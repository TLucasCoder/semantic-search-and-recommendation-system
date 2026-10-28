"""Evaluate CF rankings on the same chronological test split used in training."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

from src.data.loader import Default_items, Default_users, PROJECT_ROOT, load_cf_data
from src.model.cf_inference import CFRecommender


def ranking_metrics(ranked_ids, relevant, k=10):
    """Binary relevance; precision always uses k, even for short result lists."""
    if k < 1 or not relevant:
        raise ValueError("k must be positive and relevant items must be nonempty.")
    hits = [item in relevant for item in ranked_ids[:k]]
    discounts = [1 / math.log2(rank + 2) for rank in range(k)]
    dcg = sum(hit * discount for hit, discount in zip(hits, discounts))
    return {
        f"ndcg@{k}": dcg / sum(discounts[:min(k, len(relevant))]),
        f"recall@{k}": sum(hits) / len(relevant),
        f"precision@{k}": sum(hits) / k,
        f"hit_rate@{k}": float(any(hits)),
    }


def evaluate(recommender, train_loader, validation_loader, test_loader, k=10,
             relevance_threshold=4.0):
    """Macro-average over users with positive test items unseen before test.

    Rank the full trained-item catalogue using inference's cold-user fallback.
    Cold test items remain in the relevance denominator and count as misses.
    """
    if k < 1 or not math.isfinite(relevance_threshold):
        raise ValueError("k must be positive and relevance_threshold must be finite.")
    history, positives = defaultdict(set), defaultdict(set)
    for loader in (train_loader, validation_loader):
        for users, items, _ in loader:
            for user, item in zip(users.tolist(), items.tolist()):
                history[user].add(item)
    for users, items, ratings in test_loader:
        for user, item, rating in zip(users.tolist(), items.tolist(), ratings.tolist()):
            if rating >= relevance_threshold and item not in history[user]:
                positives[user].add(item)
    if not positives:
        raise ValueError("No users have relevant unseen test items.")

    user_ids = {index: user for user, index in recommender.users.items()}
    item_ids = recommender.item_ids
    totals = defaultdict(float)
    for user, items in positives.items():
        results = recommender.recommend(
            user_ids[user], k=k, exclude_items=[item_ids[item] for item in history[user]])
        metrics = ranking_metrics([row["parent_asin"] for row in results],
                                  {item_ids[item] for item in items}, k)
        for name, value in metrics.items():
            totals[name] += value
    return {
        "users": len(positives), "k": k, "relevance_threshold": relevance_threshold,
        "metrics": {name: value / len(positives) for name, value in totals.items()},
    }

def saving_result(result, indent=None):
    """Save evaluation results to a JSON file in the same directory as the checkpoint."""
    output_path = Path(__file__).resolve().parent / "cf_evaluation_results.json"
    output_path.write_text(json.dumps(result, indent=indent), encoding="utf-8")
    print(f"Saved evaluation results to {output_path}.")
    print(json.dumps(result, indent=indent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT /
                        "artifacts/matrix_factorization/matrix_factorization_model.pth")
    parser.add_argument("--input_items", type=Path, default=Default_items)
    parser.add_argument("--input_users", type=Path, default=Default_users)
    parser.add_argument("--input_interactions", type=Path)
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--relevance-threshold", type=float, default=4.0)
    args = parser.parse_args()
    # Use the same inputs and ratios as the checkpoint's training run.
    train, validation, test, num_users, num_items = load_cf_data(
        args.input_items, args.input_users, args.input_interactions,
        args.train_ratio, args.val_ratio)
    recommender = CFRecommender(args.checkpoint, args.input_users, args.input_items)
    if (len(recommender.users), len(recommender.items)) != (num_users, num_items):
        raise ValueError("Dataset mappings do not match the checkpoint.")
    saving_result(evaluate(recommender, train, validation, test, args.k,
                              args.relevance_threshold), indent=2)
    


'cold start evaluation should be added later'

if __name__ == "__main__":
    main()
