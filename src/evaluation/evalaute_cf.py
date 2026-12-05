"""Evaluate a saved CF checkpoint on its recorded test split."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
import math
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "artifacts/workspace/matrix_factorization_min15/matrix_factorization_model.pth"
DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/workspace/evaluation/cf_results.json"


def ranking_metrics(ranked_ids, relevant, k=15):
    """Binary relevance; precision divides by k even for short result lists."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or not relevant:
        raise ValueError("k must be a positive integer and relevant items must be nonempty.")
    hits = [item in relevant for item in ranked_ids[:k]]
    discounts = [1 / math.log2(rank + 2) for rank in range(k)]
    return {
        f"ndcg@{k}": sum(hit * d for hit, d in zip(hits, discounts)) /
                     sum(discounts[:min(k, len(relevant))]),
        f"recall@{k}": sum(hits) / len(relevant),
        f"precision@{k}": sum(hits) / k,
        f"hit_rate@{k}": float(any(hits)),
    }


def evaluate(recommender, train_loader, validation_loader, test_loader, k=15):
    """Macro-average top-k metrics over users with relevant unseen test products.

    Exclude all training/validation history. Relevant untrained test items count
    as misses. Both rankers use the same users, exclusions and trained catalogue.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    history, positives = defaultdict(set), defaultdict(set)
    saved_counts = getattr(getattr(train_loader, "dataset", None), "cf_metadata", {}).get("popularity_counts")
    popularity = Counter(saved_counts or {})
    for loader in (train_loader, validation_loader):
        for users, items, labels in loader:
            if any(label != 1 for label in labels.tolist()):
                raise ValueError("Observed history must contain implicit labels of 1.")
            if loader is train_loader and saved_counts is None:
                popularity.update(items.tolist())
            for user, item in zip(users.tolist(), items.tolist()):
                history[user].add(item)
    for users, items, labels in test_loader:
        for user, item, label in zip(users.tolist(), items.tolist(), labels.tolist()):
            if label != 1:
                raise ValueError("Test observations must have implicit labels of 1.")
            if item not in history[user]:
                positives[user].add(item)

    user_ids = {index: user for user, index in recommender.users.items()}
    item_ids = recommender.item_ids
    trained_items = recommender.model.seen_items.tolist()
    popular_items = sorted((item for item in item_ids if trained_items[item]),
                           key=lambda item: (-popularity[item], item))
    totals = {"cf": Counter(), "popularity": Counter()}
    for user, items in positives.items():
        results = recommender.recommend(
            user_ids[user], k=k, exclude_items=[item_ids[item] for item in history[user]])
        popular = list(islice((item_ids[item] for item in popular_items
                               if item not in history[user]), k))
        relevant = {item_ids[item] for item in items}
        for name, ranked in (("cf", [row["parent_asin"] for row in results]),
                             ("popularity", popular)):
            totals[name].update(ranking_metrics(ranked, relevant, k))

    users = len(positives)

    def average(name):
        return {metric: value / users for metric, value in totals[name].items()} if users else None

    return {
        "k": k, "interaction_type": "implicit",
        "users": users, "metrics": average("cf"),
        "popularity": {"users": users, "metrics": average("popularity")},
    }


def saving_result(result, indent=2, output_path=None):
    output_path = Path(output_path) if output_path is not None else DEFAULT_OUTPUT
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=indent, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=indent))
    print(f"Saved evaluation results to {output_path}.")


def evaluate_checkpoint(checkpoint, output_path=None, *, input_users=None, input_items=None,
                        split_path=None, batch_size=1024, k=15):
    """Display and save test loss and rankings for the selected checkpoint.

    Use its verified observed-only split. BCE covers observed test purchases;
    ranking excludes both training and validation history. Call after training
    or grid search has finished selecting the best validation checkpoint.
    """
    from src.data.loader import load_cf_split
    from src.model.cf_inference import CFRecommender
    from src.training.train_cf import evaluate_metrics

    checkpoint = Path(checkpoint)
    recommender = CFRecommender(checkpoint, input_users, input_items)
    metadata = recommender.data_metadata
    if metadata is None:
        raise ValueError("This checkpoint has no saved split identity; its original split cannot be verified.")
    split_path = Path(split_path if split_path is not None else metadata["split_path"])
    train, validation, test, num_users, num_items = load_cf_split(
        split_path, batch_size, expected_sha256=metadata["split_sha256"])
    if (len(recommender.users), len(recommender.items)) != (num_users, num_items):
        raise ValueError("Dataset mappings do not match the checkpoint.")
    result = evaluate_metrics(recommender.model, test, report_groups=True)
    result.update(evaluate(recommender, train, validation, test, k))
    result.update(bce_scope="observed_test_purchases", checkpoint=str(checkpoint.resolve()),
                  split_path=str(split_path.resolve()))
    saving_result(result, output_path=output_path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--input_items", type=Path, help="Override items mapping; fingerprint must match")
    parser.add_argument("--input_users", type=Path, help="Override users mapping; fingerprint must match")
    parser.add_argument("--split_path", type=Path, help="Override saved split; fingerprint must match")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--k", type=int, default=15)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        evaluate_checkpoint(args.checkpoint, args.output, input_users=args.input_users,
                            input_items=args.input_items, split_path=args.split_path,
                            batch_size=args.batch_size, k=args.k)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
