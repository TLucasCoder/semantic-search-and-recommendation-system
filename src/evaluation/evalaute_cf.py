"""Evaluate CF rankings on the same chronological test split used in training."""

import argparse
from collections import Counter, defaultdict
from itertools import islice
import json
import math
from pathlib import Path

HISTORY_BUCKETS = ("0", "1", "2-4", "5+")


def history_bucket(count):
    return "0" if count == 0 else "1" if count == 1 else "2-4" if count < 5 else "5+"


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


class RankingSummary:
    """Macro-average both rankers on identical users, targets and candidates."""

    def __init__(self, k):
        self.k = k
        self.counts = Counter()
        self.coverage = defaultdict(Counter)
        self.totals = {model: defaultdict(Counter) for model in ("cf", "popularity")}

    def update(self, rankings, relevant, eligible_relevant, groups):
        for group in groups:
            self.counts[group] += 1
            self.coverage[group].update({
                "relevant_items": len(relevant),
                "recommendable_relevant_items": len(eligible_relevant),
                "recall_ceiling": min(self.k, len(eligible_relevant)) / len(relevant),
            })
        for model, ranked in rankings.items():
            metrics = ranking_metrics(ranked, relevant, self.k)
            for group in groups:
                self.totals[model][group].update(metrics)

    def summary(self, model, group):
        count = self.counts[group]
        coverage = self.coverage[group]
        relevant = coverage["relevant_items"]
        return {
            "users": count,
            "metrics": {name: value / count for name, value in
                        self.totals[model][group].items()} if count else None,
            "coverage": {
                "relevant_items": relevant,
                "recommendable_relevant_items": coverage["recommendable_relevant_items"],
                "recommendable_relevant_fraction":
                    coverage["recommendable_relevant_items"] / relevant if relevant else None,
                f"catalogue_recall_ceiling@{self.k}":
                    coverage["recall_ceiling"] / count if count else None,
            },
        }

    def result(self, threshold):
        def model_summary(model):
            return {
                **self.summary(model, "all"),
                **{group: self.summary(model, group) for group in
                   ("warm_users", "cold_users", "warm_users_warm_items")},
                "by_training_history": {
                    bucket: self.summary(model, f"history_{bucket}")
                    for bucket in HISTORY_BUCKETS
                },
            }

        return {"k": self.k, "relevance_threshold": threshold,
                **model_summary("cf"), "popularity": model_summary("popularity")}


def evaluate_thresholds(recommender, train_loader, validation_loader, test_loader,
                        k=10, relevance_thresholds=(3.0, 4.0, 5.0)):
    """Compare relevance definitions for an inference wrapper or an in-memory model.

    Targets are held-out ratings >= the threshold for products absent from
    that user's train/validation history. Users without qualifying targets
    are omitted at that threshold. Thresholds define different questions;
    do not choose one simply to maximise the test score.

    Cold target items remain misses in full/warm-user scores. The additional
    warm_users_warm_items diagnostic retains warm users with >=1 trained
    relevant target and measures only those targets, without changing ranking.
    """
    thresholds = tuple(dict.fromkeys(float(value) for value in relevance_thresholds))
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer.")
    if not thresholds or any(not math.isfinite(t) or not 1 <= t <= 5 for t in thresholds):
        raise ValueError("Relevance thresholds must be finite ratings from 1 to 5.")
    minimum_threshold = min(thresholds)
    history, test_ratings = defaultdict(set), defaultdict(dict)
    popularity, training_counts = Counter(), Counter()
    for loader in (train_loader, validation_loader):
        for users, items, _ in loader:
            if loader is train_loader:
                popularity.update(items.tolist())
                training_counts.update(users.tolist())
            for user, item in zip(users.tolist(), items.tolist()):
                history[user].add(item)

    rating_histogram, unseen_rating_histogram = Counter(), Counter()
    test_users = set()
    history_overlap = 0
    for users, items, ratings in test_loader:
        for user, item, rating in zip(users.tolist(), items.tolist(), ratings.tolist()):
            if not math.isfinite(rating) or not 1 <= rating <= 5:
                raise ValueError("Test ratings must be finite ratings from 1 to 5.")
            test_users.add(user)
            rating_histogram[format(rating, "g")] += 1
            if item in history[user]:
                history_overlap += 1
                continue
            unseen_rating_histogram[format(rating, "g")] += 1
            if rating >= minimum_threshold:
                # Preparation deduplicates pairs. Max also makes target
                # membership deterministic if duplicate records are supplied.
                test_ratings[user][item] = max(rating, test_ratings[user].get(item, rating))

    indexed = hasattr(recommender, "recommend_indices")
    model = recommender if indexed else recommender.model
    user_ids = None if indexed else {index: user for user, index in recommender.users.items()}
    item_ids = range(model.num_items) if indexed else recommender.item_ids
    warm_users = model.seen_users.tolist()
    trained_items = model.seen_items.tolist()
    popular_items = sorted((item for item in item_ids if trained_items[item]),
                           key=lambda item: (-popularity[item], item))
    summaries = {threshold: RankingSummary(k) for threshold in thresholds}
    for user, ratings in test_ratings.items():
        if indexed:
            ranked, _ = model.recommend_indices(user, k, history[user])
        else:
            results = recommender.recommend(
                user_ids[user], k=k, exclude_items=[item_ids[item] for item in history[user]])
            ranked = [row["parent_asin"] for row in results]
        popular = list(islice((item_ids[item] for item in popular_items
                               if item not in history[user]), k))
        rankings = {"cf": ranked, "popularity": popular}
        for threshold, summary in summaries.items():
            relevant = {item_ids[item] for item, rating in ratings.items() if rating >= threshold}
            if not relevant:
                continue
            eligible_relevant = {item_ids[item] for item, rating in ratings.items()
                                 if rating >= threshold and trained_items[item]}
            groups = ("all", "warm_users" if warm_users[user] else "cold_users",
                      f"history_{history_bucket(training_counts[user])}")
            summary.update(rankings, relevant, eligible_relevant, groups)
            if warm_users[user] and eligible_relevant:
                summary.update(rankings, eligible_relevant, eligible_relevant,
                               ("warm_users_warm_items",))

    test_history_counts = Counter(history_bucket(training_counts[user]) for user in test_users)
    return {
        "protocol": {
            "task": "Discover previously unreviewed products the user likes",
            "relevance": "Binary: held-out user rating >= relevance_threshold",
            "averaging": "Macro-average over users with >=1 relevant unseen test product; users can differ by threshold",
            "candidates": "All checkpoint-trained items, excluding each user's train and validation history",
            "history": "All prior ratings, including low ratings; never test interactions",
            "popularity": "Training interaction counts only; ascending item index breaks ties",
            "warm_users_warm_items": "Warm users with >=1 trained relevant target; only trained targets enter metrics",
            "coverage": "Relevant-item fraction is micro-averaged; catalogue recall ceiling is macro-averaged and accounts for k",
        },
        "diagnostics": {
            "test_users": len(test_users),
            "test_interactions": sum(rating_histogram.values()),
            "test_rating_histogram": dict(sorted(rating_histogram.items())),
            "unseen_test_rating_histogram": dict(sorted(unseen_rating_histogram.items())),
            "test_interactions_already_in_history": history_overlap,
            "test_users_by_training_history": {
                bucket: test_history_counts[bucket] for bucket in HISTORY_BUCKETS
            },
            "trained_catalogue_items": sum(trained_items),
            "mapped_catalogue_items": len(item_ids),
        },
        "thresholds": {str(t).removesuffix(".0"): summaries[t].result(t) for t in thresholds},
    }


def evaluate(recommender, train_loader, validation_loader, test_loader, k=10,
             relevance_threshold=4.0):
    """Single-threshold evaluation, preserving the existing result fields."""
    report = evaluate_thresholds(recommender, train_loader, validation_loader,
                                 test_loader, k, (relevance_threshold,))
    result = report["thresholds"][str(float(relevance_threshold)).removesuffix(".0")]
    return {**result, "protocol": report["protocol"], "diagnostics": report["diagnostics"]}


def saving_result(result, indent=None, output_path=None):
    """Save a report; an explicit output can preserve older evaluation results."""
    output_path = (Path(output_path) if output_path is not None else
                   Path(__file__).resolve().parent / "cf_evaluation_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=indent, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved evaluation results to {output_path}.")
    print(json.dumps(result, indent=indent))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path(__file__).resolve().parents[2] /
                        "artifacts/matrix_factorization/matrix_factorization_model.pth")
    parser.add_argument("--input_items", type=Path,
                        help="Override the checkpoint's items mapping; fingerprint must match")
    parser.add_argument("--input_users", type=Path,
                        help="Override the checkpoint's users mapping; fingerprint must match")
    parser.add_argument("--split_path", type=Path,
                        help="Override the saved split path; fingerprint must match the checkpoint")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--k", type=int, default=10)
    relevance = parser.add_mutually_exclusive_group()
    relevance.add_argument("--relevance-threshold", type=float, default=4.0,
                           help="Minimum actual user rating counted as liked (default: 4)")
    relevance.add_argument("--relevance-thresholds", type=float, nargs="+",
                           help="Compare cutoffs in one ranking pass, e.g. 3 4 5; users may differ")
    parser.add_argument("--output", type=Path,
                        help="Report path (default: cf_evaluation_results.json beside this script)")
    args = parser.parse_args()
    # Keep metric/report functions usable without importing the training stack.
    from src.data.loader import load_cf_split
    from src.model.cf_inference import CFRecommender

    recommender = CFRecommender(args.checkpoint, args.input_users, args.input_items)
    metadata = recommender.data_metadata
    if metadata is None:
        parser.error("This legacy checkpoint has no saved split identity. Its original split "
                     "cannot be verified; train a checkpoint with saved split metadata first.")
    split_path = args.split_path if args.split_path is not None else Path(metadata["split_path"])
    train, validation, test, num_users, num_items = load_cf_split(
        split_path, args.batch_size, expected_sha256=metadata["split_sha256"])
    if (len(recommender.users), len(recommender.items)) != (num_users, num_items):
        raise ValueError("Dataset mappings do not match the checkpoint.")
    if args.relevance_thresholds is not None:
        result = evaluate_thresholds(recommender, train, validation, test, args.k,
                                     args.relevance_thresholds)
    else:
        result = evaluate(recommender, train, validation, test, args.k,
                          args.relevance_threshold)
    result["data_identity"] = {**metadata, "split_path": str(split_path.resolve())}
    saving_result(result, indent=2, output_path=args.output)


if __name__ == "__main__":
    main()
