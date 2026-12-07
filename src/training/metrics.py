"""Shared MF/NN metrics, validation, and post-training checkpoint evaluation."""

from collections import Counter, defaultdict
from itertools import islice
import json
import math
from pathlib import Path

import torch
import torch.nn as nn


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


class BinaryInteractionMetrics:
    """Accumulate unweighted binary loss and probability diagnostics."""

    def __init__(self):
        self.count = 0
        self.loss = self.squared_error = self.probability_sum = 0.0

    def update(self, logits, targets):
        if not torch.all((targets == 0) | (targets == 1)):
            raise ValueError("Interaction labels must be binary (0 or 1).")
        self.count += targets.numel()
        self.loss += nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="sum").item()
        probabilities = logits.sigmoid()
        self.squared_error += (probabilities - targets).square().sum().item()
        self.probability_sum += probabilities.sum().item()

    def result(self):
        if not self.count:
            return {"count": 0}
        return {"count": self.count, "bce": self.loss / self.count,
                "brier_score": self.squared_error / self.count,
                "prediction_mean": self.probability_sum / self.count}


@torch.no_grad()
def _recommendation_metrics(model, train_loader, positives, k):
    """Validate recommendations against held-out purchases, excluding training history."""
    history = defaultdict(set)
    saved_counts = getattr(train_loader.dataset, "cf_metadata", {}).get("popularity_counts")
    popularity, training_counts = Counter(saved_counts or {}), Counter()
    for users, items, _ in train_loader:
        if saved_counts is None:
            popularity.update(items.tolist())
        training_counts.update(users.tolist())
        for user, item in zip(users.tolist(), items.tolist()):
            history[user].add(item)

    trained_items = model.seen_items.tolist()
    warm_users = model.seen_users.tolist()
    popular_items = sorted((i for i, seen in enumerate(trained_items) if seen),
                           key=lambda i: (-popularity[i], i))
    totals = {name: defaultdict(Counter) for name in ("cf", "popularity")}
    counts, coverage = Counter(), defaultdict(Counter)

    def accumulate(rankings, relevant, eligible, groups):
        for group in groups:
            counts[group] += 1
            coverage[group].update(relevant_items=len(relevant),
                                   recommendable_relevant_items=len(eligible),
                                   recall_ceiling=min(k, len(eligible)) / len(relevant))
        for name, ranked in rankings.items():
            metrics = ranking_metrics(ranked, relevant, k)
            for group in groups:
                totals[name][group].update(metrics)

    for user, items in positives.items():
        relevant = items - history[user]
        if not relevant:
            continue
        eligible = {item for item in relevant if trained_items[item]}
        ranked, _ = model.recommend_indices(user, k, history[user])
        popular = list(islice((item for item in popular_items if item not in history[user]), k))
        rankings = {"cf": ranked, "popularity": popular}
        count = training_counts[user]
        bucket = "0" if count == 0 else "1" if count == 1 else "2-4" if count < 5 else "5+"
        groups = ("all", "warm_users" if warm_users[user] else "cold_users", f"history_{bucket}")
        accumulate(rankings, relevant, eligible, groups)
        if warm_users[user] and eligible:
            accumulate(rankings, eligible, eligible, ("warm_users_warm_items",))

    def summary(name, group):
        count, covered = counts[group], coverage[group]
        relevant = covered["relevant_items"]
        return {
            "users": count,
            "metrics": {key: value / count for key, value in totals[name][group].items()} if count else None,
            "coverage": {
                "relevant_items": relevant,
                "recommendable_relevant_items": covered["recommendable_relevant_items"],
                "recommendable_relevant_fraction": covered["recommendable_relevant_items"] / relevant
                                                  if relevant else None,
                f"catalogue_recall_ceiling@{k}": covered["recall_ceiling"] / count if count else None,
            },
        }

    def model_summary(name):
        return {
            **summary(name, "all"),
            **{group: summary(name, group) for group in
               ("warm_users", "cold_users", "warm_users_warm_items")},
            "by_training_history": {bucket: summary(name, f"history_{bucket}")
                                    for bucket in ("0", "1", "2-4", "5+")},
        }

    return {"k": k, "interaction_type": "implicit", **model_summary("cf"),
            "popularity": model_summary("popularity")}


@torch.no_grad()
def evaluate_metrics(model, data_loader, report_groups=False, train_loader=None, ranking_k=10,
                     *, recommendation_metrics=None):
    """Evaluate binary labels and optionally full-catalogue purchase rankings.

    Saved validation/test splits contain positives only, so their BCE describes
    observed purchases only. Checkpoint selection uses ranking recall instead.
    """
    if isinstance(ranking_k, bool) or not isinstance(ranking_k, int) or ranking_k < 1:
        raise ValueError("ranking_k must be a positive integer.")
    device = next(model.parameters()).device
    overall, warm, cold = (BinaryInteractionMetrics() for _ in range(3))
    positives = defaultdict(set)
    was_training = model.training
    model.eval()
    try:
        for user_idx, item_idx, labels in data_loader:
            user_idx, item_idx, labels = (tensor.to(device) for tensor in (user_idx, item_idx, labels))
            predictions = model(user_idx, item_idx)
            overall.update(predictions, labels)
            if report_groups:
                mask = model.seen_users[user_idx] & model.seen_items[item_idx]
                warm.update(predictions[mask], labels[mask])
                cold.update(predictions[~mask], labels[~mask])
            if train_loader is not None:
                for user, item, value in zip(user_idx.tolist(), item_idx.tolist(), labels.tolist()):
                    if value == 1:
                        positives[user].add(item)
        if not overall.count:
            raise ValueError("Cannot evaluate an empty dataset.")
        result = overall.result()
        if report_groups:
            result.update(warm=warm.result(), cold=cold.result())
        if train_loader is not None:
            rank_metrics = recommendation_metrics or _recommendation_metrics
            result["recommendations"] = rank_metrics(model, train_loader, positives, ranking_k)
        return result
    finally:
        model.train(was_training)


def evaluate_without_embeddings(model, data_loader, report_groups=False, train_loader=None, ranking_k=10,
                                *, evaluator=None):
    """Evaluate the same learned MF biases with the latent dot product disabled.

    Restore the embedding flag even if evaluation fails. No weights, gradients,
    or optimizer state are changed by this comparison.
    """
    previous = model.use_embeddings
    model.use_embeddings = False
    try:
        evaluate = evaluator or evaluate_metrics
        return evaluate(model, data_loader, report_groups=report_groups,
                        train_loader=train_loader, ranking_k=ranking_k)
    finally:
        model.use_embeddings = previous


def evaluate_test(checkpoint, train_loader, test_loader, output_path, ranking_k=15):
    """Evaluate the selected checkpoint with the same method as validation.

    Keep ranking diagnostics under recommendations, including coverage and
    warm/cold groups. As in validation, exclude only observed training history.
    """
    from src.training.matrix_factorisation import MatrixFactorisationTrainer, model_from_state

    checkpoint, output_path = Path(checkpoint), Path(output_path)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = model_from_state(saved["state_dict"])
    result = evaluate_metrics(model, test_loader, report_groups=True,
                              train_loader=train_loader, ranking_k=ranking_k)
    result.update(bce_scope="observed_test_purchases", ranking_history="train",
                  training_loss=saved.get("training", {}).get("loss"),
                  checkpoint=str(checkpoint.resolve()))
    if saved.get("data") is not None:
        result["split_path"] = saved["data"]["split_path"]
    if isinstance(model, MatrixFactorisationTrainer):
        result["without_embeddings"] = evaluate_without_embeddings(
            model, test_loader, report_groups=True, train_loader=train_loader, ranking_k=ranking_k)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = json.dumps(result, indent=2, allow_nan=False)
    output_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"Saved test results to {output_path}.")
    return result
