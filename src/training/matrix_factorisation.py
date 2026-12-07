"""Matrix factorisation and bias-only models, checkpoint loading, and metrics."""

from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
import json
import math

import torch
import torch.nn as nn


# Last MF run configuration, used by both programmatic training and the CLI.
TRAINING_CONFIG = {
    "epochs": 10,
    "k_factor": 32,
    "lr": 0.001,
    "weight_decay": 1e-6,
    "seed": 42,
    "ranking_k": 15,
    "negative_ratio": 4,
    "popularity_ratio": 0.2,  # 0 = uniform, 1 = popularity, values between mix both.
}
GRID_SEARCH_CONFIG = {
    "k_factors": (16, 32, 64),
    "lr": (0.001, 0.003),
    "weight_decays": (0.0, 1e-6, 1e-5),
}
BIAS_ONLY_TRAINING_CONFIG = dict(TRAINING_CONFIG)
BIAS_ONLY_GRID_SEARCH_CONFIG = dict(GRID_SEARCH_CONFIG)
BATCH_SIZE = 1024


class BiasOnlyTrainer(nn.Module):
    """Global log-odds offset plus user/item biases, without latent factors."""

    model_type = "bias_only"
    checkpoint_name = "bias_only_model"

    def __init__(self, num_users, num_items, global_mean=0.0):
        super().__init__()
        self.register_buffer("global_mean", torch.tensor(float(global_mean)))
        self.register_buffer("seen_users", torch.zeros(num_users, dtype=torch.bool))
        self.register_buffer("seen_items", torch.zeros(num_items, dtype=torch.bool))
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        self.num_items = num_items
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_indices, item_indices):
        return (self.global_mean + self.user_bias(user_indices).squeeze(-1)
                + self.item_bias(item_indices).squeeze(-1))

    def _item_scores(self, user_index):
        scores = self.item_bias.weight[:, 0] + self.global_mean
        if user_index is not None and self.seen_users[user_index].item():
            scores = scores + self.user_bias.weight[user_index, 0]
        return scores

    @torch.inference_mode()
    def recommend_indices(self, user_index, k=10, exclude_items=()):
        """Rank items with positive training observations; mask prior history."""
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError("k must be a positive integer.")
        scores = self._item_scores(user_index)
        eligible = self.seen_items.clone()
        eligible[list(exclude_items)] = False
        indices = torch.where(eligible & torch.isfinite(scores))[0]
        order = torch.argsort(scores[indices], descending=True, stable=True)[:k]
        ranked = indices[order]
        return ranked.tolist(), scores[ranked].tolist()


class MatrixFactorisationTrainer(BiasOnlyTrainer):
    """Add a user/item embedding dot product to the bias-only score.

    global_mean retains its checkpoint key but stores a log-odds offset.
    Seen masks represent observed training purchases, never sampled negatives.
    """

    model_type = "matrix_factorisation"
    checkpoint_name = "matrix_factorization_model"

    def __init__(self, num_users, num_items, k_factor=32, global_mean=0.0):
        super().__init__(num_users, num_items, global_mean)
        self.user_embedding = nn.Embedding(num_users, k_factor)
        self.item_embedding = nn.Embedding(num_items, k_factor)
        self.k = k_factor
        self.use_embeddings = True
        nn.init.normal_(self.user_embedding.weight, std=0.06)
        nn.init.normal_(self.item_embedding.weight, std=0.06)

    def forward(self, user_indices, item_indices):
        if not self.use_embeddings:
            return super().forward(user_indices, item_indices)
        interaction = (self.user_embedding(user_indices) * self.item_embedding(item_indices)).sum(dim=1)
        return super().forward(user_indices, item_indices) + interaction

    def _item_scores(self, user_index):
        scores = super()._item_scores(user_index)
        if self.use_embeddings and user_index is not None and self.seen_users[user_index].item():
            scores = scores + self.item_embedding.weight @ self.user_embedding.weight[user_index]
        return scores


def model_from_state(state):
    """Restore NN, MF, or bias-only weights, including existing checkpoints."""
    if "user_tower.0.weight" in state:
        from src.training.two_tower_nn import model_from_state as load_nn
        return load_nn(state)
    num_users = state["user_bias.weight"].shape[0]
    num_items = state["item_bias.weight"].shape[0]
    if "user_embedding.weight" in state:
        model = MatrixFactorisationTrainer(num_users, num_items, state["user_embedding.weight"].shape[1])
    else:
        model = BiasOnlyTrainer(num_users, num_items)
    model.load_state_dict(state)
    return model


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
    discounts = [1 / math.log2(rank + 2) for rank in range(k)]

    def accumulate(rankings, relevant, eligible, groups):
        for group in groups:
            counts[group] += 1
            coverage[group].update(relevant_items=len(relevant),
                                   recommendable_relevant_items=len(eligible),
                                   recall_ceiling=min(k, len(eligible)) / len(relevant))
        for name, ranked in rankings.items():
            hits = [item in relevant for item in ranked[:k]]
            metrics = {
                f"ndcg@{k}": sum(hit * d for hit, d in zip(hits, discounts)) /
                              sum(discounts[:min(k, len(relevant))]),
                f"recall@{k}": sum(hits) / len(relevant),
                f"precision@{k}": sum(hits) / k,
                f"hit_rate@{k}": float(any(hits)),
            }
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
    observed purchases only. Checkpoint selection uses ranking NDCG instead.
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


@torch.no_grad()
def embedding_probe(model):
    """Report shared bias diagnostics, plus latent norms for MF models only."""
    diagnostics = {"item_bias_std": model.item_bias.weight.std(unbiased=False).item()}
    if not isinstance(model, MatrixFactorisationTrainer):
        return diagnostics

    u_emb = model.user_embedding.weight
    i_emb = model.item_embedding.weight

    diagnostics.update({
        "user_norm": u_emb.norm(dim=1).mean().item(),
        "item_norm": i_emb.norm(dim=1).mean().item(),
        "warm_user_norm": u_emb[model.seen_users]
            .norm(dim=1).mean().item() if model.seen_users.any().item() else None,
        "warm_item_norm": i_emb[model.seen_items]
            .norm(dim=1).mean().item() if model.seen_items.any().item() else None,
    })
    return diagnostics

def evaluate_test(checkpoint, train_loader, test_loader, output_path, ranking_k=15):
    """Evaluate the selected checkpoint with the same method as validation.

    Keep ranking diagnostics under recommendations, including coverage and
    warm/cold groups. As in validation, exclude only observed training history.
    """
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


