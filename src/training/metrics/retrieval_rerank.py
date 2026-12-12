"""Retrieval evaluation for the staged retrieval/reranking pipeline."""

from collections import Counter

import torch


class RetrievalEvaluation:
    """Frozen per-user queries, targets, and history exclusions."""

    def __init__(self, queries, history, num_items):
        rows_by_user = {}
        for row, user in enumerate(queries["user_indices"].tolist()):
            rows_by_user.setdefault(user, row)
        self.users = torch.tensor(sorted(rows_by_user), dtype=torch.long)
        self.profiles = queries["history_text_features"][[rows_by_user[user] for user in self.users.tolist()]]
        row_indices = torch.searchsorted(self.users, queries["user_indices"])
        if not torch.allclose(self.profiles[row_indices], queries["history_text_features"], atol=1e-7, rtol=0):
            raise ValueError("Held-out queries must share one frozen history per user.")
        self.blocked = torch.zeros((len(self.users), num_items), dtype=torch.bool)
        for row, user in enumerate(self.users.tolist()):
            self.blocked[row, list(history.get(user, ()))] = True
        self.relevant = torch.zeros_like(self.blocked)
        self.relevant[row_indices, queries["item_indices"]] = True
        self.relevant &= ~self.blocked
        if not self.relevant.any(dim=1).all():
            raise ValueError("Every evaluation user needs an unseen relevant item.")


def _accumulate_retrieval_ranking(totals, scores, relevant, eligible, k):
    ranked = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :k]
    finite = scores.gather(1, ranked).isfinite()
    hits = relevant.gather(1, ranked) & finite
    counts = relevant.sum(dim=1)
    valid = counts > 0
    discounts = 1 / torch.log2(torch.arange(ranked.shape[1], device=scores.device, dtype=torch.float64) + 2)
    ideal = discounts.cumsum(0)[counts.clamp(1, ranked.shape[1]) - 1]
    hit_counts = hits.sum(dim=1)
    metrics = {
        f"recall@{k}": hit_counts.double() / counts.clamp_min(1),
        f"ndcg@{k}": (hits * discounts).sum(dim=1) / ideal,
        f"precision@{k}": hit_counts.double() / k,
        f"hit_rate@{k}": hits.any(dim=1).double(),
    }
    totals["users"] += valid.sum().item()
    for name, values in metrics.items():
        totals[name] += values[valid].sum().item()
    covered = (relevant & eligible).sum(dim=1)
    totals["relevant_items"] += counts.sum().item()
    totals["recommendable_relevant_items"] += covered.sum().item()
    totals["recall_ceiling"] += (covered.clamp_max(k).double() / counts.clamp_min(1))[valid].sum().item()


@torch.inference_mode()
def evaluate_retrieval(model, evaluation, *, use_history, k=200, policies=("trained_items",), batch_size=256):
    """Rank cached item vectors with identical exclusions for each model."""
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer.")
    if not policies or any(policy not in ("trained_items", "catalogue") for policy in policies):
        raise ValueError("Unknown retrieval candidate policy.")
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    totals = {}
    groups = ("all", "trained_item_targets", "untrained_item_targets")
    for policy in policies:
        totals[policy] = {group: Counter() for group in groups}
    try:
        items = torch.arange(model.num_items, device=device)
        item_vectors = model.encode_item(items)
        seen = model.seen_items.unsqueeze(0)
        for start in range(0, len(evaluation.users), batch_size):
            users = evaluation.users[start:start + batch_size].to(device)
            profiles = evaluation.profiles[start:start + batch_size].to(device)
            if use_history:
                user_vectors = model.encode_user(users, profiles)
            else:
                user_vectors = model.encode_user(users) * model.seen_users[users].unsqueeze(1)
            scores = user_vectors @ item_vectors.T
            scores += model.global_mean + model.user_bias(users) * model.seen_users[users].unsqueeze(1)
            scores += model.item_bias.weight[:, 0] * model.seen_items
            blocked = evaluation.blocked[start:start + batch_size].to(device)
            relevant = evaluation.relevant[start:start + batch_size].to(device)
            for policy in policies:
                eligible = ~blocked
                if policy == "trained_items":
                    eligible = eligible & seen
                ranked_scores = scores.masked_fill(~eligible, float("-inf"))
                targets = {"all": relevant, "trained_item_targets": relevant & seen,
                           "untrained_item_targets": relevant & ~seen}
                for group, group_targets in targets.items():
                    _accumulate_retrieval_ranking(totals[policy][group], ranked_scores, group_targets, eligible, k)
    finally:
        model.train(was_training)

    def summary(counts):
        users = counts["users"]
        relevant = counts["relevant_items"]
        return {
            "users": users,
            "metrics": {name: counts[name] / users for name in
                        (f"recall@{k}", f"ndcg@{k}", f"precision@{k}", f"hit_rate@{k}")} if users else None,
            "coverage": {
                "relevant_items": relevant,
                "recommendable_relevant_items": counts["recommendable_relevant_items"],
                "recommendable_relevant_fraction": counts["recommendable_relevant_items"] / relevant if relevant else None,
                f"catalogue_recall_ceiling@{k}": counts["recall_ceiling"] / users if users else None,
            },
        }

    results = {}
    for policy in policies:
        results[policy] = {"k": k, "candidate_policy": policy, "ranking_history": "retrieval_train+reranker_train",
                           **summary(totals[policy]["all"])}
        for group in groups[1:]:
            results[policy][group] = summary(totals[policy][group])
    return results
