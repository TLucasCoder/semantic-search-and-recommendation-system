"""Matrix factorisation and bias-only models, configuration, and weight diagnostics."""

import torch
import torch.nn as nn


# Last MF run configuration, used by both programmatic training and the CLI.
TRAINING_CONFIG = {
    "epochs": 8,
    "k_factor": 32,
    "lr": 0.001,
    "weight_decay": 1e-6,
    "seed": 42,
    "ranking_k": 200,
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
BATCH_SIZE = 256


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
        from src.training.models.two_tower_nn import model_from_state as load_nn
        return load_nn(state)
    num_users = state["user_bias.weight"].shape[0]
    num_items = state["item_bias.weight"].shape[0]
    if "user_embedding.weight" in state:
        model = MatrixFactorisationTrainer(num_users, num_items, state["user_embedding.weight"].shape[1])
    else:
        model = BiasOnlyTrainer(num_users, num_items)
    model.load_state_dict(state)
    return model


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
