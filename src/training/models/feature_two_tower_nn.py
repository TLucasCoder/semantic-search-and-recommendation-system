"""Feature-aware towers with per-query user history."""

import torch
import torch.nn as nn

from src.training.models.two_tower_nn import TwoTowerModel


TRAINING_CONFIG = {
    "epochs": 8,
    "k_factor": 32,
    "hidden_dim": 64,
    "category_dim": 8,
    "id_dropout": 0.1,
    "lr": 0.001,
    "weight_decay": 8e-5,
    "seed": 42,
    "ranking_k": 200,
    "negative_ratio": 4,
    "popularity_ratio": 0.2,
}
BATCH_SIZE = 256


class FeatureTwoTowerModel(TwoTowerModel):
    model_type = "feature_two_tower"
    checkpoint_name = "feature_two_tower_model"

    def __init__(self, num_users, num_items, k_factor=32, hidden_dim=64, global_mean=0.0,
                 *, item_text_features, item_categories, item_category_mask, num_categories,
                 trained_user_mask, trained_item_mask, category_dim=8, id_dropout=0.1):
        super().__init__(num_users, num_items, k_factor, hidden_dim, global_mean=global_mean)
        text = torch.as_tensor(item_text_features, dtype=torch.float32).detach().clone()
        categories = torch.as_tensor(item_categories, dtype=torch.long).detach().clone()
        mask = torch.as_tensor(item_category_mask, dtype=torch.bool).detach().clone()
        if text.ndim != 2 or text.shape[0] != num_items or text.shape[1] < 1 or not torch.isfinite(text).all():
            raise ValueError("Expected finite item text features [num_items, text_dim].")
        if (categories.ndim != 2 or categories.shape[0] != num_items or categories.shape[1] < 1
                or categories.shape != mask.shape or not torch.equal(categories != 0, mask)
                or not mask.any(dim=1).all() or categories.min() < 0 or categories.max() >= num_categories):
            raise ValueError("Invalid category IDs, vocabulary size, or pooling mask.")
        if not 0 <= id_dropout < 1:
            raise ValueError("id_dropout must be between zero and one.")
        users_seen = torch.as_tensor(trained_user_mask, dtype=torch.bool)
        items_seen = torch.as_tensor(trained_item_mask, dtype=torch.bool)
        if users_seen.shape != (num_users,) or items_seen.shape != (num_items,):
            raise ValueError("Training masks must match user and item dimensions.")
        self.seen_users.copy_(users_seen)
        self.seen_items.copy_(items_seen)
        self.register_buffer("item_text_features", text)
        self.register_buffer("item_categories", categories)
        self.register_buffer("item_category_mask", mask)
        self.register_buffer("id_dropout_probability", torch.tensor(float(id_dropout)))
        self.id_dropout = id_dropout
        self.text_dim = text.shape[1]
        self.category_embedding = nn.Embedding(num_categories, category_dim, padding_idx=0)
        self.user_tower = nn.Sequential(nn.Linear(k_factor + self.text_dim, hidden_dim),
                                        nn.ReLU(), nn.Linear(hidden_dim, k_factor))
        self.item_tower = nn.Sequential(nn.Linear(k_factor + self.text_dim + category_dim, hidden_dim),
                                        nn.ReLU(), nn.Linear(hidden_dim, k_factor))
        self.init_weights(0.06)
        nn.init.normal_(self.category_embedding.weight, std=0.06)
        with torch.no_grad():
            self.category_embedding.weight[0].zero_()

    def _id_features(self, indices, embedding, seen):
        features = embedding(indices) * seen[indices].unsqueeze(-1)
        if self.training and self.id_dropout:
            keep = torch.rand((*indices.shape, 1), device=indices.device) >= self.id_dropout
            features = features * keep
        return features

    def encode_user(self, user_indices, history_text_features=None):
        if history_text_features is None or history_text_features.shape != (*user_indices.shape, self.text_dim):
            raise ValueError("Supply one history text vector per user query.")
        user_ids = self._id_features(user_indices, self.user_embedding, self.seen_users)
        combined = torch.cat((user_ids, history_text_features), dim=-1)
        return self.user_tower(combined)

    def encode_item(self, item_indices):
        item_ids = self._id_features(item_indices, self.item_embedding, self.seen_items)
        mask = self.item_category_mask[item_indices].unsqueeze(-1)
        category_vectors = self.category_embedding(self.item_categories[item_indices])
        category_sum = (category_vectors * mask).sum(dim=-2)
        category_mean = category_sum / mask.sum(dim=-2).clamp_min(1)
        combined = torch.cat((item_ids, self.item_text_features[item_indices], category_mean), dim=-1)
        return self.item_tower(combined)

    def score_candidates(self, user_indices, candidate_indices, history_text_features):
        """Score [batch, candidates] using one shared history per query."""
        if user_indices.ndim != 1 or candidate_indices.ndim != 2 or len(candidate_indices) != len(user_indices):
            raise ValueError("Expected users [batch] and candidates [batch, candidates].")
        user_vectors = self.encode_user(user_indices, history_text_features)
        item_vectors = self.encode_item(candidate_indices)
        interaction = (user_vectors.unsqueeze(1) * item_vectors).sum(dim=-1)
        user_bias = self.user_bias(user_indices) * self.seen_users[user_indices].unsqueeze(-1)
        item_bias = self.item_bias(candidate_indices).squeeze(-1) * self.seen_items[candidate_indices]
        return self.global_mean + user_bias + item_bias + interaction

    def forward(self, user_indices, item_indices, history_text_features=None):
        return self.score_candidates(user_indices, item_indices.unsqueeze(-1), history_text_features).squeeze(-1)

    @torch.inference_mode()
    def recommend_indices(self, user_index, k=200, exclude_items=(), *, history_text_features=None):
        """Rank the known catalogue, including items with unseen IDs."""
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer.")
        device = self.item_text_features.device
        user = torch.tensor([user_index], device=device)
        if history_text_features is None:
            raise ValueError("Recommendations require the query's history text vector.")
        history = torch.as_tensor(history_text_features, dtype=torch.float32, device=device).reshape(1, -1)
        items = torch.arange(self.num_items, device=device)
        scores = self.score_candidates(user, items.unsqueeze(0), history)[0]
        eligible = torch.isfinite(scores)
        eligible[list(exclude_items)] = False
        candidates = items[eligible]
        ranked = candidates[torch.argsort(scores[candidates], descending=True, stable=True)[:k]]
        return ranked.tolist(), scores[ranked].tolist()


def model_from_state(state):
    """Restore on CPU, including checkpoints saved from CUDA."""
    state = {name: tensor.cpu() for name, tensor in state.items()}
    model = FeatureTwoTowerModel(
        state["user_embedding.weight"].shape[0], state["item_embedding.weight"].shape[0],
        k_factor=state["user_embedding.weight"].shape[1], hidden_dim=state["user_tower.0.weight"].shape[0],
        item_text_features=state["item_text_features"], item_categories=state["item_categories"],
        item_category_mask=state["item_category_mask"], num_categories=state["category_embedding.weight"].shape[0],
        category_dim=state["category_embedding.weight"].shape[1],
        trained_user_mask=state["seen_users"], trained_item_mask=state["seen_items"],
        id_dropout=float(state["id_dropout_probability"]),
    )
    model.load_state_dict(state)
    return model
