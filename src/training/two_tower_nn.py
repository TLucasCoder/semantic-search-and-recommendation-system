"""Two-tower neural collaborative filtering model and its run settings."""

import torch
import torch.nn as nn

from src.training.matrix_factorisation import BiasOnlyTrainer


TRAINING_CONFIG = {
    "epochs": 8,
    "k_factor": 32,
    "lr": 0.001,
    "weight_decay": 8e-5,
    "seed": 42,
    "ranking_k": 200,
    "negative_ratio": 4,
    "popularity_ratio": 0.2,
}
GRID_SEARCH_CONFIG = {
    "k_factors": (16, 32, 64),
    "lr": (0.001, 0.003),
    "weight_decays": (0.0, 1e-6, 5e-5),
}
BATCH_SIZE = 256


class TwoTowerModel(BiasOnlyTrainer):
    model_type = "two_tower_nn"
    checkpoint_name = "two_tower_nn_model"

    def __init__(
        self,
        num_users,
        num_items,
        num_categories=0,
        item_text_features=None,
        item_categories=0,
        k_factor=32,
        hidden_dim=64,
        init_std=0.06,
        global_mean=0.0,
        
    ):
        super().__init__(num_users, num_items, global_mean)
        self.k = k_factor

        self.user_embedding = nn.Embedding(
            num_users, k_factor
        )
        self.item_embedding = nn.Embedding(
            num_items, k_factor
        )

        self.category_embedding = nn.Embedding(
                    num_categories, 8)
        
        self.register_buffer("item_text_features", 
                                torch.as_tensor(item_text_features, dtype=torch.float32))

        self.register_buffer(
            "item_categories",
            torch.as_tensor(item_categories, dtype=torch.long)
        )

        self.user_tower = nn.Sequential(
            nn.Linear(k_factor, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, k_factor)
        )

        self.item_tower = nn.Sequential(
            nn.Linear(k_factor, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, k_factor)
        )


        self.init_weights(init_std)

    def init_weights(self, std):
        nn.init.normal_(self.user_embedding.weight, std=std)
        nn.init.normal_(self.item_embedding.weight, std=std)

        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

        for tower in (self.user_tower, self.item_tower):
            nn.init.kaiming_normal_(
                tower[0].weight,
                nonlinearity="relu"
            )
            nn.init.xavier_normal_(tower[2].weight)

            nn.init.zeros_(tower[0].bias)
            nn.init.zeros_(tower[2].bias)

    def encode_user(self, user_indices):
        id_emb = self.user_embedding(user_indices)
        return self.user_tower(id_emb)

    def encode_item(self, item_indices):
        id_emb = self.item_embedding(item_indices)
        text = self.item_text_features[item_indices]
        category = self.category_embedding(
            self.item_categories[item_indices]
        )
        combined = torch.cat([id_emb, text, category], dim=-1)
        return self.item_tower(combined)

    def forward(self, user_indices, item_indices):
        user_repr = self.encode_user(user_indices)
        item_repr = self.encode_item(item_indices)

        interaction = (user_repr * item_repr).sum(dim=-1)

        return (
            self.global_mean
            + self.user_bias(user_indices).squeeze(-1)
            + self.item_bias(item_indices).squeeze(-1)
            + interaction
        )

    def _item_scores(self, user_index):
        scores = super()._item_scores(user_index)
        if user_index is not None and self.seen_users[user_index].item():
            # Score the projected tower representations used by forward().
            items = torch.arange(self.num_items, device=self.item_embedding.weight.device)
            user = torch.tensor(user_index, device=items.device)
            scores = scores + self.encode_item(items) @ self.encode_user(user)
        return scores


def model_from_state(state):
    """Restore the architecture from the saved embedding and tower shapes."""
    model = TwoTowerModel(
        state["user_embedding.weight"].shape[0],
        state["item_embedding.weight"].shape[0],
        k_factor=state["user_embedding.weight"].shape[1],
        hidden_dim=state["user_tower.0.weight"].shape[0],
    )
    model.load_state_dict(state)
    return model


@torch.no_grad()
def embedding_probe(model):
    """Track learned embeddings and the neural projection weights."""
    user_repr = model.user_embedding.weight
    item_repr = model.item_embedding.weight
    return {
        "item_bias_std": model.item_bias.weight.std(unbiased=False).item(),
        "user_norm": user_repr.norm(dim=1).mean().item(),
        "item_norm": item_repr.norm(dim=1).mean().item(),
        "user_tower_norm": model.user_tower[0].weight.norm().item(),
        "item_tower_norm": model.item_tower[0].weight.norm().item(),
        "warm_user_norm": user_repr[model.seen_users].norm(dim=1).mean().item()
                          if model.seen_users.any().item() else None,
        "warm_item_norm": item_repr[model.seen_items].norm(dim=1).mean().item()
                          if model.seen_items.any().item() else None,
    }
