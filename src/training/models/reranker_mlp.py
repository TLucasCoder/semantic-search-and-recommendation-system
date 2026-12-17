"""Independent V3 reranker: frozen retrieval features in, ranking logits out."""

import torch.nn as nn


TRAINING_CONFIG = {
    "epochs": 8,
    "lr": 0.001,
    "weight_decay": 8e-5,
    "seed": 42,
    "batch_size": 256,
    "negative_ratio": 4,
    "popularity_ratio": 0.2,
    "candidate_k": 200,
    "ranking_k": 15,
    "candidate_policy": "catalogue",
}


class RerankerMLP(nn.Module):
    checkpoint_name = "reranker_mlp"

    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(67, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, features):
        if features.shape[-1] != 67:
            raise ValueError("Reranker features must have 67 dimensions.")
        return self.mlp(features).squeeze(-1)
