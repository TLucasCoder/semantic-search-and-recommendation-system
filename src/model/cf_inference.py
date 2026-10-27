import json
from pathlib import Path

import torch

from src.data.loader import Default_items, Default_users, PROJECT_ROOT
from src.training.train_cf import MatrixFactorisationTrainer


class CFRecommender:
    """Load mappings from the same dataset used to train the checkpoint."""

    def __init__(self, checkpoint=PROJECT_ROOT / "artifacts/matrix_factorization/matrix_factorization_model.pth",
                 users_path=Default_users, items_path=Default_items, device="cpu"):
        self.device = torch.device(device)
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        num_users, factors = state["user_embedding.weight"].shape
        num_items = state["item_embedding.weight"].shape[0]
        self.model = MatrixFactorisationTrainer(num_users, num_items, factors).to(self.device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.users = self._mapping(users_path, "user_id", "user_index", num_users)
        self.items = self._mapping(items_path, "parent_asin", "item_index", num_items)
        self.item_ids = {index: item_id for item_id, index in self.items.items()}

    @staticmethod
    def _mapping(path, id_field, index_field, size):
        mapping = {}
        with Path(path).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                entity, index = row[id_field], row[index_field]
                if entity in mapping or type(index) is not int:
                    raise ValueError(f"Invalid or duplicate mapping in {path}")
                mapping[entity] = index
        if len(mapping) != size or set(mapping.values()) != set(range(size)):
            raise ValueError(f"Mapping does not match checkpoint dimensions: {path}")
        return mapping

    def _warm_user(self, user_id):
        index = self.users.get(user_id)
        if index is not None and self.model.seen_users[index].item():
            return index
        else:
            return None

    @torch.inference_mode()
    def predict_rating(self, user_id, item_id):
        """Cold entities contribute no bias or interaction; unknown items raise KeyError."""
        item = self.items[item_id]
        user = self._warm_user(user_id)
        score = self.model.global_mean.clone()
        warm_item = self.model.seen_items[item].item()
        if warm_item:
            score += self.model.item_bias.weight[item, 0]
        if user is not None:
            score += self.model.user_bias.weight[user, 0]
            if warm_item:
                score += self.model.user_embedding.weight[user] @ self.model.item_embedding.weight[item]
        return score.item()

    @torch.inference_mode()
    def recommend(self, user_id, k=10, exclude_items=()):
        """Rank trained items; pass prior interactions/unavailable IDs in exclude_items.

        Unknown or untrained users fall back to global mean plus item bias.
        """
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer.")
        scores = self.model.item_bias.weight[:, 0] + self.model.global_mean
        user = self._warm_user(user_id)
        if user is not None:
            scores = scores + self.model.item_embedding.weight @ self.model.user_embedding.weight[user]
            scores += self.model.user_bias.weight[user, 0]
        eligible = self.model.seen_items.clone()
        excluded = [self.items[item] for item in exclude_items if item in self.items]
        eligible[excluded] = False
        indices = torch.where(eligible & torch.isfinite(scores))[0]
        order = torch.argsort(scores[indices], descending=True, stable=True)[:k]
        ranked = indices[order].tolist()
        values = scores[indices[order]].tolist()
        
        return [{"parent_asin": self.item_ids[index], "score": value}
                for index, value in zip(ranked, values)]
