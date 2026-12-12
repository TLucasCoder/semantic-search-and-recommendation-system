import json
from pathlib import Path

import torch

from src.data.loader import Default_items, Default_users, PROJECT_ROOT, file_sha256
from src.training.models.matrix_factorisation import model_from_state


class CFRecommender:
    """Load mappings from the same dataset used to train the checkpoint."""

    def __init__(self, checkpoint=PROJECT_ROOT / "artifacts/workspace/matrix_factorization/matrix_factorization_model.pth",
                 users_path=None, items_path=None, device="cpu"):
        self.device = torch.device(device)
        saved = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.data_metadata = saved.get("data")
        if self.data_metadata is not None:
            # Bundles can move while their original provenance remains frozen.
            self.data_metadata = dict(self.data_metadata)
            checkpoint_dir = Path(checkpoint).resolve().parent
            # Resolve historical project paths against the current checkout.
            for key in ("input_users", "input_items", "source_input_users", "split_path"):
                recorded = self.data_metadata.get(key)
                if recorded and not Path(recorded).is_file():
                    parts = Path(recorded).parts
                    if PROJECT_ROOT.name in parts:
                        relative = parts[parts.index(PROJECT_ROOT.name) + 1:]
                        relocated = PROJECT_ROOT.joinpath(*relative)
                        if relocated.is_file():
                            self.data_metadata[key] = str(relocated)
            candidates = {
                "input_users": checkpoint_dir / "split.users.jsonl",
                "input_items": checkpoint_dir.parent / "data/cf/items.jsonl",
                "split_path": checkpoint_dir / "split.pt",
            }
            for key, candidate in candidates.items():
                recorded = self.data_metadata.get(key)
                if recorded and not Path(recorded).is_file() and candidate.is_file():
                    self.data_metadata[key] = str(candidate)
        state = saved.get("state_dict", saved)
        metadata = self.data_metadata or {}
        users_path = users_path if users_path is not None else metadata.get("input_users", Default_users)
        items_path = items_path if items_path is not None else metadata.get("input_items", Default_items)
        if self.data_metadata is not None:
            for name, path in (("users", users_path), ("items", items_path)):
                if file_sha256(path) != metadata[f"{name}_sha256"]:
                    raise ValueError(f"{name} mapping does not match the checkpoint's fingerprint: {path}")
        num_users = state["user_bias.weight"].shape[0]
        num_items = state["item_bias.weight"].shape[0]
        self.model = model_from_state(state).to(self.device)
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
    def predict_score(self, user_id, item_id):
        """Return a ranking logit; cold entities contribute no bias or interaction."""
        item = self.items[item_id]
        user = self._warm_user(user_id)
        score = self.model.global_mean.clone()
        warm_item = self.model.seen_items[item].item()
        if warm_item:
            score += self.model.item_bias.weight[item, 0]
        if user is not None:
            score += self.model.user_bias.weight[user, 0]
            if warm_item:
                user_tensor = torch.tensor([user], device=self.device)
                item_tensor = torch.tensor([item], device=self.device)
                return self.model(user_tensor, item_tensor).item()
        return score.item()

    def predict_rating(self, user_id, item_id):
        """Compatibility alias for predict_score; implicit scores are not ratings."""
        return self.predict_score(user_id, item_id)

    @torch.inference_mode()
    def recommend(self, user_id, k=10, exclude_items=()):
        """Rank trained items; pass prior interactions/unavailable IDs in exclude_items.

        Unknown or untrained users fall back to global mean plus item bias.
        """
        excluded = [self.items[item] for item in exclude_items if item in self.items]
        ranked, values = self.model.recommend_indices(self._warm_user(user_id), k, excluded)
        
        return [{"parent_asin": self.item_ids[index], "score": value}
                for index, value in zip(ranked, values)]
