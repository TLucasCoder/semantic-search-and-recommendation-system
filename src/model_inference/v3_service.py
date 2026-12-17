"""External-ID interface and fixed training-history profiles for V3 serving."""

from pathlib import Path

import torch

from src.data.feature import read_jsonl
from src.data.loader import PROJECT_ROOT, file_sha256
from src.model_inference.cf_inference import CFRecommender
from src.model_inference.v3_inference import V3Recommender


def product_details(row):
    """Return a small, stable product representation from catalogue metadata."""
    def strings(name):
        value = row.get(name) or []
        return [value] if isinstance(value, str) else [s for s in value if isinstance(s, str)]

    images = row.get("images") or []
    image = next((i for i in images if isinstance(i, dict) and i.get("variant") == "MAIN"), None)
    if image is None:
        image = next((i for i in images if isinstance(i, dict)), {})
    return {
        "parent_asin": row["parent_asin"],
        "title": row.get("title"), "main_category": row.get("main_category"),
        "categories": strings("categories"), "features": strings("features"),
        "description": strings("description"), "price": row.get("price"),
        "image_url": image.get("large") or image.get("hi_res") or image.get("thumb"),
    }


def verified_source(manifest, name, override=None):
    """Resolve relocatable project paths while retaining original source fingerprints."""
    recorded = manifest["sources"][name]
    path = Path(override) if override is not None else Path(recorded["path"])
    if override is None and not path.is_file() and PROJECT_ROOT.name in path.parts:
        relative = path.parts[path.parts.index(PROJECT_ROOT.name) + 1:]
        path = PROJECT_ROOT.joinpath(*relative)
    if not path.is_file():
        setting = "V3_USERS_PATH" if name == "users" else "V3_CATALOGUE_PATH"
        raise FileNotFoundError(f"Missing V3 {name} source; configure {setting}: {path}")
    if file_sha256(path) != recorded["sha256"]:
        raise ValueError(f"V3 {name} source fingerprint does not match the trained feature bundle.")
    return path


class V3RecommendationService:
    """Own serving histories and translate external IDs into the model's indices.

    Profiles are frozen at the end of reranker training. Held-out events are never
    added to profiles or exclusions. No request mutates the profile snapshot.
    """

    @torch.no_grad()
    def __init__(self, pipeline, data, users, catalogue):
        self.pipeline = pipeline
        self.users = dict(users)
        size = data.manifest["num_users"]
        if len(users) != size or set(users.values()) != set(range(size)):
            raise ValueError("User mapping does not match the V3 model.")
        self.user_ids = tuple(sorted(users, key=users.get))
        self.item_ids = tuple(data.parent_asins)
        self.items = {item: index for index, item in enumerate(self.item_ids)}
        rows = {}
        for row in catalogue:
            item = row["parent_asin"]
            if item in rows:
                raise ValueError(f"Duplicate catalogue product: {item}")
            rows[item] = row
        if not set(self.item_ids).issubset(rows):
            raise ValueError("Catalogue is missing V3 products.")
        self.products = {item: product_details(rows[item]) for item in self.item_ids}
        self.histories = [[] for _ in range(size)]
        sums = torch.zeros(size, data.item_text_features.shape[1], dtype=torch.float64)
        counts = torch.zeros(size, dtype=torch.long)
        for name in ("retrieval_train", "reranker_train"):
            q = data.loaders[name].dataset.tensors
            user_indices, item_indices = q["user_indices"], q["item_indices"]
            sums.index_add_(0, user_indices, data.item_text_features[item_indices].double())
            counts.index_add_(0, user_indices, torch.ones_like(user_indices))
            for user, item, timestamp in zip(user_indices.tolist(), item_indices.tolist(), q["timestamps"].tolist()):
                self.histories[user].append((timestamp, item))
        for events in self.histories:
            events.sort()
        # Accumulation follows the existing preprocessor's double-precision mean.
        self.history_counts = counts
        self.profiles = (sums / counts[:, None].clamp_min(1)).float()
        self.exclusions = [frozenset(item for _, item in events) for events in self.histories]

    @classmethod
    def from_checkpoints(cls, retrieval_checkpoint, reranker_checkpoint, feature_dir, *,
                         users_path=None, catalogue_path=None, device="cpu"):
        pipeline = V3Recommender.from_checkpoints(
            retrieval_checkpoint, reranker_checkpoint, feature_dir, device=device)
        data = pipeline.data
        users_path = verified_source(data.manifest, "users", users_path)
        catalogue_path = verified_source(data.manifest, "catalogue", catalogue_path)
        users = CFRecommender._mapping(users_path, "user_id", "user_index", data.manifest["num_users"])
        service = cls(pipeline, data, users, read_jsonl(catalogue_path))
        # Evaluation tensors are only needed during loading/verification, not requests.
        del pipeline.data
        return service

    def _user_index(self, user_id):
        if user_id not in self.users:
            raise KeyError("Unknown user")
        return self.users[user_id]

    def list_users(self, limit=10, offset=0):
        return [{"user_id": user, "history_count": self.history_counts[self.users[user]].item()}
                for user in self.user_ids[offset:offset + limit]]

    def product(self, item_id):
        if item_id not in self.products:
            raise KeyError("Unknown product")
        return self.products[item_id]

    def history(self, user_id, limit=20, offset=0):
        events = self.histories[self._user_index(user_id)]
        return [{**self.product(self.item_ids[item]), "timestamp": timestamp}
                for timestamp, item in list(reversed(events))[offset:offset + limit]]

    def recommend(self, user_id, k=15, exclude_items=()):
        user = self._user_index(user_id)
        if type(k) is not int or not 1 <= k <= self.pipeline.config["candidate_k"]:
            raise ValueError(f"k must be between 1 and {self.pipeline.config['candidate_k']}.")
        excluded = self.exclusions[user] | {self.items[item] for item in exclude_items if item in self.items}
        ranked = self.pipeline.recommend(user, self.profiles[user], exclude_items=excluded, k=k)
        return [{**self.product(row["parent_asin"]), "score": row["score"],
                 "retrieval_score": row["retrieval_score"]} for row in ranked]
