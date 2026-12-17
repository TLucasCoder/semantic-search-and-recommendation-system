"""Unified V3 inference with independently trained retrieval and ranking models."""

import torch

from src.data.loader import file_sha256, load_feature_data
from src.data.reranker_features import (
    FrozenFeatureExtractor, feature_fingerprints, load_frozen_retrieval,
)
from src.training.models.reranker_mlp import RerankerMLP


class V3Recommender:
    def __init__(self, retrieval, reranker, popularity, *, config, item_ids=None):
        self.extractor = FrozenFeatureExtractor(retrieval)
        self.reranker = reranker.to(self.extractor.device).eval()
        self.popularity = torch.as_tensor(popularity, dtype=torch.float32, device=self.extractor.device)
        if self.popularity.shape != (retrieval.num_items,) or not torch.isfinite(self.popularity).all():
            raise ValueError("Popularity must contain one finite value per item.")
        self.config, self.item_ids = config, item_ids

    @classmethod
    def from_checkpoints(cls, retrieval_checkpoint, reranker_checkpoint, feature_dir, *, device="cpu"):
        saved = torch.load(reranker_checkpoint, weights_only=True, map_location="cpu")
        fingerprints = feature_fingerprints(feature_dir)
        if (saved["provenance"]["retrieval_sha256"] != file_sha256(retrieval_checkpoint)
                or saved["provenance"]["feature_files"] != fingerprints):
            raise ValueError("Reranker checkpoint provenance does not match retrieval or features.")
        data = load_feature_data(feature_dir, batch_size=saved["config"]["batch_size"])
        retrieval = load_frozen_retrieval(retrieval_checkpoint, data, fingerprints, device)
        reranker = RerankerMLP()
        reranker.load_state_dict(saved["state_dict"])
        pipeline = cls(retrieval, reranker, saved["popularity"], config=saved["config"], item_ids=data.parent_asins)
        pipeline.data = data
        return pipeline

    @torch.no_grad()
    def recommend(self, user_index, history_text_features, *, exclude_items=(), k=15, popularity=None):
        """Use mapping indices; supply prior/unavailable item indices as exclusions.

        Text history and optional updated popularity must use strictly prior events.
        The default popularity snapshot contains both historical training windows.
        """
        if type(k) is not int or k < 1 or k > self.config["candidate_k"]:
            raise ValueError("Require 1 <= k <= candidate_k.")
        device = self.extractor.device
        users = torch.tensor([user_index], dtype=torch.long, device=device)
        histories = torch.as_tensor(history_text_features, dtype=torch.float32, device=device).reshape(1, -1)
        popular = self.popularity if popularity is None else torch.as_tensor(popularity, dtype=torch.float32, device=device)
        vectors, candidates, scalars, _, _ = self.extractor.retrieve(
            users, histories, popular.reshape(1, -1), [set(exclude_items)],
            candidate_k=self.config["candidate_k"], policy=self.config["candidate_policy"])
        features = self.extractor.assemble(vectors, candidates, scalars)
        scores = self.reranker.eval()(features)[0]
        scores = scores.masked_fill(candidates[0] < 0, -torch.inf)
        ranked = torch.argsort(scores, descending=True, stable=True)[:k]
        return [{"item_index": candidates[0, index].item(),
                 **({"parent_asin": self.item_ids[candidates[0, index].item()]} if self.item_ids else {}),
                 "score": scores[index].item(), "retrieval_score": scalars[0, index, 0].item()}
                for index in ranked if candidates[0, index] >= 0]
