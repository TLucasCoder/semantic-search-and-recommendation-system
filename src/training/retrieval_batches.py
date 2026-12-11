"""Align sampled candidates with their original query histories."""

from collections import defaultdict

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.training.train_cf import sample_negative_interactions


class RetrievalTrainingData:
    def __init__(self, feature_data):
        self.queries = feature_data.loaders["retrieval_train"].dataset.tensors
        self.num_items = feature_data.manifest["num_items"]
        self.batch_size = feature_data.loaders["retrieval_train"].batch_size
        self.observed = defaultdict(set)
        self.history = defaultdict(set)
        for name, loader in feature_data.loaders.items():
            tensors = loader.dataset.tensors
            for user, item in zip(tensors["user_indices"].tolist(), tensors["item_indices"].tolist()):
                self.observed[user].add(item)
                if name in ("retrieval_train", "reranker_train"):
                    self.history[user].add(item)
        users, items = self.queries["user_indices"], self.queries["item_indices"]
        pairs = torch.stack((users, items), dim=1)
        if len(torch.unique(pairs, dim=0)) != len(pairs):
            raise ValueError("Retrieval training requires unique user/item observations.")
        self.positive_loader = DataLoader(
            TensorDataset(users, items, torch.ones(len(users))), batch_size=self.batch_size)
        self.grouped_rows = torch.argsort(users, stable=True)

    def sample_epoch(self, negative_ratio, popularity_ratio, generator):
        sampled = sample_negative_interactions(
            self.positive_loader, self.num_items, self.observed, negative_ratio, generator,
            grouped=True, popularity_ratio=popularity_ratio)
        users, positives, negatives = sampled.dataset.tensors
        rows = self.grouped_rows
        if (not torch.equal(users, self.queries["user_indices"][rows])
                or not torch.equal(positives, self.queries["item_indices"][rows])):
            raise ValueError("Sampled candidates no longer match their source queries.")
        candidates = torch.cat((positives.unsqueeze(1), negatives), dim=1)
        histories = self.queries["history_text_features"][rows]
        return DataLoader(TensorDataset(users, candidates, histories), batch_size=self.batch_size,
                          shuffle=True, generator=generator)
