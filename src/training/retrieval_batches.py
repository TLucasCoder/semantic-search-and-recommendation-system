"""Candidate batches for interactions and causal user histories."""

from collections import defaultdict

import torch
from torch.utils.data import DataLoader, TensorDataset


def score_candidates(model, users, candidates, histories, *, use_history):
    if use_history:
        return model.score_candidates(users, candidates, histories)
    user_vectors = model.encode_user(users)
    item_vectors = model.encode_item(candidates)
    return (model.global_mean + model.user_bias(users) + model.item_bias(candidates).squeeze(-1)
            + (user_vectors.unsqueeze(1) * item_vectors).sum(dim=-1))


class InteractionTrainingData:
    """Grouped positive/negative batches for MF and the ID-only NN."""

    def __init__(self, train_loader, num_items, observed, negative_sampler):
        self.train_loader = train_loader
        self.num_items = num_items
        self.observed = observed
        self.negative_sampler = negative_sampler

    def sample_epoch(self, negative_ratio, popularity_ratio, generator):
        return self.negative_sampler(
            self.train_loader, self.num_items, self.observed, negative_ratio, generator,
            grouped=True, popularity_ratio=popularity_ratio)

    def score_batch(self, model, batch, device, *, use_history=False):
        users, positives, negatives = (tensor.to(device) for tensor in batch)
        positive_scores = model(users, positives)
        negative_scores = model(users.repeat_interleave(negatives.shape[1]), negatives.reshape(-1))
        return positive_scores, negative_scores.reshape_as(negatives)


class RetrievalTrainingData:
    def __init__(self, feature_data, negative_sampler):
        self.feature_data = feature_data
        self.negative_sampler = negative_sampler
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
        sampled = self.negative_sampler(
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

    def score_batch(self, model, batch, device, *, use_history=False):
        users, candidates, histories = (tensor.to(device) for tensor in batch)
        scores = score_candidates(model, users, candidates, histories, use_history=use_history)
        return scores[:, 0], scores[:, 1:]
