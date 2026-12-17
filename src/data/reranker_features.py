"""Frozen retrieval features, causal training context, and compact candidate caches."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from src.data.loader import file_sha256
from src.data.user_history import InteractionEvent, build_user_text_profiles
from src.training.models.feature_two_tower_nn import model_from_state


FEATURE_ORDER = ["user_tower[32]", "item_tower[32]", "retrieval_logit",
                 "history_item_text_cosine", "normalised_historical_popularity"]


def feature_fingerprints(directory):
    return {p.name: file_sha256(p) for p in sorted(Path(directory).iterdir()) if p.is_file()}


def load_frozen_retrieval(checkpoint, data, fingerprints, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    recorded = (saved.get("data") or {}).get("feature_files")
    if not recorded or any(fingerprints.get(name) != digest for name, digest in recorded.items()):
        raise ValueError("Retrieval checkpoint feature fingerprints do not match the bundle.")
    state = saved["state_dict"]
    if "item_text_features" not in state:
        raise ValueError("V3 reranking requires a feature-aware retrieval checkpoint.")
    model = model_from_state(state)
    if (model.k != 32 or model.user_embedding.num_embeddings != data.manifest["num_users"]
            or model.num_items != data.manifest["num_items"]):
        raise ValueError("Retrieval dimensions must match the bundle and use 32-dimensional towers.")
    for name in ("item_text_features", "item_categories", "item_category_mask"):
        if not torch.equal(getattr(model, name), getattr(data, name)):
            raise ValueError(f"Checkpoint {name} differs from the feature bundle.")
    return model.to(device).requires_grad_(False).eval()


def training_events(data):
    events = []
    for name in ("retrieval_train", "reranker_train"):
        q = data.loaders[name].dataset.tensors
        events.extend(InteractionEvent(u, i, t) for u, i, t in zip(
            q["user_indices"].tolist(), q["item_indices"].tolist(), q["timestamps"].tolist()))
    return sorted(events, key=lambda e: e.timestamp)


def known_positives(data):
    observed = defaultdict(set)
    for loader in data.loaders.values():
        q = loader.dataset.tensors
        for user, item in zip(q["user_indices"].tolist(), q["item_indices"].tolist()):
            observed[user].add(item)
    return observed


def normalise_popularity(counts):
    counts = torch.as_tensor(counts, dtype=torch.float32)
    return counts / counts.amax(dim=-1, keepdim=True).clamp_min(1)


def causal_context(data, queries):
    """Rebuild with the existing strict-time utility and verify prepared histories."""
    events = training_events(data)
    targets = [InteractionEvent(u, i, t) for u, i, t in zip(
        queries["user_indices"].tolist(), queries["item_indices"].tolist(),
        queries["timestamps"].tolist())]
    profiles = build_user_text_profiles(events, targets, data.item_text_features.numpy())
    histories = torch.from_numpy(profiles.text_features)
    if not torch.allclose(histories, queries["history_text_features"], atol=1e-6, rtol=1e-5):
        raise ValueError("Prepared user histories differ from strictly preceding training events.")
    if "history_counts" in queries and not np.array_equal(profiles.history_counts, queries["history_counts"].numpy()):
        raise ValueError("Prepared history counts differ from causal training histories.")
    return events, histories


class FrozenFeatureExtractor:
    """Inference-only retriever; cache item tower outputs once per checkpoint."""

    @torch.no_grad()
    def __init__(self, retrieval):
        if retrieval.k != 32:
            raise ValueError("Reranking requires 32-dimensional retrieval tower outputs.")
        self.retrieval = retrieval.requires_grad_(False).eval()
        self.device = next(retrieval.parameters()).device
        self.item_vectors = retrieval.encode_item(torch.arange(retrieval.num_items, device=self.device)).detach()
        self.item_text = F.normalize(retrieval.item_text_features, dim=-1)

    @torch.no_grad()
    def retrieve(self, users, histories, popularity, excluded, *, candidate_k=200, policy="catalogue"):
        if type(candidate_k) is not int or candidate_k < 1 or policy not in ("catalogue", "trained_items"):
            raise ValueError("Invalid retrieval candidate count or policy.")
        model = self.retrieval.eval()
        users, histories = users.to(self.device), histories.to(self.device)
        popularity = popularity.to(self.device)
        vectors = model.encode_user(users, histories)
        logits = vectors @ self.item_vectors.T
        logits += model.global_mean + model.user_bias(users) * model.seen_users[users, None]
        logits += model.item_bias.weight[:, 0] * model.seen_items
        eligible = torch.ones_like(logits, dtype=torch.bool)
        for row, blocked in enumerate(excluded):
            eligible[row, list(blocked)] = False
        if policy == "trained_items":
            eligible &= model.seen_items
        masked = logits.masked_fill(~eligible, -torch.inf)
        candidates = torch.argsort(masked, dim=1, descending=True, stable=True)[:, :candidate_k]
        valid = eligible.gather(1, candidates)
        cosine = F.normalize(histories, dim=-1) @ self.item_text.T
        scalars = torch.stack((logits.gather(1, candidates), cosine.gather(1, candidates),
                               popularity.gather(1, candidates)), dim=-1)
        return vectors, candidates.masked_fill(~valid, -1), scalars, logits, cosine

    def assemble(self, vectors, candidates, scalars):
        return torch.cat((vectors[:, None, :].expand(-1, candidates.shape[1], -1),
                          self.item_vectors[candidates.clamp_min(0)], scalars), dim=-1).detach()


@dataclass
class CandidateCache:
    user_vectors: torch.Tensor
    item_vectors: torch.Tensor
    candidates: torch.Tensor
    scalars: torch.Tensor
    positive_features: torch.Tensor | None = None
    negative_mask: torch.Tensor | None = None

    def features(self, rows, columns=None):
        candidates, scalars = self.candidates[rows], self.scalars[rows]
        if columns is not None:
            candidates = candidates.gather(1, columns)
            scalars = scalars.gather(1, columns[..., None].expand(-1, -1, 3))
        return torch.cat((self.user_vectors[rows, None, :].expand(-1, candidates.shape[1], -1),
                          self.item_vectors[candidates.clamp_min(0)], scalars), dim=-1)


@torch.no_grad()
def build_candidate_cache(extractor, data, queries, *, candidate_k=200, policy="catalogue",
                          batch_size=256, training=False):
    """Cache vectors and three scalars, avoiding a [queries, 200, 67] allocation."""
    events, histories = causal_context(data, queries)
    size = len(queries["user_indices"])
    width = min(candidate_k, extractor.retrieval.num_items)
    cache = CandidateCache(torch.empty(size, 32), extractor.item_vectors.cpu(),
                           torch.empty(size, width, dtype=torch.long), torch.empty(size, width, 3),
                           torch.empty(size, 67) if training else None,
                           torch.empty(size, width, dtype=torch.bool) if training else None)
    observed = known_positives(data) if training else None
    counts = torch.zeros(extractor.retrieval.num_items)
    past = defaultdict(set)
    position = 0
    order = torch.argsort(queries["timestamps"], stable=True)
    for start in tqdm(range(0, size, batch_size), desc="Caching reranker train" if training else "Caching evaluation"):
        rows = order[start:start + batch_size]
        popularity, excluded = [], []
        for row in rows.tolist():
            timestamp = queries["timestamps"][row].item()
            while position < len(events) and events[position].timestamp < timestamp:
                event = events[position]
                counts[event.item_index] += 1
                past[event.user_index].add(event.item_index)
                position += 1
            popularity.append(normalise_popularity(counts))
            excluded.append(past[queries["user_indices"][row].item()].copy())
        users = queries["user_indices"][rows]
        popularity = torch.stack(popularity)
        vectors, candidates, scalars, logits, cosine = extractor.retrieve(
            users, histories[rows], popularity, excluded, candidate_k=candidate_k, policy=policy)
        cache.user_vectors[rows] = vectors.cpu()
        cache.candidates[rows] = candidates.cpu()
        cache.scalars[rows] = scalars.cpu()
        if training:
            items = queries["item_indices"][rows].to(extractor.device)
            batch = torch.arange(len(rows), device=extractor.device)
            positive_scalars = torch.stack((logits[batch, items], cosine[batch, items],
                                            popularity[torch.arange(len(rows)), items.cpu()].to(extractor.device)), dim=-1)
            # Training positives are scored independently, even when retrieval misses them.
            cache.positive_features[rows] = extractor.assemble(
                vectors, items[:, None], positive_scalars[:, None, :])[:, 0].cpu()
            for local, row in enumerate(rows.tolist()):
                cache.negative_mask[row] = torch.tensor([
                    item >= 0 and item not in observed[users[local].item()]
                    for item in cache.candidates[row].tolist()])
    return cache


def sample_candidate_negatives(cache, negative_ratio, popularity_ratio, generator):
    """Existing uniform/popularity mixture, with replacement, within the top pool."""
    if type(negative_ratio) is not int or negative_ratio < 1 or not 0 <= popularity_ratio <= 1:
        raise ValueError("Invalid negative sampling configuration.")
    available = cache.negative_mask.sum(dim=1)
    active = torch.where(available > 0)[0]
    if not len(active):
        raise ValueError("No retrieved candidates remain after excluding known positives.")
    mask = cache.negative_mask[active]
    uniform = mask.float() / available[active, None]
    popular = cache.scalars[active, :, 2] * mask
    totals = popular.sum(dim=1, keepdim=True)
    popular = torch.where(totals > 0, popular / totals.clamp_min(1e-12), uniform)
    weights = (1 - popularity_ratio) * uniform + popularity_ratio * popular
    columns = torch.multinomial(weights, negative_ratio, replacement=True, generator=generator)
    return active, columns
