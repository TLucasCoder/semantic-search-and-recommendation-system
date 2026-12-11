"""Build user text profiles from strictly earlier interactions."""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from src.data.feature import read_jsonl


@dataclass(frozen=True)
class InteractionEvent:
    user_index: int
    item_index: int
    timestamp: int


@dataclass(frozen=True)
class UserTextProfiles:
    text_features: np.ndarray
    history_counts: np.ndarray


def _load_mapping(path: str | Path, id_field: str, index_field: str) -> dict:
    mapping = {}
    indices = set()
    for row in read_jsonl(path):
        identifier = row.get(id_field)
        index = row.get(index_field)
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"Invalid {id_field} in {path}.")
        if type(index) is not int or index < 0:
            raise ValueError(f"Invalid {index_field} in {path}.")
        if identifier in mapping or index in indices:
            raise ValueError(f"Duplicate mapping in {path}.")
        mapping[identifier] = index
        indices.add(index)
    if not mapping or sorted(indices) != list(range(len(indices))):
        raise ValueError(f"Mapping indices must be contiguous from zero in {path}.")
    return mapping


def load_feature_interactions(interactions_path: str | Path, users_path: str | Path,
                              items_path: str | Path) -> list[InteractionEvent]:
    """Remap prepared events by external IDs, retaining timestamps."""
    users = _load_mapping(users_path, "user_id", "user_index")
    items = _load_mapping(items_path, "parent_asin", "item_index")
    events = []
    for row in read_jsonl(interactions_path):
        user_id = row.get("user_id")
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("Interactions need nonempty user_id values.")
        user_index = users.get(user_id)
        if user_index is None:
            continue
        product_id = row.get("parent_asin")
        if product_id not in items:
            raise ValueError(f"Interaction item is absent from the mapping: {product_id}.")
        timestamp = row.get("timestamp")
        if type(timestamp) is not int or timestamp < 0:
            raise ValueError("Interaction timestamps must be nonnegative integer milliseconds.")
        events.append(InteractionEvent(user_index, items[product_id], timestamp))
    return events


def _validate_events(events, num_items):
    for event in events:
        for value in (event.user_index, event.item_index, event.timestamp):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError("Event indices and timestamps must be nonnegative integers.")
        if event.item_index >= num_items:
            raise ValueError("Event item index is outside the text feature matrix.")


def build_user_text_profiles(history_events: list[InteractionEvent], query_events: list[InteractionEvent],
                             item_text_features: np.ndarray) -> UserTextProfiles:
    """Average prior item vectors; preserve query order and exclude timestamp ties."""
    item_vectors = np.asarray(item_text_features, dtype=np.float32)
    if (item_vectors.ndim != 2 or min(item_vectors.shape) < 1
            or not np.isfinite(item_vectors).all()):
        raise ValueError("Item text features must be a finite nonempty [items, dimensions] matrix.")
    _validate_events(history_events, len(item_vectors))
    _validate_events(query_events, len(item_vectors))
    history = sorted(history_events, key=lambda event: event.timestamp)
    queries = sorted(enumerate(query_events), key=lambda entry: entry[1].timestamp)
    profiles = np.zeros((len(query_events), item_vectors.shape[1]), dtype=np.float32)
    counts = np.zeros(len(query_events), dtype=np.int64)
    user_sums = {}
    user_counts = {}
    history_position = 0

    for query_index, query in queries:
        while history_position < len(history) and history[history_position].timestamp < query.timestamp:
            event = history[history_position]
            if event.user_index not in user_sums:
                user_sums[event.user_index] = np.zeros(item_vectors.shape[1], dtype=np.float64)
                user_counts[event.user_index] = 0
            user_sums[event.user_index] += item_vectors[event.item_index]
            user_counts[event.user_index] += 1
            history_position += 1

        count = user_counts.get(query.user_index, 0)
        if count:
            profiles[query_index] = user_sums[query.user_index] / count
            counts[query_index] = count
    return UserTextProfiles(profiles, counts)
