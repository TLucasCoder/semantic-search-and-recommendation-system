"""Prepare item and user-history features for the feature-aware retriever."""

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.utils.validation import check_is_fitted

from src.data.feature import ItemMetadata, item_text_records
from src.data.item_category_encoder import ItemCategoryEncoder
from src.data.item_text_encoder import ItemTextEncoder
from src.data.user_history import (
    InteractionEvent, UserTextProfiles, build_user_text_profiles, load_feature_interactions,
)


@dataclass(frozen=True)
class ItemFeatures:
    parent_asins: tuple[str, ...]
    text_features: np.ndarray
    category_ids: np.ndarray
    category_mask: np.ndarray


@dataclass(frozen=True)
class FeatureInteractionSplit:
    train_events: list[InteractionEvent]
    validation_events: list[InteractionEvent]
    test_events: list[InteractionEvent]
    num_users: int
    num_items: int
    users_path: Path
    items_path: Path


def load_feature_split(split_path: str | Path, interactions_path: str | Path,
                       users_path: str | Path | None = None,
                       items_path: str | Path | None = None) -> FeatureInteractionSplit:
    """Recover timestamps without changing recorded split membership or order."""
    import torch
    from src.data.loader import file_sha256

    saved = torch.load(split_path, map_location="cpu", weights_only=True)
    metadata = saved["metadata"]
    if metadata.get("interaction_type") != "implicit":
        raise ValueError("Feature preparation requires an implicit split.")
    users_path = Path(users_path if users_path is not None else metadata["input_users"])
    items_path = Path(items_path if items_path is not None else metadata["input_items"])
    if file_sha256(users_path) != metadata["users_sha256"]:
        raise ValueError("User mapping does not match the recorded split.")
    if file_sha256(items_path) != metadata["items_sha256"]:
        raise ValueError("Item mapping does not match the recorded split.")

    events = load_feature_interactions(interactions_path, users_path, items_path)
    events_by_pair = {}
    for event in events:
        pair = (event.user_index, event.item_index)
        if pair in events_by_pair:
            raise ValueError("Prepared interactions must contain unique user/item pairs.")
        events_by_pair[pair] = event

    partitions = {}
    matched_pairs = set()
    for name in ("train", "validation", "test"):
        users, items, labels = saved[name]
        if not torch.all(labels == 1):
            raise ValueError("Recorded split observations must have positive labels.")
        partition = []
        for user_index, item_index in zip(users.tolist(), items.tolist()):
            pair = (user_index, item_index)
            if pair not in events_by_pair:
                raise ValueError(f"Missing timestamped interaction for {pair}.")
            if pair in matched_pairs:
                raise ValueError("Recorded split contains duplicate user/item pairs.")
            partition.append(events_by_pair[pair])
            matched_pairs.add(pair)
        if not partition:
            raise ValueError(f"Recorded {name} partition is empty.")
        partitions[name] = partition
    if len(matched_pairs) != len(events_by_pair):
        raise ValueError("Prepared interactions contain retained-user pairs outside the recorded split.")
    for earlier, later in (("train", "validation"), ("validation", "test")):
        last_earlier = max(event.timestamp for event in partitions[earlier])
        first_later = min(event.timestamp for event in partitions[later])
        if last_earlier >= first_later:
            raise ValueError("Source timestamps do not preserve the recorded chronological split.")
    return FeatureInteractionSplit(partitions["train"], partitions["validation"], partitions["test"],
                                   metadata["num_users"], metadata["num_items"], users_path, items_path)


class FeaturePreprocessor:
    def __init__(self, text_dim: int = 64, max_text_features: int = 20000, seed: int = 42):
        self.text_encoder = ItemTextEncoder(text_dim, max_text_features, seed)
        self.category_encoder = ItemCategoryEncoder()

    def fit(self, items: list[ItemMetadata], training_events: list[InteractionEvent]):
        """Fit both encoders on the same explicitly supplied training window."""
        training_item_indices = []
        for event in training_events:
            training_item_indices.append(event.item_index)
        records = item_text_records(items)
        text_encoder = ItemTextEncoder(
            self.text_encoder.embedding_dim,
            self.text_encoder.vectorizer.max_features,
            self.text_encoder.svd.random_state,
        )
        category_encoder = ItemCategoryEncoder()
        text_encoder.fit(records, training_item_indices)
        category_encoder.fit(items, training_item_indices)
        self.text_encoder = text_encoder
        self.category_encoder = category_encoder
        self.parent_asins_ = tuple(item.parent_asin for item in items)
        return self

    def transform(self, items: list[ItemMetadata]) -> ItemFeatures:
        """Transform the fitted catalogue in its original item order."""
        check_is_fitted(self, "parent_asins_")
        parent_asins = tuple(item.parent_asin for item in items)
        if parent_asins != self.parent_asins_:
            raise ValueError("Item identities or ordering differ from the fitted catalogue.")
        records = item_text_records(items)
        text = self.text_encoder.transform(records)
        categories = self.category_encoder.transform(items)
        return ItemFeatures(parent_asins, text, categories.category_ids, categories.category_mask)

    def user_profiles(self, item_features: ItemFeatures, history_events: list[InteractionEvent],
                      query_events: list[InteractionEvent]) -> UserTextProfiles:
        """Use train/train for causal training profiles, or train/held-out for evaluation."""
        check_is_fitted(self, "parent_asins_")
        if item_features.parent_asins != self.parent_asins_:
            raise ValueError("Item features belong to a different catalogue mapping.")
        return build_user_text_profiles(history_events, query_events, item_features.text_features)

    def save(self, path: str | Path) -> None:
        check_is_fitted(self, "parent_asins_")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
        preprocessor = joblib.load(path)
        if not isinstance(preprocessor, cls):
            raise ValueError("Artifact is not a FeaturePreprocessor.")
        check_is_fitted(preprocessor, "parent_asins_")
        return preprocessor
