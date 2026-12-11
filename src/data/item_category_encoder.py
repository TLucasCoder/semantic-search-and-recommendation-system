"""Encode category paths using a training-only vocabulary."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np
from sklearn.utils.validation import check_is_fitted

from src.data.feature import ItemMetadata, clean_item_text


@dataclass(frozen=True)
class ItemCategoryFeatures:
    category_ids: np.ndarray
    category_mask: np.ndarray


def category_path(item: ItemMetadata) -> tuple[str, ...]:
    """Normalise labels without inventing missing categories."""
    categories = item.metadata.get("categories")
    if categories is None:
        return ()
    if not isinstance(categories, list):
        raise ValueError(f"Categories must be a list for {item.parent_asin}.")
    path = []
    for category in categories:
        if not isinstance(category, str):
            raise ValueError(f"Category labels must be strings for {item.parent_asin}.")
        label = clean_item_text(category).casefold()
        if label:
            path.append(label)
    return tuple(path)


class ItemCategoryEncoder:
    padding_index = 0
    unknown_index = 1

    def fit(self, items: list[ItemMetadata], training_item_indices):
        """Learn category prefixes from training items only."""
        self._validate_items(items)
        training_indices = set()
        for item_index in training_item_indices:
            if (isinstance(item_index, bool) or not isinstance(item_index, Integral)
                    or not 0 <= item_index < len(items)):
                raise ValueError(f"Invalid training item index: {item_index}.")
            training_indices.add(int(item_index))
        if not training_indices:
            raise ValueError("Training item indices are empty.")

        prefixes = set()
        for item_index in sorted(training_indices):
            path = category_path(items[item_index])
            for depth in range(1, len(path) + 1):
                prefixes.add(path[:depth])
        vocabulary = {}
        for index, prefix in enumerate(sorted(prefixes), start=2):
            vocabulary[prefix] = index
        self.category_to_index_ = vocabulary
        self.training_item_indices_ = tuple(sorted(training_indices))
        return self

    @property
    def vocabulary_size(self) -> int:
        check_is_fitted(self, "category_to_index_")
        return len(self.category_to_index_) + 2

    def transform(self, items: list[ItemMetadata]) -> ItemCategoryFeatures:
        """Return padded [items, depth] IDs and their pooling mask."""
        check_is_fitted(self, "category_to_index_")
        self._validate_items(items)
        paths = []
        for item in items:
            paths.append(category_path(item))
        depth = max(1, max(len(path) for path in paths))
        ids = np.zeros((len(items), depth), dtype=np.int64)
        mask = np.zeros((len(items), depth), dtype=np.bool_)
        for item_index, path in enumerate(paths):
            if not path:
                ids[item_index, 0] = self.unknown_index
                mask[item_index, 0] = True
                continue
            for position in range(len(path)):
                prefix = path[:position + 1]
                ids[item_index, position] = self.category_to_index_.get(prefix, self.unknown_index)
                mask[item_index, position] = True
        return ItemCategoryFeatures(ids, mask)

    @staticmethod
    def _validate_items(items):
        if not items:
            raise ValueError("Item metadata is empty.")
        for item_index, item in enumerate(items):
            if item.item_index != item_index:
                raise ValueError("Items must be ordered by contiguous item_index values.")
