import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.data.feature import ItemMetadata, load_item_metadata
from src.data.feature_two_tower_nn import FeaturePreprocessor, load_feature_split
from src.data.item_category_encoder import ItemCategoryEncoder
from src.data.user_history import InteractionEvent, build_user_text_profiles


class CategoryFeatureTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            ItemMetadata("p0", 0, {"categories": [" Electronics ", "Phone", "Cases"]}),
            ItemMetadata("p1", 1, {"categories": ["Electronics", "Computer", "Cases"]}),
            ItemMetadata("p2", 2, {"categories": ["Electronics", "New category"]}),
            ItemMetadata("p3", 3, {"categories": []}),
        ]

    def test_category_paths_are_contextual_and_training_only(self):
        encoder = ItemCategoryEncoder().fit(self.items, [0, 1, 0])
        features = encoder.transform(self.items)
        self.assertEqual(features.category_ids.shape, (4, 3))
        self.assertEqual(features.category_ids.dtype, np.int64)
        self.assertEqual(features.category_mask.dtype, np.bool_)
        self.assertNotEqual(features.category_ids[0, 2], features.category_ids[1, 2])
        self.assertEqual(features.category_ids[0, 0], features.category_ids[2, 0])
        self.assertEqual(features.category_ids[2, 1], encoder.unknown_index)
        np.testing.assert_array_equal(features.category_ids[3], [1, 0, 0])
        np.testing.assert_array_equal(features.category_mask[3], [True, False, False])
        self.assertEqual(encoder.vocabulary_size, len(encoder.category_to_index_) + 2)

    def test_all_missing_categories_have_an_unknown_token(self):
        items = [ItemMetadata("p0", 0, {})]
        encoder = ItemCategoryEncoder().fit(items, [0])
        features = encoder.transform(items)
        self.assertEqual(encoder.vocabulary_size, 2)
        np.testing.assert_array_equal(features.category_ids, [[1]])
        np.testing.assert_array_equal(features.category_mask, [[True]])

    def test_invalid_category_refit_preserves_vocabulary(self):
        encoder = ItemCategoryEncoder().fit(self.items, [0, 1])
        before = dict(encoder.category_to_index_)
        malformed = [ItemMetadata("p0", 0, {"categories": [123]})]
        with self.assertRaises(ValueError):
            encoder.fit(malformed, [0])
        self.assertEqual(encoder.category_to_index_, before)
        for indices in ([], [True], [-1], [10]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                encoder.fit(self.items, indices)


class UserHistoryTests(unittest.TestCase):
    def setUp(self):
        self.text = np.array([[1, 0], [0, 1], [1, 1], [2, 0]], dtype=np.float32)

    def test_causal_profiles_exclude_targets_future_and_timestamp_ties(self):
        events = [InteractionEvent(0, 3, 30), InteractionEvent(0, 1, 20),
                  InteractionEvent(1, 1, 5), InteractionEvent(0, 0, 10),
                  InteractionEvent(0, 2, 20)]
        profiles = build_user_text_profiles(events, events, self.text)
        np.testing.assert_allclose(profiles.text_features,
                                   [[2/3, 2/3], [1, 0], [0, 0], [0, 0], [1, 0]])
        np.testing.assert_array_equal(profiles.history_counts, [3, 1, 0, 0, 1])
        self.assertEqual(profiles.text_features.dtype, np.float32)
        self.assertEqual(events[0].timestamp, 30)

    def test_evaluation_queries_do_not_update_the_supplied_history(self):
        history = [InteractionEvent(0, 0, 10)]
        queries = [InteractionEvent(0, 1, 20), InteractionEvent(0, 2, 30), InteractionEvent(99, 3, 40)]
        profiles = build_user_text_profiles(history, queries, self.text)
        np.testing.assert_array_equal(profiles.text_features, [[1, 0], [1, 0], [0, 0]])
        np.testing.assert_array_equal(profiles.history_counts, [1, 1, 0])
        self.assertEqual(len(history), 1)

    def test_empty_queries_and_invalid_inputs(self):
        profiles = build_user_text_profiles([], [], self.text)
        self.assertEqual(profiles.text_features.shape, (0, 2))
        for event in (InteractionEvent(-1, 0, 1), InteractionEvent(0, 4, 1),
                      InteractionEvent(0, 0, -1), InteractionEvent(True, 0, 1)):
            with self.subTest(event=event), self.assertRaises(ValueError):
                build_user_text_profiles([], [event], self.text)
        with self.assertRaises(ValueError):
            build_user_text_profiles([], [], np.array([[float("nan")]]))


class FeaturePreprocessorTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            ItemMetadata("p0", 0, {"title": "USB-C charger 65W", "categories": ["Electronics", "Chargers"]}),
            ItemMetadata("p1", 1, {"title": "HDMI cable 2.1", "categories": ["Electronics", "Cables"]}),
            ItemMetadata("p2", 2, {"title": "Wireless audio headphones", "categories": ["Electronics", "Audio"]}),
            ItemMetadata("p3", 3, {"title": "USB-C heldoutword", "categories": ["New category"]}),
        ]
        self.events = [InteractionEvent(0, 0, 10), InteractionEvent(0, 1, 20), InteractionEvent(1, 2, 30)]

    def test_complete_features_and_saved_preprocessing(self):
        preprocessor = FeaturePreprocessor(text_dim=2).fit(self.items, self.events)
        features = preprocessor.transform(self.items)
        self.assertEqual(features.text_features.shape, (4, 2))
        self.assertEqual(features.parent_asins, ("p0", "p1", "p2", "p3"))
        self.assertNotIn("heldoutword", preprocessor.text_encoder.vectorizer.vocabulary_)
        self.assertEqual(features.category_ids[3, 0], 1)
        profiles = preprocessor.user_profiles(features, self.events, self.events)
        np.testing.assert_array_equal(profiles.history_counts, [0, 1, 0])
        np.testing.assert_array_equal(profiles.text_features[1], features.text_features[0])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "features.joblib"
            preprocessor.save(path)
            restored = FeaturePreprocessor.load(path)
            restored_features = restored.transform(self.items)
            np.testing.assert_array_equal(features.text_features, restored_features.text_features)
            np.testing.assert_array_equal(features.category_ids, restored_features.category_ids)

    def test_changed_mapping_and_failed_refit_are_rejected(self):
        preprocessor = FeaturePreprocessor(text_dim=2).fit(self.items, self.events)
        before = preprocessor.transform(self.items)
        with self.assertRaisesRegex(ValueError, "identities or ordering"):
            preprocessor.transform(list(reversed(self.items)))
        malformed = list(self.items)
        malformed[0] = ItemMetadata("p0", 0, {"title": "charger", "categories": [123]})
        with self.assertRaises(ValueError):
            preprocessor.fit(malformed, self.events)
        np.testing.assert_array_equal(preprocessor.transform(self.items).text_features, before.text_features)


class FeatureSplitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.users = self.root / "users.jsonl"
        self.items = self.root / "items.jsonl"
        self.interactions = self.root / "interactions.jsonl"
        self.split = self.root / "split.pt"
        self.write_rows(self.users, [{"user_id": "retained", "user_index": 0}])
        self.write_rows(self.items, [{"parent_asin": f"p{i}", "item_index": i} for i in range(4)])
        self.rows = []
        for item, timestamp in ((2, 30), (0, 10), (3, 40), (1, 20)):
            self.rows.append({"user_id": "retained", "user_index": 99, "parent_asin": f"p{item}",
                              "item_index": item, "timestamp": timestamp})
        self.rows.append({"user_id": "filtered", "parent_asin": "p0", "timestamp": 5})
        self.write_rows(self.interactions, self.rows)
        metadata = {"interaction_type": "implicit", "input_users": str(self.users), "input_items": str(self.items),
                    "users_sha256": hashlib.sha256(self.users.read_bytes()).hexdigest(),
                    "items_sha256": hashlib.sha256(self.items.read_bytes()).hexdigest(),
                    "num_users": 1, "num_items": 4}
        torch.save({"metadata": metadata,
                    "train": (torch.tensor([0, 0]), torch.tensor([1, 0]), torch.ones(2)),
                    "validation": (torch.tensor([0]), torch.tensor([2]), torch.ones(1)),
                    "test": (torch.tensor([0]), torch.tensor([3]), torch.ones(1))}, self.split)

    def write_rows(self, path, rows):
        with path.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row) + "\n")

    def test_restores_original_partition_order_and_compact_user_indices(self):
        data = load_feature_split(self.split, self.interactions)
        self.assertEqual(data.train_events, [InteractionEvent(0, 1, 20), InteractionEvent(0, 0, 10)])
        self.assertEqual(data.validation_events, [InteractionEvent(0, 2, 30)])
        self.assertEqual(data.test_events, [InteractionEvent(0, 3, 40)])
        self.assertEqual((data.num_users, data.num_items), (1, 4))

    def test_rejects_mapping_mismatch(self):
        self.write_rows(self.users, [{"user_id": "different", "user_index": 0}])
        with self.assertRaisesRegex(ValueError, "User mapping"):
            load_feature_split(self.split, self.interactions)

    def test_rejects_duplicate_missing_or_reordered_source_events(self):
        cases = [(self.rows + [self.rows[0]], "unique"),
                 (self.rows[1:], "Missing timestamped"),
                 ([dict(row, timestamp=50) if row.get("parent_asin") == "p0" else row for row in self.rows],
                  "chronological")]
        for rows, message in cases:
            self.write_rows(self.interactions, rows)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                load_feature_split(self.split, self.interactions)


if __name__ == "__main__":
    unittest.main()
