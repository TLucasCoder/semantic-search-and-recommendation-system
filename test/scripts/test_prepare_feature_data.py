from contextlib import redirect_stdout
from io import StringIO
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.prepare_feature_data import prepare_feature_data, split_retriever_training
from src.data.feature_two_tower_nn import FeaturePreprocessor
from src.data.user_history import InteractionEvent


class PrepareFeatureDataTests(unittest.TestCase):
    def test_inner_split_preserves_timestamp_ties(self):
        events = [InteractionEvent(0, 3, 30), InteractionEvent(0, 1, 20),
                  InteractionEvent(0, 0, 10), InteractionEvent(0, 2, 20)]
        retrieval, reranker = split_retriever_training(events, 0.5)
        self.assertEqual([event.timestamp for event in retrieval], [10, 20, 20])
        self.assertEqual([event.timestamp for event in reranker], [30])
        with self.assertRaisesRegex(ValueError, "distinct timestamps"):
            split_retriever_training([InteractionEvent(0, i, 10) for i in range(3)])
        for ratio in (0, 1, True, float("nan")):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                split_retriever_training(events, ratio)

    def test_bundle_fits_retrieval_window_and_keeps_heldout_histories_frozen(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            users, items = root / "users.jsonl", root / "items.jsonl"
            catalogue, interactions = root / "catalogue.jsonl", root / "interactions.jsonl"
            split, output = root / "split.pt", root / "features"
            users.write_text(json.dumps({"user_id": "u", "user_index": 0}) + "\n")
            titles = ["USB-C charger 65W", "HDMI cable 2.1", "wireless headphones audio",
                      "rerankeronlyword", "validationonlyword", "testonlyword"]
            with items.open("w") as item_file, catalogue.open("w") as catalogue_file, interactions.open("w") as event_file:
                for i, title in enumerate(titles):
                    product_id = f"p{i}"
                    item_file.write(json.dumps({"parent_asin": product_id, "item_index": i}) + "\n")
                    catalogue_file.write(json.dumps({"parent_asin": product_id, "title": title,
                                                     "categories": ["Electronics", f"category{i}"]}) + "\n")
                    event_file.write(json.dumps({"user_id": "u", "parent_asin": product_id,
                                                 "timestamp": (i + 1) * 10}) + "\n")
            metadata = {"interaction_type": "implicit", "input_users": str(users), "input_items": str(items),
                        "users_sha256": hashlib.sha256(users.read_bytes()).hexdigest(),
                        "items_sha256": hashlib.sha256(items.read_bytes()).hexdigest(),
                        "num_users": 1, "num_items": 6}
            torch.save({"metadata": metadata,
                        "train": (torch.zeros(4, dtype=torch.long), torch.arange(4), torch.ones(4)),
                        "validation": (torch.tensor([0]), torch.tensor([4]), torch.ones(1)),
                        "test": (torch.tensor([0]), torch.tensor([5]), torch.ones(1))}, split)
            manifest = prepare_feature_data(catalogue, split, interactions, output, text_dim=2)
            self.assertEqual(manifest["fit_items"], 3)
            self.assertEqual(manifest["partitions"]["retrieval_train"]["examples"], 3)
            encoder = FeaturePreprocessor.load(output / "preprocessor.joblib")
            for term in ("rerankeronlyword", "validationonlyword", "testonlyword"):
                self.assertNotIn(term, encoder.text_encoder.vectorizer.vocabulary_)
            with np.load(output / "retrieval_train.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["history_counts"], [0, 1, 2])
                self.assertEqual(data["history_text_features"].shape, (3, 2))
            with np.load(output / "reranker_train.npz", allow_pickle=False) as data:
                np.testing.assert_array_equal(data["history_counts"], [3])
            with np.load(output / "validation.npz", allow_pickle=False) as validation, \
                    np.load(output / "test.npz", allow_pickle=False) as test:
                np.testing.assert_array_equal(validation["history_counts"], [4])
                np.testing.assert_array_equal(test["history_counts"], [4])
                np.testing.assert_array_equal(validation["history_text_features"], test["history_text_features"])
            with np.load(output / "items.npz", allow_pickle=False) as data:
                self.assertEqual(data["text_features"].shape, (6, 2))
                self.assertEqual(data["category_ids"][4, 1], 1)
            self.assertTrue((output / "manifest.json").is_file())
            with self.assertRaisesRegex(ValueError, "already exists"):
                prepare_feature_data(catalogue, split, interactions, output, text_dim=2)


if __name__ == "__main__":
    unittest.main()
