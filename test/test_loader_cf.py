from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.data.loader import file_sha256, load_cf_data, load_cf_split, save_cf_split
from src.evaluation.evalaute_cf import main as evaluate_main
from src.model.cf_inference import CFRecommender
from src.training.train_cf import save_model, train_model


class UserFilteringTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.users, self.items, self.interactions = (
            self.root / name for name in ("users.jsonl", "items.jsonl", "interactions.jsonl"))
        # Non-contiguous source indices make accidental oversized embeddings visible.
        self.users.write_text("".join(json.dumps({"user_id": f"u{i}", "user_index": i}) + "\n"
                                      for i in (5, 42, 77, 99)), encoding="utf-8")
        self.items.write_text("".join(json.dumps({"parent_asin": f"p{i}", "item_index": i}) + "\n"
                                      for i in range(60)), encoding="utf-8")
        pairs = ([(99, i, 1 if i % 2 == 0 else 5) for i in range(10)] +
                 [(42, i, 4) for i in range(11)] +
                 [(5, i, 5) for i in range(9)] + [(77, i, 5) for i in range(2)])
        # Original 80/10/10 split: 32 train, 4 validation, 4 test records.
        pairs += [(5, 50, 5), (42, 11, 5), (99, 10, 5), (77, 2, 5)]
        pairs += [(5, 51, 5), (99, 11, 5), (42, 12, 5), (77, 3, 5)]
        self.rows = [dict(user_index=u, item_index=i, rating=r, timestamp=t)
                     for t, (u, i, r) in enumerate(pairs)]
        self.write_interactions()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.enterContext(patch("src.data.loader.MIN_USER_INTERACTIONS", 10))

    def write_interactions(self):
        self.interactions.write_text("".join(json.dumps(row) + "\n" for row in reversed(self.rows)),
                                     encoding="utf-8")

    def load(self, minimum=None):
        return load_cf_data(self.items, self.users, self.interactions, batch_size=4,
                            min_user_interactions=minimum)

    def test_default_ten_counts_only_training_and_compacts_users_without_resplitting(self):
        original = self.interactions.read_bytes()
        train, validation, test, users, items = self.load()
        self.assertEqual((users, items), (2, 60))
        self.assertEqual([len(part.dataset) for part in (train, validation, test)], [21, 2, 2])
        counts = torch.bincount(train.dataset.tensors[0]).tolist()
        self.assertEqual(counts, [11, 10])  # u42 -> 0; u99 -> 1, including exactly ten.
        self.assertEqual(validation.dataset.tensors[0].tolist(), [0, 1])
        self.assertEqual(validation.dataset.tensors[1].tolist(), [11, 10])
        self.assertEqual(test.dataset.tensors[0].tolist(), [1, 0])
        self.assertEqual(test.dataset.tensors[1].tolist(), [11, 12])
        self.assertEqual((train.dataset.tensors[2] == 1).sum().item(), 5)
        self.assertEqual(train.dataset.cf_metadata["user_filter"]["interactions_before"],
                         {"train": 32, "validation": 4, "test": 4})
        self.assertEqual(self.interactions.read_bytes(), original)

    def test_saved_split_uses_matching_compact_mapping_and_original_popularity(self):
        data = self.load()
        original_users = self.users.read_bytes()
        path = self.root / "filtered" / "split.pt"
        metadata = save_cf_split(data, path, self.users, self.items)
        compact = Path(metadata["input_users"])
        records = [json.loads(line) for line in compact.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row["user_id"], row["user_index"]) for row in records], [("u42", 0), ("u99", 1)])
        self.assertNotEqual(compact, self.users)
        self.assertEqual(self.users.read_bytes(), original_users)
        self.assertEqual(metadata["min_user_interactions"], 10)
        self.assertEqual(metadata["users_sha256"], file_sha256(compact))
        self.assertEqual(metadata["source_users_sha256"], file_sha256(self.users))
        restored = load_cf_split(path, expected_sha256=metadata["split_sha256"])
        self.assertEqual(restored[0].dataset.cf_metadata["popularity_counts"][0], 4)
        self.assertEqual((restored[0].dataset.tensors[1] == 0).sum().item(), 2)
        for before, after in zip(data[:3], restored[:3]):
            for a, b in zip(before.dataset.tensors, after.dataset.tensors):
                self.assertTrue(torch.equal(a, b))

    def test_filtered_checkpoint_inference_and_evaluation_work_without_source_users_or_interactions(self):
        data = self.load()
        output = self.root / "run"
        metadata = save_cf_split(data, output / "split.pt", self.users, self.items)
        model = train_model(data[0], data[3], data[4], k_factor=2, epochs=1, validation_loader=data[1])
        save_model(model, output, metadata)
        checkpoint = output / "matrix_factorization_model.pth"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            CFRecommender(checkpoint, users_path=self.users)
        self.users.unlink()
        self.interactions.unlink()
        recommender = CFRecommender(checkpoint)
        self.assertEqual(recommender.users, {"u42": 0, "u99": 1})
        expected = recommender.model(torch.tensor([1]), torch.tensor([1])).item()
        self.assertAlmostEqual(recommender.predict_rating("u99", "p1"), expected, places=5)
        report = output / "evaluation.json"
        with patch("sys.argv", ["evaluate_cf", "--checkpoint", str(checkpoint), "--output", str(report)]), \
                patch("src.data.loader.load_cf_data", side_effect=AssertionError("Do not load source data")):
            evaluate_main()
        result = json.loads(report.read_text(encoding="utf-8"))
        self.assertEqual(result["users"], 2)
        self.assertEqual(result["split_path"], metadata["split_path"])

    def test_future_reviews_do_not_promote_users_past_the_training_threshold(self):
        # u42 has 13 total interactions, but only 11 in training.
        with self.assertRaisesRegex(ValueError, "at least 12 training"):
            self.load(12)

    def test_empty_heldout_partition_after_filtering_has_a_clear_error(self):
        for row in self.rows[-4:]:
            row["user_index"] = 5
        self.write_interactions()
        with self.assertRaisesRegex(ValueError, "validation or test empty"):
            self.load()

    def test_zero_disables_filtering_and_invalid_thresholds_are_rejected(self):
        data = self.load(0)
        self.assertEqual(data[3], 100)
        self.assertEqual([len(part.dataset) for part in data[:3]], [32, 4, 4])
        for minimum in (-1, True, 1.5):
            with self.subTest(minimum=minimum), self.assertRaisesRegex(ValueError, "nonnegative integer"):
                self.load(minimum)


if __name__ == "__main__":
    unittest.main()
