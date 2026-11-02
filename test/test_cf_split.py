from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import torch

from src.data.loader import file_sha256, load_cf_data, load_cf_split, save_cf_split
from src.evaluation.evalaute_cf import main as evaluate_main
from src.model.cf_inference import CFRecommender
from src.training.train_cf import main as train_main, save_model


class SavedCFSplitTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.users = self.root / "users.jsonl"
        self.items = self.root / "items.jsonl"
        self.interactions = self.root / "interactions.jsonl"
        self.users.write_text("".join(json.dumps({"user_id": f"u{i}", "user_index": i}) + "\n"
                                      for i in range(3)), encoding="utf-8")
        self.items.write_text("".join(json.dumps({"parent_asin": f"p{i}", "item_index": i}) + "\n"
                                      for i in range(4)), encoding="utf-8")
        pairs = [(0, 0, 5), (0, 1, 4), (1, 0, 3), (1, 3, 5), (1, 2, 4),
                 (2, 0, 4), (2, 1, 2), (2, 2, 3), (0, 2, 2), (0, 3, 5)]
        self.interactions.write_text("".join(json.dumps({
            "user_index": u, "item_index": i, "rating": r, "timestamp": t,
        }) + "\n" for t, (u, i, r) in enumerate(pairs)), encoding="utf-8")
        self.split = self.root / "run" / "split.pt"
        self.checkpoint = self.split.parent / "matrix_factorization_model.pth"
        self.enterContext(patch.dict("src.training.train_cf.TRAINING_CONFIG", {"epochs": 1}))
        self.enterContext(patch("src.training.train_cf.BATCH_SIZE", 4))

    def train_args(self):
        return ["train_cf", "--input_users", str(self.users), "--input_items", str(self.items),
                "--input_interactions", str(self.interactions), "--output", str(self.split.parent)]

    def train(self):
        with patch("sys.argv", self.train_args()), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            train_main()

    def test_roundtrip_preserves_partition_membership_order_types_and_sizes(self):
        with redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            original = load_cf_data(self.items, self.users, self.interactions, batch_size=4)
        metadata = save_cf_split(original, self.split, self.users, self.items)
        self.interactions.unlink()
        restored = load_cf_split(self.split, batch_size=2, expected_sha256=metadata["split_sha256"])
        self.assertEqual(restored[3:], (3, 4))
        self.assertEqual([len(part.dataset) for part in restored[:3]], [8, 1, 1])
        for before, after in zip(original[:3], restored[:3]):
            self.assertEqual(after.batch_size, 2)
            for a, b in zip(before.dataset.tensors, after.dataset.tensors):
                self.assertTrue(torch.equal(a, b))
                self.assertEqual(a.dtype, b.dtype)

    def test_training_checkpoint_and_evaluation_use_saved_split_without_raw_data(self):
        self.train()
        self.interactions.unlink()
        report_path = self.root / "report.json"
        args = ["evaluate_cf", "--checkpoint", str(self.checkpoint),
                "--relevance-thresholds", "3", "4", "5", "--output", str(report_path)]
        with patch("sys.argv", args), redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch("src.data.loader.load_cf_data", side_effect=AssertionError("Must not read raw data")), \
                patch("src.data.loader.split_interactions", side_effect=AssertionError("Must not split again")):
            evaluate_main()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["data_identity"]["split_sha256"], file_sha256(self.split))
        self.assertEqual(report["data_identity"]["users_sha256"], file_sha256(self.users))
        self.assertEqual(report["thresholds"]["4"]["metrics"]["recall@10"], 1)

    def test_same_size_changed_mappings_are_rejected(self):
        self.train()
        for path in (self.users, self.items):
            original = path.read_bytes()
            rows = original.decode("utf-8").splitlines()
            first, second = json.loads(rows[0]), json.loads(rows[1])
            field = "user_id" if path == self.users else "parent_asin"
            first[field], second[field] = second[field], first[field]
            path.write_text("\n".join([json.dumps(first), json.dumps(second), *rows[2:]]) + "\n",
                            encoding="utf-8")
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "fingerprint"):
                CFRecommender(self.checkpoint)
            path.write_bytes(original)

    def test_modified_split_is_rejected_and_identical_copy_is_accepted(self):
        self.train()
        metadata = CFRecommender(self.checkpoint).data_metadata
        copy = self.root / "copied_split.pt"
        shutil.copyfile(self.split, copy)
        load_cf_split(copy, expected_sha256=metadata["split_sha256"])
        saved = torch.load(copy, weights_only=True)
        saved["test"][2][0] = 1
        torch.save(saved, copy)
        with self.assertRaisesRegex(ValueError, "split fingerprint"):
            load_cf_split(copy, expected_sha256=metadata["split_sha256"])

    def test_legacy_checkpoint_still_loads_for_inference_but_cannot_claim_verified_split(self):
        self.train()
        model = CFRecommender(self.checkpoint).model
        save_model(model, self.split.parent)
        self.assertIsNone(CFRecommender(self.checkpoint, self.users, self.items).data_metadata)
        args = ["evaluate_cf", "--checkpoint", str(self.checkpoint),
                "--input_users", str(self.users), "--input_items", str(self.items)]
        errors = StringIO()
        with patch("sys.argv", args), redirect_stderr(errors), self.assertRaises(SystemExit) as error:
            evaluate_main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("original split cannot be verified", errors.getvalue())

    def test_prepare_split_only_does_not_train_or_create_a_checkpoint(self):
        args = [*self.train_args(), "--prepare_split_only"]
        with patch("sys.argv", args), redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch("src.training.train_cf.train_model", side_effect=AssertionError("Must not train")):
            train_main()
        self.assertTrue(self.split.exists())
        self.assertFalse(self.checkpoint.exists())

    def test_training_records_code_settings_and_split_identity(self):
        settings = {"lr": 0.02, "k_factor": 2, "weight_decay": 0.001, "seed": 7,
                    "ranking_k": 2, "relevance_threshold": 3.5}
        with patch("sys.argv", self.train_args()), redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch.dict("src.training.train_cf.TRAINING_CONFIG", settings):
            train_main()
        metadata = json.loads(self.checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
        for key, value in {"epochs": 1, "best_epoch": 1, "lr": 0.02, "k_factor": 2,
                           "weight_decay": 0.001, "seed": 7, "batch_size": 4,
                           "ranking_k": 2, "relevance_threshold": 3.5}.items():
            self.assertEqual(metadata[key], value)
        self.assertEqual(metadata["data"]["split_sha256"], file_sha256(self.split))


if __name__ == "__main__":
    unittest.main()
