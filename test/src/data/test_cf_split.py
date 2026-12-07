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
from src.training.train_cf import evaluate_metrics, evaluate_test, evaluate_without_embeddings, main as train_main, save_model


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
                                      for i in range(6)), encoding="utf-8")
        pairs = [(0, 0, 5), (0, 1, 4), (1, 0, 3), (1, 3, 5), (1, 2, 4),
                 (2, 0, 4), (2, 1, 2), (2, 2, 3), (0, 2, 2), (0, 3, 5)]
        self.interactions.write_text("".join(json.dumps({
            "user_index": u, "item_index": i, "rating": r, "timestamp": t,
        }) + "\n" for t, (u, i, r) in enumerate(pairs)), encoding="utf-8")
        self.split = self.root / "run" / "split.pt"
        self.checkpoint = self.split.parent / "matrix_factorization_model.pth"
        self.enterContext(patch.dict("src.training.train_cf.TRAINING_CONFIG", {"epochs": 1, "ranking_k": 15}))
        self.enterContext(patch("src.training.train_cf.BATCH_SIZE", 4))
        self.enterContext(patch("src.data.loader.MIN_USER_INTERACTIONS", 0))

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
        self.assertEqual(restored[3:], (3, 6))
        self.assertEqual([len(part.dataset) for part in restored[:3]], [8, 1, 1])
        for before, after in zip(original[:3], restored[:3]):
            self.assertEqual(after.batch_size, 2)
            for a, b in zip(before.dataset.tensors, after.dataset.tensors):
                self.assertTrue(torch.equal(a, b))
                self.assertEqual(a.dtype, b.dtype)

    def test_training_checkpoint_and_evaluation_use_saved_split_without_raw_data(self):
        with patch("src.evaluation.evalaute_cf.evaluate_checkpoint", side_effect=AssertionError("Must use training metrics")), \
                patch("src.evaluation.evalaute_cf.evaluate", side_effect=AssertionError("Must use training rankings")):
            self.train()
        automatic = json.loads((self.split.parent / "test_results.json").read_text(encoding="utf-8"))
        self.assertEqual(automatic["bce_scope"], "observed_test_purchases")
        self.assertEqual(automatic["training_loss"], "softmax_cross_entropy")
        recommender = CFRecommender(self.checkpoint)
        train, _, test, _, _ = load_cf_split(self.split)
        users, items, labels = test.dataset.tensors
        with torch.no_grad():
            expected_bce = torch.nn.functional.binary_cross_entropy_with_logits(
                recommender.model(users, items), labels).item()
        self.assertAlmostEqual(automatic["bce"], expected_bce)
        self.assertEqual(automatic["count"], len(test.dataset))
        self.assertIn("brier_score", automatic)
        self.assertIn("warm", automatic)
        self.assertIn("cold", automatic)
        self.assertEqual(set(automatic["recommendations"]["metrics"]),
                         {"ndcg@15", "recall@15", "precision@15", "hit_rate@15"})
        expected = evaluate_metrics(recommender.model, test, report_groups=True,
                                    train_loader=train, ranking_k=15)
        for key, value in expected.items():
            self.assertEqual(automatic[key], value)
        self.assertEqual(automatic["ranking_history"], "train")
        self.assertIn("coverage", automatic["recommendations"])
        self.assertIn("warm_users_warm_items", automatic["recommendations"])
        self.assertNotIn("bias_only", automatic)
        self.assertIn("without_embeddings", automatic)
        expected_ablated = evaluate_without_embeddings(recommender.model, test, report_groups=True,
                                                      train_loader=train, ranking_k=15)
        self.assertEqual(automatic["without_embeddings"], expected_ablated)
        self.assertFalse((self.split.parent / "bias_only_model.pth").exists())
        self.interactions.unlink()
        report_path = self.root / "report.json"
        args = ["evaluate_cf", "--checkpoint", str(self.checkpoint),
                "--output", str(report_path)]
        with patch("sys.argv", args), redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch("src.data.loader.load_cf_data", side_effect=AssertionError("Must not read raw data")), \
                patch("src.data.loader.split_interactions", side_effect=AssertionError("Must not split again")):
            evaluate_main()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["split_path"], str(self.split.resolve()))
        self.assertEqual(report["checkpoint"], str(self.checkpoint.resolve()))
        self.assertEqual(report["metrics"]["recall@15"], 1)
        self.assertEqual(report["bce"], automatic["bce"])

    def test_grid_search_evaluates_test_once_after_all_validation_runs(self):
        def evaluate_after_search(*args, **kwargs):
            results = json.loads((self.split.parent / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(len(results), 2)
            training = json.loads(self.checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(training["best_validation_recall"], results[0]["validation_recall"])
            return evaluate_test(*args, **kwargs)

        args = [*self.train_args(), "--grid_search"]
        settings = {"k_factors": (1, 2), "lr": (0.01,), "weight_decays": (0.0,)}
        output = StringIO()
        with patch("sys.argv", args), redirect_stdout(output), redirect_stderr(StringIO()), \
                patch.dict("src.training.train_cf.GRID_SEARCH_CONFIG", settings), \
                patch("src.training.train_cf.evaluate_test", side_effect=evaluate_after_search) as evaluate:
            train_main()
        self.assertEqual(evaluate.call_count, 1)
        report = json.loads((self.split.parent / "test_results.json").read_text(encoding="utf-8"))
        self.assertGreater(report["bce"], 0)
        self.assertIn("recall@15", report["recommendations"]["metrics"])
        self.assertFalse((self.split.parent / "bias_only_model.pth").exists())
        self.assertFalse((self.split.parent / "bias_only_model.json").exists())
        self.assertNotIn("bias_only", report)
        self.assertIn("without_embeddings", report)
        self.assertIn("Validation without embeddings", output.getvalue())
        self.assertIn('"bce":', output.getvalue())
        self.assertIn('"ndcg@15":', output.getvalue())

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
        saved["test"][2][0] = 0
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
        self.assertFalse((self.split.parent / "test_results.json").exists())

    def test_training_records_code_settings_and_split_identity(self):
        settings = {"lr": 0.02, "k_factor": 2, "weight_decay": 0.001, "seed": 7,
                    "ranking_k": 2, "negative_ratio": 4}
        with patch("sys.argv", self.train_args()), redirect_stdout(StringIO()), redirect_stderr(StringIO()), \
                patch.dict("src.training.train_cf.TRAINING_CONFIG", settings):
            train_main()
        metadata = json.loads(self.checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
        for key, value in {"epochs": 1, "best_epoch": 1, "lr": 0.02, "k_factor": 2,
                           "weight_decay": 0.001, "seed": 7, "batch_size": 4,
                           "ranking_k": 2, "negative_ratio": 4}.items():
            self.assertEqual(metadata[key], value)
        self.assertEqual(metadata["data"]["split_sha256"], file_sha256(self.split))


if __name__ == "__main__":
    unittest.main()
