from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.model.cf_inference import CFRecommender
from src.training import train_cf as cf
from src.training.models import matrix_factorisation as mf, two_tower_nn as nn


def loader(users, items):
    return DataLoader(TensorDataset(torch.tensor(users), torch.tensor(items),
                                   torch.ones(len(users))), batch_size=2)


class TwoTowerTrainingTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        self.stdout = self.enterContext(redirect_stdout(StringIO()))
        self.stderr = self.enterContext(redirect_stderr(StringIO()))
        self.train = loader([0, 1, 1], [0, 1, 2])
        self.validation = loader([0, 2], [1, 1])
        self.test = loader([0, 1], [2, 0])
        self.enterContext(patch.dict(nn.TRAINING_CONFIG, epochs=1, k_factor=3, ranking_k=2))

    def test_nn_training_updates_towers_and_roundtrips_scores_rankings_and_metrics(self):
        torch.manual_seed(42)
        initial = nn.TwoTowerModel(3, 5, k_factor=3).user_tower[0].weight.detach().clone()
        model = cf.train_model(self.train, 3, 5, model_type="nn", validation_loader=self.validation,
                               test_loader=self.test, output=self.root)
        self.assertIsInstance(model, nn.TwoTowerModel)
        self.assertFalse(torch.equal(initial, model.user_tower[0].weight))
        self.assertEqual(model.training_metadata["model"], "two_tower_nn")
        self.assertEqual(model.training_metadata["ranking_k"], 2)
        self.assertEqual(model.training_metadata["weight_decay"], nn.TRAINING_CONFIG["weight_decay"])
        self.assertNotIn("validation_without_embeddings", model.training_metadata["history"][0])
        self.assertIn("NN (two-tower) epoch 1/1", self.stderr.getvalue())
        checkpoint = self.root / "two_tower_nn_model.pth"
        self.assertTrue(checkpoint.is_file())
        self.assertFalse((self.root / "matrix_factorization_model.pth").exists())
        saved = torch.load(checkpoint, weights_only=True)
        restored = cf.model_from_state(saved["state_dict"])
        self.assertIsInstance(restored, nn.TwoTowerModel)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[key]), key)
        self.assertEqual(model.recommend_indices(0, 3, [0]), restored.recommend_indices(0, 3, [0]))
        report = cf.evaluate_test(checkpoint, self.train, self.test, self.root / "test_results.json", ranking_k=2)
        live = cf.evaluate_metrics(model, self.test, report_groups=True, train_loader=self.train, ranking_k=2)
        self.assertEqual(report["recommendations"], live["recommendations"])
        self.assertNotIn("without_embeddings", report)
        users, items = self.root / "users.jsonl", self.root / "items.jsonl"
        users.write_text("".join(json.dumps({"user_id": str(i), "user_index": i}) + "\n"
                                 for i in range(3)), encoding="utf-8")
        items.write_text("".join(json.dumps({"parent_asin": str(i), "item_index": i}) + "\n"
                                 for i in range(5)), encoding="utf-8")
        recommender = CFRecommender(checkpoint, users, items)
        expected = model(torch.tensor([0]), torch.tensor([1])).item()
        self.assertAlmostEqual(recommender.predict_score("0", "1"), expected)
        self.assertEqual([int(row["parent_asin"]) for row in recommender.recommend("0", 3, ["0"])],
                         model.recommend_indices(0, 3, [0])[0])

    def test_nn_ranking_matches_forward_and_preserves_cold_user_fallback(self):
        model = nn.TwoTowerModel(3, 5, k_factor=3, hidden_dim=7)
        model.seen_users[:2] = True
        model.seen_items[:4] = True
        ranked, scores = model.recommend_indices(0, 5, [1])
        items = torch.tensor([0, 2, 3])
        expected = model(torch.zeros(3, dtype=torch.long), items)
        order = torch.argsort(expected, descending=True, stable=True)
        self.assertEqual(ranked, items[order].tolist())
        self.assertTrue(torch.allclose(torch.tensor(scores), expected[order]))
        self.assertEqual(model.recommend_indices(2, 5), model.recommend_indices(None, 5))
        restored = cf.model_from_state(model.state_dict())
        self.assertEqual(restored.user_tower[0].out_features, 7)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            model.recommend_indices(0, 0)

    def test_cli_selects_model_configuration_and_evaluates_matching_checkpoint(self):
        for choice, model_type in (("MF", "matrix_factorisation"), ("NN", "two_tower_nn")):
            with self.subTest(model=choice):
                output = self.root / choice
                args = ["train_cf", "--model", choice, "--output", str(output)]
                backend = cf.MODEL_BACKENDS[model_type]
                with patch.dict(mf.TRAINING_CONFIG, epochs=1, k_factor=2), \
                        patch.object(cf, "load_cf_data", return_value=(self.train, self.validation, self.test, 3, 5)), \
                        patch.object(cf, "save_cf_split", return_value=None), patch("sys.argv", args):
                    cf.main()
                metadata = json.loads((output / f"{backend.checkpoint_name}.json").read_text())
                self.assertEqual(metadata["model"], model_type)
                self.assertEqual(metadata["k_factor"], 3 if choice == "NN" else 2)
                report = json.loads((output / "test_results.json").read_text())
                self.assertEqual("without_embeddings" in report, choice == "MF")

    def test_nn_grid_search_keeps_separate_checkpoint_and_configuration(self):
        args = ["train_cf", "--model", "nn", "--grid_search", "--output", str(self.root)]
        with patch.dict(nn.GRID_SEARCH_CONFIG, k_factors=(2, 3), lr=(0.01,), weight_decays=(0.0,)), \
                patch.object(cf, "load_cf_data", return_value=(self.train, self.validation, self.test, 3, 5)), \
                patch.object(cf, "save_cf_split", return_value=None), patch("sys.argv", args):
            cf.main()
        results = json.loads((self.root / "results.json").read_text())
        self.assertEqual(len(results), 2)
        metadata = json.loads((self.root / "two_tower_nn_model.json").read_text())
        self.assertEqual(metadata["best_validation_recall"], results[0]["validation_recall"])
        self.assertTrue((self.root / "test_results.json").exists())
        self.assertFalse((self.root / "matrix_factorization_model.pth").exists())

    def test_nn_default_output_directory_is_separate_from_mf(self):
        args = ["train_cf", "--model", "nn", "--prepare_split_only"]
        with patch.object(cf, "load_cf_data", return_value=(self.train, self.validation, self.test, 3, 5)), \
                patch.object(cf, "save_cf_split", return_value=None) as save_split, patch("sys.argv", args):
            cf.main()
        self.assertEqual(save_split.call_args.args[1], cf.PROJECT_ROOT / "artifacts/workspace/two_tower_nn/split.pt")


if __name__ == "__main__":
    unittest.main()
