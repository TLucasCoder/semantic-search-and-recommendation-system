from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data.loader import save_cf_split
from src.evaluation.evalaute_cf import evaluate_checkpoint
from src.training.metrics.conventional import evaluate_metrics, evaluate_test
from src.training.models.matrix_factorisation import MatrixFactorisationTrainer
from src.training.models.two_tower_nn import TwoTowerModel


def loader(users, items):
    return DataLoader(TensorDataset(torch.tensor(users, dtype=torch.long),
                                   torch.tensor(items, dtype=torch.long), torch.ones(len(users))),
                      batch_size=2)


class SharedCFEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.train = loader([0, 1, 1], [0, 1, 2])
        self.test = loader([0, 2, 1], [1, 1, 3])

    def model(self, model_class):
        model = model_class(3, 4, k_factor=2)
        model.seen_users[:2] = True
        model.seen_items[:3] = True
        return model

    def test_shared_metrics_evaluate_both_models_and_restore_mode_without_gradients(self):
        for model_class in (MatrixFactorisationTrainer, TwoTowerModel):
            with self.subTest(model=model_class.__name__):
                model = self.model(model_class)
                before = {key: value.clone() for key, value in model.state_dict().items()}
                for training in (True, False):
                    model.train(training)
                    metrics = evaluate_metrics(model, self.test, report_groups=True,
                                               train_loader=self.train, ranking_k=2)
                    self.assertEqual(model.training, training)
                    self.assertEqual(metrics["count"], 3)
                    self.assertEqual(metrics["warm"]["count"], 1)
                    self.assertEqual(metrics["cold"]["count"], 2)
                    self.assertEqual(metrics["recommendations"]["users"], 3)
                    self.assertEqual(metrics["recommendations"]["coverage"]["relevant_items"], 3)
                    self.assertEqual(metrics["recommendations"]["coverage"]["recommendable_relevant_items"], 2)
                    users, items, labels = self.test.dataset.tensors
                    with torch.no_grad():
                        expected = torch.nn.functional.binary_cross_entropy_with_logits(model(users, items), labels)
                    self.assertAlmostEqual(metrics["bce"], expected.item(), places=6)
                self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, before[key]), key)

    def test_training_and_offline_reports_agree_for_both_saved_models_with_same_history(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            users, items = root / "users.jsonl", root / "items.jsonl"
            users.write_text("".join(json.dumps({"user_id": str(i), "user_index": i}) + "\n"
                                     for i in range(3)), encoding="utf-8")
            items.write_text("".join(json.dumps({"parent_asin": str(i), "item_index": i}) + "\n"
                                     for i in range(4)), encoding="utf-8")
            # Empty validation history makes the two evaluation policies identical.
            metadata = save_cf_split((self.train, loader([], []), self.test, 3, 4),
                                     root / "split.pt", users, items)
            for model_class in (MatrixFactorisationTrainer, TwoTowerModel):
                with self.subTest(model=model_class.__name__):
                    model = self.model(model_class)
                    checkpoint = root / f"{model.checkpoint_name}.pth"
                    torch.save({"state_dict": model.state_dict(), "data": metadata,
                                "training": {"loss": "BPR"}}, checkpoint)
                    automatic = evaluate_test(checkpoint, self.train, self.test,
                                              root / f"{model.model_type}_automatic.json", ranking_k=2)
                    offline_path = root / f"{model.model_type}_offline.json"
                    offline = evaluate_checkpoint(checkpoint, offline_path, k=2)
                    self.assertAlmostEqual(automatic["bce"], offline["bce"], places=6)
                    self.assertEqual(automatic["recommendations"]["metrics"], offline["metrics"])
                    self.assertEqual(automatic["recommendations"]["popularity"]["metrics"],
                                     offline["popularity"]["metrics"])
                    self.assertEqual("without_embeddings" in automatic, model_class is MatrixFactorisationTrainer)
                    self.assertEqual(json.loads(offline_path.read_text()), offline)


if __name__ == "__main__":
    unittest.main()
