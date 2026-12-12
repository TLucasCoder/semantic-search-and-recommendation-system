from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from src.data.loader import FeatureDataset
from src.training.models import feature_two_tower_nn
from src.training.models.matrix_factorisation import model_from_state
from src.training.metrics.common import ranking_metrics
from src.training.metrics.retrieval_rerank import RetrievalEvaluation, evaluate_retrieval
from src.training.retrieval_batches import RetrievalTrainingData, score_candidates
from src.training import train_cf as cf


def feature_data():
    partitions = {
        "retrieval_train": ([1, 0, 1, 0], [0, 1, 2, 3], [[0, 0], [0, 0], [1, 0], [0, 1]]),
        "reranker_train": ([1], [4], [[1, 0]]),
        "validation": ([0, 1], [4, 5], [[0, 1], [1, 0]]),
        "test": ([0, 1], [5, 1], [[0, 1], [1, 0]]),
    }
    loaders = {}
    for name, (users, items, profiles) in partitions.items():
        tensors = {"user_indices": torch.tensor(users), "item_indices": torch.tensor(items),
                   "history_text_features": torch.tensor(profiles, dtype=torch.float32)}
        loaders[name] = DataLoader(FeatureDataset(tensors), batch_size=2)
    return SimpleNamespace(
        manifest={"num_users": 2, "num_items": 6, "category_vocabulary_size": 3}, loaders=loaders,
        item_text_features=torch.tensor([[1., 0], [0, 1], [.5, .5], [.8, .2], [.2, .8], [.6, .4]]),
        item_categories=torch.tensor([[1], [1], [1], [2], [2], [2]]),
        item_category_mask=torch.ones(6, 1, dtype=torch.bool),
        trained_user_mask=torch.tensor([True, True]),
        trained_item_mask=torch.tensor([True, True, True, True, False, False]),
    )


class TestRetrievalTraining(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.data = feature_data()
        self.training = RetrievalTrainingData(self.data, cf.sample_negative_interactions)

    def model(self, kind):
        config = {**feature_two_tower_nn.TRAINING_CONFIG, "k_factor": 3, "hidden_dim": 5, "id_dropout": 0}
        backend = cf.MODEL_BACKENDS[cf.MODEL_ALIASES[kind]]
        with patch.dict(backend.training_config, config):
            return cf.create_training_model(backend, 2, 6, config["k_factor"],
                                            -math.log(config["negative_ratio"]), self.training)

    def test_sampling_keeps_query_history_and_excludes_all_known_purchases(self):
        expected = {}
        queries = self.training.queries
        for row in range(len(queries["user_indices"])):
            key = (queries["user_indices"][row].item(), queries["item_indices"][row].item())
            expected[key] = queries["history_text_features"][row]
        batches = self.training.sample_epoch(4, .2, torch.Generator().manual_seed(42))
        visited = set()
        for users, candidates, histories in batches:
            for user, items, history in zip(users.tolist(), candidates, histories):
                key = (user, items[0].item())
                visited.add(key)
                torch.testing.assert_close(history, expected[key])
                self.assertFalse(set(items[1:].tolist()) & self.training.observed[user])
        self.assertEqual(visited, set(expected))
        self.assertIn(4, self.training.history[1])
        self.assertNotIn(5, self.training.history[1])

    def test_batched_rankings_match_native_models_for_both_catalogues(self):
        queries = self.data.loaders["test"].dataset.tensors
        evaluation = RetrievalEvaluation(queries, self.training.history, 6)
        for kind in ("nn", "feature_nn"):
            model = self.model(kind).train()
            model.seen_users[1] = False
            policies = ("trained_items", "catalogue") if kind == "feature_nn" else ("trained_items",)
            for k in (2, 200):
                reports = evaluate_retrieval(model, evaluation, use_history=kind == "feature_nn", k=k,
                                             policies=policies, batch_size=1)
                self.assertTrue(model.training)
                model.eval()
                for policy in policies:
                    totals = Counter()
                    for row, user in enumerate(evaluation.users.tolist()):
                        excluded = set(self.training.history[user])
                        if policy == "trained_items":
                            excluded.update(torch.where(~model.seen_items)[0].tolist())
                        kwargs = {"history_text_features": evaluation.profiles[row]} if kind == "feature_nn" else {}
                        ranked, _ = model.recommend_indices(user, k, excluded, **kwargs)
                        relevant = set(torch.where(evaluation.relevant[row])[0].tolist())
                        totals.update(ranking_metrics(ranked, relevant, k))
                    for metric, total in totals.items():
                        self.assertAlmostEqual(reports[policy]["metrics"][metric], total / 2, places=10)
                model.train()

    def test_grouped_scores_match_forward(self):
        users = torch.tensor([0, 1])
        candidates = torch.tensor([[1, 2, 4], [0, 3, 5]])
        histories = torch.tensor([[0., 1.], [1., 0.]])
        for kind in ("nn", "feature_nn"):
            model = self.model(kind).eval()
            scores = score_candidates(model, users, candidates, histories, use_history=kind == "feature_nn")
            for column in range(3):
                args = (histories,) if kind == "feature_nn" else ()
                torch.testing.assert_close(scores[:, column], model(users, candidates[:, column], *args))

    def test_rejects_changing_heldout_user_history(self):
        queries = {"user_indices": torch.tensor([0, 0]), "item_indices": torch.tensor([4, 5]),
                   "history_text_features": torch.tensor([[1., 0], [0., 1.]])}
        with self.assertRaisesRegex(ValueError, "frozen history"):
            RetrievalEvaluation(queries, self.training.history, 6)

    def test_training_saves_selected_checkpoint_and_complete_history(self):
        validation = RetrievalEvaluation(self.data.loaders["validation"].dataset.tensors, self.training.history, 6)
        test = RetrievalEvaluation(self.data.loaders["test"].dataset.tensors, self.training.history, 6)
        config = {**feature_two_tower_nn.TRAINING_CONFIG, "epochs": 2, "ranking_k": 2}
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            backend = cf.MODEL_BACKENDS["feature_two_tower"]
            with patch.dict(backend.training_config, config):
                result = cf.train_model(
                    self.training.positive_loader, 2, 6, output=output, model_type="feature_nn",
                    validation_loader=self.data.loaders["validation"], test_loader=self.data.loaders["test"],
                    retrieval_data=self.training, data_metadata={})
            saved = torch.load(output / "feature_two_tower_model.pth", weights_only=True)
            model = model_from_state(saved["state_dict"])
            actual = evaluate_retrieval(model, validation, use_history=True, k=2)
            self.assertEqual(len(saved["training"]["history"]), 2)
            self.assertEqual(result.validation_results["trained_items"]["metrics"], actual["trained_items"]["metrics"])
            self.assertEqual(saved["training"]["best_epoch"], result.training_metadata["best_epoch"])

    def test_cli_routes_feature_training_and_matched_comparison(self):
        cases = (("v3", [], ("feature_nn",)), ("feature_nn", ["--compare-nn"], ("nn", "feature_nn")),
                 ("nn", [], ("nn",)))
        for model, flags, expected in cases:
            args = ["train_cf", "--model", model, "--feature-dir", "features", "--output", "experiment", *flags]
            with self.subTest(model=model, flags=flags), patch("sys.argv", args), \
                    patch.object(cf, "run_feature_experiment") as run, patch.object(cf, "load_cf_data") as legacy:
                cf.main()
                run.assert_called_once_with(Path("features"), Path("experiment"), expected)
                legacy.assert_not_called()

    def test_cli_rejects_incompatible_feature_options_before_loading(self):
        cases = (
            ["--model", "v3"],
            ["--model", "nn", "--compare-nn"],
            ["--model", "mf", "--feature-dir", "features"],
            ["--model", "v3", "--feature-dir", "features", "--grid_search"],
            ["--model", "v3", "--feature-dir", "features", "--prepare_split_only"],
            ["--model", "v3", "--feature-dir", "features", "--input_items", "other.jsonl"],
        )
        for flags in cases:
            with self.subTest(flags=flags), patch("sys.argv", ["train_cf", *flags]), \
                    patch.object(cf, "load_cf_data") as legacy, patch.object(cf, "load_feature_data") as features, \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                cf.main()
            self.assertEqual(error.exception.code, 2)
            legacy.assert_not_called()
            features.assert_not_called()

    def test_cli_runs_both_feature_models_through_the_shared_trainer(self):
        backends = {}
        for name in ("two_tower_nn", "feature_two_tower"):
            backend = cf.MODEL_BACKENDS[name]
            config = {**backend.training_config, "epochs": 1, "ranking_k": 2}
            backends[name] = replace(backend, training_config=config, batch_size=2)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = root / "features"
            features.mkdir()
            output = root / "experiment"
            args = ["train_cf", "--model", "v3", "--compare-nn", "--feature-dir", str(features), "--output", str(output)]
            with patch.dict(cf.MODEL_BACKENDS, backends), patch.object(cf, "load_feature_data", return_value=self.data), \
                    patch.object(cf, "train_model", wraps=cf.train_model) as train, patch("sys.argv", args), \
                    redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                cf.main()
            report = json.loads((output / "comparison.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(set(report["models"]), {"nn", "feature_nn"})
            self.assertEqual(train.call_count, 2)
            for name in report["models"]:
                self.assertTrue((output / name / "validation_results.json").is_file())
                self.assertTrue((output / name / "test_results.json").is_file())
                saved = torch.load(report["models"][name]["checkpoint"], weights_only=True, map_location="cpu")
                self.assertEqual(saved["training"]["best_epoch"], 1)


if __name__ == "__main__":
    unittest.main()
