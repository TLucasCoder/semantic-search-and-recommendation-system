from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluation.evalaute_cf import evaluate
from src.model.cf_inference import CFRecommender
from src.training.train_cf import (
    MatrixFactorisationTrainer, _recommendation_metrics, evaluate_metrics,
    evaluate_rmse, grid_search, save_model, train_model,
)


def make_loader(rows):
    users, items, ratings = zip(*rows)
    return DataLoader(TensorDataset(torch.tensor(users), torch.tensor(items),
                                   torch.tensor(ratings, dtype=torch.float32)), batch_size=2)


class CFTrainingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.train = make_loader([(0, 0, 5), (1, 1, 4), (1, 2, 3)])
        self.validation = make_loader([(0, 1, 4), (2, 1, 5)])
        self.users = self.root / "users.jsonl"
        self.items = self.root / "items.jsonl"
        self.users.write_text("".join(json.dumps({"user_id": f"u{i}", "user_index": i}) + "\n"
                                      for i in range(3)), encoding="utf-8")
        self.items.write_text("".join(json.dumps({"parent_asin": f"p{i}", "item_index": i}) + "\n"
                                      for i in range(4)), encoding="utf-8")
        for context in (redirect_stdout(StringIO()), redirect_stderr(StringIO()),
                        patch("torch.cuda.is_available", return_value=False)):
            context.__enter__()
            self.addCleanup(context.__exit__, None, None, None)

    def test_each_validation_evaluates_ranking_but_lowest_rmse_selects_saved_weights(self):
        states, writes = [], []

        def validation_metrics(model, loader, **kwargs):
            self.assertIs(loader, self.validation)
            self.assertIs(kwargs["train_loader"], self.train)
            self.assertEqual(kwargs["ranking_k"], 2)
            self.assertEqual(kwargs["relevance_threshold"], 3.5)
            result = evaluate_metrics(model, loader, **kwargs)
            states.append({key: value.clone() for key, value in model.state_dict().items()})
            # Ranking improves at epoch 3, while RMSE is best at epoch 2.
            result["rmse"] = (0.9, 0.7, 0.8)[len(states) - 1]
            result["recommendations"]["metrics"]["ndcg@2"] = len(states) / 10
            return result

        def record_save(model, output, metadata):
            writes.append(model.training_metadata["best_epoch"])
            save_model(model, output, metadata)

        with patch("src.training.train_cf.evaluate_metrics", side_effect=validation_metrics), \
                patch("src.training.train_cf._recommendation_metrics", wraps=_recommendation_metrics) as ranking, \
                patch("src.evaluation.evalaute_cf.evaluate", side_effect=AssertionError("Offline evaluation must not run")), \
                patch("src.training.train_cf.save_model", side_effect=record_save):
            model = train_model(self.train, 3, 4, k_factor=2, epochs=3, lr=0.02,
                                validation_loader=self.validation, weight_decay=0.001,
                                seed=7, ranking_k=2, relevance_threshold=3.5, output=self.root)

        self.assertEqual(ranking.call_count, 3)
        self.assertEqual(writes, [1, 2, 2])
        saved = torch.load(self.root / "matrix_factorization_model.pth", weights_only=True)
        metadata = json.loads((self.root / "matrix_factorization_model.json").read_text(encoding="utf-8"))
        for key in model.state_dict():
            self.assertTrue(torch.equal(model.state_dict()[key], states[1][key]))
            self.assertTrue(torch.equal(saved["state_dict"][key], states[1][key]))
        self.assertTrue(any(not torch.equal(states[1][key], states[2][key]) for key in states[1]))
        self.assertEqual(saved["training"], {key: value for key, value in metadata.items() if key != "data"})
        self.assertEqual(metadata["best_epoch"], 2)
        self.assertEqual(metadata["best_validation_rmse"], 0.7)
        self.assertEqual(metadata["selection_metric"], "validation_rmse")
        for key, value in {"epochs": 3, "lr": 0.02, "weight_decay": 0.001, "k_factor": 2,
                           "seed": 7, "batch_size": 2, "ranking_k": 2, "relevance_threshold": 3.5}.items():
            self.assertEqual(metadata[key], value)
        self.assertEqual(len(metadata["history"]), 3)
        self.assertEqual(metadata["history"][2]["validation_recommendations"]["metrics"]["ndcg@2"], 0.3)

    def test_live_validation_ranking_matches_saved_inference_and_keeps_targets_eligible(self):
        model = train_model(self.train, 3, 4, k_factor=2, epochs=2,
                            validation_loader=self.validation, ranking_k=3, output=self.root)
        recommender = CFRecommender(self.root / "matrix_factorization_model.pth", self.users, self.items)
        live = evaluate_metrics(model, self.validation, train_loader=self.train,
                                ranking_k=3, relevance_threshold=4)["recommendations"]
        saved = evaluate(recommender, self.train, (), self.validation, 3, 4)
        self.assertEqual(live, {key: value for key, value in saved.items()
                                if key not in ("protocol", "diagnostics")})
        self.assertEqual(live["users"], 2)
        self.assertEqual(live["coverage"]["recommendable_relevant_fraction"], 1)
        self.assertEqual(live["metrics"]["recall@3"], 1)
        self.assertEqual(live["cold_users"]["users"], 1)
        self.assertEqual(saved["diagnostics"]["test_interactions_already_in_history"], 0)
        self.assertEqual(len(model.training_metadata["history"]), 2)

    def test_rating_and_ranking_validation_disable_gradients_and_restore_model_mode(self):
        model = MatrixFactorisationTrainer(3, 4, k_factor=2, global_mean=4)
        model.seen_users[:2] = True
        model.seen_items[:3] = True
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        original = {key: value.clone() for key, value in model.state_dict().items()}
        observed = []

        def observe_forward(module, inputs):
            observed.append(("ratings", module.training, torch.is_grad_enabled()))

        def observe_ranking(*args):
            observed.append(("ranking", args[0].training, torch.is_grad_enabled()))
            return _recommendation_metrics(*args)

        hook = model.register_forward_pre_hook(observe_forward)
        self.addCleanup(hook.remove)
        for training in (True, False):
            model.train(training)
            with patch("src.training.train_cf._recommendation_metrics", side_effect=observe_ranking):
                result = evaluate_metrics(model, self.validation, train_loader=self.train, ranking_k=3)
            self.assertEqual(model.training, training)
            self.assertTrue(torch.is_grad_enabled())
            self.assertIn("rmse", result)
            self.assertIn("recommendations", result)
        self.assertTrue(any(name == "ratings" for name, _, _ in observed))
        self.assertTrue(any(name == "ranking" for name, _, _ in observed))
        self.assertTrue(all(not training and not gradients for _, training, gradients in observed))
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]))
        for parameter in model.parameters():
            self.assertTrue(torch.equal(parameter.grad, torch.ones_like(parameter)))

    def test_validation_failure_restores_training_mode_and_gradients(self):
        model = MatrixFactorisationTrainer(3, 4)
        model.train()
        with patch("src.training.train_cf._recommendation_metrics", side_effect=RuntimeError("ranking failed")), \
                self.assertRaisesRegex(RuntimeError, "ranking failed"):
            evaluate_metrics(model, self.validation, train_loader=self.train)
        self.assertTrue(model.training)
        self.assertTrue(torch.is_grad_enabled())

    def test_original_rating_only_validation_does_not_run_recommendation_metrics(self):
        model = MatrixFactorisationTrainer(3, 4)
        with patch("src.training.train_cf._recommendation_metrics", side_effect=AssertionError("Rating-only call")):
            metrics = evaluate_metrics(model, self.validation, report_groups=True)
            self.assertEqual(evaluate_rmse(model, self.validation), metrics["rmse"])
        self.assertNotIn("recommendations", metrics)
        self.assertIn("warm", metrics)
        self.assertIn("cold", metrics)

    def test_validation_without_liked_targets_still_saves_rmse_and_json(self):
        validation = make_loader([(0, 1, 1), (2, 1, 2)])
        model = train_model(self.train, 3, 4, epochs=1, validation_loader=validation, output=self.root)
        metadata = json.loads((self.root / "matrix_factorization_model.json").read_text(encoding="utf-8"))
        ranking = metadata["history"][0]["validation_recommendations"]
        self.assertEqual(ranking["users"], 0)
        self.assertIsNone(ranking["metrics"])
        self.assertEqual(metadata["best_epoch"], 1)
        self.assertFalse(model.training)
        json.dumps(metadata, allow_nan=False)

    def test_grid_search_saves_the_overall_best_model_and_matching_hyperparameters(self):
        best = grid_search(self.train, 3, 4, k_factors=(1, 2), epochs=2, lr=(0.01,),
                           validation_loader=self.validation, output=self.root, seed=7,
                           weight_decays=(0.0,), ranking_k=3)
        metadata = json.loads((self.root / "matrix_factorization_model.json").read_text(encoding="utf-8"))
        results = json.loads((self.root / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(results), 2)
        self.assertEqual((metadata["k_factor"], metadata["epochs"], metadata["lr"], metadata["weight_decay"]), best)
        self.assertEqual(metadata["best_validation_rmse"], results[0]["validation_rmse"])
        self.assertEqual(metadata["best_epoch"], results[0]["best_epoch"])
        recommender = CFRecommender(self.root / "matrix_factorization_model.pth", self.users, self.items)
        self.assertAlmostEqual(evaluate_rmse(recommender.model, self.validation), metadata["best_validation_rmse"])


if __name__ == "__main__":
    unittest.main()
