from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

from src.data.loader import FeatureDataset
from src.training import feature_two_tower_nn
from src.training.matrix_factorisation import model_from_state
from src.training.metrics import RetrievalEvaluation, evaluate_retrieval, ranking_metrics
from src.training.retrieval_batches import RetrievalTrainingData
from src.training.train_retrieval import create_model, score_candidates, train_retriever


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
        self.training = RetrievalTrainingData(self.data)

    def model(self, kind):
        config = {**feature_two_tower_nn.TRAINING_CONFIG, "k_factor": 3, "hidden_dim": 5, "id_dropout": 0}
        return create_model(self.data, kind, config)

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
            with patch.object(feature_two_tower_nn, "TRAINING_CONFIG", config), patch.object(feature_two_tower_nn, "BATCH_SIZE", 2):
                result = train_retriever(self.data, self.training, validation, test, output, "feature_nn", {})
            saved = torch.load(output / "feature_two_tower_model.pth", weights_only=True)
            model = model_from_state(saved["state_dict"])
            actual = evaluate_retrieval(model, validation, use_history=True, k=2)
            self.assertEqual(len(saved["training"]["history"]), 2)
            self.assertEqual(result["validation"]["trained_items"]["metrics"], actual["trained_items"]["metrics"])
            self.assertEqual(saved["training"]["best_epoch"], result["best_epoch"])


if __name__ == "__main__":
    unittest.main()
