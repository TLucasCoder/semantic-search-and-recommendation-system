from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import shutil
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.loader import FeatureDataset, PROJECT_ROOT
from src.data.reranker_features import (
    CandidateCache, FrozenFeatureExtractor, build_candidate_cache, causal_context,
    feature_fingerprints, load_frozen_retrieval, sample_candidate_negatives,
)
from src.data.user_history import InteractionEvent, build_user_text_profiles
from src.evaluation.evaluate_reranker import build_evaluation_cache, evaluate_cached
from src.model_inference.v3_inference import V3Recommender
from src.training.models.feature_two_tower_nn import FeatureTwoTowerModel
from src.training.models.reranker_mlp import RerankerMLP, TRAINING_CONFIG
from src.training.train_cf import bpr_loss
from src.training.train_reranker import run_experiment, train_model


def fixture():
    text = torch.tensor([[1., 0], [0, 1], [.5, .5], [.8, .2], [.2, .8], [.6, .4], [.3, .7], [.9, .1]])
    partitions = {
        "retrieval_train": [(0, 0, 1), (1, 1, 2), (0, 2, 3), (1, 3, 3)],
        "reranker_train": [(0, 4, 4), (1, 5, 4), (0, 6, 5)],
        "validation": [(0, 7, 6), (1, 4, 6)],
        "test": [(0, 5, 7), (1, 6, 7)],
    }
    events = {name: [InteractionEvent(*event) for event in rows] for name, rows in partitions.items()}
    loaders = {}
    for name, rows in partitions.items():
        history = events["retrieval_train"] if name == "retrieval_train" else events["retrieval_train"] + events["reranker_train"]
        profiles = build_user_text_profiles(history, events[name], text.numpy())
        q = {"user_indices": torch.tensor([r[0] for r in rows]), "item_indices": torch.tensor([r[1] for r in rows]),
             "timestamps": torch.tensor([r[2] for r in rows]), "history_counts": torch.from_numpy(profiles.history_counts),
             "history_text_features": torch.from_numpy(profiles.text_features)}
        loaders[name] = DataLoader(FeatureDataset(q), batch_size=2)
    return SimpleNamespace(
        manifest={"schema_version": 1, "interaction_type": "implicit", "positive_label": 1,
                  "num_users": 2, "num_items": 8, "text_dim": 2, "category_shape": [8, 1],
                  "category_vocabulary_size": 2,
                  "partitions": {name: {"examples": len(rows)} for name, rows in partitions.items()}},
        loaders=loaders, item_text_features=text, item_categories=torch.ones(8, 1, dtype=torch.long),
        item_category_mask=torch.ones(8, 1, dtype=torch.bool), trained_user_mask=torch.ones(2, dtype=torch.bool),
        trained_item_mask=torch.tensor([True] * 4 + [False] * 4), parent_asins=tuple(f"p{i}" for i in range(8)),
    )


def retrieval_model(data):
    return FeatureTwoTowerModel(2, 8, item_text_features=data.item_text_features,
                                item_categories=data.item_categories, item_category_mask=data.item_category_mask,
                                num_categories=2, trained_user_mask=data.trained_user_mask,
                                trained_item_mask=data.trained_item_mask, id_dropout=.8)


class RerankerTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        self.data = fixture()
        self.retrieval = retrieval_model(self.data)
        self.extractor = FrozenFeatureExtractor(self.retrieval)

    def train_cache(self, candidate_k=8):
        return build_candidate_cache(self.extractor, self.data,
                                     self.data.loaders["reranker_train"].dataset.tensors,
                                     candidate_k=candidate_k, training=True, batch_size=2)

    def test_architecture_dimensions_and_raw_output(self):
        model = RerankerMLP()
        linears = [m for m in model.mlp if isinstance(m, torch.nn.Linear)]
        self.assertEqual([(m.in_features, m.out_features) for m in linears], [(67, 64), (64, 32), (32, 1)])
        self.assertEqual(sum(isinstance(m, torch.nn.ReLU) for m in model.mlp), 2)
        with torch.no_grad():
            linears[-1].weight.zero_()
            linears[-1].bias.fill_(-2)
        torch.testing.assert_close(model(torch.zeros(2, 3, 67)), torch.full((2, 3), -2.))
        with self.assertRaisesRegex(ValueError, "67"):
            model(torch.zeros(2, 66))

    def test_features_use_tower_outputs_bias_logits_and_text_cosine(self):
        with torch.no_grad():
            self.retrieval.global_mean.fill_(.7)
            self.retrieval.user_bias.weight.copy_(torch.tensor([[.2], [-.3]]))
            self.retrieval.item_bias.weight.copy_(torch.arange(8).float()[:, None] / 10)
        cache = self.train_cache()
        q = self.data.loaders["reranker_train"].dataset.tensors
        features = cache.positive_features
        self.assertEqual(features.shape, (3, 67))
        torch.testing.assert_close(features[:, :32], self.retrieval.encode_user(q["user_indices"], q["history_text_features"]))
        torch.testing.assert_close(features[:, 32:64], self.retrieval.encode_item(q["item_indices"]))
        torch.testing.assert_close(features[:, 64], self.retrieval(q["user_indices"], q["item_indices"], q["history_text_features"]))
        expected = torch.nn.functional.cosine_similarity(q["history_text_features"], self.data.item_text_features[q["item_indices"]])
        torch.testing.assert_close(features[:, 65], expected)
        self.assertTrue(((features[:, 66] >= 0) & (features[:, 66] <= 1)).all())
        self.assertEqual(cache.features(torch.tensor([0, 1])).shape, (2, 8, 67))

    def test_bpr_changes_only_mlp_and_retrieval_stays_deterministic(self):
        before = deepcopy(self.retrieval.state_dict())
        cache = self.train_cache()
        rows, columns = sample_candidate_negatives(cache, 4, .2, torch.Generator().manual_seed(2))
        model = RerankerMLP()
        mlp_before = deepcopy(model.state_dict())
        optimizer = torch.optim.Adam(model.parameters(), lr=.01)
        loss = bpr_loss(model(cache.positive_features[rows])[:, None], model(cache.features(rows, columns)))
        loss.backward()
        optimizer.step()
        self.assertFalse(self.retrieval.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.retrieval.parameters()))
        self.assertFalse(cache.positive_features.requires_grad)
        for name, tensor in self.retrieval.state_dict().items():
            torch.testing.assert_close(tensor, before[name], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(t, mlp_before[n]) for n, t in model.state_dict().items()))
        again = self.train_cache()
        torch.testing.assert_close(cache.positive_features, again.positive_features, rtol=0, atol=0)

    def test_causal_history_popularity_and_exclusions_ignore_ties_and_future(self):
        cache = self.train_cache()
        q = self.data.loaders["reranker_train"].dataset.tensors
        _, history = causal_context(self.data, q)
        torch.testing.assert_close(history[0], self.data.item_text_features[[0, 2]].mean(dim=0))
        # Both events at t=4 have zero popularity before their target event.
        torch.testing.assert_close(cache.positive_features[:2, 66], torch.zeros(2))
        for row, prior in ((0, {0, 2}), (1, {1, 3}), (2, {0, 2, 4})):
            pool = set(cache.candidates[row].tolist()) - {-1}
            self.assertFalse(pool & prior)
        self.assertIn(4, cache.candidates[0].tolist())
        for row, item, expected in ((0, 5, 0.), (0, 1, 1.), (2, 5, 1.)):
            column = torch.where(cache.candidates[row] == item)[0].item()
            self.assertEqual(cache.scalars[row, column, 2].item(), expected)
        # Corrupt precomputed history: the builder must refuse it.
        bad = {**q, "history_text_features": q["history_text_features"].clone()}
        bad["history_text_features"][0] = self.data.item_text_features[4]
        with self.assertRaisesRegex(ValueError, "strictly preceding"):
            causal_context(self.data, bad)

    def test_negative_sampling_excludes_all_known_positives_and_is_reproducible(self):
        cache = self.train_cache()
        a = sample_candidate_negatives(cache, 20, .2, torch.Generator().manual_seed(10))
        b = sample_candidate_negatives(cache, 20, .2, torch.Generator().manual_seed(10))
        torch.testing.assert_close(a[1], b[1])
        known = {0: {0, 2, 4, 6, 7, 5}, 1: {1, 3, 5, 4, 6}}
        users = self.data.loaders["reranker_train"].dataset.tensors["user_indices"]
        for row, columns in zip(a[0].tolist(), a[1]):
            self.assertFalse(set(cache.candidates[row, columns].tolist()) & known[users[row].item()])

    def test_negative_sampler_handles_zero_popularity_and_no_eligible_items(self):
        cache = CandidateCache(torch.zeros(2, 32), torch.zeros(3, 32), torch.tensor([[0, 1], [1, 2]]),
                               torch.zeros(2, 2, 3), negative_mask=torch.tensor([[False, True], [False, False]]))
        active, columns = sample_candidate_negatives(cache, 10, 1., torch.Generator().manual_seed(3))
        self.assertEqual(active.tolist(), [0])
        self.assertEqual(columns.tolist(), [[1] * 10])
        cache.negative_mask.zero_()
        with self.assertRaisesRegex(ValueError, "No retrieved candidates"):
            sample_candidate_negatives(cache, 4, .2, torch.Generator())

    def test_top_candidates_match_native_retrieval_and_zero_history_is_finite(self):
        users = torch.tensor([0])
        history = torch.zeros(1, 2)
        popularity = torch.zeros(1, 8)
        for policy in ("catalogue", "trained_items"):
            excluded = {0, 2}
            if policy == "trained_items":
                excluded |= {4, 5, 6, 7}
            _, candidates, scalars, _, _ = self.extractor.retrieve(
                users, history, popularity, [{0, 2}], candidate_k=200, policy=policy)
            expected, _ = self.retrieval.recommend_indices(0, 200, excluded, history_text_features=history)
            self.assertEqual([i for i in candidates[0].tolist() if i >= 0], expected)
            self.assertTrue(torch.isfinite(scalars).all())
            self.assertTrue((scalars[..., 1] == 0).all())

    def test_short_empty_pools_and_retrieval_misses_count_in_metrics(self):
        cache = CandidateCache(torch.zeros(2, 32), torch.zeros(4, 32),
                               torch.tensor([[0, 1, -1], [-1, -1, -1]]), torch.zeros(2, 3, 3))
        relevant = torch.tensor([[True, False, True, False], [False, False, False, True]])
        model = RerankerMLP()
        for parameter in model.parameters():
            parameter.data.zero_()
        report = evaluate_cached(model, cache, relevant, k=2, candidate_k=3)
        for name in ("retrieval_only", "retrieval_plus_reranking"):
            self.assertEqual(report[name]["recall@2"], .25)
            self.assertEqual(report[name]["precision@2"], .25)
            self.assertEqual(report[name]["hit_rate@2"], .5)
            self.assertAlmostEqual(report[name]["ndcg@2"], .5 / (1 + 1 / np.log2(3)))
        self.assertEqual(report["retrieval_recall_upper_bound"]["recall@3"], .25)

    def test_reranking_changes_order_within_exact_same_pool(self):
        cache = CandidateCache(torch.zeros(1, 32), torch.zeros(3, 32), torch.tensor([[0, 1]]),
                               torch.tensor([[[2., 0, 0], [1., 0, 0]]]))
        model = RerankerMLP()
        for p in model.parameters():
            p.data.zero_()
        model.mlp[0].weight.data[0, 64] = 1
        model.mlp[2].weight.data[0, 0] = 1
        model.mlp[4].weight.data[0, 0] = -1
        report = evaluate_cached(model, cache, torch.tensor([[False, True, False]]), k=1, candidate_k=2)
        self.assertEqual(report["retrieval_only"]["recall@1"], 0)
        self.assertEqual(report["retrieval_plus_reranking"]["recall@1"], 1)
        self.assertEqual(report["retrieval_recall_upper_bound"]["recall@2"], 1)

    def test_checkpoint_selection_uses_validation_ndcg_and_restores_best(self):
        cache = self.train_cache()
        validation, relevant = build_evaluation_cache(self.extractor, self.data, "validation", candidate_k=8)
        config = {**TRAINING_CONFIG, "epochs": 3, "candidate_k": 8, "ranking_k": 2, "batch_size": 2}
        reports = [{"retrieval_plus_reranking": {"ndcg@2": n}} for n in (.3, .7, .4)]
        snapshots = {}
        with patch("src.training.train_reranker.evaluate_cached", side_effect=reports):
            model, result = train_model(cache, validation, relevant, config,
                                        on_best=lambda m, e, n: snapshots.update({e: deepcopy(m.state_dict())}))
        self.assertEqual(result["best_epoch"], 2)
        self.assertEqual(len(result["history"]), 3)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, snapshots[2][name])

    def test_inference_matches_cached_candidate_scores_and_exclusions(self):
        config = {**TRAINING_CONFIG, "candidate_k": 8, "ranking_k": 2}
        model = RerankerMLP()
        pipeline = V3Recommender(self.retrieval, model, torch.ones(8), config=config)
        q = self.data.loaders["validation"].dataset.tensors
        result = pipeline.recommend(0, q["history_text_features"][0], exclude_items={0, 2, 4, 6}, k=2)
        cache, relevant = build_evaluation_cache(self.extractor, self.data, "validation", candidate_k=8)
        # Popularities of all observed training items are one in this fixture.
        scores = model(cache.features(torch.tensor([0])))[0]
        scores[cache.candidates[0] < 0] = -torch.inf
        ranked = torch.argsort(scores, descending=True, stable=True)[:2]
        self.assertEqual([r["item_index"] for r in result], cache.candidates[0, ranked].tolist())

    def test_complete_experiment_saves_reloadable_independent_checkpoint(self):
        # Default mkdir permissions inherit workspace access on restricted Windows runners.
        root = PROJECT_ROOT / "artifacts/workspace" / f"reranker_test_{uuid4().hex}"
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            features = root / "features"
            features.mkdir()
            (features / "manifest.json").write_text(json.dumps(self.data.manifest))
            (features / "item_ids.json").write_text(json.dumps(self.data.parent_asins))
            np.savez(features / "items.npz", text_features=self.data.item_text_features.numpy(),
                     category_ids=self.data.item_categories.numpy(), category_mask=self.data.item_category_mask.numpy())
            for name, loader in self.data.loaders.items():
                np.savez(features / f"{name}.npz", **{n: t.numpy() for n, t in loader.dataset.tensors.items()})
            checkpoint = root / "retrieval.pth"
            torch.save({"state_dict": self.retrieval.state_dict(),
                        "data": {"feature_files": feature_fingerprints(features)}}, checkpoint)
            output = root / "run"
            config = {**TRAINING_CONFIG, "epochs": 2, "candidate_k": 8, "ranking_k": 2, "batch_size": 2}
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                report = run_experiment(features, checkpoint, output, config=config)
            self.assertEqual(report["reserved_training_events"], 3)
            for name in ("config.json", "provenance.json", "history.json", "validation_results.json",
                         "test_results.json", "summary.json", "reranker_mlp.pth", "cache/reranker_train.pt"):
                self.assertTrue((output / name).is_file(), name)
            saved = torch.load(output / "reranker_mlp.pth", weights_only=True)
            self.assertTrue(all(name.startswith("mlp.") for name in saved["state_dict"]))
            pipeline = V3Recommender.from_checkpoints(checkpoint, output / "reranker_mlp.pth", features)
            self.assertEqual(pipeline.config, config)
            loaded_cache = CandidateCache(**torch.load(output / "cache/validation.pt", weights_only=True)["cache"])
            _, relevant = build_evaluation_cache(pipeline.extractor, pipeline.data, "validation", candidate_k=8)
            actual = evaluate_cached(pipeline.reranker, loaded_cache, relevant, k=2, candidate_k=8)
            self.assertEqual(report["validation"], actual)
            (features / "item_ids.json").write_text(json.dumps(list(reversed(self.data.parent_asins))))
            with self.assertRaisesRegex(ValueError, "provenance"):
                V3Recommender.from_checkpoints(checkpoint, output / "reranker_mlp.pth", features)


if __name__ == "__main__":
    unittest.main()
