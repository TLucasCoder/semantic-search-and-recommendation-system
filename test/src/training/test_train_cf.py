from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import product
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
    BiasOnlyTrainer, MatrixFactorisationTrainer, _recommendation_metrics, evaluate_metrics,
    bpr_loss, embedding_probe, evaluate_test, evaluate_without_embeddings, grid_search, save_model,
    train_model, sample_negative_interactions, observed_items_by_user,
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
        self.train = make_loader([(0, 0, 1), (1, 1, 1), (1, 2, 1)])
        self.validation = make_loader([(0, 1, 1), (2, 1, 1)])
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

    def test_bias_only_scores_and_rankings_without_latent_factors(self):
        model = BiasOnlyTrainer(3, 4, global_mean=-1)
        with torch.no_grad():
            model.user_bias.weight[:, 0] = torch.tensor([0.5, -0.5, 2.0])
            model.item_bias.weight[:, 0] = torch.tensor([0.2, 0.8, 0.8, 2.0])
        self.assertEqual(set(dict(model.named_parameters())), {"user_bias.weight", "item_bias.weight"})
        scores = model(torch.tensor([0, 1]), torch.tensor([1, 0]))
        self.assertTrue(torch.allclose(scores, torch.tensor([0.3, -1.3])))
        model.seen_users[:2] = True
        model.seen_items[:3] = True
        for user in (0, 1, 2, None):
            self.assertEqual(model.recommend_indices(user, k=3)[0], [1, 2, 0])
            self.assertEqual(model.recommend_indices(user, k=3, exclude_items=[1])[0], [2, 0])

    def test_embedding_probe_supports_bias_only_and_empty_warm_groups(self):
        bias_stats = embedding_probe(BiasOnlyTrainer(1, 1))
        self.assertEqual(bias_stats, {"item_bias_std": 0.0})
        mf_stats = embedding_probe(MatrixFactorisationTrainer(1, 1, k_factor=2))
        self.assertGreater(mf_stats["user_norm"], 0)
        self.assertGreater(mf_stats["item_norm"], 0)
        self.assertIsNone(mf_stats["warm_user_norm"])
        self.assertIsNone(mf_stats["warm_item_norm"])
        json.dumps({"bias": bias_stats, "mf": mf_stats}, allow_nan=False)

    def test_bias_only_uses_identical_samples_and_has_separate_checkpoint_and_metrics(self):
        samples = []

        def sample(*args, **kwargs):
            loader = sample_negative_interactions(*args, **kwargs)
            samples.append(tuple(t.clone() for t in loader.dataset.tensors))
            return loader

        with patch("src.training.train_cf.sample_negative_interactions", side_effect=sample):
            train_model(self.train, 3, 4, k_factor=2, epochs=2, seed=7,
                        validation_loader=self.validation, output=self.root)
            mf_path = self.root / "matrix_factorization_model.pth"
            mf_bytes = mf_path.read_bytes()
            baseline = train_model(self.train, 3, 4, epochs=2, seed=7, model_type="bias_only",
                                   validation_loader=self.validation, output=self.root)
        for mf_epoch, bias_epoch in zip(samples[:2], samples[2:]):
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(mf_epoch, bias_epoch)))
        self.assertEqual(mf_path.read_bytes(), mf_bytes)
        # A same-user BPR comparison cancels the user bias.
        self.assertTrue(torch.allclose(baseline.user_bias.weight, torch.zeros_like(baseline.user_bias.weight)))
        self.assertTrue(torch.any(baseline.item_bias.weight != 0))
        bias_path = self.root / "bias_only_model.pth"
        restored = CFRecommender(bias_path, self.users, self.items)
        self.assertIsInstance(restored.model, BiasOnlyTrainer)
        self.assertNotIsInstance(restored.model, MatrixFactorisationTrainer)
        self.assertAlmostEqual(restored.predict_score("u0", "p1"),
                               baseline(torch.tensor([0]), torch.tensor([1])).item())
        self.assertEqual(restored.recommend("u0", k=2)[0]["parent_asin"],
                         f"p{baseline.recommend_indices(0, k=2)[0][0]}")
        metadata = json.loads((self.root / "bias_only_model.json").read_text())
        self.assertEqual(metadata["model"], "bias_only")
        self.assertIsNone(metadata["k_factor"])
        self.assertEqual(set(metadata["initial_embeddings"]), {"item_bias_std"})
        for epoch in metadata["history"]:
            self.assertIn("item_bias_std", epoch)
            self.assertNotIn("user_norm", epoch)
            self.assertNotIn("item_norm", epoch)
        selected = next(row for row in metadata["history"] if row["epoch"] == metadata["best_epoch"])
        self.assertEqual(selected["validation_ndcg"], metadata["best_validation_ndcg"])
        report = evaluate_test(mf_path, self.train, self.validation, self.root / "comparison.json", ranking_k=3)
        mf = CFRecommender(mf_path, self.users, self.items).model
        expected = evaluate_without_embeddings(mf, self.validation, report_groups=True,
                                               train_loader=self.train, ranking_k=3)
        for key, value in expected.items():
            self.assertEqual(report["without_embeddings"][key], value)
        self.assertEqual(json.loads((self.root / "comparison.json").read_text()), report)

    def test_without_embeddings_disables_dot_product_for_loss_and_rankings_and_restores_model(self):
        model = MatrixFactorisationTrainer(3, 4, k_factor=2)
        with torch.no_grad():
            model.user_embedding.weight.zero_()
            model.item_embedding.weight.zero_()
            model.user_embedding.weight[0, 0] = 1
            model.item_embedding.weight[0, 0] = 2
            model.item_embedding.weight[2, 0] = -0.5
            model.user_bias.weight.fill_(0.2)
            model.item_bias.weight[:, 0] = torch.tensor([0.0, 0.1, 0.2, 0.3])
        model.seen_users[:2] = True
        model.seen_items[:3] = True
        train = make_loader([(0, 1, 1), (1, 0, 1), (1, 2, 1)])
        heldout = make_loader([(0, 2, 1)])
        before = {key: value.clone() for key, value in model.state_dict().items()}
        for parameter in model.parameters():
            parameter.grad = torch.ones_like(parameter)
        for training in (True, False):
            model.train(training)
            full = evaluate_metrics(model, heldout, train_loader=train, ranking_k=1)
            ablated = evaluate_without_embeddings(model, heldout, train_loader=train, ranking_k=1)
            self.assertNotEqual(full["bce"], ablated["bce"])
            self.assertEqual(full["recommendations"]["metrics"]["recall@1"], 0)
            self.assertEqual(ablated["recommendations"]["metrics"]["recall@1"], 1)
            self.assertEqual(model.recommend_indices(0, 2, [1])[0], [0, 2])
            with patch.object(model, "use_embeddings", False):
                self.assertEqual(model.recommend_indices(0, 2, [1])[0], [2, 0])
                expected = evaluate_metrics(model, heldout, train_loader=train, ranking_k=1)
            self.assertEqual(ablated, expected)
            self.assertTrue(model.use_embeddings)
            self.assertEqual(model.training, training)
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))
        for parameter in model.parameters():
            self.assertTrue(torch.equal(parameter.grad, torch.ones_like(parameter)))
        with patch("src.training.train_cf.evaluate_metrics", side_effect=RuntimeError("evaluation failed")), \
                self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            evaluate_without_embeddings(model, heldout)
        self.assertTrue(model.use_embeddings)

    def test_each_validation_evaluates_ranking_and_highest_ndcg_selects_saved_weights(self):
        states, writes = [], []

        def validation_metrics(model, loader, **kwargs):
            self.assertIs(loader, self.validation)
            self.assertIs(kwargs["train_loader"], self.train)
            self.assertEqual(kwargs["ranking_k"], 2)
            result = evaluate_metrics(model, loader, **kwargs)
            if not model.use_embeddings:
                return result
            states.append({key: value.clone() for key, value in model.state_dict().items()})
            result["recommendations"]["metrics"]["ndcg@2"] = (0.1, 0.7, 0.3)[len(states) - 1]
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
                                seed=7, ranking_k=2, output=self.root)

        self.assertEqual(ranking.call_count, 6)
        self.assertEqual(writes, [1, 2, 2])
        saved = torch.load(self.root / "matrix_factorization_model.pth", weights_only=True)
        metadata = json.loads((self.root / "matrix_factorization_model.json").read_text(encoding="utf-8"))
        for key in model.state_dict():
            self.assertTrue(torch.equal(model.state_dict()[key], states[1][key]))
            self.assertTrue(torch.equal(saved["state_dict"][key], states[1][key]))
        self.assertTrue(any(not torch.equal(states[1][key], states[2][key]) for key in states[1]))
        self.assertEqual(saved["training"], {key: value for key, value in metadata.items() if key != "data"})
        self.assertEqual(metadata["best_epoch"], 2)
        self.assertEqual(metadata["best_validation_ndcg"], 0.7)
        self.assertEqual(metadata["selection_metric"], "validation_ndcg@2")
        for key, value in {"epochs": 3, "lr": 0.02, "weight_decay": 0.001, "k_factor": 2,
                           "seed": 7, "batch_size": 2, "ranking_k": 2, "negative_ratio": 4}.items():
            self.assertEqual(metadata[key], value)
        self.assertEqual(len(metadata["history"]), 3)
        self.assertEqual(metadata["history"][2]["validation_recommendations"]["metrics"]["ndcg@2"], 0.3)
        for row in metadata["history"]:
            self.assertIn("bce", row["validation_without_embeddings"])
            self.assertIn("ndcg@2", row["validation_without_embeddings"]["recommendations"]["metrics"])

    def test_live_validation_ranking_matches_saved_inference_and_keeps_targets_eligible(self):
        model = train_model(self.train, 3, 4, k_factor=2, epochs=2,
                            validation_loader=self.validation, ranking_k=3, output=self.root)
        recommender = CFRecommender(self.root / "matrix_factorization_model.pth", self.users, self.items)
        live = evaluate_metrics(model, self.validation, train_loader=self.train,
                                ranking_k=3)["recommendations"]
        saved = evaluate(recommender, self.train, (), self.validation, 3)
        for key in ("users", "metrics", "k", "interaction_type"):
            self.assertEqual(live[key], saved[key])
        self.assertEqual(live["popularity"]["metrics"], saved["popularity"]["metrics"])
        self.assertEqual(live["users"], 2)
        self.assertEqual(live["coverage"]["recommendable_relevant_fraction"], 1)
        self.assertEqual(live["metrics"]["recall@3"], 1)
        self.assertEqual(live["cold_users"]["users"], 1)
        self.assertEqual(len(model.training_metadata["history"]), 2)

    def test_binary_and_ranking_validation_disable_gradients_and_restore_model_mode(self):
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
            self.assertIn("bce", result)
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

    def test_binary_only_validation_does_not_run_recommendation_metrics(self):
        model = MatrixFactorisationTrainer(3, 4)
        with patch("src.training.train_cf._recommendation_metrics", side_effect=AssertionError("Rating-only call")):
            metrics = evaluate_metrics(model, self.validation, report_groups=True)
            self.assertGreater(metrics["bce"], 0)
        self.assertNotIn("recommendations", metrics)
        self.assertIn("warm", metrics)
        self.assertIn("cold", metrics)

    def test_low_rated_reviews_are_now_observed_purchases(self):
        validation = make_loader([(0, 1, 1), (2, 1, 1)])
        model = train_model(self.train, 3, 4, epochs=1, validation_loader=validation, output=self.root)
        metadata = json.loads((self.root / "matrix_factorization_model.json").read_text(encoding="utf-8"))
        ranking = metadata["history"][0]["validation_recommendations"]
        self.assertEqual(ranking["users"], 2)
        self.assertIsNotNone(ranking["metrics"])
        self.assertEqual(metadata["best_epoch"], 1)
        self.assertFalse(model.training)
        json.dumps(metadata, allow_nan=False)

    def test_grid_search_saves_the_overall_best_model_and_matching_hyperparameters(self):
        best = grid_search(self.train, 3, 4, k_factors=(1, 2), epochs=2, lr=(0.01,),
                           validation_loader=self.validation, output=self.root, seed=7,
                           weight_decays=(0.0,), ranking_k=3, popularity_ratio=0.25)
        metadata = json.loads((self.root / "matrix_factorization_model.json").read_text(encoding="utf-8"))
        results = json.loads((self.root / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(results), 2)
        self.assertEqual(metadata["popularity_ratio"], 0.25)
        self.assertTrue(all(row["popularity_ratio"] == 0.25 for row in results))
        self.assertEqual((metadata["k_factor"], metadata["epochs"], metadata["lr"], metadata["weight_decay"]), best)
        self.assertEqual(metadata["best_validation_ndcg"], results[0]["validation_ndcg"])
        self.assertEqual(metadata["best_epoch"], results[0]["best_epoch"])
        recommender = CFRecommender(self.root / "matrix_factorization_model.pth", self.users, self.items)
        self.assertAlmostEqual(evaluate_metrics(recommender.model, self.validation, train_loader=self.train,
                                                ranking_k=3)["recommendations"]["metrics"]["ndcg@3"],
                               metadata["best_validation_ndcg"])


    def test_hybrid_sampler_exact_ratio_exclusions_reproducibility_and_no_mutation(self):
        original = tuple(t.clone() for t in self.train.dataset.tensors)
        observed = observed_items_by_user(self.train, self.validation)
        generator = torch.Generator().manual_seed(17)
        first = sample_negative_interactions(self.train, 10, observed, generator=generator)
        second = sample_negative_interactions(self.train, 10, observed, generator=generator)
        repeated = sample_negative_interactions(self.train, 10, observed,
                                                generator=torch.Generator().manual_seed(17))
        users, items, labels = first.dataset.tensors
        self.assertEqual((int((labels == 1).sum()), int((labels == 0).sum())), (3, 12))
        for user, item in zip(users[labels == 0].tolist(), items[labels == 0].tolist()):
            self.assertNotIn(item, observed[user])
        for user in (0, 1):
            self.assertEqual(int(((users == user) & (labels == 0)).sum()),
                             4 * int(((users == user) & (labels == 1)).sum()))
        self.assertFalse(torch.equal(first.dataset.tensors[1], second.dataset.tensors[1]))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first.dataset.tensors, repeated.dataset.tensors)))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(original, self.train.dataset.tensors)))

    def test_hybrid_sampler_uniform_fallback_dense_histories_and_validation(self):
        train = make_loader([(0, 0, 1)] * 2500)
        epoch = sample_negative_interactions(train, 5, {0: {0, 2}},
                                             generator=torch.Generator().manual_seed(42))
        negatives = epoch.dataset.tensors[1][2500:]
        counts = torch.bincount(negatives, minlength=5)
        self.assertEqual(counts[[0, 2]].sum().item(), 0)
        self.assertTrue(all(abs(counts[i].item() - 10000 / 3) < 200 for i in (1, 3, 4)))
        dense = sample_negative_interactions(make_loader([(0, 0, 1)]), 3, {0: {0, 1}})
        self.assertEqual(dense.dataset.tensors[1].tolist(), [0, 2, 2, 2, 2])
        with self.assertRaisesRegex(ValueError, "no unobserved items"):
            sample_negative_interactions(self.train, 4, {0: {0, 1, 2, 3}})
        for ratio in (0, -1, True, 1.5):
            with self.subTest(ratio=ratio), self.assertRaises(ValueError):
                sample_negative_interactions(self.train, 4, negative_ratio=ratio)

    def test_hybrid_sampler_mixes_training_popularity_with_uniform_including_odd_totals(self):
        train = make_loader([(0, 0, 1)] * 2501 + [(1, 1, 1)] * 300
                            + [(1, 2, 1)] * 100 + [(2, 4, 1)] * 1000)
        # Item 4 is popular but held out for user 0; item 3 has no purchases.
        observed = observed_items_by_user(train, make_loader([(0, 4, 1)]))
        for ratio, popularity_ratio in product((1, 3, 4), (0, 0.25, 0.5, 0.75, 1)):
            with self.subTest(ratio=ratio, popularity_ratio=popularity_ratio):
                epoch = sample_negative_interactions(
                    train, 5, observed, negative_ratio=ratio, pairwise=True,
                    popularity_ratio=popularity_ratio,
                    generator=torch.Generator().manual_seed(42))
                users, positives, negatives = epoch.dataset.tensors
                selected = users == 0
                self.assertEqual(selected.sum().item(), 2501 * ratio)
                self.assertTrue(torch.all(positives[selected] == 0))
                counts = torch.bincount(negatives[selected], minlength=5)
                self.assertEqual(counts[[0, 4]].sum().item(), 0)
                # Eligible popularity is 3:1:0; uniform is 1:1:1.
                probabilities = {1: popularity_ratio * 0.75 + (1 - popularity_ratio) / 3,
                                 2: popularity_ratio * 0.25 + (1 - popularity_ratio) / 3,
                                 3: (1 - popularity_ratio) / 3}
                if popularity_ratio == 1:
                    self.assertEqual(counts[3].item(), 0)
                for item, probability in probabilities.items():
                    self.assertLess(abs(counts[item].item() - 2501 * ratio * probability), 150)

    def test_popularity_ratio_validation_in_sampling_training_and_grid_search(self):
        for ratio in (-0.1, 1.1, float("nan"), float("inf"), True, "0.5", None):
            for entry_point in (sample_negative_interactions, train_model, grid_search):
                with self.subTest(ratio=ratio, entry_point=entry_point.__name__), \
                        self.assertRaisesRegex(ValueError, "popularity_ratio"):
                    if entry_point is sample_negative_interactions:
                        entry_point(self.train, 4, popularity_ratio=ratio)
                    else:
                        entry_point(self.train, 3, 4, popularity_ratio=ratio)

    def test_training_passes_popularity_ratio_to_sampler_and_records_sampling_mode(self):
        for ratio, mode in ((0, "uniform"), (0.25, "hybrid"), (1, "popularity")):
            with self.subTest(ratio=ratio), \
                    patch("src.training.train_cf.sample_negative_interactions",
                          wraps=sample_negative_interactions) as sampler:
                model = train_model(self.train, 3, 4, epochs=1, popularity_ratio=ratio)
                self.assertEqual(sampler.call_args.kwargs["popularity_ratio"], ratio)
                self.assertEqual(model.training_metadata["popularity_ratio"], ratio)
                self.assertEqual(model.training_metadata["negative_sampling_popularity_fraction"], ratio)
                self.assertEqual(model.training_metadata["negative_sampling"], f"{mode}_with_replacement")

    def test_bpr_loss_prefers_positive_scores_and_is_stable_at_extreme_margins(self):
        positive = torch.tensor([0.0], requires_grad=True)
        negative = torch.tensor([0.0], requires_grad=True)
        loss = bpr_loss(positive, negative)
        self.assertAlmostEqual(loss.item(), 0.69314718)
        loss.backward()
        self.assertLess(positive.grad.item(), 0)
        self.assertGreater(negative.grad.item(), 0)
        good = bpr_loss(torch.tensor([5.0]), torch.tensor([-5.0]))
        bad = bpr_loss(torch.tensor([-5.0]), torch.tensor([5.0]))
        self.assertLess(good.item(), loss.item())
        self.assertGreater(bad.item(), loss.item())
        extreme = bpr_loss(torch.tensor([-1000.0, 1000.0]), torch.tensor([1000.0, -1000.0]))
        self.assertTrue(torch.isfinite(extreme))

    def test_pairwise_sampler_pairs_each_purchase_with_four_hybrid_unobserved_items(self):
        observed = observed_items_by_user(self.train, self.validation)
        binary = sample_negative_interactions(self.train, 10, observed,
                                              generator=torch.Generator().manual_seed(17))
        pairs = sample_negative_interactions(self.train, 10, observed, pairwise=True,
                                             generator=torch.Generator().manual_seed(17))
        users, positives, negatives = pairs.dataset.tensors
        self.assertEqual(len(users), 12)
        self.assertTrue(all(t.dtype == torch.long for t in pairs.dataset.tensors))
        expected = {(0, 0): 4, (1, 1): 4, (1, 2): 4}
        from collections import Counter
        self.assertEqual(Counter(zip(users.tolist(), positives.tolist())), expected)
        for user, negative in zip(users.tolist(), negatives.tolist()):
            self.assertNotIn(negative, observed[user])
        self.assertTrue(torch.equal(negatives, binary.dataset.tensors[1][3:]))

    def test_training_uses_bpr_without_binary_loss_when_validation_is_not_requested(self):
        with patch("src.training.train_cf.bpr_loss", wraps=bpr_loss) as criterion, \
                patch("torch.nn.functional.binary_cross_entropy_with_logits",
                      side_effect=AssertionError("BCE must not be used for training")):
            model = train_model(self.train, 3, 4, epochs=1, seed=7)
        self.assertGreater(criterion.call_count, 0)
        metadata = model.training_metadata
        self.assertEqual(metadata["loss"], "BPR")
        self.assertEqual(metadata["negative_sampling"], "hybrid_with_replacement")
        self.assertEqual(metadata["negative_sampling_popularity_fraction"], 0.5)
        self.assertEqual(metadata["negative_sampling_popularity_source"], "training_positive_counts")
        self.assertNotIn("train_bce", metadata["history"][0])
        self.assertGreater(metadata["history"][0]["train_bpr_loss"], 0)

    def test_training_resamples_each_epoch_excludes_all_splits_and_preserves_seen_masks(self):
        test = make_loader([(0, 2, 1)])
        sampled = []

        def sample(*args, **kwargs):
            epoch = sample_negative_interactions(*args, **kwargs)
            sampled.append(tuple(t.clone() for t in epoch.dataset.tensors))
            return epoch

        with patch("src.training.train_cf.sample_negative_interactions", side_effect=sample):
            model = train_model(self.train, 3, 8, epochs=3, validation_loader=self.validation,
                                test_loader=test, seed=7)
        self.assertEqual(len(sampled), 3)
        self.assertFalse(torch.equal(sampled[0][2], sampled[1][2]))
        for users, positives, negatives in sampled:
            self.assertEqual(len(negatives), 12)
            self.assertEqual(len(positives), 12)
            self.assertFalse(any(user == 0 and item in (0, 1, 2)
                                 for user, item in zip(users, negatives)))
        self.assertEqual(model.seen_users.tolist(), [True, True, False])
        self.assertEqual(model.seen_items.tolist(), [True, True, True, False, False, False, False, False])
        self.assertEqual(model.training_metadata["loss"], "BPR")
        self.assertTrue(model.training_metadata["resample_every_epoch"])
        for epoch in model.training_metadata["history"]:
            self.assertEqual((epoch["positive_examples"], epoch["negative_examples"]), (3, 12))
            self.assertEqual(epoch["training_pairs"], 12)
            self.assertIn("train_bpr_loss", epoch)


if __name__ == "__main__":
    unittest.main()
