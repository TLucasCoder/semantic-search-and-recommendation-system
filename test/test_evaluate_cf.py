import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from src.evaluation.evalaute_cf import (
    evaluate, evaluate_thresholds, ranking_metrics, saving_result,
)


class Column(list):
    """Small tensor-like column; metric tests do not require PyTorch."""

    def tolist(self):
        return list(self)


def loader(rows):
    return [tuple(Column(values) for values in zip(*rows))] if rows else []


class Recommender:
    def __init__(self):
        self.users = {user: index for index, user in enumerate(("u", "v", "cold", "s", "seed"))}
        self.item_ids = dict(enumerate("ABCDEFG"))
        self.model = SimpleNamespace(
            seen_users=Column([True, True, False, True, True]),
            seen_items=Column([True, True, True, True, True, False, True]),
        )
        self.calls = []

    def recommend(self, user_id, k=10, exclude_items=()):
        self.calls.append((user_id, set(exclude_items)))
        order = "EBDACG" if user_id == "cold" else "ABCDEG"
        return [{"parent_asin": item} for item in order if item not in exclude_items][:k]


class CFEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.recommender = Recommender()
        self.train = loader([
            (0, 0, 1), (1, 1, 4), (1, 2, 5),
            (3, 0, 5), (3, 1, 5), (3, 2, 5), (3, 3, 5), (3, 4, 5),
            (4, 6, 4),
        ])
        self.validation = loader([(0, 1, 2), (2, 4, 2)])
        self.test = loader([
            (0, 2, 3), (0, 3, 4), (0, 5, 5), (0, 0, 5), (0, 1, 5),
            (1, 0, 5), (1, 5, 4), (2, 1, 4), (2, 3, 3), (3, 6, 5),
        ])

    def report(self, thresholds=(3, 4, 5), k=2):
        return evaluate_thresholds(self.recommender, self.train, self.validation,
                                   self.test, k, thresholds)

    def test_binary_metrics_short_list_and_missing_target(self):
        metrics = ranking_metrics(["miss", "hit"], {"hit", "cold_target"}, k=3)
        self.assertAlmostEqual(metrics["ndcg@3"], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
        self.assertEqual(metrics["recall@3"], 0.5)
        self.assertEqual(metrics["precision@3"], 1 / 3)
        self.assertEqual(metrics["hit_rate@3"], 1)

    def test_threshold_comparison_ranks_once_and_reports_different_cohorts(self):
        report = self.report()
        self.assertEqual(len(self.recommender.calls), 4)
        results = report["thresholds"]
        self.assertEqual([results[t]["users"] for t in ("3", "4", "5")], [4, 4, 3])
        self.assertAlmostEqual(results["4"]["metrics"]["recall@2"], 0.75)
        self.assertAlmostEqual(results["5"]["metrics"]["recall@2"], 2 / 3)
        self.assertEqual(results["5"]["cold_users"]["users"], 0)
        self.assertIsNone(results["5"]["cold_users"]["metrics"])

    def test_history_excludes_train_and_validation_but_never_test_targets(self):
        report = self.report()
        excluded = dict(self.recommender.calls)
        self.assertEqual(excluded["u"], {"A", "B"})  # Includes low ratings.
        self.assertEqual(excluded["cold"], {"E"})   # Validation-only user is cold.
        self.assertNotIn("C", excluded["u"])
        self.assertNotIn("D", excluded["u"])
        diagnostics = report["diagnostics"]
        self.assertEqual(diagnostics["test_interactions_already_in_history"], 2)
        self.assertEqual(diagnostics["test_rating_histogram"], {"3": 2, "4": 3, "5": 5})
        self.assertEqual(diagnostics["unseen_test_rating_histogram"], {"3": 2, "4": 3, "5": 3})

    def test_warm_item_diagnostic_preserves_full_metrics_and_measures_coverage(self):
        result = self.report()["thresholds"]["4"]
        self.assertAlmostEqual(result["warm_users"]["metrics"]["recall@2"], 2 / 3)
        warm = result["warm_users_warm_items"]
        self.assertEqual(warm["users"], 3)
        self.assertEqual(warm["metrics"]["recall@2"], 1)
        self.assertEqual(warm["coverage"]["recommendable_relevant_fraction"], 1)
        self.assertEqual(result["coverage"]["relevant_items"], 6)
        self.assertEqual(result["coverage"]["recommendable_relevant_items"], 4)
        self.assertAlmostEqual(result["coverage"]["recommendable_relevant_fraction"], 2 / 3)
        self.assertEqual(result["coverage"]["catalogue_recall_ceiling@2"], 0.75)

    def test_history_buckets_use_training_only_and_match_both_rankers(self):
        report = self.report()
        result = report["thresholds"]["4"]
        self.assertEqual(report["diagnostics"]["test_users_by_training_history"],
                         {"0": 1, "1": 1, "2-4": 1, "5+": 1})
        for bucket in ("0", "1", "2-4", "5+"):
            self.assertEqual(result["by_training_history"][bucket]["users"], 1)
            self.assertEqual(result["popularity"]["by_training_history"][bucket]["users"], 1)
        # Validation E would outrank D if its interaction were counted.
        self.assertEqual(result["popularity"]["by_training_history"]["1"]["metrics"]["recall@2"], 0.5)
        self.assertEqual(result["cold_users"]["metrics"]["ndcg@2"], 1)
        self.assertAlmostEqual(result["popularity"]["cold_users"]["metrics"]["ndcg@2"],
                               1 / math.log2(3))

    def test_single_threshold_preserves_metrics_and_keys(self):
        single = evaluate(self.recommender, self.train, self.validation, self.test, 2, 4)
        compared = self.report()["thresholds"]["4"]
        for key in ("metrics", "users", "warm_users", "popularity", "coverage"):
            self.assertEqual(single[key], compared[key])

    def test_no_relevant_users_is_explicit_and_json_safe(self):
        self.test = loader([(0, 2, 2)])
        result = self.report((4, 5))
        self.assertEqual(self.recommender.calls, [])
        for threshold in ("4", "5"):
            self.assertEqual(result["thresholds"][threshold]["users"], 0)
            self.assertIsNone(result["thresholds"][threshold]["metrics"])
            self.assertIsNone(result["thresholds"][threshold]["coverage"]["catalogue_recall_ceiling@2"])
        json.dumps(result, allow_nan=False)

    def test_recall_ceiling_accounts_for_k_and_short_candidate_lists(self):
        self.test = loader([(0, 2, 4), (0, 3, 5), (0, 4, 4), (0, 5, 5)])
        result = self.report((4,), k=1)["thresholds"]["4"]
        self.assertEqual(result["coverage"]["recommendable_relevant_fraction"], 0.75)
        self.assertEqual(result["coverage"]["catalogue_recall_ceiling@1"], 0.25)
        self.assertEqual(result["warm_users_warm_items"]["coverage"]["catalogue_recall_ceiling@1"], 1 / 3)

    def test_invalid_thresholds_and_k(self):
        for thresholds in ((), (float("nan"),), (float("inf"),), (0,), (6,)):
            with self.subTest(thresholds=thresholds), self.assertRaises(ValueError):
                self.report(thresholds)
        for k in (0, -1, 1.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.report(k=k)

    def test_duplicate_targets_do_not_inflate_recall(self):
        self.test = loader([(0, 2, 3), (0, 2, 5), (0, 2, 4)])
        result = self.report()["thresholds"]["5"]
        self.assertEqual(result["coverage"]["relevant_items"], 1)
        self.assertEqual(result["metrics"]["recall@2"], 1)

    def test_report_can_be_saved_to_separate_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "cf.json"
            saving_result({"users": 0, "metrics": None}, indent=2, output_path=path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                             {"users": 0, "metrics": None})


if __name__ == "__main__":
    unittest.main()
