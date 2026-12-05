import json
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from src.evaluation.evalaute_cf import (
    evaluate, ranking_metrics, saving_result,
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

        self.train = loader([(u, i, 1) for batch in self.train for u, i, _ in zip(*batch)])
        self.validation = loader([(u, i, 1) for batch in self.validation for u, i, _ in zip(*batch)])
        self.test = loader([(u, i, 1) for batch in self.test for u, i, _ in zip(*batch)])

    def report(self, k=2):
        return evaluate(self.recommender, self.train, self.validation, self.test, k)

    def test_binary_metrics_short_list_and_missing_target(self):
        metrics = ranking_metrics(["miss", "hit"], {"hit", "cold_target"}, k=3)
        self.assertAlmostEqual(metrics["ndcg@3"], (1 / math.log2(3)) / (1 + 1 / math.log2(3)))
        self.assertEqual(metrics["recall@3"], 0.5)
        self.assertEqual(metrics["precision@3"], 1 / 3)
        self.assertEqual(metrics["hit_rate@3"], 1)

    def test_core_metrics_compare_identical_users_and_candidates(self):
        report = self.report()
        self.assertEqual(report["users"], 4)
        self.assertEqual(report["popularity"]["users"], 4)
        self.assertEqual(len(self.recommender.calls), 4)
        self.assertAlmostEqual(report["metrics"]["ndcg@2"], (3 + 1 / (1 + 1 / math.log2(3))) / 4)
        self.assertEqual(report["metrics"]["recall@2"], (2 / 3 + 0.5 + 1 + 1) / 4)
        self.assertEqual(report["metrics"]["precision@2"], 0.75)
        self.assertEqual(report["metrics"]["hit_rate@2"], 1)
        self.assertEqual(report["popularity"]["metrics"]["recall@2"], (2 / 3 + 0.5 + 0.5 + 1) / 4)
        self.assertAlmostEqual(report["popularity"]["metrics"]["ndcg@2"],
                               0.75)

    def test_history_excludes_train_and_validation_but_never_test_targets(self):
        self.report()
        excluded = dict(self.recommender.calls)
        self.assertEqual(excluded["u"], {"A", "B"})  # Includes low ratings.
        self.assertEqual(excluded["cold"], {"E"})
        self.assertNotIn("C", excluded["u"])
        self.assertNotIn("D", excluded["u"])

    def test_pre_filter_popularity_counts_take_precedence_over_filtered_loader(self):
        class Batches(list):
            pass

        self.train = Batches(self.train)
        self.train.dataset = SimpleNamespace(cf_metadata={
            "popularity_counts": {6: 100, 0: 50, 1: 40, 2: 30, 3: 20, 4: 10},
        })
        report = self.report()
        self.assertEqual(report["metrics"]["recall@2"], (2 / 3 + 0.5 + 1 + 1) / 4)
        self.assertEqual(report["popularity"]["metrics"]["recall@2"], (1 / 3 + 0.5 + 1 + 0) / 4)

    def test_untrained_relevant_products_remain_misses(self):
        self.test = loader([(0, 5, 1)])
        report = self.report()
        self.assertEqual(report["users"], 1)
        self.assertTrue(all(value == 0 for value in report["metrics"].values()))
        self.assertTrue(all(value == 0 for value in report["popularity"]["metrics"].values()))

    def test_all_observed_reviews_are_relevant_and_empty_cohorts_are_json_safe(self):
        self.test = loader([(0, 3, 1)])
        self.assertEqual(self.report()["metrics"]["recall@2"], 1)
        self.recommender.calls.clear()
        self.test = loader([(0, 0, 1)])  # Already in history.
        report = self.report()
        self.assertEqual(report["users"], 0)
        self.assertIsNone(report["metrics"])
        self.assertIsNone(report["popularity"]["metrics"])
        self.assertEqual(self.recommender.calls, [])
        json.dumps(report, allow_nan=False)

    def test_duplicate_targets_do_not_inflate_recall(self):
        self.test = loader([(0, 2, 1), (0, 2, 1), (0, 2, 1)])
        self.assertEqual(self.report()["metrics"]["recall@2"], 1)

    def test_invalid_parameters_and_explicit_labels(self):
        for k in (0, -1, 1.5, True):
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.report(k=k)
        for value in (float("nan"), 0, 4):
            self.test = loader([(0, 2, value)])
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "implicit labels"):
                self.report()

    def test_report_can_be_saved_to_separate_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reports" / "cf.json"
            report = self.report()
            saving_result(report, output_path=path)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), report)


if __name__ == "__main__":
    unittest.main()
