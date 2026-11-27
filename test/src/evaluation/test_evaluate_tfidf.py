import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.evaluation.pool_tfidf import build_pool, load_judgments, read_queries
from src.model.tfidf_inference import TFIDFSearch

from src.evaluation.evaluate_tfidf import evaluate, ranking_metrics

def save_fixture(root, documents, ids, metadata):
    vectorizer = TfidfVectorizer(ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(documents)
    joblib.dump(vectorizer, root / "vectorizer.joblib")
    save_npz(root / "item_matrix.npz", matrix)
    joblib.dump({"item_ids": ids, "metadata": metadata}, root / "catalogue.joblib")


class EvaluationTests(unittest.TestCase):
    def test_graded_metrics_and_missing_relevant_product(self):
        metrics = ranking_metrics(["irrelevant", "a"], {"a": 3, "b": 1}, 3)
        expected_dcg = 7 / math.log2(3)
        expected_idcg = 7 + 1 / math.log2(3)
        self.assertAlmostEqual(metrics["ndcg@3"], expected_dcg / expected_idcg)
        self.assertEqual(metrics["recall@3"], 0.5)
        self.assertEqual(metrics["precision@3"], 1 / 3)
        self.assertEqual(metrics["mrr@3"], 0.5)

    def test_saved_model_labelled_queries_and_unknown_vocabulary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_fixture(root, ["wireless headphones", "usb cable"], ["a", "b"],
                                [{"title": "wireless headphones"}, {"title": "usb cable"}])
            queries = root / "queries.jsonl"
            queries.write_text("\n".join(json.dumps(q) for q in [
                {"query_id": "one", "query": "wireless", "relevance": {"a": 1}},
                {"query_id": "two", "query": "xyzunknown", "relevance": {"b": 1}},
            ]), encoding="utf-8")
            summary, rows = evaluate(root, queries, k=10)
            self.assertEqual(summary["metrics"]["recall@10"], 0.5)
            self.assertEqual(summary["zero_vector_queries"], 1)
            self.assertEqual(rows[1]["results"], [])
            queries.write_text(json.dumps({"query_id": "bad", "query": "wireless",
                                          "relevance": {"unknown-id": 1}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate(root, queries)


class PoolingTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        save_fixture(self.root, ["wireless headphones", "wireless cable", "usb cable"],
                     ["a", "b", "c"], [{"title": title} for title in
                                       ["wireless headphones", "wireless cable", "usb cable"]])
        self.model = TFIDFSearch(self.root)
        self.queries = [{"query_id": "q1", "query": "wireless", "intent": "Headphones"}]
        self.pool_path = self.root / "pool.json"
        self.judgments = self.root / "judgments.csv"

    def write_pool(self):
        # Two different rankings overlap on b; the union must retain a, b and c.
        with patch.object(self.model, "search", side_effect=[
                [{"parent_asin": "a", "score": 1}, {"parent_asin": "b", "score": .5}],
                [{"parent_asin": "b", "score": 1}, {"parent_asin": "c", "score": .5}]]):
            rows, manifest = build_pool({"one": self.model, "two": self.model}, self.queries, depth=2)
        self.pool_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.write_judgments(rows)
        return rows, manifest

    def write_judgments(self, rows):
        with self.judgments.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["query_id", "query", "intent", "item_id", "product", "grade"])
            writer.writeheader()
            writer.writerows(rows)

    def test_union_deduplication_blinding_and_provenance(self):
        rows, manifest = self.write_pool()
        self.assertEqual({row["item_id"] for row in rows}, {"a", "b", "c"})
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["grade"] == "" for row in rows))
        self.assertTrue(all("sources" not in row and "score" not in row for row in rows))
        sources = next(row["sources"] for row in manifest["candidates"] if row["item_id"] == "b")
        self.assertEqual([source["run"] for source in sources], ["one", "two"])
        with self.assertRaisesRegex(ValueError, "unjudged"):
            load_judgments(self.pool_path, self.judgments, self.model)

    def test_completed_pool_evaluation_and_coverage(self):
        rows, _ = self.write_pool()
        for row in rows:
            row["grade"] = 3 if row["item_id"] == "a" else 0
        self.write_judgments(rows)
        summary, results = evaluate(self.root, k=2, pool_path=self.pool_path, judgments_path=self.judgments)
        self.assertEqual(summary["mode"], "pooled_judgments")
        self.assertEqual(summary["judgment_coverage"], 1)
        self.assertEqual(summary["metrics"]["recall@2"], 1)
        self.assertEqual(summary["metrics"]["precision@2"], .5)
        self.assertEqual(results[0]["unjudged_results"], 0)
        json.dumps(summary, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "pool depth"):
            evaluate(self.root, k=3, pool_path=self.pool_path, judgments_path=self.judgments)

    def test_missing_duplicate_unknown_and_invalid_grades_rejected(self):
        rows, _ = self.write_pool()
        for row in rows:
            row["grade"] = 0
        for invalid in (rows[:-1], rows + [rows[0]],
                        [dict(rows[0], item_id="unknown"), *rows[1:]],
                        [dict(rows[0], grade="1.5"), *rows[1:]]):
            with self.subTest(rows=invalid):
                self.write_judgments(invalid)
                with self.assertRaises(ValueError):
                    load_judgments(self.pool_path, self.judgments, self.model)

    def test_zero_positives_are_explicit_and_do_not_crash(self):
        rows, _ = self.write_pool()
        for row in rows:
            row["grade"] = 0
        self.write_judgments(rows)
        summary, _ = evaluate(self.root, k=2, pool_path=self.pool_path, judgments_path=self.judgments)
        self.assertEqual(summary["queries_without_positive_judgments"], 1)
        self.assertIsNone(summary["metrics"]["ndcg@2"])
        self.assertIsNone(summary["metrics"]["recall@2"])
        self.assertEqual(summary["metrics"]["precision@2"], 0)

    def test_unjudged_new_results_and_changed_catalogue_rejected(self):
        with patch.object(self.model, "search", return_value=[{"parent_asin": "a", "score": 1}]):
            rows, manifest = build_pool({"one": self.model}, self.queries, depth=2)
        self.pool_path.write_text(json.dumps(manifest), encoding="utf-8")
        rows[0]["grade"] = 3
        self.write_judgments(rows)
        with self.assertRaisesRegex(ValueError, "Unjudged"):
            evaluate(self.root, k=2, pool_path=self.pool_path, judgments_path=self.judgments)
        self.model.metadata[0]["title"] = "changed"
        with self.assertRaisesRegex(ValueError, "catalogue"):
            load_judgments(self.pool_path, self.judgments, self.model)

    def test_query_validation_and_proxy_requires_opt_in(self):
        with self.assertRaisesRegex(ValueError, "Choose"):
            evaluate(self.root)
        path = self.root / "queries.jsonl"
        for queries in ([], ["invalid"], self.queries * 2, [{"query_id": "q", "query": " "}]):
            path.write_text("".join(json.dumps(row) + "\n" for row in queries), encoding="utf-8")
            with self.assertRaises(ValueError):
                read_queries(path)

    def test_empty_candidate_query_is_retained_and_reported(self):
        self.queries = [{"query_id": "empty", "query": "xyzunknown"}]
        rows, manifest = build_pool({"one": self.model}, self.queries, depth=2)
        self.assertEqual(rows, [])
        self.pool_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.write_judgments(rows)
        summary, results = evaluate(self.root, k=2, pool_path=self.pool_path, judgments_path=self.judgments)
        self.assertEqual(summary["queries"], 1)
        self.assertEqual(summary["zero_vector_queries"], 1)
        self.assertEqual(summary["no_result_queries"], 1)
        self.assertIsNone(summary["judgment_coverage"])
        self.assertEqual(results[0]["results"], [])

    def test_reproducible_pool_and_catalogue_identity(self):
        first = build_pool({"one": self.model}, self.queries, seed=7)
        second = build_pool({"one": self.model}, self.queries, seed=7)
        self.assertEqual(first, second)
        different = TFIDFSearch(self.root)
        different.metadata[0]["title"] = "different"
        with self.assertRaisesRegex(ValueError, "same product IDs"):
            build_pool({"one": self.model, "two": different}, self.queries)

    def test_changed_query_text_in_sheet_is_rejected(self):
        rows, _ = self.write_pool()
        for row in rows:
            row["grade"] = 1
        rows[0]["query"] = "a different search intent"
        self.write_judgments(rows)
        with self.assertRaisesRegex(ValueError, "query text or intent"):
            load_judgments(self.pool_path, self.judgments, self.model)


if __name__ == "__main__":
    unittest.main()
