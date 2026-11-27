import importlib
import json
import math
import tempfile
import unittest
from pathlib import Path

from src.evaluation.evaluate_tfidf import evaluate, ranking_metrics

training = importlib.import_module("src.training.train_TF-IDF")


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
            vectorizer, matrix = training.train_tfidf(["wireless headphones", "usb cable"])
            training.save_model(root, vectorizer, matrix, ["a", "b"],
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


if __name__ == "__main__":
    unittest.main()
