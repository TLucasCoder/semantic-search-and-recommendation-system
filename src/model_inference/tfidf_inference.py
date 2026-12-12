from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz


class TFIDFSearch:
    def __init__(self, model_dir=Path(__file__).resolve().parents[2] / "artifacts/workspace/tfidf"):
        model_dir = Path(model_dir)
        self.vectorizer = joblib.load(model_dir / "vectorizer.joblib")
        self.matrix = load_npz(model_dir / "item_matrix.npz").tocsr()
        catalogue = joblib.load(model_dir / "catalogue.joblib")
        self.item_ids = catalogue["item_ids"]
        self.metadata = catalogue["metadata"]
        if (self.matrix.shape != (len(self.item_ids), len(self.vectorizer.vocabulary_))
                or len(self.metadata) != len(self.item_ids)
                or len(set(self.item_ids)) != len(self.item_ids)):
            raise ValueError("Vectorizer, matrix and catalogue do not align.")
        if self.vectorizer.norm != "l2":
            raise ValueError("Scoring requires L2-normalized TF-IDF vectors.")
        self.item_rows = {item: row for row, item in enumerate(self.item_ids)}

    def _rank(self, vector, k, exclude_items):
        if type(k) is not int or k < 1:
            raise ValueError("k must be a positive integer.")
        scores = (self.matrix @ vector.T).toarray().ravel()
        excluded = set(exclude_items)
        ranked = np.argsort(-scores, kind="stable")
        ranked = [int(row) for row in ranked
                  if scores[row] > 0 and self.item_ids[row] not in excluded][:k]
        return [{"parent_asin": self.item_ids[row], "score": float(scores[row]),
                 "title": self.metadata[row].get("title", "")} for row in ranked]

    def search(self, query, k=10, exclude_items=()):
            if not isinstance(query, str) or not query.strip():
                raise ValueError("query must be a non-empty string.")
            return self._rank(self.vectorizer.transform([query]), k, exclude_items)
    
    def similar_items(self, item_id, k=10, exclude_items=()):
        vector = self.matrix[self.item_rows[item_id]]
        return self._rank(vector, k, {*exclude_items, item_id})
