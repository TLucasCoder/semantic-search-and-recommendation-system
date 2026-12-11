"""Encode aligned item text as compact TF-IDF/SVD features."""

from collections.abc import Iterable
from numbers import Integral
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.validation import check_is_fitted

from src.data.feature import ItemText


class ItemTextEncoder:
    def __init__(self, embedding_dim: int = 64, max_features: int = 20000, seed: int = 42):
        if type(embedding_dim) is not int or embedding_dim < 1:
            raise ValueError("embedding_dim must be a positive integer.")
        if type(max_features) is not int or max_features < embedding_dim:
            raise ValueError("max_features must be an integer at least as large as embedding_dim.")
        self.embedding_dim = embedding_dim
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w+(?:[-.]\w+)*\b",
            dtype=np.float32,
        )
        self.svd = TruncatedSVD(n_components=embedding_dim, random_state=seed)

    def fit(self, records: list[ItemText], training_item_indices: Iterable[int]):
        """Fit vocabulary, IDF, and SVD using unique training items only."""
        documents = self._documents(records)
        training_indices = set()
        for item_index in training_item_indices:
            if (isinstance(item_index, bool) or not isinstance(item_index, Integral)
                    or not 0 <= item_index < len(documents)):
                raise ValueError(f"Invalid training item index: {item_index}.")
            training_indices.add(int(item_index))
        if len(training_indices) < self.embedding_dim:
            raise ValueError("Need at least embedding_dim unique training items.")

        training_documents = []
        for item_index in sorted(training_indices):
            training_documents.append(documents[item_index])
        if not any(document.strip() for document in training_documents):
            raise ValueError("Training items contain no usable text.")

        vectorizer = clone(self.vectorizer)
        svd = clone(self.svd)
        training_matrix = vectorizer.fit_transform(training_documents)
        if training_matrix.shape[1] < self.embedding_dim:
            raise ValueError("Training vocabulary has fewer terms than embedding_dim.")
        svd.fit(training_matrix)
        self.vectorizer = vectorizer
        self.svd = svd
        self.training_item_indices_ = tuple(sorted(training_indices))
        return self

    def transform(self, records: list[ItemText]) -> np.ndarray:
        """Return [items, embedding_dim] features; empty/OOV text stays zero."""
        check_is_fitted(self, "training_item_indices_")
        documents = self._documents(records)
        text_matrix = self.vectorizer.transform(documents)
        embeddings = self.svd.transform(text_matrix)
        embeddings = normalize(embeddings, norm="l2", copy=False)
        return embeddings.astype(np.float32, copy=False)

    def save(self, path: str | Path) -> None:
        """Save fitted preprocessing for reuse without refitting."""
        check_is_fitted(self, "training_item_indices_")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path):
        encoder = joblib.load(path)
        if not isinstance(encoder, cls):
            raise ValueError("Artifact is not an ItemTextEncoder.")
        check_is_fitted(encoder, "training_item_indices_")
        return encoder

    @staticmethod
    def _documents(records: list[ItemText]) -> list[str]:
        if not records:
            raise ValueError("Item text records are empty.")
        documents = []
        for item_index, record in enumerate(records):
            if record.item_index != item_index:
                raise ValueError("Records must be ordered by contiguous item_index values.")
            if not isinstance(record.text, str):
                raise ValueError("Each item text must be a string.")
            documents.append(record.text)
        return documents
