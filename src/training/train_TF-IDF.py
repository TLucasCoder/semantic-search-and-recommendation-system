"""Train a catalogue TF-IDF model.

Run from the project root:
    python -m src.training.train_TF-IDF
"""

from argparse import ArgumentParser
from pathlib import Path
import hashlib
import json
import time

import joblib
import sklearn
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.loader import Default_metadata, PROJECT_ROOT, load_catalogue


DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/workspace/tfidf"
ngram_range = (1, 2)  # unigrams and bigrams

def train_tfidf(documents: list[str], *, max_ngram=None):
    """Return the fitted vectorizer and sparse product-by-term matrix.

    Matrix row i corresponds to documents[i], hence item_ids[i].
    This is a content model: no user IDs or ratings are needed.
    """
    if not documents or not any(document.strip() for document in documents):
        raise ValueError("The catalogue contains no usable product text.")

    if max_ngram is not None and (type(max_ngram) is not int or max_ngram not in (1, 2)):
        raise ValueError("max_ngram must be 1 or 2.")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, max_ngram) if max_ngram else ngram_range,
                                 min_df=1, sublinear_tf=True)
    
    
    result = vectorizer.fit_transform(documents)
    return vectorizer, result


def save_model(output: Path, vectorizer, matrix, item_ids, metadata) -> None:
    """Save everything needed to transform queries and identify result rows."""
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, output / "vectorizer.joblib")
    save_npz(output / "item_matrix.npz", matrix)
    # Keep IDs and metadata together so retrieval preserves training row order.
    joblib.dump(
        {"item_ids": item_ids, "metadata": metadata},
        output / "catalogue.joblib",
    )


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Default_metadata)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-ngram", type=int, choices=(1, 2), default=ngram_range[1],
                        help="1 for unigrams only; 2 for unigrams and bigrams (default).")
    args = parser.parse_args()

    try:
        item_ids, documents, metadata = load_catalogue(args.input)
        print(f"Loaded {len(item_ids)} products from {args.input}")
        started = time.perf_counter()
        vectorizer, matrix = train_tfidf(documents, max_ngram=args.max_ngram)

        # Save the model and matrix to disk for later use in search and retrieval.
        save_model(args.output, vectorizer, matrix, item_ids, metadata)
        manifest = {
            "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "sklearn_version": sklearn.__version__,
            "parameters": {key: vectorizer.get_params()[key] for key in
                           ("stop_words", "ngram_range", "min_df", "sublinear_tf", "norm")},
            "products": matrix.shape[0], "terms": matrix.shape[1],
            "nonzero_entries": matrix.nnz,
            "build_and_save_seconds": time.perf_counter() - started,
        }
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    except (OSError, ValueError, NotImplementedError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"TF-IDF matrix: {matrix.shape[0]} products x {matrix.shape[1]} terms")
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
