"""Train a catalogue TF-IDF model.

Run from the project root:
    python -m src.training.train_TF-IDF
"""

from argparse import ArgumentParser
from pathlib import Path

import joblib
from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.loader import Default_metadata, PROJECT_ROOT, load_catalogue


DEFAULT_OUTPUT = PROJECT_ROOT / "artifacts/tfidf"


def train_tfidf(documents: list[str]):
    """Return the fitted vectorizer and sparse product-by-term matrix.

    Matrix row i corresponds to documents[i], hence item_ids[i].
    This is a content model: no user IDs or ratings are needed.
    """
    if not documents or not any(document.strip() for document in documents):
        raise ValueError("The catalogue contains no usable product text.")

    # YOUR PART 1: create a TfidfVectorizer and assign it to `vectorizer`.
    # Start with stop_words="english", ngram_range=(1, 2), min_df=1,
    # and sublinear_tf=True. Leave norm at its default ("l2") so that
    # dot products between rows give cosine similarity later.
    #
    # YOUR PART 2: call vectorizer.fit_transform(documents) and assign
    # the result to `matrix`. Fit learns the vocabulary and IDF weights;
    # transform creates one sparse TF-IDF row per product.
    #
    # YOUR PART 3: return vectorizer, matrix.
    raise NotImplementedError("Complete the three TODO steps in train_tfidf first.")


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
    args = parser.parse_args()

    try:
        item_ids, documents, metadata = load_catalogue(args.input)
        print(f"Loaded {len(item_ids)} products from {args.input}")
        vectorizer, matrix = train_tfidf(documents)

        # Save the model and matrix to disk for later use in search and retrieval.
        save_model(args.output, vectorizer, matrix, item_ids, metadata)
    except (OSError, ValueError, NotImplementedError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"TF-IDF matrix: {matrix.shape[0]} products x {matrix.shape[1]} terms")
    print(f"Saved model to {args.output}")


if __name__ == "__main__":
    main()
