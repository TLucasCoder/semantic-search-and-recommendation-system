"""Prepare aligned item features and causal user profiles for v3 training."""

from argparse import ArgumentParser
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from src.data.feature import load_item_metadata
from src.data.feature_two_tower_nn import FeaturePreprocessor, load_feature_split


def split_retriever_training(events, retriever_train_ratio=0.8):
    """Reserve a later training window for reranking, keeping timestamp ties together."""
    if (isinstance(retriever_train_ratio, bool) or not isinstance(retriever_train_ratio, (int, float))
            or not math.isfinite(retriever_train_ratio) or not 0 < retriever_train_ratio < 1):
        raise ValueError("retriever_train_ratio must be between zero and one.")
    ordered = sorted(events, key=lambda event: event.timestamp)
    boundary = int(len(ordered) * retriever_train_ratio)
    while 0 < boundary < len(ordered) and ordered[boundary - 1].timestamp == ordered[boundary].timestamp:
        boundary += 1
    if boundary == 0 or boundary == len(ordered):
        raise ValueError("Need distinct timestamps for nonempty retrieval and reranker windows.")
    return ordered[:boundary], ordered[boundary:]


def _fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _save_queries(path, events, profiles):
    users = []
    items = []
    timestamps = []
    for event in events:
        users.append(event.user_index)
        items.append(event.item_index)
        timestamps.append(event.timestamp)
    np.savez_compressed(path, user_indices=np.asarray(users, dtype=np.int64),
                        item_indices=np.asarray(items, dtype=np.int64),
                        timestamps=np.asarray(timestamps, dtype=np.int64),
                        history_text_features=profiles.text_features,
                        history_counts=profiles.history_counts)


def prepare_feature_data(catalogue_path, split_path, interactions_path, output,
                         text_dim=64, retriever_train_ratio=0.8, seed=42):
    """Fit on the retrieval window and write a new feature bundle."""
    output = Path(output)
    if output.exists():
        raise ValueError("Output already exists; choose a new feature directory.")
    print("Restoring split membership and timestamps...", flush=True)
    split = load_feature_split(split_path, interactions_path)
    items = load_item_metadata(catalogue_path, split.items_path)
    if len(items) != split.num_items:
        raise ValueError("Catalogue dimensions do not match the recorded split.")
    retrieval_train, reranker_train = split_retriever_training(split.train_events, retriever_train_ratio)
    preprocessor = FeaturePreprocessor(text_dim=text_dim, seed=seed)
    preprocessor.fit(items, retrieval_train)
    item_features = preprocessor.transform(items)
    output.mkdir(parents=True, exist_ok=False)
    preprocessor.save(output / "preprocessor.joblib")
    np.savez_compressed(output / "items.npz", text_features=item_features.text_features,
                        category_ids=item_features.category_ids, category_mask=item_features.category_mask)
    (output / "item_ids.json").write_text(json.dumps(item_features.parent_asins) + "\n", encoding="utf-8")

    partitions = {
        "retrieval_train": (retrieval_train, retrieval_train),
        "reranker_train": (split.train_events, reranker_train),
        "validation": (split.train_events, split.validation_events),
        "test": (split.train_events, split.test_events),
    }
    summary = {}
    for name, (history, queries) in partitions.items():
        print(f"Building {name} profiles: {len(queries):,} examples...", flush=True)
        profiles = preprocessor.user_profiles(item_features, history, queries)
        _save_queries(output / f"{name}.npz", queries, profiles)
        summary[name] = {"examples": len(queries), "empty_histories": int((profiles.history_counts == 0).sum()),
                         "history_shape": list(profiles.text_features.shape),
                         "min_timestamp": min(event.timestamp for event in queries),
                         "max_timestamp": max(event.timestamp for event in queries)}

    sources = {"catalogue": catalogue_path, "split": split_path, "interactions": interactions_path,
               "users": split.users_path, "items": split.items_path}
    source_metadata = {}
    for name, path in sources.items():
        source_metadata[name] = {"path": str(Path(path).resolve()), "sha256": _fingerprint(path)}
    manifest = {
        "schema_version": 1, "interaction_type": "implicit", "positive_label": 1,
        "num_users": split.num_users, "num_items": split.num_items,
        "text_dim": text_dim, "category_vocabulary_size": preprocessor.category_encoder.vocabulary_size,
        "category_shape": list(item_features.category_ids.shape), "padding_index": 0, "unknown_index": 1,
        "retriever_train_ratio": retriever_train_ratio, "seed": seed,
        "fit_items": len(preprocessor.text_encoder.training_item_indices_),
        "history_policy": "Strictly earlier timestamps; tied events excluded; arithmetic mean; empty history is zero.",
        "evaluation_history": "Original training partition only; validation/test do not update history.",
        "reranker_history": "Earlier retrieval and reranker training events only.",
        "partitions": summary, "sources": source_metadata,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--interactions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--text-dim", type=int, default=64)
    parser.add_argument("--retriever-train-ratio", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        manifest = prepare_feature_data(args.catalogue, args.split, args.interactions, args.output,
                                         args.text_dim, args.retriever_train_ratio, args.seed)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
