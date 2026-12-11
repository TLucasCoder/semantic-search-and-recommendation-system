from collections import defaultdict, Counter
from pathlib import Path
import hashlib
import json
import torch 
from torch.utils.data import DataLoader, TensorDataset
from dataclasses import dataclass
import numpy as np
from tqdm.auto import tqdm
'''
    Inputs:
    - CF interactions.jsonl: user/item indices and timestamps (ratings ignored)
    - CF users.jsonl and items.jsonl: ID mappings
    - Catalogue metadata: titles, descriptions, other product fields

    Outputs:
    - Observed-only binary interaction loaders, split chronologically
    - User and item ID mappings
    - Item metadata aligned with the matrix's item columns
'''

PROJECT_ROOT = Path(__file__).resolve().parents[2]
Default_metadata = PROJECT_ROOT / "data/processed/meta/interaction-focused/2000_electronic/2000_elec.jsonl"
Default_items = PROJECT_ROOT / "data/processed/review/interaction-focused/2000_electronic/cf/items.jsonl"
Default_users = PROJECT_ROOT / "data/processed/review/interaction-focused/2000_electronic/cf/users.jsonl"
MIN_USER_INTERACTIONS = 8  # Count prepared interactions in the training partition only; 0 disables filtering.


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class FeatureData:
    manifest: dict
    parent_asins: tuple[str, ...]
    item_text_features: torch.Tensor
    item_categories: torch.Tensor
    item_category_mask: torch.Tensor
    trained_user_mask: torch.Tensor
    trained_item_mask: torch.Tensor
    loaders: dict[str, DataLoader]


class FeatureDataset(torch.utils.data.Dataset):
    """Keep each target and its causal history in the same example."""

    def __init__(self, tensors):
        self.tensors = tensors

    def __len__(self):
        return len(self.tensors["user_indices"])

    def __getitem__(self, index):
        example = {}
        for name, tensor in self.tensors.items():
            example[name] = tensor[index]
        return example


def load_feature_data(feature_dir: str | Path, batch_size=256, seed=42) -> FeatureData:
    """Load frozen v3 assets and aligned query batches without refitting."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    feature_dir = Path(feature_dir)
    manifest = json.loads((feature_dir / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1 or manifest.get("interaction_type") != "implicit"
            or manifest.get("positive_label") != 1):
        raise ValueError("Expected a version-1 implicit feature bundle.")
    num_items, text_dim = manifest["num_items"], manifest["text_dim"]
    for size in (num_items, text_dim, manifest["num_users"]):
        if type(size) is not int or size < 1:
            raise ValueError("Feature dimensions must be positive integers.")
    parent_asins = tuple(json.loads((feature_dir / "item_ids.json").read_text(encoding="utf-8")))
    if len(parent_asins) != num_items or len(set(parent_asins)) != num_items:
        raise ValueError("Item IDs do not match the feature dimensions.")
    with np.load(feature_dir / "items.npz", allow_pickle=False) as data:
        text = data["text_features"]
        categories = data["category_ids"]
        mask = data["category_mask"]
    if text.shape != (num_items, text_dim) or text.dtype != np.float32 or not np.isfinite(text).all():
        raise ValueError("Invalid item text features.")
    if (categories.ndim != 2 or categories.shape[0] != num_items or categories.shape[1] < 1
            or categories.shape != tuple(manifest["category_shape"]) or categories.dtype != np.int64
            or mask.shape != categories.shape or mask.dtype != np.bool_
            or not np.array_equal(categories != 0, mask) or not mask.any(axis=1).all()
            or categories.min() < 0 or categories.max() >= manifest["category_vocabulary_size"]):
        raise ValueError("Invalid category IDs or padding masks.")

    loaders = {}
    integer_fields = ("user_indices", "item_indices", "timestamps", "history_counts")
    for partition in ("retrieval_train", "reranker_train", "validation", "test"):
        tensors = {}
        count = manifest["partitions"][partition]["examples"]
        if type(count) is not int or count < 1:
            raise ValueError(f"Expected positive example count in {partition}.")
        with np.load(feature_dir / f"{partition}.npz", allow_pickle=False) as data:
            for name in integer_fields:
                values = data[name]
                if values.shape != (count,) or values.dtype != np.int64 or (values < 0).any():
                    raise ValueError(f"Invalid {name} in {partition}.")
                tensors[name] = torch.from_numpy(values)
            history = data["history_text_features"]
        if (history.shape != (count, text_dim) or history.dtype != np.float32
                or not np.isfinite(history).all()):
            raise ValueError(f"Invalid history features in {partition}.")
        if (tensors["user_indices"] >= manifest["num_users"]).any() or (tensors["item_indices"] >= num_items).any():
            raise ValueError(f"Indices are outside the mappings in {partition}.")
        if np.any(history[tensors["history_counts"].numpy() == 0] != 0):
            raise ValueError(f"Empty histories must have zero features in {partition}.")
        tensors["history_text_features"] = torch.from_numpy(history)
        generator = torch.Generator().manual_seed(seed)
        loaders[partition] = DataLoader(FeatureDataset(tensors), batch_size=batch_size,
                                       shuffle=partition == "retrieval_train", generator=generator)
    training = loaders["retrieval_train"].dataset.tensors
    trained_users = torch.zeros(manifest["num_users"], dtype=torch.bool)
    trained_items = torch.zeros(num_items, dtype=torch.bool)
    trained_users[training["user_indices"]] = True
    trained_items[training["item_indices"]] = True
    return FeatureData(manifest, parent_asins, torch.from_numpy(text), torch.from_numpy(categories),
                       torch.from_numpy(mask), trained_users, trained_items, loaders)


def save_cf_split(data, path, input_users=Default_users, input_items=Default_items,
                  train_ratio=0.8, val_ratio=0.1):
    """Save partition tensors; return the identity to record in the checkpoint."""
    train, validation, test, num_users, num_items = data
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    info = getattr(train.dataset, "cf_metadata", {})
    user_mapping = info.get("user_mapping")
    source_users = Path(input_users).resolve()
    if user_mapping is not None:
        users_path = path.with_suffix(".users.jsonl")
        if users_path == source_users:
            raise ValueError("The compact users mapping must differ from the source mapping.")
        retained = {}
        with source_users.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    old_index = row["user_index"]
                    if old_index in user_mapping:
                        if old_index in retained:
                            raise ValueError("Duplicate user index in the source mapping.")
                        retained[old_index] = {**row, "user_index": user_mapping[old_index]}
        if len(retained) != num_users:
            raise ValueError("Retained interaction users are missing from the source mapping.")
        temporary_users = users_path.with_suffix(".jsonl.tmp")
        with temporary_users.open("w", encoding="utf-8") as stream:
            for row in sorted(retained.values(), key=lambda row: row["user_index"]):
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        temporary_users.replace(users_path)
        input_users = users_path
    metadata = {
        "input_users": str(Path(input_users).resolve()),
        "input_items": str(Path(input_items).resolve()),
        "users_sha256": file_sha256(input_users),
        "items_sha256": file_sha256(input_items),
        "train_ratio": train_ratio, "val_ratio": val_ratio,
        "num_users": num_users, "num_items": num_items,
        "min_user_interactions": info.get("min_user_interactions", 0),
        "interaction_type": "implicit", "positive_label": 1,
    }
    if user_mapping is not None:
        metadata.update(source_input_users=str(source_users), source_users_sha256=file_sha256(source_users),
                        user_filter=info["user_filter"])
    payload = {name: loader.dataset.tensors for name, loader in
               (("train", train), ("validation", validation), ("test", test))}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({**payload, "metadata": metadata,
                "popularity_counts": info.get("popularity_counts")}, temporary)
    temporary.replace(path)
    return {**metadata, "split_path": str(path), "split_sha256": file_sha256(path)}


def load_cf_split(path, batch_size=1024, expected_sha256=None):
    """Restore saved partitions without reading or splitting interactions."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    path = Path(path)
    if expected_sha256 is not None and file_sha256(path) != expected_sha256:
        raise ValueError("Saved split does not match the checkpoint's split fingerprint.")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["metadata"].get("interaction_type") != "implicit":
        raise ValueError("This is an explicit-rating split; prepare a new implicit split from the unchanged dataset.")
    loaders = tuple(DataLoader(TensorDataset(*saved[name]), batch_size=batch_size,
                               shuffle=False) for name in ("train", "validation", "test"))
    loaders[0].dataset.cf_metadata = {"popularity_counts": saved.get("popularity_counts"),
                                      "min_user_interactions": saved["metadata"].get("min_user_interactions", 0)}
    return (*loaders, saved["metadata"]["num_users"], saved["metadata"]["num_items"])


def load_catalogue(source: Path = Default_metadata) -> tuple[list[str], list[str], list[dict]]:
    """Load TF-IDF inputs: IDs, text documents, and metadata in the same row order.

    documents[i] describes item_ids[i], and metadata[i] is its original record.
    These positions are local to this catalogue, not CF's item_index values.
    """
    item_ids, documents, metadata = [], [], []
    seen = set()
    with Path(source).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"Expected a product object on line {line_number}.")
            product_id = item.get("parent_asin")
            if not isinstance(product_id, str) or not product_id.strip():
                raise ValueError(f"Missing product ID on line {line_number}.")
            if product_id in seen:
                raise ValueError(f"Duplicate product ID on line {line_number}: {product_id}")

            # Start with light cleaning; preserve model numbers and units.
            parts = []
            for field in ("title", "features", "description", "categories"):
                value = item.get(field)
                if isinstance(value, str):
                    parts.append(value)
                elif isinstance(value, list):
                    parts.extend(text for text in value if isinstance(text, str))
            document = " ".join(" ".join(parts).split())

            seen.add(product_id)
            item_ids.append(product_id)
            documents.append(document)
            metadata.append(item)
    return item_ids, documents, metadata


def split_interactions(interactions, train_ratio=0.8, val_ratio=0.1):
    """Split globally by time, keeping equal timestamps in the same partition.

    The test fraction is the remainder. Sparse users/items may appear only in
    held-out data; evaluate those separately from warm-start CF predictions.
    """
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1
            and train_ratio + val_ratio < 1):
        raise ValueError("Ratios must be positive and sum to less than 1.")

    ordered = sorted(interactions, key=lambda row: row["timestamp"])
    train_end = int(len(ordered) * train_ratio)
    val_end = int(len(ordered) * (train_ratio + val_ratio))

    # Move boundaries forward so one timestamp cannot leak across splits.
    def boundary(index):
        while 0 < index < len(ordered) and ordered[index - 1]["timestamp"] == ordered[index]["timestamp"]:
            index += 1
        return index

    train_end, val_end = boundary(train_end), boundary(val_end)
    train, validation, test = ordered[:train_end], ordered[train_end:val_end], ordered[val_end:]
    if not train or not validation or not test:
        raise ValueError("Not enough distinct timestamps/data for three nonempty splits.")
    return train, validation, test


def interaction_examples(rows):
    """Every recorded review is an observed purchase, regardless of rating."""
    return [(row["user_index"], row["item_index"], 1.0) for row in rows]


def load_cf_data(
    input_items: Path = Default_items,
    input_users: Path = Default_users,
    input_interactions: Path | None = None,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    batch_size: int = 1024,
    min_user_interactions: int | None = None,
):
    """Read observed purchases and return batched loaders and embedding sizes.

    Interaction records default to interactions.jsonl beside the items file.
    Users need MIN_USER_INTERACTIONS training rows (prepared data is deduplicated).
    Filtering preserves the original time boundaries and compacts user indices.
    A threshold of 0 retains the original unfiltered mappings.
    Ratings are ignored; all labels are 1. Negatives are sampled during training.
    """
    

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if min_user_interactions is None:
        min_user_interactions = MIN_USER_INTERACTIONS
    if (isinstance(min_user_interactions, bool) or not isinstance(min_user_interactions, int)
            or min_user_interactions < 0):
        raise ValueError("min_user_interactions must be a nonnegative integer.")

    items_path = Path(input_items)
    interactions_path = (
        Path(input_interactions) if input_interactions is not None
        else items_path.with_name("interactions.jsonl")
    )

    def read_rows(path):
        path = Path(path)
        rows = []
        # Track bytes so percentages/ETA need no extra pass over the file.
        with path.open("rb") as stream, tqdm(
            total=path.stat().st_size, desc=f"Reading {path.name}",
            unit="B", unit_scale=True, unit_divisor=1024,
        ) as progress:
            for line in stream:
                if line.strip():
                    rows.append(json.loads(line.decode("utf-8")))
                progress.update(len(line))
        return rows

    interactions = read_rows(interactions_path)
    tqdm.write("Sorting interactions and creating chronological splits...")
    train, validation, test = split_interactions(interactions, train_ratio, val_ratio)
    del interactions
    info = {"min_user_interactions": min_user_interactions}
    if min_user_interactions:
        counts = Counter(row["user_index"] for row in train)
        user_mapping = {user: index for index, user in enumerate(sorted(
            user for user, count in counts.items() if count >= min_user_interactions))}
        if not user_mapping:
            raise ValueError(f"No users have at least {min_user_interactions} training interactions.")
        info["popularity_counts"] = dict(Counter(row["item_index"] for row in train))
        before = {name: len(rows) for name, rows in (("train", train), ("validation", validation), ("test", test))}
        train, validation, test = (
            [{**row, "user_index": user_mapping[row["user_index"]]}
             for row in rows if row["user_index"] in user_mapping]
            for rows in (train, validation, test))
        if not validation or not test:
            raise ValueError("User filtering left validation or test empty; lower the threshold or adjust the time split.")
        num_users = len(user_mapping)
        info.update(user_mapping=user_mapping, user_filter={
            "counted_partition": "train", "training_users_before": len(counts), "retained_users": num_users,
            "interactions_before": before,
            "interactions_after": {"train": len(train), "validation": len(validation), "test": len(test)},
        })
        tqdm.write(f"User filter: >= {min_user_interactions} training interactions; "
                   f"{num_users:,}/{len(counts):,} training users retained.")
        del counts
    else:
        users = read_rows(input_users)
        num_users = max(row["user_index"] for row in users) + 1
    items = read_rows(items_path)

    def make_loader(rows, name, shuffle=False):
        dataset = TensorDataset(
            torch.tensor([row["user_index"] for row in rows], dtype=torch.long),
            torch.tensor([row["item_index"] for row in rows], dtype=torch.long),
            torch.ones(len(rows), dtype=torch.float32),
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    loaders = (
        make_loader(train, "training", shuffle=True),
        make_loader(validation, "validation"),
        make_loader(test, "test"),
        num_users,
        max(row["item_index"] for row in items) + 1,
    )
    # Preserve compact mapping and pre-filter popularity when saving the split.
    loaders[0].dataset.cf_metadata = info
    return loaders
