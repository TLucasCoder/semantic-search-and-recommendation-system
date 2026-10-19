"""Prepare auditable CF interactions from an existing catalogue and review subset."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def valid_id(value):
    return isinstance(value, str) and bool(value.strip())


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def prepare_cf(source, catalogue, destination):
    """Write a new output directory; never overwrite an existing dataset."""
    source, catalogue, destination = map(Path, (source, catalogue, destination))
    if destination.exists():
        raise ValueError("Output directory already exists; choose a new destination.")
    products = set()
    product_metadata = {}
    catalogue_rows = 0
    with catalogue.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
                product = row.get("parent_asin") if isinstance(row, dict) else None
                if not valid_id(product):
                    raise ValueError("Invalid product ID")
            except (ValueError, TypeError) as error:
                raise ValueError(f"Invalid catalogue record on line {number}") from error
            products.add(product)
            product_metadata.setdefault(product, {
                "average_rating": row.get("average_rating"),
                "rating_number": row.get("rating_number"),
            })
            catalogue_rows += 1
    if not products:
        raise ValueError("Catalogue is empty.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    # SQLite bounds memory even when processing the complete raw review file.
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staging = Path(folder)
        with closing(sqlite3.connect(staging / "pairs.sqlite")) as database:
            database.execute("CREATE TABLE pairs (user TEXT, product TEXT, rating REAL, timestamp INTEGER, PRIMARY KEY(user, product))")
            with source.open(encoding="utf-8") as stream:
                for line in stream:
                    counts["input_records"] += 1
                    try:
                        row = json.loads(line)
                    except ValueError:
                        counts["malformed_json"] += 1
                        continue
                    if not isinstance(row, dict):
                        counts["non_object"] += 1
                        continue
                    user, product = row.get("user_id"), row.get("parent_asin")
                    if not valid_id(user) or not valid_id(product):
                        counts["invalid_ids"] += 1
                        continue
                    if product not in products:
                        counts["outside_catalogue"] += 1
                        continue
                    rating, timestamp = row.get("rating"), row.get("timestamp")
                    if type(rating) not in (int, float) or not math.isfinite(rating) or not 1 <= rating <= 5:
                        counts["invalid_rating"] += 1
                        continue
                    if type(timestamp) is not int or not 0 <= timestamp <= 9223372036854775807:
                        counts["invalid_timestamp"] += 1
                        continue
                    counts["valid_records"] += 1
                    database.execute("""INSERT INTO pairs VALUES (?, ?, ?, ?)
                        ON CONFLICT(user, product) DO UPDATE SET rating=excluded.rating, timestamp=excluded.timestamp
                        WHERE excluded.timestamp > pairs.timestamp
                        OR (excluded.timestamp = pairs.timestamp AND excluded.rating > pairs.rating)""",
                                     (user, product, rating, timestamp))
                    if counts["valid_records"] % 10000 == 0:
                        database.commit()
            database.commit()
            users = dict(database.execute("SELECT user, COUNT(*) FROM pairs GROUP BY user ORDER BY user"))
            item_counts = dict(database.execute("SELECT product, COUNT(*) FROM pairs GROUP BY product ORDER BY product"))
            user_indices = {user: index for index, user in enumerate(users)}
            product_indices = {product: index for index, product in enumerate(sorted(products))}
            retained = sum(users.values())
            if not retained:
                raise ValueError("No valid matching interactions; no dataset written.")
            output = staging / "output"
            output.mkdir()
            write_jsonl(output / "interactions.jsonl", (
                {"user_id": user, "parent_asin": product, "user_index": user_indices[user],
                 "item_index": product_indices[product], "rating": rating, "timestamp": timestamp}
                for user, product, rating, timestamp in database.execute("SELECT * FROM pairs ORDER BY user, product")))
            write_jsonl(output / "users.jsonl", (
                {"user_id": user, "user_index": user_indices[user], "interaction_count": count}
                for user, count in users.items()))
            write_jsonl(output / "items.jsonl", (
                {"parent_asin": product, "item_index": index, "interaction_count": item_counts.get(product, 0),
                 **product_metadata[product]}
                for product, index in product_indices.items()))
            summary = {
                "schema_version": 1,
                "source": str(source.resolve()), "catalogue": str(catalogue.resolve()),
                "source_sha256": fingerprint(source), "catalogue_sha256": fingerprint(catalogue),
                "duplicate_policy": "Latest timestamp; equal timestamps choose highest rating (deterministic).",
                "rating_policy": "All finite ratings from 1 to 5; no positive-only filtering.",
                "timestamp_policy": "Required nonnegative integer milliseconds, within signed 64-bit range.",
                "mapping_policy": "Zero-based lexicographic IDs; all catalogue products included. Stable for identical ID sets, not across expanded subsets.",
                "pruning": "None", "counts": dict(sorted(counts.items())),
                "duplicate_records_removed": counts["valid_records"] - retained,
                "catalogue_rows": catalogue_rows, "catalogue_products": len(products),
                "interactions": retained, "unique_users": len(users), "unique_products": len(item_counts),
                "products_without_interactions": len(products) - len(item_counts),
                "users_with_multiple_products": sum(count >= 2 for count in users.values()),
                "user_interaction_count_histogram": dict(sorted(Counter(users.values()).items())),
                "product_interaction_count_histogram": dict(sorted(Counter(item_counts.get(p, 0) for p in products).items())),
                "density": retained / (len(users) * len(products)),
                "sparsity": 1 - retained / (len(users) * len(products)),
                "catalogue_membership_verified": all(product in products for product in item_counts),
                "evaluation_note": "Unsplit preparation dataset. Split by time before fitting; build training mappings/statistics without future interactions. Full-data counts are descriptive only.",
            }
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            output.rename(destination)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("first", "popular", "popularity_ranked", "interaction-focused"), default="first",
                        help="Catalogue strategy (must match prepare_catalogue.py and prepare_review.py).")
    parser.add_argument("--count", type=int, default=2000,
                        help="Catalogue product count, not an interaction limit (default: %(default)s).")
    parser.add_argument("--input", type=Path,
                        help="Override data/processed/review/<strategy-folder>/<count>_electronic/interactions.jsonl.")
    parser.add_argument("--catalogue", type=Path,
                        help="Override data/processed/meta/<strategy-folder>/<count>_electronic/<count>_elec.jsonl.")
    parser.add_argument("--output-dir", type=Path,
                        help="Override data/processed/review/<strategy-folder>/<count>_electronic/cf/.")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("Count must be a positive integer.")
    strategy_folder = "popularity_ranked" if args.strategy in ("popular", "popularity_ranked") else args.strategy
    review_folder = ROOT / f"data/processed/review/{strategy_folder}/{args.count}_electronic"
    source = args.input if args.input is not None else review_folder / "interactions.jsonl"
    catalogue = args.catalogue if args.catalogue is not None else (
        ROOT / f"data/processed/meta/{strategy_folder}/{args.count}_electronic/{args.count}_elec.jsonl"
    )
    output_dir = args.output_dir if args.output_dir is not None else review_folder / "cf"
    try:
        summary = prepare_cf(source, catalogue, output_dir)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved {summary['interactions']:,} interactions; {summary['unique_users']:,} users; "
          f"{summary['unique_products']:,}/{summary['catalogue_products']:,} products. "
          f"Multi-product users: {summary['users_with_multiple_products']:,}; "
          f"sparsity: {summary['sparsity']:.4%}; duplicates removed: {summary['duplicate_records_removed']:,}.")
    print(f"Outputs: {output_dir}")


if __name__ == "__main__":
    main()
