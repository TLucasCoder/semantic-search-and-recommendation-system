"""Stream reviews matching a catalogue into compact CF interaction records."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile
import os

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def prepare_reviews(source: Path, catalogue: Path, destination: Path) -> dict:
    if destination.resolve() in {source.resolve(), catalogue.resolve()}:
        raise ValueError("Output must differ from both inputs.")
    product_ids = set()
    with catalogue.open(encoding="utf-8") as stream:
        for line in stream:
            product_id = json.loads(line)["parent_asin"]
            if not isinstance(product_id, str) or not product_id:
                raise ValueError("Catalogue contains an invalid parent_asin.")
            product_ids.add(product_id)
    if not product_ids:
        raise ValueError("Catalogue is empty.")

    users = {}
    products = Counter()
    scanned = matched = 0
    skipped = Counter()
    skipped_examples = {}

    def skip(reason, line_number):
        skipped[reason] += 1
        skipped_examples.setdefault(reason, line_number)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=destination.parent, delete=False) as output:
            temporary = Path(output.name)
            with source.open(encoding="utf-8") as stream:
                for scanned, line in enumerate(stream, 1):
                    try:
                        review = json.loads(line)
                    except json.JSONDecodeError:
                        skip("malformed_json", scanned)
                        continue
                    if not isinstance(review, dict):
                        skip("non_object", scanned)
                        continue
                    product_id = review.get("parent_asin")
                    if not isinstance(product_id, str) or not product_id.strip():
                        skip("invalid_product_id", scanned)
                        continue
                    if product_id not in product_ids:
                        continue
                    user_id = review.get("user_id")
                    rating = review.get("rating")
                    timestamp = review.get("timestamp")
                    if not isinstance(user_id, str) or not user_id.strip():
                        skip("invalid_user_id", scanned)
                        continue
                    if type(rating) not in (int, float) or not 1 <= rating <= 5:
                        skip("invalid_rating", scanned)
                        continue
                    if type(timestamp) is not int or not 0 <= timestamp <= 9223372036854775807:
                        skip("invalid_timestamp", scanned)
                        continue
                    output.write(json.dumps({"user_id": user_id, "parent_asin": product_id,
                                             "rating": rating, "timestamp": timestamp}) + "\n")
                    users.setdefault(user_id, set()).add(product_id)
                    products[product_id] += 1
                    matched += 1
                    if matched % 10000 == 0:
                        print(f"Scanned {scanned:,}; matched {matched:,}", flush=True)
        os.replace(temporary, destination)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return {"scanned_reviews": scanned, "matched_reviews": matched,
            "catalogue_products": len(product_ids), "products_with_reviews": len(products),
            "users": len(users),
            "users_with_multiple_products": sum(len(items) > 1 for items in users.values()),
            "unique_user_product_pairs": sum(map(len, users.values())),
            "skipped_invalid_records": sum(skipped.values()),
            "skipped_by_reason": dict(skipped),
            "first_skipped_line_by_reason": skipped_examples}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=PROJECT_ROOT / "data/raw/review/Electronics.jsonl")
    parser.add_argument("--strategy", choices=("first", "popular", "popularity_ranked", "interaction-focused"), default="first",
                        help="Catalogue selection strategy (must match prepare_catalogue.py).")
    parser.add_argument("--count", type=int, default=2000,
                        help="Catalogue product count, not a review limit (default: %(default)s).")
    parser.add_argument("--catalogue", type=Path,
                        help="Override the catalogue path selected by strategy and count.")
    parser.add_argument("--output", type=Path,
                        help="Override data/processed/review/<strategy-folder>/<count>_electronic/interactions.jsonl.")
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("Count must be a positive integer.")
    strategy_folder = "popularity_ranked" if args.strategy in ("popular", "popularity_ranked") else args.strategy
    catalogue = args.catalogue if args.catalogue is not None else (
        PROJECT_ROOT / f"data/processed/meta/{strategy_folder}/{args.count}_electronic/{args.count}_elec.jsonl"
    )
    output = args.output if args.output is not None else (
        PROJECT_ROOT / f"data/processed/review/{strategy_folder}/{args.count}_electronic/interactions.jsonl"
    )
    try:
        stats = prepare_reviews(args.input, catalogue, output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Error: {error}\n")
    output.with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
