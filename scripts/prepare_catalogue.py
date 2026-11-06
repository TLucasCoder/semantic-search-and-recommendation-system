"""Extract Electronics metadata records (default: 2,000) without changing fields."""

import argparse
import heapq
import json
from itertools import islice
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/raw/metadata/meta_Electronics.jsonl"
DEFAULT_COUNT = 2000


def interaction_product_ids(source: Path, counts_file: Path, count: int = DEFAULT_COUNT) -> list[str]:
    """Take catalogue matches from counts sorted by (interaction_count, ID) descending."""
    if count <= 0:
        raise ValueError("Count must be a positive integer.")
    eligible = set()
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            product = json.loads(line).get("parent_asin")
            if isinstance(product, str) and product.strip():
                eligible.add(product)
    selected = []
    seen = set()
    previous = None
    with counts_file.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            product, value = row["parent_asin"], row["interaction_count"]
            if (not isinstance(product, str) or not product.strip()
                    or type(value) is not int or value < 1 or product in seen):
                raise ValueError("Counts must contain unique product IDs and positive integer interaction counts.")
            key = (value, product)
            if previous is not None and key > previous:
                raise ValueError("Counts must be sorted by interaction_count and product ID descending.")
            previous = key
            seen.add(product)
            if product in eligible:
                selected.append(product)
                if len(selected) == count:
                    return selected
    raise ValueError(f"Expected {count} products with review counts and metadata; found {len(selected)}.")


def popular_product_ids(source: Path, count: int = DEFAULT_COUNT) -> list[str]:
    """Select unique IDs by review count, then ID descending, using bounded memory."""
    if count <= 0:
        raise ValueError("Count must be a positive integer.")
    ranked = []
    selected = {}
    with source.open("r", encoding="utf-8") as raw_file:
        for line_number, record in enumerate(raw_file, start=1):
            try:
                item = json.loads(record)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}.") from error
            if not isinstance(item, dict):
                raise ValueError(f"Expected a product object on line {line_number}.")
            product_id = item.get("parent_asin")
            popularity = item.get("rating_number")
            if (not isinstance(product_id, str) or not product_id.strip()
                    or type(popularity) is not int or popularity < 0):
                continue
            candidate = (popularity, product_id)
            if product_id in selected:
                # Duplicate metadata IDs use their largest reported review count.
                if popularity <= selected[product_id]:
                    continue
                ranked.remove((selected[product_id], product_id))
                heapq.heapify(ranked)
                heapq.heappush(ranked, candidate)
                selected[product_id] = popularity
            elif len(ranked) < count:
                heapq.heappush(ranked, candidate)
                selected[product_id] = popularity
            elif candidate > ranked[0]:
                _, removed_id = heapq.heapreplace(ranked, candidate)
                del selected[removed_id]
                selected[product_id] = popularity
    if len(ranked) != count:
        raise ValueError(f"Expected {count} rankable products, but found only {len(ranked)}.")
    return [product_id for _, product_id in sorted(ranked, reverse=True)]


def extract_catalogue(
    source: Path, destination: Path, count: int = DEFAULT_COUNT,
    product_ids: list[str] | None = None,
    interaction_counts: Path | None = None,
) -> int:
    """Extract records; optionally attach review counts without changing metadata fields."""
    if count <= 0:
        raise ValueError("Count must be a positive integer.")
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output must be different files.")

    # JSONL stores one item per line; never load the entire raw catalogue.
    with source.open("r", encoding="utf-8") as raw_file:
        if product_ids is None:
            records = list(islice(raw_file, count))
        else:
            if len(product_ids) != count or len(set(product_ids)) != count:
                raise ValueError("Selected IDs must contain exactly count unique products.")
            wanted = set(product_ids)
            selected_records = {}
            selected_scores = {}
            for line_number, record in enumerate(raw_file, start=1):
                try:
                    item = json.loads(record)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on line {line_number}.") from error
                if not isinstance(item, dict):
                    raise ValueError(f"Expected a product object on line {line_number}.")
                product_id = item.get("parent_asin")
                if isinstance(product_id, str) and product_id in wanted:
                    score = item.get("rating_number")
                    score = score if type(score) is int and score >= 0 else -1
                    if product_id not in selected_records or score > selected_scores[product_id]:
                        selected_records[product_id] = record
                        selected_scores[product_id] = score
            records = [selected_records[key] for key in product_ids if key in selected_records]

    if len(records) != count:
        raise ValueError(
            f"Expected {count} records, but found only {len(records)}."
        )

    # Validate before writing so bad input does not replace an existing subset.
    for line_number, record in enumerate(records, start=1):
        try:
            item = json.loads(record)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number}.") from error
        if not isinstance(item, dict):
            raise ValueError(f"Expected a product object on line {line_number}.")

    if interaction_counts is not None:
        if destination.resolve() == interaction_counts.resolve():
            raise ValueError("Output must differ from the interaction counts file.")
        items = [json.loads(record) for record in records]
        wanted = {item["parent_asin"] for item in items}
        counts = {}
        with interaction_counts.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["parent_asin"] in wanted:
                    counts[row["parent_asin"]] = row
        for item in items:
            review_counts = counts[item["parent_asin"]]
            for field in ("interaction_count", "review_event_count"):
                value = review_counts[field]
                if type(value) is not int or value < 1:
                    raise ValueError(f"Invalid {field} for {item['parent_asin']}.")
                item[field] = value
        records = [json.dumps(item, ensure_ascii=False) for item in items]

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(record.rstrip("\r\n") + "\n")

    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--interaction-counts", type=Path,
                        default=PROJECT_ROOT / "data/processed/lookups/electronics/product_counts.jsonl",
                        help="Review-only counts generated by count_product_interactions.py.")
    parser.add_argument(
        "--strategy", choices=("first", "popular", "popularity_ranked", "interaction-focused", "user-focused"), default="first",
        help="Select first, metadata popularity, or review-only interaction-ranked products.",
    )
    parser.add_argument(
        "--count", type=int, default=DEFAULT_COUNT,
        help="Number of records to extract (default: %(default)s).",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Output path (default: data/processed/meta/<strategy-folder>/<count>_electronic/<count>_elec.jsonl).",
    )
    args = parser.parse_args()
    strategy_folder = "popularity_ranked" if args.strategy in ("popular", "popularity_ranked") else args.strategy
    output = args.output if args.output is not None else (
        PROJECT_ROOT / f"data/processed/meta/{strategy_folder}/{args.count}_electronic/{args.count}_elec.jsonl"
    )

    try:
        if args.strategy == "interaction-focused":
            product_ids = interaction_product_ids(args.input, args.interaction_counts, args.count)
        #elif args.strategy == "user-focused":
            #product_ids = user_product_ids(args.input, args.interaction_counts, args.count)
        else:
            product_ids = popular_product_ids(args.input, args.count) if strategy_folder == "popularity_ranked" else None
        count = extract_catalogue(args.input, output, args.count, product_ids,
                                  args.interaction_counts 
                                  if args.strategy in ("interaction-focused", "user-focused") else None)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Saved {count} items to {output}")


if __name__ == "__main__":
    main()
