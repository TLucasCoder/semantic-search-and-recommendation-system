"""Extract Electronics metadata records (default: 2,000) without changing fields."""

import argparse
import json
from itertools import islice
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data/raw/metadata/meta_Electronics.jsonl"
DEFAULT_COUNT = 2000


def extract_catalogue(
    source: Path, destination: Path, count: int = DEFAULT_COUNT
) -> int:
    """Read only the required records, validate them, and preserve their text."""
    if count <= 0:
        raise ValueError("Count must be a positive integer.")
    if source.resolve() == destination.resolve():
        raise ValueError("Input and output must be different files.")

    # JSONL stores one item per line; never load the entire raw catalogue.
    with source.open("r", encoding="utf-8") as raw_file:
        records = list(islice(raw_file, count))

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

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as output_file:
        for record in records:
            output_file.write(record.rstrip("\r\n") + "\n")

    return len(records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--count", type=int, default=DEFAULT_COUNT,
        help="Number of records to extract (default: %(default)s).",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Output path (default: data/processed/<count>_electronic/<count>_elec.jsonl).",
    )
    args = parser.parse_args()
    output = args.output if args.output is not None else (
        PROJECT_ROOT / f"data/processed/{args.count}_electronic/{args.count}_elec.jsonl"
    )

    try:
        count = extract_catalogue(args.input, output, args.count)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")

    print(f"Saved {count} items to {output}")


if __name__ == "__main__":
    main()
