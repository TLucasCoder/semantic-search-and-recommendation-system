"""Count distinct valid reviewers per parent_asin using review data only."""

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
DEFAULT_COUNTS = ROOT / "data/processed/lookups/electronics/product_counts.jsonl"


def count_product_interactions(source: Path, destination: Path) -> dict:
    """Stream events; deduplicate on disk. Refuse to replace existing outputs."""
    source, destination = Path(source), Path(destination)
    stats_path = destination.with_suffix(".stats.json")
    if destination.exists() or stats_path.exists():
        raise ValueError("Counts or statistics already exist; choose another output path.")
    if source.resolve() in {destination.resolve(), stats_path.resolve()}:
        raise ValueError("Outputs must differ from input.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=destination.parent) as folder:
        staged = Path(folder)
        with closing(sqlite3.connect(staged / "counts.sqlite")) as db:
            db.execute("CREATE TABLE pairs (product TEXT, user TEXT, PRIMARY KEY(product,user)) WITHOUT ROWID")
            db.execute("CREATE TABLE products (product TEXT PRIMARY KEY, events INTEGER NOT NULL) WITHOUT ROWID")
            with source.open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    stats["input_records"] += 1
                    try:
                        row = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        stats["malformed_json"] += 1
                        continue
                    if not isinstance(row, dict):
                        stats["invalid_record"] += 1
                        continue
                    product, user = row.get("parent_asin"), row.get("user_id")
                    rating, timestamp = row.get("rating"), row.get("timestamp")
                    if (not isinstance(product, str) or not product.strip()
                            or not isinstance(user, str) or not user.strip()
                            or type(rating) not in (int, float) or not 1 <= rating <= 5
                            or not math.isfinite(rating)
                            or type(timestamp) is not int or not 0 <= timestamp <= 9223372036854775807):
                        stats["invalid_record"] += 1
                        continue
                    db.execute("INSERT OR IGNORE INTO pairs VALUES (?, ?)", (product, user))
                    db.execute("INSERT INTO products VALUES (?, 1) ON CONFLICT(product) DO UPDATE SET events=events+1", (product,))
                    stats["valid_review_events"] += 1
                    if stats["valid_review_events"] % 100000 == 0:
                        db.commit()
                        print(f"Scanned {stats['input_records']:,} reviews", flush=True)
            db.commit()
            stats["unique_interactions"] = db.execute("SELECT COUNT(*) FROM pairs").fetchone()[0]
            stats["products"] = db.execute("SELECT COUNT(*) FROM products").fetchone()[0]
            if not stats["products"]:
                raise ValueError("No valid review interactions found.")
            with (staged / "counts.jsonl").open("w", encoding="utf-8", newline="\n") as output:
                for product, interactions, events in db.execute("""SELECT p.product, COUNT(*), r.events
                        FROM pairs p JOIN products r ON p.product=r.product
                        GROUP BY p.product ORDER BY COUNT(*) DESC, p.product DESC"""):
                    output.write(json.dumps({"parent_asin": product, "interaction_count": interactions,
                                             "review_event_count": events}) + "\n")
            summary = dict(stats)
            summary.update(source=str(source.resolve()), source_sha256=digest.hexdigest(),
                           count_policy="Distinct user_id per parent_asin among valid review events; all ratings 1–5. No metadata used.",
                           duplicate_events=stats["valid_review_events"] - stats["unique_interactions"])
            (staged / "stats.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (staged / "counts.jsonl").rename(destination)
        (staged / "stats.json").rename(stats_path)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/review/Electronics.jsonl")
    parser.add_argument("--output", type=Path, default=DEFAULT_COUNTS)
    args = parser.parse_args()
    try:
        summary = count_product_interactions(args.input, args.output)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved counts for {summary['products']:,} products; {summary['unique_interactions']:,} unique interactions to {args.output}")


if __name__ == "__main__":
    main()
