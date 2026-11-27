"""Build a blinded relevance-judgment pool from saved TF-IDF runs."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path
from src.model.tfidf_inference import TFIDFSearch

def read_queries(path):
    queries = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
               if line.strip()]
    seen = set()
    for row in queries:
        if not isinstance(row, dict):
            raise ValueError("Each query must be a JSON object.")
        qid, text = row.get("query_id"), row.get("query")
        if (not isinstance(qid, str) or not qid.strip() or qid in seen
                or not isinstance(text, str) or not text.strip()):
            raise ValueError("Queries need unique non-empty string IDs and non-empty query text.")
        seen.add(qid)
    if not queries:
        raise ValueError("No evaluation queries found.")
    return queries


def catalogue_sha256(model):
    rows = sorted(zip(model.item_ids, model.metadata), key=lambda row: row[0])
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def artifact_sha256(directory):
    return {name: hashlib.sha256((Path(directory) / name).read_bytes()).hexdigest()
            for name in ("vectorizer.joblib", "item_matrix.npz", "catalogue.joblib")}


def build_pool(models, queries, depth=20, seed=42):
    """Return blinded rows and a provenance manifest; models maps run names to searchers."""
    if type(depth) is not int or depth < 1 or not models:
        raise ValueError("Use at least one run and a positive integer pool depth.")
    signatures = {catalogue_sha256(model) for model in models.values()}
    if len(signatures) != 1:
        raise ValueError("All pooling runs must use the same product IDs and metadata.")
    reference = next(iter(models.values()))
    metadata = dict(zip(reference.item_ids, reference.metadata))
    rows, provenance = [], []
    for query in queries:
        candidates = {}
        for name, model in models.items():
            for rank, result in enumerate(model.search(query["query"], k=depth), 1):
                item = result["parent_asin"]
                candidates.setdefault(item, []).append({"run": name, "rank": rank,
                                                        "score": result["score"]})
        for item in sorted(candidates):
            rows.append({"query_id": query["query_id"], "query": query["query"],
                         "intent": query.get("intent", ""), "item_id": item,
                         "product": json.dumps(metadata[item], ensure_ascii=False, sort_keys=True),
                         "grade": ""})
            provenance.append({"query_id": query["query_id"], "item_id": item,
                               "sources": candidates[item]})
    random.Random(seed).shuffle(rows)
    return rows, {"version": 1, "depth": depth, "seed": seed,
                  "catalogue_sha256": signatures.pop(),
                  "queries": [{key: row[key] for key in ("query_id", "query", "intent") if key in row}
                              for row in queries],
                  "runs": list(models), "candidates": provenance}


def load_judgments(pool_path, judgments_path, model):
    """Require exactly one integer grade per pooled pair; never turn blanks into negatives."""
    pool = json.loads(Path(pool_path).read_text(encoding="utf-8"))
    if catalogue_sha256(model) != pool["catalogue_sha256"]:
        raise ValueError("Judgment pool and evaluation catalogue do not match.")
    expected = {(row["query_id"], row["item_id"]) for row in pool["candidates"]}
    definitions = {row["query_id"]: row for row in pool["queries"]}
    labels = {}
    with Path(judgments_path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            pair = (row.get("query_id"), row.get("item_id"))
            grade = (row.get("grade") or "").strip()
            if pair not in expected or pair in labels or grade not in {"0", "1", "2", "3"}:
                raise ValueError(f"Invalid, duplicate, unknown or unjudged pool pair: {pair}.")
            definition = definitions[pair[0]]
            if (row.get("query") != definition["query"]
                    or row.get("intent", "") != definition.get("intent", "")):
                raise ValueError(f"Judgment query text or intent does not match the pool: {pair[0]}.")
            labels[pair] = int(grade)
    if set(labels) != expected:
        raise ValueError(f"Incomplete judgments: {len(expected - set(labels))} pooled pairs missing.")
    queries = [{**row, "relevance": {item: grade for (qid, item), grade in labels.items()
                                    if qid == row["query_id"]}} for row in pool["queries"]]
    return queries, pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=MODEL_DIR",
                        help="Repeat for different saved retrieval configurations on the same catalogue.")
    parser.add_argument("--depth", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any((args.output / name).exists() for name in ("judgments.csv", "pool.json")):
        parser.error("Pool output already exists; choose a new directory to preserve judgments and provenance.")
    directories = {}
    for spec in args.run:
        name, separator, directory = spec.partition("=")
        if not separator or not name or not directory or name in directories:
            parser.error("Each run must have a unique name and use NAME=MODEL_DIR.")
        directories[name] = Path(directory)
    for name, directory in directories.items():
        missing = [filename for filename in ("vectorizer.joblib", "item_matrix.npz", "catalogue.joblib")
                   if not (directory / filename).is_file()]
        if missing:
            parser.error(f"Run '{name}' is missing artifacts in {directory}: {', '.join(missing)}. "
                         "Train this run first with src.training.train_TF-IDF --output MODEL_DIR "
                         "--max-ngram 1 (unigrams) or 2 (unigrams and bigrams).")
    models = {name: TFIDFSearch(directory) for name, directory in directories.items()}
    rows, manifest = build_pool(models, read_queries(args.queries), args.depth, args.seed)
    manifest["artifacts"] = {name: artifact_sha256(directory) for name, directory in directories.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    # Exclusive creation prevents overwriting completed human judgments.
    with (args.output / "judgments.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["query_id", "query", "intent", "item_id", "product", "grade"])
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "pool.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Pooled {len(rows)} query/product pairs from {len(models)} runs. Fill grades 0–3 in judgments.csv.")


if __name__ == "__main__":
    main()
