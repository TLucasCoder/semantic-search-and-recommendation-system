"""Evaluate saved TF-IDF artifacts using labelled queries or a title self-retrieval proxy."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import load_npz

from src.data.loader import PROJECT_ROOT


def ranking_metrics(ranked_ids, relevance, k):
    """Grades > 0 are relevant; nDCG uses exponential graded gains."""
    positives = {item for item, grade in relevance.items() if grade > 0}
    if not positives:
        raise ValueError("Each query needs at least one positively judged product.")
    grades = [relevance.get(item, 0) for item in ranked_ids[:k]]
    hits = sum(grade > 0 for grade in grades)
    dcg = sum((2 ** grade - 1) / math.log2(rank + 2) 
              for rank, grade in enumerate(grades))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(rank + 2) 
               for rank, grade in enumerate(ideal))
    return {
        f"ndcg@{k}": dcg / idcg,
        f"recall@{k}": hits / len(positives),
        f"precision@{k}": hits / k,
        f"mrr@{k}": next((1 / (i + 1) for i, grade in enumerate(grades) if grade > 0), 0.0),
        f"hit_rate@{k}": float(hits > 0),
    }


def evaluate(model_dir, queries_path=None, k=10, limit=200, seed=42):
    if k < 1 or limit < 1:
        raise ValueError("k and limit must be positive.")
    vectorizer = joblib.load(model_dir / "vectorizer.joblib")
    matrix = load_npz(model_dir / "item_matrix.npz")
    catalogue = joblib.load(model_dir / "catalogue.joblib")
    ids, metadata = catalogue["item_ids"], catalogue["metadata"]
    if (matrix.shape != (len(ids), len(vectorizer.vocabulary_))
            or len(metadata) != len(ids) or len(set(ids)) != len(ids)):
        raise ValueError("Model, matrix and catalogue dimensions/IDs do not align.")
    if vectorizer.norm != "l2":
        raise ValueError("Dot-product scoring requires L2-normalized vectors.")
    known_ids = set(ids)
    if queries_path:
        queries = [json.loads(line) for line in 
                   queries_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        mode = "labelled_queries"
    else:
        eligible = [i for i, item in enumerate(metadata)
                    if isinstance(item.get("title"), str) and item["title"].strip()]
        indices = np.random.default_rng(seed).choice(eligible, size=min(limit, len(eligible)), replace=False)
        queries = [{"query_id": f"title-{int(i)}", "query": metadata[i]["title"],
                    "relevance": {ids[i]: 1}} for i in indices]
        mode = "title_self_retrieval_proxy"
    if not queries:
        raise ValueError("No evaluation queries found.")
    seen = set()
    for query in queries:
        qid = query["query_id"]
        if qid in seen or not isinstance(query["query"], str) or not query["query"].strip():
            raise ValueError("Query IDs must be unique and query text non-empty.")
        seen.add(qid)
        relevance = query["relevance"]
        if (not relevance or set(relevance) - known_ids
                or any(not isinstance(g, (int, float)) or not math.isfinite(g) or not 0 <= g <= 3
                       for g in relevance.values()) or not any(g > 0 for g in relevance.values())):
            raise ValueError(f"Invalid relevance labels for {qid}: use known IDs and grades 0-3, with a positive.")

    # Warm encoding, multiplication and ranking before recording query latency.
    warm = (matrix @ vectorizer.transform([queries[0]["query"]]).T).toarray().ravel()
    np.argsort(-warm, kind="stable")
    rows, latencies = [], []
    for query in queries:
        started = time.perf_counter()
        query_vector = vectorizer.transform([query["query"]])
        scores = (matrix @ query_vector.T).toarray().ravel()
        # Exclude zero matches; ties retain catalogue row order deterministically.
        ranked = [int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0][:k]
        latencies.append((time.perf_counter() - started) * 1000)
        ranked_ids = [ids[i] for i in ranked]
        rows.append({**query, "metrics": ranking_metrics(ranked_ids, query["relevance"], k),
                     "zero_vector": query_vector.nnz == 0,
                     "results": [{"item_id": ids[i], "score": float(scores[i]),
                                  "title": metadata[i].get("title", "")} for i in ranked]})
    summary = {
        "mode": mode, "queries": len(rows), "k": k, "seed": seed,
        "products": matrix.shape[0], "terms": matrix.shape[1],
        "metrics": {name: float(np.mean([row["metrics"][name] for row in rows])) for name in rows[0]["metrics"]},
        "zero_vector_queries": sum(row["zero_vector"] for row in rows),
        "no_result_queries": sum(not row["results"] for row in rows),
        "latency_ms": {"median": float(np.median(latencies)), "p95": float(np.percentile(latencies, 95))},
        "artifact_sha256": {name: hashlib.sha256((model_dir / name).read_bytes()).hexdigest()
                            for name in ("vectorizer.joblib", "item_matrix.npz", "catalogue.joblib")},
        "limitations": ("Titles are already indexed. This is an optimistic pipeline diagnostic, not independent relevance evaluation."
                        if not queries_path else "Unjudged products count as irrelevant; incomplete judgments can bias all metrics."),
    }
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "artifacts/tfidf")
    parser.add_argument("--queries", type=Path, help="JSONL with query_id, query and relevance {product_id: grade}.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts/tfidf/evaluation")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=200, help="Number of proxy queries; labelled queries are all evaluated.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary, rows = evaluate(args.model_dir, args.queries, args.k, args.limit, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
