"""Evaluate TF-IDF with human relevance judgments; title diagnostics require explicit opt-in."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
import numpy as np
from src.evaluation.pool_tfidf import artifact_sha256, load_judgments, read_queries
from src.model.tfidf_inference import TFIDFSearch

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def ranking_metrics(ranked_ids, relevance, k):
    """Grades > 0 are relevant; nDCG uses exponential graded gains."""
    positives = {item for item, grade in relevance.items() if grade > 0}
    grades = [relevance.get(item, 0) for item in ranked_ids[:k]]
    hits = sum(grade > 0 for grade in grades)
    dcg = sum((2 ** grade - 1) / math.log2(rank + 2) 
              for rank, grade in enumerate(grades))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** grade - 1) / math.log2(rank + 2) 
               for rank, grade in enumerate(ideal))
    return {
        f"ndcg@{k}": dcg / idcg if idcg else None,
        f"recall@{k}": hits / len(positives) if positives else None,
        f"precision@{k}": hits / k,
        f"mrr@{k}": next((1 / (i + 1) for i, grade in enumerate(grades) if grade > 0), 0.0),
        f"hit_rate@{k}": float(hits > 0),
    }


def evaluate(model_dir, queries_path=None, k=10, limit=200, seed=42, *,
             pool_path=None, judgments_path=None, proxy=False):
    if type(k) is not int or type(limit) is not int or k < 1 or limit < 1:
        raise ValueError("k and limit must be positive.")
    if bool(pool_path) != bool(judgments_path):
        raise ValueError("Provide both pool_path and judgments_path.")
    if sum((bool(queries_path), bool(pool_path), bool(proxy))) != 1:
        raise ValueError("Choose pooled judgments, labelled queries, or explicit title proxy diagnostics.")
    model_dir = Path(model_dir)
    model = TFIDFSearch(model_dir)
    ids, metadata = model.item_ids, model.metadata
    known_ids = set(ids)
    if pool_path:
        queries, pool = load_judgments(pool_path, judgments_path, model)
        if k > pool["depth"]:
            raise ValueError("Evaluation k must not exceed pool depth.")
        mode = "pooled_judgments"
    elif queries_path:
        queries = read_queries(queries_path)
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
        if ((not relevance and not pool_path) or set(relevance) - known_ids
                or any(isinstance(g, bool) or not isinstance(g, (int, float)) or not math.isfinite(g) or not 0 <= g <= 3
                       for g in relevance.values())):
            raise ValueError(f"Invalid relevance labels for {qid}: use known IDs and grades 0-3.")

    # Warm encoding, multiplication and ranking before recording query latency.
    model.search(queries[0]["query"], k=k)
    rows, latencies = [], []
    for query in queries:
        started = time.perf_counter()
        results = model.search(query["query"], k=k)
        latencies.append((time.perf_counter() - started) * 1000)
        ranked_ids = [result["parent_asin"] for result in results]
        unjudged = [item for item in ranked_ids if item not in query["relevance"]]
        if pool_path and unjudged:
            raise ValueError(f"Unjudged top-{k} results for {query['query_id']}: {unjudged}. Expand and rejudge the pool.")
        rows.append({**query, "judged_results": len(ranked_ids) - len(unjudged),
                     "unjudged_results": len(unjudged), "metrics": ranking_metrics(ranked_ids, query["relevance"], k),
                     "zero_vector": model.vectorizer.transform([query["query"]]).nnz == 0,
                     "results": [{"item_id": result["parent_asin"], "score": result["score"],
                                  "title": result["title"]} for result in results]})
    averages = {}
    for name in rows[0]["metrics"]:
        values = [row["metrics"][name] for row in rows if row["metrics"][name] is not None]
        averages[name] = float(np.mean(values)) if values else None
    returned = sum(len(row["results"]) for row in rows)
    summary = {
        "mode": mode, "queries": len(rows), "k": k, "seed": seed,
        "products": model.matrix.shape[0], "terms": model.matrix.shape[1],
        "metrics": averages,
        "queries_without_positive_judgments": sum(not any(g > 0 for g in row["relevance"].values()) for row in rows),
        "judgment_coverage": (sum(row["judged_results"] for row in rows) / returned if returned else None),
        "zero_vector_queries": sum(row["zero_vector"] for row in rows),
        "no_result_queries": sum(not row["results"] for row in rows),
        "latency_ms": {"median": float(np.median(latencies)), "p95": float(np.percentile(latencies, 95))},
        "artifact_sha256": artifact_sha256(model_dir),
        "limitations": (
            "Recall and nDCG use pooled judgments, not exhaustive catalogue relevance. "
            "Pool composition and depth can bias comparisons. Queries with no judged positives "
            "are excluded from mean recall and nDCG; precision, MRR and hit rate include them."
            if pool_path else
            "Titles are indexed: this is only a pipeline diagnostic, not relevance evaluation."
            if proxy else "Unjudged products count as irrelevant; incomplete judgments can bias metrics."),
    }
    if pool_path:
        summary["pool"] = {"depth": pool["depth"], "runs": pool["runs"],
                           "pairs": len(pool["candidates"]),
                           "sha256": hashlib.sha256(Path(pool_path).read_bytes()).hexdigest(),
                           "judgments_sha256": hashlib.sha256(Path(judgments_path).read_bytes()).hexdigest()}
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=PROJECT_ROOT / "artifacts/workspace/tfidf")
    parser.add_argument("--pool", type=Path, help="pool.json from pool_tfidf.")
    parser.add_argument("--judgments", type=Path, help="Completed judgments.csv with grades 0-3.")
    parser.add_argument("--title-proxy", action="store_true", help="Explicit pipeline diagnostic only.")
    parser.add_argument("--queries", type=Path, help="JSONL with query_id, query and relevance {product_id: grade}.")
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts/workspace/tfidf/evaluation")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--limit", type=int, default=200, help="Number of proxy queries; labelled queries are all evaluated.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        summary, rows = evaluate(args.model_dir, args.queries, args.k, args.limit, args.seed,
                                 pool_path=args.pool, judgments_path=args.judgments, proxy=args.title_proxy)
    except ValueError as error:
        parser.error(str(error))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.output / "results.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
