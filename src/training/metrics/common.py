"""Shared binary ranking formulas."""

import math


def ranking_metrics(ranked_ids, relevant, k=15):
    """Binary relevance; precision divides by k even for short result lists."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or not relevant:
        raise ValueError("k must be a positive integer and relevant items must be nonempty.")
    hits = [item in relevant for item in ranked_ids[:k]]
    discounts = [1 / math.log2(rank + 2) for rank in range(k)]
    return {
        f"ndcg@{k}": sum(hit * d for hit, d in zip(hits, discounts)) /
                     sum(discounts[:min(k, len(relevant))]),
        f"recall@{k}": sum(hits) / len(relevant),
        f"precision@{k}": sum(hits) / k,
        f"hit_rate@{k}": float(any(hits)),
    }
