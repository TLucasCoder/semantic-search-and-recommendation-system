# TF-IDF evaluation

Run from the project root:

```powershell
python -m src.training.train_TF-IDF
python -m src.evaluation.evaluate_tfidf
python -m unittest discover -s test -p test_evaluate_tfidf.py
```

Training builds TF-IDF vectors from product metadata. Evaluation transforms queries
with the saved vectorizer, ranks products by cosine similarity, and returns up to
10 positive-score matches. Queries without matching vocabulary return no results.

## Metrics

Metrics are calculated per query, then averaged equally. Grades above zero count
as relevant; unjudged products count as irrelevant.

| Metric | Meaning |
| --- | --- |
| nDCG@10 | Graded ranking quality relative to the ideal ranking; gain `2^grade - 1`, discounted by `log2(rank + 1)`. Best score: 1. |
| Recall@10 | Relevant products retrieved / all labelled relevant products |
| Precision@10 | Relevant products retrieved / 10, even if fewer results are returned |
| MRR@10 | Reciprocal rank of the first relevant result; zero if absent |
| Hit rate@10 | Fraction of queries with a relevant top-10 result |
| Latency | Warm median/p95 query encoding, scoring and ranking time; excludes model loading and report writing |

## Recorded results

Default evaluation samples 200 product titles without replacement using seed 42.
Each title's source product is its only labelled relevant result.

| Measure | Result |
| --- | ---: |
| Products / features | 2,000 / 192,857 |
| nDCG@10 | 0.9926 |
| Recall@10 / Hit rate@10 | 1.0 / 1.0 |
| Precision@10 | 0.1 |
| MRR@10 | 0.99 |
| Median / p95 latency | 1.406 / 1.601 ms |
| Queries with no results | 0 |

**This is a pipeline check, not independent search-quality evaluation.** Titles
already appear in the index, making scores optimistic. With one labelled positive
per query, precision@10 cannot exceed 0.1. Other matches may also be relevant.
Timings vary with machine and load.

## Evaluate real queries

Create UTF-8 JSONL with one query per line. Replace the placeholder IDs with real
catalogue `parent_asin` values:

```json
{"query_id":"dev-001","query":"wireless headphones","relevance":{"PRODUCT_A":3,"PRODUCT_B":0}}
```

Use unique query IDs and grades **0 = irrelevant, 1 = marginal, 2 = relevant,
3 = highly relevant**. Each query needs at least one positive label. Incomplete
judgments can bias metrics.

```powershell
python -m src.evaluation.evaluate_tfidf --queries data/evaluation/dev_queries.jsonl --output artifacts/tfidf/evaluation_dev
```

Use separate development and held-out query files. Tune on development only, then
freeze settings before held-out evaluation. The script does not create these splits.
Audit queries with no relevant catalogue products separately.

## Outputs and options

Models are saved in `artifacts/tfidf`. Default reports go to
`artifacts/tfidf/evaluation`: `summary.json` contains aggregate metrics and model
hashes; `results.jsonl` contains per-query labels, metrics and ranked products.
Reruns overwrite reports.

Options: `--model-dir` selects the model, `--k` changes the cutoff (default 10), and
`--limit`/`--seed` control title sampling (defaults 200/42). Supplying `--queries`
evaluates every query in that file instead of sampling titles.
