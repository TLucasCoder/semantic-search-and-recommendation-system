# TF-IDF evaluation with pooling

Pool results from multiple retrieval runs, grade their relevance, then compare runs using the same judgments.

## 1. Prepare queries and runs

Create `data/evaluation/tfidf_queries.jsonl` with independent search needs, not copied product titles:

```json
{"query_id":"q01","query":"wireless headphones for running","intent":"Wireless headphones with a secure fit for exercise."}
```

Use diverse queries and keep development and final evaluation sets separate. Save different TF-IDF configurations in separate artifact directories, using identical product IDs and metadata.

## 2. Build the pool

Run from the project root. First create the unigram variant (`artifacts/workspace/tfidf` is the existing unigram/bigram model):

```powershell
python -m src.training.train_TF-IDF --max-ngram 1 --output artifacts/workspace/tfidf_unigrams
```

Both runs must use the same input catalogue; pass `--input` when using a custom dataset. Then build the pool:

```powershell
python -m src.evaluation.pool_tfidf --queries data/evaluation/tfidf_queries.jsonl --run bigrams=artifacts/workspace/tfidf --run unigrams=artifacts/workspace/tfidf_unigrams --depth 20 --output artifacts/workspace/evaluation/tfidf_pool
```

This merges each run's top 20 results per query, removes duplicates, and shuffles candidates reproducibly. Outputs:

- `judgments.csv`: product evidence and blank grades; run names, ranks and scores are hidden.
- `pool.json`: queries, pool membership, retrieval provenance and fingerprints. Keep separate from the assessor's sheet.

Use a new output directory for each pool version. Existing pools are protected from overwrite.

## 3. Grade relevance

Edit only `grade` in `judgments.csv`, judging each product against the query and intent:

| Grade | Meaning |
| --- | --- |
| 0 | Irrelevant or fails a required constraint |
| 1 | Partially meets the need |
| 2 | Meets the main need with minor uncertainty |
| 3 | Clearly satisfies the need |

Grade every row consistently. Blanks are unjudged, not zeros. Investigate missing evidence before assigning a grade.

## 4. Evaluate

```powershell
python -m src.evaluation.evaluate_tfidf --model-dir artifacts/workspace/tfidf --pool artifacts/workspace/evaluation/tfidf_pool/pool.json --judgments artifacts/workspace/evaluation/tfidf_pool/judgments.csv --k 10 --output artifacts/workspace/evaluation/tfidf_bigrams
```

Repeat for each model, changing `--model-dir` and `--output`. Evaluation requires `k <= depth`, matching catalogue metadata, complete pool judgments, and judgments for every returned result. If a new run retrieves unjudged products, expand and judge the pool, then rescore all runs.

`summary.json` contains aggregate metrics; `results.jsonl` contains per-query judgments, metrics and results:

- **nDCG@k:** graded ranking quality using gains `2^grade - 1`.
- **Precision, MRR and hit rate:** grades 1-3 count as relevant; precision divides by k even for short lists.
- **Recall@k:** recall relative to relevant products found in the pool, not the whole catalogue.
- **Diagnostics:** judgment coverage, zero-vector/no-result counts, latency and fingerprints.

Queries without positive judgments have null recall and nDCG and are excluded from those means; their other metrics remain zero. Pool depth and run diversity affect scores, so compare runs on a fixed pool. See [TREC pooling](https://trec.nist.gov/howto.html).

## Other modes and tests

`--queries` accepts labelled JSONL with a `relevance` mapping of product IDs to grades 0-3; unjudged results count as irrelevant. `--title-proxy` explicitly enables title self-retrieval as a pipeline diagnostic only.

```powershell
python -m unittest test.src.evaluation.test_evaluate_tfidf
```
