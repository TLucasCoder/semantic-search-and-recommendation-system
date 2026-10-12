# Collaborative filtering interaction preparation

## Existing subsets

`data/processed/meta/2000_electronic/2000_elec.jsonl` contains 2,000 product metadata records. `data/processed/review/2000_electronic/interactions.jsonl` contains 169,299 extracted review events linked by `parent_asin`; its adjacent statistics describe extraction, before deduplication.

The inspected `meta/5000_electronic`, `review/6000_electronic_review`, and `review/15000_electronic_review` folders are empty. They are preserved as separate placeholders; their names do not prove a data relationship. No catalogue was regenerated. `prepare_catalogue.py` currently defaults to an older output location without `meta/`; pass an explicit catalogue path rather than regenerating it for this task. `prepare_review.py` extracts raw events; the new script cleans an existing extraction without changing it.

## Reproduce

```powershell
python -B scripts/prepare_cf.py
python -B -m unittest discover -s test -p test_prepare_cf.py -v
```

The default output is `data/processed/review/2000_electronic/cf/`. Existing output directories are refused. For another run or catalogue, pass `--input`, `--catalogue`, and a fresh `--output-dir`.

Only Python's standard library is required. JSONL is streamed and SQLite stages user–product pairs on disk; user/item mappings and counts occupy memory proportional to distinct IDs. Outputs are staged before publication. Existing `data/processed/` Git exclusions cover the generated files.

## Policies and files

- Invalid JSON, non-object records, missing/blank IDs, nonfinite/out-of-range ratings, and invalid/missing timestamps are rejected and counted. Matching uses exact `parent_asin`, without substituting child `asin`. Timestamps must be nonnegative integer milliseconds within signed 64-bit range; booleans are rejected for ratings and timestamps.
- Keep the latest timestamp per user–product pair. Equal timestamps choose the higher rating, a deterministic tie-break rather than a claim about which conflicting event is correct. All ratings from 1 to 5 remain; no positive-only filtering or minimum-history pruning is applied.
- `interactions.jsonl`: unique pairs with original IDs, rating, timestamp, zero-based `user_index` and `item_index`, sorted by user then product.
- `users.jsonl`: user ID, integer index, and retained interaction count for every observed valid user.
- `items.jsonl`: catalogue product ID, integer index, and retained interaction count, including zero-interaction products.
- `summary.json`: source paths and SHA-256 hashes, policies, rejection/duplicate counts, degree histograms, density, and coverage. Indices follow lexicographic ID order and are reproducible for an identical ID set; adding IDs can change indices. Always load the mappings bundled with the dataset.

## Result and suitability

The existing extraction has no rejected records. Deduplication removes 2,325 events, leaving **166,974 pairs**, **165,305 users**, and **1,999 observed products** out of 2,000 catalogue products. Every retained product belongs to the catalogue.

User degrees: 163,711 users have one product; 1,527 have two; 59 have three; eight have four. Only **1,594 users (0.964%)** connect multiple products. Product counts range from zero to 30,679; 424 products have exactly one interaction, and one has none. Full per-ID counts and histograms are exported. The user-by-catalogue matrix is **99.9495% sparse**. Review volume or a reviews-to-products ratio alone cannot establish suitability: overlap is limited and item exposure is highly uneven.

The files support MF data loading and development, but do not establish a reliable evaluation cohort. No model was trained. Before temporal evaluation, split the **original event file** by time, then deduplicate within each split: using the full-period latest-review output can discard an earlier training review. Build training mappings and statistics from training data and handle unseen IDs explicitly. Measure overlap and coverage again after splitting or positive-rating filtering. Any later pruning must report users, products, and interactions removed, plus the resulting evaluation coverage.
