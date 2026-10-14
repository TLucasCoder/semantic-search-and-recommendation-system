# Review-only interaction strategy

Run from the project root:

```cmd
python -B -m scripts.count_product_interactions
python -B -m scripts.prepare_catalogue --strategy interaction-focused --count 2000
python -B -m scripts.prepare_review --strategy interaction-focused --count 2000
python -B -m scripts.prepare_cf --strategy interaction-focused --count 2000
```

The counter scans the full raw Electronics review file once, using disk-backed SQLite to count distinct valid `user_id` values per `parent_asin`. Repeated reviews by the same user for a product count once. All ratings from 1–5 are included; valid IDs and nonnegative integer timestamps within signed 64-bit range are required, matching CF eligibility. Invalid records are skipped and reported. It also exports `review_event_count` before deduplication. Metadata and its `rating_number` never contribute to these counts.

Counts are saved in `data/processed/lookups/electronics/product_counts.jsonl`, with a sibling `.stats.json` recording rejection counts, duplicate events, source path, and SHA-256. Existing outputs are refused. Use `--input` and `--output` for other sources. For comparable selection, use the complete review file, not an already product-filtered subset. Counting can require substantial temporary disk space for distinct user–product pairs; progress prints every 100,000 valid events. No new dependencies are needed.

Catalogue selection uses counts only for ranking and metadata only to restrict selection to available products. Ties use descending product ID. Products without observed valid interactions are not selected. Counts are reused for any requested catalogue size; override their path with `prepare_catalogue --interaction-counts PATH`. The existing extractor preserves original metadata fields, including `rating_number`, without using it as this strategy's selection score. Interaction-focused catalogue records additionally include `interaction_count` (distinct reviewers) and `review_event_count` (valid review events before deduplication). Other strategies retain their existing record format.

Interaction-focused selection loads catalogue IDs, then reads counts sequentially until the requested number of matching products is found. Counts must be sorted by `interaction_count` descending, then product ID descending, as produced by the counter. Duplicate IDs and ordering violations are rejected in the portion read; the suffix after the final match is not inspected. Older unsorted count files must be sorted or regenerated. Metadata-popularity selection still uses a heap because raw metadata is unsorted.

Catalogue outputs use `meta/interaction-focused/<count>_electronic/`; extracted reviews and CF outputs use `review/interaction-focused/<count>_electronic/`. Existing `first` and `popular` strategies remain available; `popularity_ranked` is an alias for `popular`. Generated data remains Git-ignored.

This strategy improves alignment with observed review volume, but does not guarantee shared-user overlap. Inspect CF coverage after extraction. For temporal evaluation, derive selection counts from training-period reviews only, or explicitly disclose full-period selection; otherwise future interactions influence catalogue selection.
