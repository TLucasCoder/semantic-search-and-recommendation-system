# Versioned MVP plan

**Goal:** an Electronics search and recommendation system for learning and an ML / applied AI engineering portfolio.

**Deadline:** 14 October 2026. **Budget:** 4-6 hours/day; plan for 56 hours, including 8 hours of release buffer.

## Version progression

Each version is a working release with a learning objective and a comparison against earlier versions.

| Version | Adds | Learning objective | Schedule |
| --- | --- | --- | --- |
| **v0/v1 - Lexical + collaborative baseline** | Lexical search; review interaction loader; item-to-item collaborative filtering candidates; popularity fallback; evaluation harness | Understand retrieval, user–item signals, sparsity, and cold start | Days 1-6 |
| **v2 - Semantic MVP** | Pretrained embeddings, semantic search/neighbours, interactive demo | Compare lexical and semantic relevance and cost | Days 7-10 |
| **v2 - Release hardening** | Evaluation, documentation, review, fixes, demo recording | Deliver a reproducible system | Days 11-14 |
| **v3 - Hybrid** | Combine retrieval methods; evaluate reranking | Justify ranking complexity | After MVP |
| **v4 - Advanced personalization** | Stronger collaborative models, history weighting, and improved cold-start handling | Improve preference modelling and evaluate over time | After MVP |
| **v5 - Adaptation** | Targeted training and a second domain | Measure reuse and domain adaptation | After MVP |
| **v6 - Operations** | Reliable updates, monitoring, scaling, rollback | Meet explicit service targets | After MVP |

The two-week commitment ends at **v2**. Testing and reproducibility start in v0.

## Preserving versions

- Maintain one codebase with shared interfaces and selectable retrieval implementations. Earlier baselines remain runnable.
- Tag the combined reviewed baseline `v1-lexical-cf`, followed by `v2-mvp`. Preserve any already published tags unchanged; record later fixes separately.
- Record code revision, dataset manifest/checksum, configuration, dependencies, model revision, and results for each release.
- Compare versions using the same catalogue and evaluation protocol; identify any changes explicitly.
- Keep a short changelog: changes, rationale, results, failures. Commit scripts/manifests; exclude large data and indexes from Git.

## Data and evaluation

Use [Amazon Reviews 2023 Electronics](https://amazon-reviews-2023.github.io/) **product metadata and reviews**. Start with the existing 2,000-product catalogue; expand or revise selection if review coverage and shared-user overlap are insufficient. Document selection rules and freeze the same catalogue across comparisons.

### Combined v0/v1 recommendation pipeline

- Run `python scripts/prepare_review.py` to stream the raw reviews and retain only records whose `parent_asin` appears in the selected metadata. Output compact `user_id`, `parent_asin`, `rating`, and `timestamp` records plus coverage statistics. Keep all ratings at preparation time; a review is not automatically a positive preference.
- Before fitting, split interactions by a fixed chronological cutoff into training, development, and held-out periods. Resolve repeated user–product events within each split; exclude previously seen products from recommendation results. Fit similarity, popularity, and ID mappings on training data only.
- Start with item-to-item collaborative filtering: build a sparse user–item matrix from positive reviews (initial baseline: rating >= 4), compute cosine similarity between product columns, and keep top neighbours. For a known user, combine neighbours of positively reviewed products to generate candidates. For a selected product, use its collaborative neighbours.
- Retain lexical retrieval for query search. Collaborative filtering requires an item or user history and cannot answer an arbitrary text query alone. Use training-period popularity when history or collaborative neighbours are unavailable; v2 adds semantic candidates and content-based cold-start coverage.
- Audit users with multiple distinct products, products with reviews, positive-interaction coverage, and neighbour availability before choosing catalogue size. Do not cap each product's reviews independently without measuring the effect on shared-user overlap.
- Load the prepared records through an interaction loader when implementing the model; the preparation output alone is not a trained model or a fitted recommendation index.

- **Search:** 40 queries split into 20 development / 20 held out before tuning. Record relevance criteria, pool each version's top 10 results, and judge without showing system identity. Report nDCG@10 and failure examples, acknowledging incomplete judgments.
- **Annotation:** reserve 6-8 hours. Time a five-query pilot; reduce to 15/15 queries before holdout evaluation if needed. The user owns final labels.
- **Recommendations:** inspect five neighbours for 10 products; exclude the source product and duplicates. Evaluate personalized candidates with Recall@K and nDCG@K on future positive reviews against a training-popularity baseline. Report eligible-user counts, catalogue coverage, and cold-start results separately; freeze eligibility and candidate rules before tuning.
- **Performance:** measure warmed p95 latency including query encoding, startup/build time, and index size on stated hardware/load.
- **Holdout:** freeze configurations before final comparisons; keep test results out of tuning prompts. Disclose and remeasure correctness fixes.

Audit unsupported queries separately. Similarity scores are not confidence probabilities; catalogue prices are historical and compatibility is unverified.

## Agent-assisted development

- **Coordinator:** defines interfaces, assigns tasks, integrates changes, and verifies the system.
- **Implementation / verification agents:** own separate files and check acceptance criteria; parallelize independent work.
- **Review agent:** independently checks correctness, evaluation validity, and reproducibility.
- **Learning:** each version includes a walkthrough, worked example, and reproducible experiment explaining improvements or regressions.

Use small reviewed changes. Agents assist development; the product does not require a runtime agent.

## MVP completion

- [ ] Combined v0/v1 and v2 are reproducible and comparable.
- [ ] Demo supports lexical/semantic search, collaborative candidates for known histories/products, and cold-start fallbacks.
- [ ] Checks cover malformed data, empty queries, unknown IDs, duplicates, and index/catalogue mismatches.
- [ ] Report explains relevance, performance, and limitations.
- [ ] Clean setup, README, architecture summary, and demo recording are ready.
- [ ] Independent review findings are resolved or documented.

Reserve days 13-14 for fixes and release verification. If time slips, reduce catalogue size and UI polish, and defer hosting. Preserve version progression, evaluation, and a usable local demo. Training, ESCI integration, cross-domain experiments, and distributed infrastructure follow the MVP.
