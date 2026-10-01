# Versioned MVP plan

**Goal:** an Electronics search and recommendation system for learning and an ML / applied AI engineering portfolio.

**Deadline:** 14 October 2026. **Budget:** 4-6 hours/day; plan for 56 hours, including 8 hours of release buffer.

## Version progression

Each version is a working release with a learning objective and a comparison against earlier versions.

| Version | Adds | Learning objective | Schedule |
| --- | --- | --- | --- |
| **v0 - Baseline** | Query -> process -> keyword score -> rank; data loader and evaluation harness | Understand the complete pipeline | Days 1-4 |
| **v1 - Lexical** | Better text scoring and similar-product recommendations | Understand term weighting and content similarity | Days 5-6 |
| **v2 - Semantic MVP** | Pretrained embeddings, semantic search/neighbours, interactive demo | Compare lexical and semantic relevance and cost | Days 7-10 |
| **v2 - Release hardening** | Evaluation, documentation, review, fixes, demo recording | Deliver a reproducible system | Days 11-14 |
| **v3 - Hybrid** | Combine retrieval methods; evaluate reranking | Justify ranking complexity | After MVP |
| **v4 - Personalization** | User histories, collaborative signals, cold-start fallbacks | Model preferences and evaluate over time | After MVP |
| **v5 - Adaptation** | Targeted training and a second domain | Measure reuse and domain adaptation | After MVP |
| **v6 - Operations** | Reliable updates, monitoring, scaling, rollback | Meet explicit service targets | After MVP |

The two-week commitment ends at **v2**. Testing and reproducibility start in v0.

## Preserving versions

- Maintain one codebase with shared interfaces and selectable retrieval implementations. Earlier baselines remain runnable.
- Tag reviewed releases: `v0-baseline`, `v1-lexical`, `v2-mvp`. Keep published tags unchanged; record later fixes separately.
- Record code revision, dataset manifest/checksum, configuration, dependencies, model revision, and results for each release.
- Compare versions using the same catalogue and evaluation protocol; identify any changes explicitly.
- Keep a short changelog: changes, rationale, results, failures. Commit scripts/manifests; exclude large data and indexes from Git.

## Data and evaluation

Use [Amazon Reviews 2023 Electronics](https://amazon-reviews-2023.github.io/) **product metadata**. Target 5,000-10,000 deduplicated products; verify access on day 1 and fall back to a reproducible 1,000-product subset if necessary. Document selection rules. MVP recommendations mean similar products; personalization starts in v4.

- **Search:** 40 queries split into 20 development / 20 held out before tuning. Record relevance criteria, pool each version's top 10 results, and judge without showing system identity. Report nDCG@10 and failure examples, acknowledging incomplete judgments.
- **Annotation:** reserve 6-8 hours. Time a five-query pilot; reduce to 15/15 queries before holdout evaluation if needed. The user owns final labels.
- **Recommendations:** inspect five neighbours for 10 products; exclude the source product and duplicates.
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

- [ ] v0, v1, and v2 are reproducible and comparable.
- [ ] Demo supports lexical/semantic search and similar-product discovery.
- [ ] Checks cover malformed data, empty queries, unknown IDs, duplicates, and index/catalogue mismatches.
- [ ] Report explains relevance, performance, and limitations.
- [ ] Clean setup, README, architecture summary, and demo recording are ready.
- [ ] Independent review findings are resolved or documented.

Reserve days 13-14 for fixes and release verification. If time slips, reduce catalogue size and UI polish, and defer hosting. Preserve version progression, evaluation, and a usable local demo. Training, ESCI integration, cross-domain experiments, and distributed infrastructure follow the MVP.
