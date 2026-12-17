# Results and engineering decisions

Updated: 17 December 2026. Recall, precision, and hit rate are percentages; NDCG/MRR use 0–1. Full metrics are linked. Generated artifacts are available locally and excluded from Git.

**Current result:** V3 improves matched NN test Recall@200 from **8.87% to 11.87%**. A separately trained reranker improves test NDCG@15 from **0.00525 to 0.01428** and Recall@15 from **1.27% to 2.86%** on identical candidate pools. Full-catalogue retrieval Recall@200 is **12.84%**, which bounds what the reranker can recover.

## Product goal and decision history

The goal is product discovery: support text search, similar-product exploration and personalised recommendations. The system was developed using reviews and product metadata, without logged impressions, clicks, views, carts or transaction events. Reviews supply a positive interaction proxy; they do not provide a complete record of user interest or exposure.

The main iterations addressed observed issues in the earlier approach:

| Finding | Engineering response | Evidence |
| --- | --- | --- |
| Better rating prediction did not imply better recommendation ranking | Evaluated ranking against popularity, then moved to review-derived positives and sampled ranking objectives. | V1 rating MF improved RMSE over the mean baseline but underperformed popularity on ranking. |
| Latent interactions might add little beyond learned popularity | Evaluated MF with its latent dot product disabled and compared MF/NN against popularity. | The softmax MF run achieved 14.97% Recall@200 versus 12.16% with its dot product disabled; this is evidence of a collaborative contribution in that run. |
| Sampling and objective choices affected rankings | Compared uniform/hybrid negatives and four/eight-negative softmax training. | Hybrid BPR changed recall and NDCG differently; four-negative NN outperformed its eight-negative counterpart in the recorded full-window run. |
| ID-only NN could not generalise its item IDs to unseen products | Added text/category features and causal history, then trained a matched ID-only baseline. | V3 improved matched Recall@200 by 3.00 percentage points; cold-item ranking remains limited. |
| Retrieval coverage and final ordering need different selection criteria | Separated frozen retrieval from a BPR-trained MLP reranker. | The reranker improved all four top-15 metrics using the exact same evaluation candidate pools. |

These experiments support the recorded design decisions under their stated protocols. They do not attribute the remaining error to every individual dataset factor or establish online product impact. The sections below retain the comparisons, including negative results and differences that prevent direct cross-version comparisons.

## Data and evaluation

- Amazon Electronics: 2,000 interaction-selected products; 31,218 users with at least eight **training** interactions.
- Chronological split: 335,868 train / 12,196 validation / 11,599 test interactions.
- V1 predicts ratings; v2/v3 treat every review as positive, regardless of rating, and sample unobserved negatives.
- Current selection: validation Recall@200 for retrieval; validation NDCG@15 for reranking. Relevant ineligible or unretrieved items count as misses.
- V3 trains retrieval on the earlier 268,694 events, reserving 67,174 for reranking. Validation/test histories use both training windows, never held-out events.
- Unobserved pairs are sampled as negatives, but they are not known dislikes or confirmed exposures. Missing behavioural logs constrain learning and the interpretation of offline relevance.

## V1: lexical search and rating prediction

### TF-IDF search

Sparse TF-IDF search; 30 queries, 747 pooled query/product judgments, K=10.

| Text features | NDCG@10 | Recall@10 | Precision@10 | MRR@10 | Hit rate@10 | Median latency |
|---|---:|---:|---:|---:|---:|---:|
| Unigrams | **0.7942** | **62.86%** | **60.33%** | **0.9222** | **100.00%** | **0.83 ms** |
| Unigrams + bigrams | 0.7570 | 58.60% | 58.00% | 0.8103 | 96.67% | 1.38 ms |

Unigrams won this benchmark. Recall covers pooled judgments, not exhaustive catalogue relevance; search and recommendation scores are separate tasks.

Sources: [unigrams](../artifacts/release/v1/evaluation/results/tfidf_unigrams/summary.json), [bigrams](../artifacts/release/v1/evaluation/results/tfidf/summary.json).

### Matrix factorisation

MF: 32-dimensional IDs + biases, MSE loss, Adam, 20 epochs, batch 1,024, learning rate 0.001, weight decay 0.0001, seed 42. Select by validation RMSE; rank ratings ≥3, excluding train/validation history.

| Rating metric | Validation | Test |
|---|---:|---:|
| RMSE | 1.2171 | 1.2542 |
| MAE | — | 0.8802 |
| R² | — | 0.0987 |
| Mean-rating baseline RMSE | — | 1.3462 |

| Ranker | Test Recall@15 | Test NDCG@15 |
|---|---:|---:|
| MF | 1.31% | 0.00675 |
| Popularity | **2.23%** | **0.00853** |

Ratings improved over the mean baseline, but ranking underperformed popularity, motivating implicit retrieval.

Sources: [settings and validation](../artifacts/release/v1/cf/matrix_factorization_model.json), [rating results](../artifacts/release/v1/evaluation/results/cf_ratings.json), [ranking results](../artifacts/release/v1/evaluation/results/cf_ranking.json).

## V2: implicit retrieval

### Approaches tried

- Added ID-only NN alongside MF: ID32 → ReLU64 → vector32 per tower; dot product + biases.
- Explored BCE and BPR, then switched to sampled softmax cross entropy: one positive versus its negatives. BPR is retained.
- Switched selection from NDCG to Recall@200; top-15 ordering moves to reranking.
- Resample negatives each epoch with replacement: currently 80% uniform / 20% training popularity; exclude known purchases across all partitions.
- Tested MF without its dot product, preserving biases, and a separately trained bias-only baseline.

### BPR negative-sampling experiment

MF: four negatives, ten epochs, batch 1,024, seed 42; select by validation NDCG@15. Historical hybrid sampling was **50/50**.

| Sampling | Best epoch | Val NDCG@15 | Test Recall@15 | Test NDCG@15 | Recall@15 without dot product |
|---|---:|---:|---:|---:|---:|
| Uniform | 3 | 0.01630 | 1.67% | **0.00748** | 1.13% |
| 50/50 hybrid | 1 | **0.01664** | **1.69%** | 0.00706 | 1.42% |
| Popularity baseline | — | — | **2.14%** | **0.00833** | — |

Hybrid sampling slightly improved recall but reduced test NDCG. [Saved comparison](../artifacts/workspace/negative_sampling_comparison/comparison.json).

### Softmax retrieval: four versus eight negatives

Full training partition; 32 factors, Adam, eight epochs, batch 256, learning rate 0.001, seed 42, 20% popularity sampling. Weight decay: MF `1e-6`; NN `8e-5`. Candidates: 1,927 trained items, excluding training history.

| Model | Negatives | Best epoch | Val Recall@200 | Test Recall@200 | Test NDCG@200 |
|---|---:|---:|---:|---:|---:|
| MF | 4 | 5 | 21.11% | 14.82% | **0.03367** |
| MF | 8 | 4 | **21.23%** | **14.97%** | 0.03314 |
| NN | 4 | 5 | **21.86%** | **15.74%** | **0.03392** |
| NN | 8 | 8 | 21.11% | 15.16% | 0.03200 |
| MF, dot product disabled | 8 | 4 | — | 12.16% | 0.02603 |
| Popularity baseline | — | — | — | 12.85% | 0.02802 |

Four-negative NN is the strongest recorded full-window run. Active configs use four negatives; release v2 preserves the **eight-negative** checkpoints. MF's small eight-negative gain is single-seed evidence.

At K=100, four-negative MF/NN achieved **9.12% / 9.31%** test recall; popularity achieved **8.03%**. Increasing K is not a model-only improvement.

Sources: [four-negative experiment](../artifacts/workspace/experiments/softmax_b256_k200/20261207_173317_UTC/comparison.json), [v2 release](../artifacts/release/v2/manifest.json), [MF ablation](../artifacts/release/v2/matrix_factorization/test_results.json).

## V3: feature-aware retrieval

### Feature construction

| Feature | Dimensions | Construction and purpose |
|---|---:|---|
| User/item IDs | 32 each | Learned collaborative preferences; unseen IDs contribute zero ID features. |
| Item text | 64 | Clean title + bullets → TF-IDF (up to 20,000 unigram/bigram terms) → SVD → L2 normalisation; product semantics. |
| Item category | 8 | Mean-pooled hierarchy-prefix embeddings; padding masked, unknown paths mapped to UNK; product-type context. |
| User history | 64 | Mean text vector of strictly earlier interactions; zero for empty history, ties excluded; content preferences. |

Preprocessing fits on the retrieval window's 1,634 observed items, then transforms all 2,000. Aggregate ratings, lifetime user totals, and product age are excluded.

User: **32 + 64 → 64 → 32**. Item: **32 + 64 + 8 → 64 → 32**. ReLU towers, dot product + biases, 10% training ID-feature dropout.

### Matched experiment

V3 and a fresh NN share 268,694 positives, four negatives, seed, eight epochs, batch size, optimiser settings, and exclusions. Both select on the **1,634 trained-item** catalogue; v3 also ranks all products.

| Model / candidate policy | Best epoch | Val Recall@200 | Test Recall@200 | Test NDCG@200 |
|---|---:|---:|---:|---:|
| NN / 1,634 trained items | 7 | 11.84% | 8.87% | 0.01841 |
| V3 / 1,634 trained items | 3 | **16.14%** | **11.87%** | **0.02508** |
| V3 / all 2,000 items | 3 | 17.34% | 12.84% | 0.02668 |

Matched gains: **+4.29 percentage points validation**, **+3.00 test (+33.8% relative)**. The smaller training window prevents a controlled comparison with full-window NN's 15.74% result.

Interpretation and remaining limits:

- Validation plateaued after epoch 3 while CE fell 1.0400 → 0.8220 by epoch 8: mild overfitting.
- Cold-item Recall@200 remains **2.11%**, despite full coverage.
- Trained-only candidates cover **51.63%** of test targets; full-catalogue eligibility alone does not guarantee relevance.
- All rows use shared-catalogue checkpoint selection. Full-catalogue validation peaked at epoch 7; test never selected checkpoints.
- Single seed. Negative exclusions use held-out positive identities; catalogue selection uses lifetime interactions. Both remain future-information limitations.

Sources: [summary](../artifacts/workspace/v3/experiments/retrieval_v1/summary.json), [epoch history and metrics](../artifacts/workspace/v3/experiments/retrieval_v1/comparison.json), [restored-checkpoint verification](../artifacts/workspace/v3/experiments/retrieval_v1/checkpoint_verification.json).

### Separate reranking

The retrieval checkpoint above stays unchanged and frozen. A separate `67 → 64 → 32 → 1` MLP uses 32-dimensional user and item tower outputs, the raw retrieval logit, history–item text cosine similarity and normalised historical popularity. ReLU separates hidden layers; the output is a raw ranking score.

All **67,174 reserved training events** had eligible retrieved negatives and contributed to BPR training. Histories and popularity use strictly earlier training events, excluding timestamp ties. Four negatives per target are drawn from the frozen retriever's top 200 using the existing uniform/popularity mixture and known-positive exclusions.

The eight-epoch run selected **epoch 6** by validation NDCG@15 (**0.030300**). Test ranking metrics were computed after restoring that checkpoint. Training BPR decreased from 0.299910 to 0.172284; its reduction is a training diagnostic, not the checkpoint-selection criterion.

Test results use **6,966 users**, identical full-catalogue top-200 candidate pools, and frozen training histories:

| Metric | Retrieval order | Retrieval + reranking |
| --- | ---: | ---: |
| Recall@15 | 1.27% | **2.86%** |
| NDCG@15 | 0.00525 | **0.01428** |
| Precision@15 | 0.161% | **0.350%** |
| Hit Rate@15 | 2.28% | **4.98%** |

Retrieval Recall@200 is **12.84%** for the shared pools. Missing positives are not injected: recall denominators and ideal DCG include relevant targets absent from retrieval. The improvement measures better ordering of the existing pool; it does not demonstrate better candidate discovery. Standalone evaluation from the saved checkpoints reproduced every reported test metric.

Sources: [experiment summary](../artifacts/workspace/v3/experiments/reranker_v1/summary.json), [training history](../artifacts/workspace/v3/experiments/reranker_v1/history.json), [validation](../artifacts/workspace/v3/experiments/reranker_v1/validation_results.json), [test](../artifacts/workspace/v3/experiments/reranker_v1/test_results.json), [saved-checkpoint reevaluation](../artifacts/workspace/v3/experiments/reranker_v1/reevaluated_test.json). See the [V3 implementation guide](V3_RERANKER.md) for the full feature and evaluation protocol.

### What the results establish

The matched retrieval comparison supports adding product content and user-history features to the ID-only approach. The reranking comparison supports separating candidate discovery from final ordering. Neither comparison establishes improved conversion, user satisfaction or performance on a fully observed shopping journey.

Review sparsity, missing exposure/behaviour logs and changing products restrict both available training signal and offline ground truth. Around **48% of test interactions** involve products unseen during retrieval training; cold-item retrieval remains the clearest unresolved modelling issue. The current measurements identify these constraints but do not quantify each one's independent contribution.

The existing protocol also has future-information limitations: held-out positive identities filter negative sampling, catalogue selection uses dataset-wide activity, and retrieval/reranking reuse the validation partition. These are distinct from missing behavioural data and remain explicit qualifications. Details are in [inherited leakage and interpretation limits](V3_RERANKER.md#inherited-leakage-and-interpretation-limits).

## Earlier diagnostics

Older cohorts/protocols; some referenced checkpoints were overwritten. Treat these as historical metrics.

| Experiment | Recorded result | Evidence |
|---|---|---|
| Initial rating grid: 16 factors, ten epochs, weight decay 0 / `1e-4` / `1e-3` | Validation RMSE: 1.4279 / 1.4435 / 1.4612 | [Grid](../artifacts/workspace/hyperparameter/results.json) |
| Unfiltered rating MF, relevance thresholds ≥3 / ≥4 / ≥5 | Test Recall@10: 0.50% / 0.53% / 0.56%; popularity: 2.47% / 2.49% / 2.51% | [Diagnostics](../artifacts/workspace/evaluation/cf_diagnostics.json) |
| Earlier rating MF, K=15 | Test recall 1.27%; NDCG 0.00638 | [Report](../artifacts/workspace/evaluation/cf_results.json) |
| Early implicit MF versus NN, K=10 | Test recall 1.29% / 0.75%; NDCG 0.00657 / 0.00413. Selection K differed. | [Comparison](../artifacts/workspace/evaluation/mf_vs_nn_k10.json) |
| Early implicit MF versus separately trained BCE bias-only model, K=15 | Test recall 1.40% / 1.07%; NDCG 0.00529 / 0.00417 | [Comparison](../artifacts/workspace/matrix_factorization/test_results_trained_bias_only.json) |
| Earlier offline implicit MF, excluding train + validation history | Test Recall@15 1.41%; NDCG@15 0.00531 | [Report](../artifacts/workspace/matrix_factorization/test_results_offline.json) |

## Implementation and delivery status

- **Implemented:** MF/NN/V3 retrieval share `train_cf.py`; the reranker has its own model, trainer and checkpoint. Unified V3 Python inference composes both stages. Conventional metrics, retrieval metrics and matched reranking evaluation remain separate responsibilities.
- **Latest verification:** 12 reranker tests and four selected retrieval regression checks passed. The tests cover input dimensions, gradient isolation, chronological features, candidate sampling, ranking behaviour, checkpoint selection and reloadable inference. Saved-checkpoint evaluation reproduced test metrics exactly.
- **Historical verification:** 69 training/evaluation regression tests passed after the earlier metric refactor. This is a historical result, not a claim that the current full suite passes: some legacy tests still import the absent `src.model` package. Experiment source snapshots are retained.
- **Preserved:** v1/v2 releases contain checkpoints, data mappings/splits, results, source, and checksums. V3 remains a workspace experiment.
- **HTTP API:** V3 now serves `/users/{user_id}/recommendations`, with training-only profiles, automatic exclusions and catalogue details. Profile listing, histories, product details, search and similarity routes are available. Thirteen API/service tests passed; a real-checkpoint HTTP smoke check reproduced direct V3 recommendations and scores.
- **Next delivery work:** prepare the compact serving bundle, complete setup/legacy-test cleanup and provide a user-facing demonstration. See [running and development](RUNNING.md) and the [API guide](../api/README.md) for environment, artifact and launch requirements.
