# Product Search and Recommendation

A product discovery prototype for an electronics catalogue: search by text, explore similar products, and generate personalised recommendations from review-derived interaction history.

The project covers catalogue preparation, lexical search, collaborative recommendation, feature-aware candidate retrieval and a separately trained reranker. It uses Amazon Electronics metadata and reviews to develop and evaluate the system offline.

[Results and decision history](docs/Result.md) · [Running the project](docs/RUNNING.md) · [V3 architecture and inference](docs/V3_RERANKER.md)

## Product capabilities

| User task | Implementation | Current interface |
| --- | --- | --- |
| Find products from a text query | TF-IDF search over product text | Python, HTTP API and web demo |
| Explore products similar to an item | Item-to-item TF-IDF similarity | Python and HTTP API |
| Discover products from interaction history | Feature-aware two-tower retrieval followed by MLP reranking | V3 Python inference, HTTP API and web demo |
| Explore a dataset user's past interactions | Training-window reviewed products and timestamps | HTTP API and web demo |

V3 training, offline evaluation, unified Python inference, the HTTP API and a static frontend demo are implemented. The API constructs training-only user profiles, excludes prior interactions automatically and returns product details. See the [API guide](api/README.md) for available routes and the [frontend guide](frontend/README.md) for local setup and GitHub Pages deployment. A distributable serving bundle remains a separate delivery step.

## How recommendations work

```mermaid
flowchart LR
    H[Earlier user interactions] --> U[User tower]
    P[Product IDs, text and categories] --> I[Item tower]
    U --> R[Retrieval scores]
    I --> R
    R --> C[Top 200 candidates]
    C --> M[MLP reranker]
    H --> F[Text similarity and historical popularity]
    F --> M
    M --> O[Top 15 recommendations]
```

The retriever learns user and item representations for candidate discovery. The reranker receives both 32-dimensional tower outputs, the retrieval logit, history–item text similarity and normalised historical popularity. Its MLP maps `67 → 64 → 32 → 1` with ReLU between hidden layers.

The two models have separate training windows, configurations and checkpoints. Retrieval parameters stay frozen during reranker training; the models are composed at inference. Histories use strictly earlier events, and evaluation retains relevant items missed by retrieval as misses.

## demo

This is the demo of search and recommendation frontend.

![front page](docs/images/frontpage.png)

### Product Search

![Product search interface](docs/images/tf-idf_seraching.png)

### Personalised Recommendation

![Recommendation interface](docs/images/personalised_recommendation.png)

## Measured outcomes

**Search:** unigram TF-IDF achieved **0.7942 NDCG@10** on 30 queries with 747 pooled query/product judgments, outperforming the unigram-plus-bigram configuration. Recall is measured against the judged pool, not exhaustive catalogue relevance.

**Candidate retrieval:** adding product content and user-history features improved matched ID-only NN test Recall@200 from **8.87% to 11.87%**, using identical training windows and the same 1,634 eligible items. V3 also supports the full 2,000-item catalogue, where Recall@200 is **12.84%**.

**Final ranking:** on identical top-200 candidate pools for 6,966 test users:

| Metric | Retrieval order | With MLP reranking |
| --- | ---: | ---: |
| Recall@15 | 1.27% | **2.86%** |
| NDCG@15 | 0.00525 | **0.01428** |
| Precision@15 | 0.161% | **0.350%** |
| Hit Rate@15 | 2.28% | **4.98%** |

All **67,174 reserved events** contributed to reranker training. Validation NDCG@15 selected epoch 6; test metrics were computed after selection. Saved-checkpoint reevaluation reproduced the reported test metrics. These are offline benchmark outcomes, not measured conversion or customer-satisfaction improvements.

Full protocols, earlier baselines and artifact references are in the [results report](docs/Result.md).

## Engineering decisions

| Observed issue | Decision and evidence |
| --- | --- |
| Predicting review ratings did not produce strong product rankings | Evaluated against popularity and moved from rating regression to review-derived positive events and sampled ranking objectives. |
| More complex collaborative models could still rely on popularity | Compared MF, ID-only NN, popularity and MF with its latent interaction disabled. |
| ID-only retrieval could not represent unseen item IDs meaningfully | Added product text, categories and causal user-history features; measured the gain against a matched NN baseline. |
| Candidate discovery and top-15 ordering have different goals | Selected retrieval by Recall@200 and trained a separate BPR reranker selected by NDCG@15. |
| Repeated frozen feature computation increases training work | Cached item tower outputs, query vectors and candidate scalar features; assembled MLP inputs per batch. |
| Model/data mismatches can invalidate inference and comparisons | Saved split membership, feature fingerprints, model configurations, source snapshots and checkpoint provenance. |

## Dataset and interpretation

The prepared catalogue contains **2,000 products and 31,218 retained users**. The chronological split has 335,868 training, 12,196 validation and 11,599 test events; V3 reserves the later 67,174 training events for reranking.

The dataset contains reviews and product metadata. It provides no impression, viewing, click, cart or transaction event stream. A review is used as a positive interaction proxy; an unobserved item is not a confirmed dislike, and lack of a review does not establish lack of relevance. This limits both the behavioural signal available for training and the interpretation of offline recommendation metrics.

Cold-item retrieval remains a substantial limitation: approximately 48% of test interactions involve items unseen during retrieval training. Existing negative sampling also excludes held-out positive identities, catalogue selection uses dataset-wide activity, and both stages reuse the validation partition. These benchmark limitations are [documented explicitly](docs/V3_RERANKER.md#inherited-leakage-and-interpretation-limits). They constrain the claims made from the results; their individual effects have not all been isolated.

## Explore the implementation

| Area | Location |
| --- | --- |
| Catalogue, review and feature preparation | [scripts/](scripts/) |
| Data loading and chronological features | [src/data/](src/data/) |
| Retrieval and reranker training | [src/training/](src/training/) |
| Offline evaluation | [src/evaluation/](src/evaluation/) |
| Search and recommendation inference | [src/model_inference/](src/model_inference/) |
| HTTP API with V3 recommendations | [api/](api/) |
| Static search, recommendations and interaction-history demo | [frontend/](frontend/) |
| Tests | [test/](test/) |

Start with the [run guide](docs/RUNNING.md) for dependencies, artifact requirements, commands and current setup limitations. Generated datasets and model artifacts are excluded from Git; frozen releases and active experiment outputs are kept separately under `artifacts/release/` and `artifacts/workspace/` when available locally.
