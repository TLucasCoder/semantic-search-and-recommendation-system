# V3 retrieval and reranking

V3 keeps the feature-aware retriever unchanged. The reranker is trained separately,
with its own configuration, optimiser, checkpoint and validation selection. Its
checkpoint contains only MLP weights, provenance, settings and a serving popularity
snapshot. Retrieval weights are loaded from a separate, fingerprint-verified file.

## Files and data flow

| File | Responsibility |
| --- | --- |
| `src/training/models/reranker_mlp.py` | Independent settings and `67 → 64 → 32 → 1` MLP |
| `src/data/reranker_features.py` | Frozen retrieval, strict-time context, compact candidate features and negative sampling |
| `src/training/train_reranker.py` | BPR training, validation selection and experiment outputs |
| `src/evaluation/evaluate_reranker.py` | Shared-pool retrieval/reranking comparison and standalone evaluation CLI |
| `src/model_inference/v3_inference.py` | Load both checkpoints and retrieve, then rerank |
| `src/model_inference/v3_service.py` | External-ID serving, fixed training-history profiles, exclusions and catalogue details |
| `api/main.py` | HTTP routes for V3 recommendations, profiles/history, product details and TF-IDF search |
| `test/src/training/test_reranker.py` | Architecture, gradient, chronology, ranking and end-to-end checks |

```text
existing feature bundle + trained retrieval checkpoint
    → verify fingerprints and dimensions
    → freeze every retrieval parameter; disable dropout with eval()
    → cache item tower outputs
    → causal user context → retrieval top 200 → compact frozen candidate cache
    → sampled positive/negative BPR pairs → optimise only the MLP
    → select highest validation NDCG@15 → restore selected weights → test once

inference: history → frozen retriever → top 200 → feature assembly → MLP → top 15
```

The pair feature order is fixed:

| Positions | Feature |
| --- | --- |
| 0–31 | User tower output, not the raw ID embedding |
| 32–63 | Item tower output, not the raw ID embedding |
| 64 | Raw retrieval dot product plus global, seen-user and seen-item biases |
| 65 | Cosine similarity between history text and item text; zero for a zero vector |
| 66 | Historical item count divided by the largest historical item count |

The MLP has `Linear(67,64), ReLU, Linear(64,32), ReLU, Linear(32,1)` and returns
raw logits. It has no sigmoid, output activation or trainable retrieval module.

## Training protocol

The existing `feature_data_v1` bundle provides 268,694 retrieval training events,
**67,174 reserved reranker training events**, 12,196 validation events and 11,599
test events. No new split is made. The trainer uses every reserved event that has
an eligible retrieved negative; events with no eligible negatives are counted in
each epoch's `skipped_no_eligible_negatives` field.

Training history text is rebuilt with the existing `build_user_text_profiles`
utility and checked against the prepared features. Only retrieval/reranker training
events with timestamps strictly less than the target timestamp contribute. Tied
events, the target and later events do not contribute. Previous user purchases are
excluded from retrieval candidates using the same strict time boundary.

Popularity uses counts from those same strictly earlier training events, normalised
by their maximum count (or one when history is empty). It never counts validation
or test events. During evaluation and default serving it uses the fixed snapshot
from both complete training windows.

For each target, retrieve the top 200 eligible catalogue items. Sample four
negatives with replacement from this pool, excluding the user's known positives
from all partitions, as in the existing sampler. Each draw has an 80% uniform /
20% popularity mixture; zero eligible popularity falls back to uniform. Negatives
are resampled each epoch. The positive's features are computed separately even
when retrieval misses it; this does not alter the retrieved pool. This lets BPR
use the reserved positive observations without inventing evaluation candidates.

The loss is the existing numerically stable `softplus(negative - positive)` BPR
implementation, averaged across pairs. Adam sees only MLP parameters. Frozen
embeddings and features have no autograd connection to retrieval parameters.

The compact CPU caches retain query vectors `[N,32]`, catalogue item vectors
`[I,32]`, candidate IDs `[N,200]`, and scalars `[N,200,3]`. They assemble 67-dimensional
features per minibatch. This avoids storing approximately 3.6 GB of expanded
training features. Cache files belong to the experiment's recorded provenance;
the trainer builds fresh caches for each new experiment directory.

## Evaluation protocol

Validation and test use the existing `RetrievalEvaluation` grouping: one query
per user with frozen history from both training windows, excluding training
purchases. All unseen held-out purchases for that user remain relevant.

The default candidate policy is the full known catalogue, matching the V3
retriever's catalogue-capable inference. `candidate_policy: "trained_items"` in
the JSON configuration enables its alternative trained-item policy. Within an
experiment, both rankings use exactly the same policy, candidate IDs, history
and exclusions. Retrieval-only preserves the candidate pool's retrieval order;
the MLP reorders that pool. Stable ties preserve item-index order in retrieval
and retrieval order in reranking.

Both report macro averages over users for Recall@15, NDCG@15, Precision@15 and
Hit Rate@15. Recall and ideal DCG denominators include **all** relevant targets,
including those absent from retrieval. Precision divides by 15 even for short
pools. Empty candidate pools receive zero. Missing positives are never injected
into evaluation pools. Retrieval Recall@200 is reported as a loose upper bound
on either model's end-to-end Recall@15.

Highest validation NDCG@15 selects the checkpoint; ties keep the earlier epoch.
Test cache construction and metric computation occur after selection and weight
restoration. Test metrics never enter the training or selection function.

## Commands and outputs

From the project root, using an environment with the existing PyTorch, NumPy,
scikit-learn, joblib and tqdm dependencies:

```powershell
python -m src.training.train_reranker --feature-dir artifacts/workspace/v3/feature_data_v1 --retrieval-checkpoint artifacts/workspace/v3/experiments/retrieval_v1/feature_nn/feature_two_tower_model.pth --output artifacts/workspace/v3/experiments/reranker_v1
```

Use a new output directory for each run. Settings live in the reranker model's
`TRAINING_CONFIG`; `--config path/to/overrides.json` supplies JSON overrides.
`--device cuda` moves retrieval and MLP computation to the GPU; caches remain on
CPU. Defaults use eight epochs, batch size 256, learning rate 0.001, weight decay
0.00008 and seed 42. Default ranking and candidate counts are 15 and 200.

Each experiment saves:

- `config.json`, `provenance.json`, and a snapshot of `source/src/`;
- `reranker_mlp.pth`, selected solely by validation NDCG;
- `history.json` with BPR loss, sample counts and both validation rankings each epoch;
- `validation_results.json`, `test_results.json`, and `summary.json`;
- `cache/reranker_train.pt`, `cache/validation.pt`, and `cache/test.pt`.

Standalone reevaluation verifies both checkpoint and bundle identities:

```powershell
python -m src.evaluation.evaluate_reranker --feature-dir artifacts/workspace/v3/feature_data_v1 --retrieval-checkpoint artifacts/workspace/v3/experiments/retrieval_v1/feature_nn/feature_two_tower_model.pth --reranker-checkpoint artifacts/workspace/v3/experiments/reranker_v1/reranker_mlp.pth --output artifacts/workspace/v3/experiments/reranker_v1/reevaluated_test.json
python -m unittest test.src.training.test_reranker -v
```

Programmatic inference:

```python
from src.model_inference.v3_inference import V3Recommender

pipeline = V3Recommender.from_checkpoints(retrieval_checkpoint, reranker_checkpoint, feature_dir)
results = pipeline.recommend(
    user_index, history_text_features, exclude_items=previous_and_unavailable_item_indices, k=15,
)
```

The caller supplies a mapped user index, a mean text vector constructed with the
existing preprocessor from strictly earlier purchases, and item indices to exclude.
Results contain item index, external product ID, raw reranker score and retrieval
logit. An optional normalised `popularity` vector supports an updated historical
snapshot. The default saved snapshot is intended for times after the training
window. Updating online history/popularity is the caller's responsibility.

For HTTP clients, the [API](../api/README.md) constructs the mean text history and
exclusions from both training windows at startup. Requests supply external user
and product IDs. Profiles remain fixed after the training window; unknown users
receive 404. Neither validation/test events nor HTTP requests update the snapshot.

## Inherited leakage and interpretation limits

- **Future positive identities:** existing negative sampling excludes all known
  purchases, including validation and test. This uses future labels to avoid false
  negatives. It is retained for consistency and is not a strictly prospective
  training experiment. Future identities only filter negatives, not history,
  popularity, retrieval pools or evaluation relevance denominators.
- **Shared validation:** the loaded retrieval checkpoint was already selected
  using this validation partition. Reranker selection reuses that validation set;
  it is not a fresh independent selection holdout. Test ranking metrics remain
  outside both selection procedures, although test identities affect sampling.
- **Dataset construction:** the existing interaction-focused catalogue and retained
  user/item mappings were prepared before this stage. Catalogue selection can
  reflect dataset-wide activity, and the minimum-user-history filter uses the
  whole original training window, including the reserved reranker period. These
  are inherited rather than reconstructed as time-varying availability snapshots.
- **Static metadata and feedback:** item text/category snapshots have no as-of
  availability dates; the original pipeline fits encoders on retrieval-window
  items but uses static metadata. Reviews are treated as positive purchases;
  unobserved negatives are not confirmed dislikes or logged impressions.
- **Frozen evaluation history:** validation/test events do not update history or
  popularity. Metrics describe the existing offline protocol, not an online replay.

## First full run

`artifacts/workspace/v3/experiments/reranker_v1` used the frozen feature-aware
checkpoint from `retrieval_v1` and the default settings above. All 67,174 reserved
events had eligible negatives and contributed in every epoch. Training BPR fell
from 0.299910 to 0.172284 across eight epochs. Validation selected **epoch 6** with
NDCG@15 **0.030300**; test results did not influence selection.

The test comparison uses 6,966 users and identical full-catalogue top-200 pools:

| Test metric | Retrieval only | Retrieval + reranking |
| --- | ---: | ---: |
| Recall@15 | 0.012653 | 0.028626 |
| NDCG@15 | 0.005252 | 0.014284 |
| Precision@15 | 0.001608 | 0.003503 |
| Hit Rate@15 | 0.022825 | 0.049813 |

Retrieval Recall@200 is **0.128385**, an upper bound shared by both rankings.
It agrees with the original retrieval evaluation within floating-point precision.
Standalone reevaluation from the saved checkpoints reproduced every reported test
metric exactly. `test_results.json` and `reevaluated_test.json` retain full precision.
The low retrieval coverage remains a material constraint on end-to-end recall.
