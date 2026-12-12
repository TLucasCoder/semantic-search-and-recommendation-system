# Product Search and Recommendation

A prototype using Amazon Electronics metadata and reviews for TF-IDF product search and collaborative recommendations.

## Implemented

- **Data preparation:** extract catalogue products and matching reviews, validate records, deduplicate user/product pairs, and create ID mappings.
- **TF-IDF:** search product text and retrieve similar products using unigrams and bigrams.
- **Collaborative filtering:** PyTorch matrix factorisation and two-tower neural models train with sampled softmax cross entropy over one positive and its sampled negatives. The existing `bpr_loss` function remains available for future use.
- **Without-embeddings comparison:** evaluate the same MF model with its latent dot product disabled, keeping its learned global offset and user/item biases. This comparison performs no additional training. Existing bias-only checkpoints remain available for historical comparisons.
- **User filtering:** retain users meeting a minimum training-interaction count, compact their indices, and preserve the original chronological split boundaries.
- **Implicit interactions:** every recorded review is an observed purchase (`1`), regardless of its rating. Unobserved pairs supply negative labels (`0`); confidence and satisfaction are not encoded. Source datasets remain unchanged.
- **Negative sampling:** `sample_negative_interactions` resamples four negatives per positive each epoch, with replacement. Training groups each positive with its negatives for cross entropy. `popularity_ratio` is currently `0.2`: 20% popularity-weighted draws and 80% uniform draws in expectation. Popularity uses training counts; sampling falls back to uniform when eligible popularity is zero. All known train/validation/test purchases are excluded from negatives. Users with no unobserved items raise an error. Binary and pairwise sampling modes remain available.
- **Validation:** BCE and ranking metrics for MF with and without embeddings, plus popularity ranking metrics, are displayed and saved every epoch under `no_grad()`. Highest validation Recall@K selects the saved MF or NN model; all held-out reviews are relevant.
- **Evaluation:** after training (or grid search), the selected checkpoint's test BCE, Brier score, and NDCG/recall/precision/hit rate against a popularity baseline are displayed and saved using its verified split.
- **API:** FastAPI endpoints for search, similar products, user recommendations, and health checks.

## Run

Generated outputs live under one root:

```text
artifacts/
  release/v1/     # Frozen models, data snapshots, source, and evaluation results
  release/v2/     # Frozen implicit MF and ID-only NN checkpoints and verified results
  workspace/      # Active training runs, experiments, and evaluation pools
```

Training, inference, and evaluation defaults use `artifacts/workspace/`.
Release files preserve their original provenance and checksums. To evaluate v1,
pass `--checkpoint artifacts/release/v1/cf/matrix_factorization_model.pth`;
the loader resolves bundled mappings and split files after relocation.

V2 packages the existing workspace MF and NN runs without retraining. Its
`README.md` documents bundled mappings, splits, actual training settings, and
verification commands. `python -m scripts.package_v2` creates the bundle and
refuses to overwrite an existing release.

Run commands from the project root with PyTorch, NumPy, SciPy, scikit-learn, joblib, and tqdm installed. The API additionally requires `api/requirements.txt`.

Prepare an interaction-ranked catalogue and CF data:

```powershell
python -m scripts.count_product_interactions
python -m scripts.prepare_catalogue --strategy interaction-focused --count 2000
python -m scripts.prepare_review --strategy interaction-focused --count 2000
python -m scripts.prepare_cf --strategy interaction-focused --count 2000
```

Train and evaluate:

```powershell
python -m src.training.train_TF-IDF
python -m src.evaluation.evaluate_tfidf --pool artifacts/workspace/evaluation/tfidf_pool/pool.json --judgments artifacts/workspace/evaluation/tfidf_pool/judgments.csv
python -m src.training.train_cf --output artifacts/workspace/matrix_factorization_min15
python -m src.training.train_cf --model nn
python -m src.evaluation.evalaute_cf
```

Train v3 and a matched ID-only NN baseline using the prepared feature bundle:

```powershell
python -m src.training.train_cf --model v3 --compare-nn --feature-dir artifacts/workspace/v3/feature_data_v1 --output artifacts/workspace/v3/experiments/retrieval_v2
```

`train_cf.py` is the single training entry point for MF, NN, and v3. Use
`--model v3` (or `feature_nn`) with `--feature-dir` for the feature-aware model;
add `--compare-nn` for the matched baseline. Use `--model nn --feature-dir ...`
to train that baseline alone. Choose a new output directory for each experiment.
Both models train on
`retrieval_train`; the later `reranker_train` window is reserved. Validation and
test use frozen history from both training windows. Checkpoint selection uses
Recall@200 on their common trained-item catalogue; v3 also reports full-catalogue
rankings. Settings live separately in `models/feature_two_tower_nn.py` and
`models/two_tower_nn.py`. Candidate/history alignment lives in `retrieval_batches.py`,
pipeline evaluation in `metrics/retrieval_rerank.py`, and the shared training loop in `train_cf.py`.
Each experiment saves source, feature fingerprints, configs, epoch history,
selected checkpoints, and a `comparison.json` report.

Edit `TRAINING_CONFIG`, `GRID_SEARCH_CONFIG`, and `BATCH_SIZE` in `src/training/models/matrix_factorisation.py` or `src/training/models/two_tower_nn.py` for the chosen model. Edit `MIN_USER_INTERACTIONS` in `src/data/loader.py` for the history threshold. Set `negative_ratio` (currently `4`), `popularity_ratio` (currently `0.2`, range `0.0` to `1.0`), and `seed` in the model config to control sampling. These settings are recorded in model metadata and also apply to grid search. Add `--prepare_split_only` to prepare CF data without training.

Choose `--model mf` (the default) or `--model nn` for the two-tower neural model. Tqdm displays the active model and epoch. Without `--output`, MF writes to `artifacts/workspace/matrix_factorization` and NN writes to `artifacts/workspace/two_tower_nn`. Both options support `--grid_search` and use their own configuration. NN checkpoints are named `two_tower_nn_model.pth` and `two_tower_nn_model.json`.

The MF output directory contains:

```text
matrix_factorization_model.pth   # Best checkpoint
matrix_factorization_model.json  # Settings, selected epoch, and metric history
split.pt                         # Saved observed-only binary train/validation/test tensors
split.users.jsonl                # Compact user mapping
test_results.json                # MF with/without embeddings: test BCE and ranking metrics
```

Recommendation evaluation is partitioned by protocol under `src/training/`:

```text
training/
  train_cf.py
  retrieval_batches.py
  models/
    __init__.py
    matrix_factorisation.py
    two_tower_nn.py
    feature_two_tower_nn.py
  metrics/
    __init__.py
    common.py
    conventional.py
    retrieval_rerank.py
```

| Module | Responsibility |
|---|---|
| `metrics/conventional.py` | Conventional MF/NN evaluation: BCE/Brier diagnostics, ranking, popularity, warm/cold groups, MF ablation, and checkpoint evaluation. |
| `metrics/retrieval_rerank.py` | V3 pipeline evaluation: frozen user histories, batched retrieval scoring, candidate policies, and coverage. Reranking evaluation will be added with the reranker. |
| `metrics/common.py` | Shared binary ranking helper: recall, precision, NDCG, and hit rate. |

The offline CLI remains in `src/evaluation/evalaute_cf.py`; it delegates metric calculation to `metrics/conventional.py`. Its history excludes both training and validation interactions, while conventional training-time evaluation excludes training history only. Frozen v1 retains its original rating metrics in its source snapshot. TF-IDF search evaluation remains separate.

Checkpoint selection and grid search maximise validation Recall@K, recorded as `best_validation_recall`; NDCG remains a diagnostic. Grid results are sorted by validation recall. Conventional training calls `evaluate_test` from `src/training/metrics/conventional.py` once after checkpoint selection and writes `<output>/test_results.json`. It uses the same `evaluate_metrics` and training-history exclusions as validation. Full MF results are at the top level; the same checkpoint evaluated without its latent dot product is under `without_embeddings`. Both include BCE and `recommendations` with coverage and warm/cold groups. Per-epoch validation comparisons are saved as `history[].validation_without_embeddings` in the model JSON. The training command and grid search support both MF and NN. NN test reports contain BCE and ranking metrics; the embedding ablation comparison applies only to MF. The separate offline evaluator defaults to `matrix_factorization_min15`, writes `artifacts/workspace/evaluation/cf_results.json`, and excludes both training and validation history. Use `--checkpoint` for another run; align evaluation K and history exclusions when comparing results. Existing rating checkpoints require retraining for the implicit objective; regenerate saved splits from the unchanged prepared data. Frozen v1 source and artifacts retain their original rating semantics.

Run tests or start the API:

```powershell
python -m unittest discover -s test -t .
uvicorn api.main:app --reload
```

Tests mirror the source and script directories:

```text
test/
  src/
    data/          # CF loading and saved splits
    training/      # CF training
    evaluation/    # CF and TF-IDF evaluation
  scripts/         # Data preparation and interaction strategy
```

Keep `-t .` when discovering tests so imports resolve from the project root. To run one group or file:

```powershell
python -m unittest discover -s test/src/data -t .
python -m unittest test.scripts.test_prepare_cf
```

API model locations can be set through `TFIDF_MODEL_DIR`, `MF_CHECKPOINT`, `MF_USERS_PATH`, and `MF_ITEMS_PATH`. Filtered CF checkpoints require their matching compact users mapping.

## Evaluation notes

The loader preserves the chronological split and user filtering on observed reviews only. Negatives exist only in each epoch loader and are never saved into the observed split. `train_cross_entropy_loss` is averaged over positive examples, each competing against its sampled negatives; this is a sampled-candidate objective, without a sampling-probability correction. History records `training_examples` and `training_candidates`. Validation/test BCE and Brier scores cover observed positives only and remain auxiliary diagnostics. Recall selects checkpoints; ranking metrics compare models. Shared user biases and the global offset cancel in the candidate softmax. Recommendation scores are ranking logits, not calibrated purchase probabilities or star ratings.

Popularity counts use the full training partition before user filtering. Previously reviewed products are excluded from recommendations. TF-IDF relevance evaluation pools results from multiple saved runs for human grading; see the [pooling workflow](docs/TFIDF_EVALUATION.md) to create the pool and judgments before evaluation. Title self-retrieval requires explicit `--title-proxy` and is only a pipeline check. Current text retrieval is lexical TF-IDF.

Generated data and model artifacts are excluded from Git. Further details: [CF workflow](docs/cf_evaluation.md), [interaction preparation](docs/INTERACTION_STRATEGY.md), and [TF-IDF evaluation](docs/TFIDF_EVALUATION.md).
