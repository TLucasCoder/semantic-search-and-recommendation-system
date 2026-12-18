# Running and development

Operational reference for [Product Search and Recommendation](../README.md). For the product goal, design decisions and measured outcomes, start with the README and [results](Result.md).

## Environment and current status

Use Python with PyTorch, NumPy, SciPy, scikit-learn, joblib and tqdm installed; the root `requirement.txt` is currently empty. The API dependencies are listed separately in `api/requirements.txt`. Data and generated model artifacts are excluded from Git, so a fresh clone also needs the source dataset and preparation steps, or matching prepared artifacts.

V3 is available through Python inference and the HTTP API. The API serves TF-IDF search and V3 recommendations with automatic history construction/exclusions; see the [API guide](../api/README.md). Its routes have been checked over HTTP using the real workspace checkpoints. Some older model tests still import `src.model`, so full-suite cleanup and dependency locking remain packaging work.

The [frontend demo](../frontend/README.md) provides keyword search, a paginated user selector, personalised recommendations and review-event history. Start the API, then run `python -m http.server 8080 --bind 127.0.0.1 --directory frontend` from the repository root and open `http://127.0.0.1:8080/`. Compiled CSS is included; Node/Sass is only needed when changing styles. The frontend guide documents the configurable API URL, CORS and manual GitHub Pages workflow. GitHub Pages hosts only static files; deploy the API separately over HTTPS.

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

V3 also has a separate BPR-trained MLP reranker (`67 → 64 → 32 → 1`). It uses the
reserved reranker window, frozen retrieval features and top-200 candidate negatives;
validation NDCG@15 selects its checkpoint. Retrieval and reranking integrate only
through inference. See [V3 reranker](V3_RERANKER.md) for the feature order,
matched evaluation protocol, saved outputs, inference API and inherited leakage limits.

```powershell
python -m src.training.train_reranker --feature-dir artifacts/workspace/v3/feature_data_v1 --retrieval-checkpoint artifacts/workspace/v3/experiments/retrieval_v1/feature_nn/feature_two_tower_model.pth --output artifacts/workspace/v3/experiments/reranker_v1
```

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
| `metrics/retrieval_rerank.py` | V3 pipeline evaluation: frozen user histories, batched retrieval scoring, candidate policies, and coverage. Matched retrieval/reranking evaluation lives in `src/evaluation/evaluate_reranker.py`. |
| `metrics/common.py` | Shared binary ranking helper: recall, precision, NDCG, and hit rate. |

The offline CLI remains in `src/evaluation/evalaute_cf.py`; it delegates metric calculation to `metrics/conventional.py`. Its history excludes both training and validation interactions, while conventional training-time evaluation excludes training history only. Frozen v1 retains its original rating metrics in its source snapshot. TF-IDF search evaluation remains separate.

Conventional CF checkpoint selection and grid search maximise validation Recall@K, recorded as `best_validation_recall`; NDCG remains a diagnostic for those models. The separate V3 reranker selects on validation NDCG@15. Grid results are sorted by validation recall. Conventional training calls `evaluate_test` from `src/training/metrics/conventional.py` once after checkpoint selection and writes `<output>/test_results.json`. It uses the same `evaluate_metrics` and training-history exclusions as validation. Full MF results are at the top level; the same checkpoint evaluated without its latent dot product is under `without_embeddings`. Both include BCE and `recommendations` with coverage and warm/cold groups. Per-epoch validation comparisons are saved as `history[].validation_without_embeddings` in the model JSON. The training command and grid search support both MF and NN. NN test reports contain BCE and ranking metrics; the embedding ablation comparison applies only to MF. The separate offline evaluator defaults to `matrix_factorization_min15`, writes `artifacts/workspace/evaluation/cf_results.json`, and excludes both training and validation history. Use `--checkpoint` for another run; align evaluation K and history exclusions when comparing results. Existing rating checkpoints require retraining for the implicit objective; regenerate saved splits from the unchanged prepared data. Frozen v1 source and artifacts retain their original rating semantics.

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

API model locations can be set through `TFIDF_MODEL_DIR`, `V3_RETRIEVAL_CHECKPOINT`, `V3_RERANKER_CHECKPOINT` and `V3_FEATURE_DIR`. `V3_USERS_PATH` and `V3_CATALOGUE_PATH` override the fingerprinted source paths when relocating assets. The API recommendation route now serves V3; former `MF_*` API settings are not used. Standalone CF inference still requires its checkpoint's matching compact user mapping.

## Evaluation notes

The loader preserves the chronological split and user filtering on observed reviews only. Negatives exist only in each epoch loader and are never saved into the observed split. `train_cross_entropy_loss` is averaged over positive examples, each competing against its sampled negatives; this is a sampled-candidate objective, without a sampling-probability correction. History records `training_examples` and `training_candidates`. Validation/test BCE and Brier scores cover observed positives only and remain auxiliary diagnostics. Recall selects retrieval checkpoints; NDCG@15 selects reranker checkpoints. Ranking metrics compare models. Shared user biases and the global offset cancel in the candidate softmax. Recommendation scores are ranking logits, not calibrated purchase probabilities or star ratings.

Popularity counts use the full training partition before user filtering. Previously reviewed products are excluded from recommendations. TF-IDF relevance evaluation pools results from multiple saved runs for human grading; see the [pooling workflow](TFIDF_EVALUATION.md) to create the pool and judgments before evaluation. Title self-retrieval requires explicit `--title-proxy` and is only a pipeline check. Current text retrieval is lexical TF-IDF.

Generated data and model artifacts are excluded from Git. Further details: [results and decision history](Result.md), [V3 training and inference](V3_RERANKER.md), and [TF-IDF evaluation](TFIDF_EVALUATION.md).
