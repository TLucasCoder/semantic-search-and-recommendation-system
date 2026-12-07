# Product Search and Recommendation

A prototype using Amazon Electronics metadata and reviews for TF-IDF product search and collaborative recommendations.

## Implemented

- **Data preparation:** extract catalogue products and matching reviews, validate records, deduplicate user/product pairs, and create ID mappings.
- **TF-IDF:** search product text and retrieve similar products using unigrams and bigrams.
- **Collaborative filtering:** PyTorch matrix factorisation with user/item embeddings, biases, and a global log-odds offset, trained with Bayesian Personalized Ranking (BPR): `mean(softplus(negative_score - positive_score))`.
- **Without-embeddings comparison:** evaluate the same MF model with its latent dot product disabled, keeping its learned global offset and user/item biases. This comparison performs no additional training. Existing bias-only checkpoints remain available for historical comparisons.
- **User filtering:** retain users meeting a minimum training-interaction count, compact their indices, and preserve the original chronological split boundaries.
- **Implicit interactions:** every recorded review is an observed purchase (`1`), regardless of its rating. Unobserved pairs supply negative labels (`0`); confidence and satisfaction are not encoded. Source datasets remain unchanged.
- **Negative sampling:** `sample_negative_interactions` in `src/training/train_cf.py` resamples four negatives per training positive every epoch, with replacement. `popularity_ratio` controls the fraction weighted by item frequency in training positives; the remainder uses uniform sampling. The default is `0.5` (50/50), `0.0` is all uniform, and `1.0` is all popularity-weighted. Draw counts are split per user with random rounding for fractional counts. If no unobserved item has training popularity, sampling falls back to uniform. For BPR, each observed purchase forms four `(user, positive_item, negative_item)` training triples. All known purchases across train/validation/test are excluded from negatives. A user with no unobserved items raises an error.
- **Validation:** BCE and ranking metrics for MF with and without embeddings, plus popularity ranking metrics, are displayed and saved every epoch under `no_grad()`. Highest full-MF validation NDCG selects the saved model; all held-out reviews are relevant.
- **Evaluation:** after training (or grid search), the selected checkpoint's test BCE, Brier score, and NDCG/recall/precision/hit rate against a popularity baseline are displayed and saved using its verified split.
- **API:** FastAPI endpoints for search, similar products, user recommendations, and health checks.

## Run

Generated outputs live under one root:

```text
artifacts/
  release/v1/     # Frozen models, data snapshots, source, and evaluation results
  workspace/      # Active training runs, experiments, and evaluation pools
```

Training, inference, and evaluation defaults use `artifacts/workspace/`.
Release files preserve their original provenance and checksums. To evaluate v1,
pass `--checkpoint artifacts/release/v1/cf/matrix_factorization_model.pth`;
the loader resolves bundled mappings and split files after relocation.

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

Edit `TRAINING_CONFIG`, `GRID_SEARCH_CONFIG`, and `BATCH_SIZE` in `src/training/matrix_factorisation.py` or `src/training/two_tower_nn.py` for the chosen model. Edit `MIN_USER_INTERACTIONS` in `src/data/loader.py` for the history threshold. Set `negative_ratio` (currently `4`), `popularity_ratio` (currently `0.2`, range `0.0` to `1.0`), and `seed` in the model config to control sampling. These settings are recorded in model metadata and also apply to grid search. Add `--prepare_split_only` to prepare CF data without training.

Choose `--model mf` (the default) or `--model nn` for the two-tower neural model. Tqdm displays the active model and epoch. Without `--output`, MF writes to `artifacts/workspace/matrix_factorization` and NN writes to `artifacts/workspace/two_tower_nn`. Both options support `--grid_search` and use their own configuration. NN checkpoints are named `two_tower_nn_model.pth` and `two_tower_nn_model.json`.

The MF output directory contains:

```text
matrix_factorization_model.pth   # Best checkpoint
matrix_factorization_model.json  # Settings, selected epoch, and metric history
split.pt                         # Saved observed-only binary train/validation/test tensors
split.users.jsonl                # Compact user mapping
test_results.json                # MF with/without embeddings: test BCE and ranking metrics
```

Shared metrics and training-time evaluation live in `src/training/metrics.py`: `evaluate_metrics` evaluates a live MF or NN model and `evaluate_test` evaluates the selected checkpoint after training. The offline CLI remains in `src/evaluation/evalaute_cf.py`, where `evaluate_checkpoint` evaluates a saved split using the shared metrics. Both paths use the same BCE and ranking metric implementations. Model files retain their architectures, hyperparameters, and weight diagnostics.

Training calls `evaluate_test` from `src/training/metrics.py` once after checkpoint selection and writes `<output>/test_results.json`. It uses the same `evaluate_metrics` and training-history exclusions as validation. Full MF results are at the top level; the same checkpoint evaluated without its latent dot product is under `without_embeddings`. Both include BCE and `recommendations` with coverage and warm/cold groups. Per-epoch validation comparisons are saved as `history[].validation_without_embeddings` in the model JSON. The training command and grid search support both MF and NN. NN test reports contain BCE and ranking metrics; the embedding ablation comparison applies only to MF. The separate offline evaluator defaults to `matrix_factorization_min15`, writes `artifacts/workspace/evaluation/cf_results.json`, and excludes both training and validation history. Use `--checkpoint` for another run; align evaluation K and history exclusions when comparing results. Existing rating checkpoints require retraining for the implicit objective; regenerate saved splits from the unchanged prepared data. Frozen v1 source and artifacts retain their original rating semantics.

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

The loader preserves the chronological split and user filtering on observed reviews only. Negative samples exist only in each epoch's training loader and are never saved into the observed split. Training history records `train_bpr_loss`, averaged over positive/negative pairs. Validation/test BCE and Brier diagnostics contain positives only and remain auxiliary diagnostics; they are not the BPR objective or calibrated probability assessments. Use ranking metrics for model comparisons. In same-user BPR score differences, the global offset and user bias cancel, so ranking learning comes from the item biases and latent interactions. Recommendation scores are logits, not predicted star ratings or calibrated purchase probabilities.

Popularity counts use the full training partition before user filtering. Previously reviewed products are excluded from recommendations. TF-IDF relevance evaluation pools results from multiple saved runs for human grading; see the [pooling workflow](docs/TFIDF_EVALUATION.md) to create the pool and judgments before evaluation. Title self-retrieval requires explicit `--title-proxy` and is only a pipeline check. Current text retrieval is lexical TF-IDF.

Generated data and model artifacts are excluded from Git. Further details: [CF workflow](docs/cf_evaluation.md), [interaction preparation](docs/INTERACTION_STRATEGY.md), and [TF-IDF evaluation](docs/TFIDF_EVALUATION.md).
