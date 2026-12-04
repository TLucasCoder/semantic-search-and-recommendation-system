# Product Search and Recommendation

A prototype using Amazon Electronics metadata and reviews for TF-IDF product search and collaborative recommendations.

## Implemented

- **Data preparation:** extract catalogue products and matching reviews, validate records, deduplicate user/product pairs, and create ID mappings.
- **TF-IDF:** search product text and retrieve similar products using unigrams and bigrams.
- **Collaborative filtering:** PyTorch matrix factorisation with user/item embeddings, biases, and a global mean rating.
- **User filtering:** retain users meeting a minimum training-interaction count, compact their indices, and preserve the original chronological split boundaries.
- **Validation:** rating and recommendation metrics every epoch under `no_grad()`. Lowest validation RMSE selects the saved model.
- **Evaluation:** NDCG, recall, precision, and hit rate against a popularity baseline, using the checkpoint's verified saved split.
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
python -m src.evaluation.evalaute_cf
```

Edit `TRAINING_CONFIG` in `src/training/train_cf.py` for hyperparameters, and `MIN_USER_INTERACTIONS` in `src/data/loader.py` for the history threshold. Training input paths remain configurable. Add `--prepare_split_only` to prepare CF data without training.

The CF output directory contains:

```text
matrix_factorization_model.pth   # Best checkpoint
matrix_factorization_model.json  # Settings, selected epoch, and metric history
split.pt                         # Saved train/validation/test tensors
split.users.jsonl                # Compact user mapping
```

The offline evaluator currently defaults to `matrix_factorization_min15` and writes `artifacts/workspace/evaluation/cf_results.json`. Use `--checkpoint` for another run; align evaluation K and relevance threshold when comparing results.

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

Popularity counts use the full training partition before user filtering. Previously reviewed products are excluded from recommendations. TF-IDF relevance evaluation pools results from multiple saved runs for human grading; see the [pooling workflow](docs/TFIDF_EVALUATION.md) to create the pool and judgments before evaluation. Title self-retrieval requires explicit `--title-proxy` and is only a pipeline check. Current text retrieval is lexical TF-IDF.

Generated data and model artifacts are excluded from Git. Further details: [CF workflow](docs/cf_evaluation.md), [interaction preparation](docs/INTERACTION_STRATEGY.md), and [TF-IDF evaluation](docs/TFIDF_EVALUATION.md).
