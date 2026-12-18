# Product search and V3 recommendation API

The FastAPI application serves TF-IDF search, similar products and the independently trained V3 retrieval/reranking pipeline. Models load once at startup; requests do not train or update model weights.

## Run

From the project root in a Python environment with the model dependencies:

```powershell
python -m pip install torch numpy scipy scikit-learn joblib tqdm -r api/requirements.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [interactive API documentation](http://127.0.0.1:8000/docs). The default paths use the existing workspace TF-IDF and V3 checkpoints. Matching prepared artifacts must exist before launch; raw dataset extraction and model training are not performed by the API. Dependency locking and a compact distributable serving bundle remain packaging work.

## Endpoints

| Method and path | Purpose |
| --- | --- |
| `GET /health` | Availability of `tfidf` and `v3`; status is `ready`, `degraded` or `unavailable` |
| `GET /search?q=wireless%20headphones&k=10` | TF-IDF product search |
| `GET /items/{item_id}` | Product details from the loaded catalogue |
| `GET /items/{item_id}/similar?k=10` | TF-IDF item similarity |
| `GET /users?limit=10&offset=0` | Existing dataset profiles for a demo selector, with training-history counts |
| `GET /users/{user_id}/history?limit=20&offset=0` | Training-window review events, newest first |
| `GET /users/{user_id}/recommendations?k=15` | V3 retrieval followed by MLP reranking |

Recommendation responses contain `parent_asin`, product details, raw MLP `score` and raw `retrieval_score`. Search/similarity responses contain the TF-IDF score and product details. Optional product fields include title, category, features, description, image URL and historical price; absent nullable fields are omitted. Scores are endpoint-specific ranking values, not calibrated purchase probabilities. Product metadata and prices are historical snapshots.

Ranking endpoints accept `k` from 1 to 100. Recommendations default to 15; search and similarity default to 10. The V3 checkpoint's candidate count also limits recommendation `k`. Short or exhausted pools return fewer results or an empty list. User/history pagination accepts `limit` from 1 to 100 and nonnegative `offset`; offsets beyond the end return an empty list.

### Try the recommendation flow

```powershell
$profiles = Invoke-RestMethod 'http://127.0.0.1:8000/users?limit=1'
$demoUser = [uri]::EscapeDataString($profiles[0].user_id)
Invoke-RestMethod "http://127.0.0.1:8000/users/$demoUser/history"
Invoke-RestMethod "http://127.0.0.1:8000/users/$demoUser/recommendations?k=15"
```

Use the returned `parent_asin` with `/items/{item_id}` to fetch product details or with `/items/{item_id}/similar` to explore alternatives. These are existing dataset profiles, not authenticated customer accounts.

### Histories and exclusions

At startup, V3 profiles are constructed from **retrieval_train + reranker_train only**, using the same mean item-text representation as preprocessing. Validation and test events are not included. The snapshot is fixed after the training window; history timestamps describe review events, not confirmed purchase or click events.

Recommendations automatically exclude the user's prior training interactions. Add repeated `exclude_items` parameters for unavailable or otherwise unwanted product IDs:

```text
/users/{user_id}/recommendations?k=15&exclude_items=PRODUCT_A&exclude_items=PRODUCT_B
```

Unknown exclusion IDs are ignored. The API translates external IDs, builds the history vector and exclusions, retrieves up to 200 candidates with the frozen checkpoint, and scores them with the separate MLP. Neither checkpoint is modified. New-user onboarding, online profile updates and cold-user fallback are not implemented: unknown users return **404**, with no silent fallback to MF or popularity.

### Errors and health

- Unknown users/products: **404**.
- Invalid query parameters or `k` above the checkpoint's candidate count: **422**.
- Required model failed to load: **503** on affected endpoints; the other service remains available.
- `/health` returns **200** with explicit availability even when degraded. Inspect `models` or `status` when checking readiness.

Startup failures are logged with their cause. Both checkpoint/feature provenance and the user/catalogue source fingerprints must match. Product detail lookup can use the TF-IDF catalogue when V3 is unavailable.

## Configuration

Set environment variables before starting the server. Paths can be absolute or relative to the process working directory.

| Variable | Default |
| --- | --- |
| `TFIDF_MODEL_DIR` | `artifacts/workspace/tfidf` |
| `V3_RETRIEVAL_CHECKPOINT` | `artifacts/workspace/v3/experiments/retrieval_v1/feature_nn/feature_two_tower_model.pth` |
| `V3_RERANKER_CHECKPOINT` | `artifacts/workspace/v3/experiments/reranker_v1/reranker_mlp.pth` |
| `V3_FEATURE_DIR` | `artifacts/workspace/v3/feature_data_v1` |
| `V3_USERS_PATH` | Fingerprinted users source recorded in the feature manifest |
| `V3_CATALOGUE_PATH` | Fingerprinted catalogue source recorded in the feature manifest |
| `V3_DEVICE` | `cpu` |
| `INFERENCE_THREADS` | `1` |
| `CORS_ORIGINS` | `http://localhost:8080,http://127.0.0.1:8080,https://tlucascoder.github.io` |

Use the source overrides when relocating mappings/catalogue files. Their contents must match the original fingerprints. GPU inference can be enabled with `V3_DEVICE=cuda` in a compatible environment. Restart the process to change models or profile snapshots. The former `MF_*` settings are no longer used by this API.

The existing V3 loader verifies the full feature bundle at startup; the service releases its evaluation tensors after constructing training-only profiles. Request-time inference does not use held-out data. A compact serving bundle is a separate packaging step.

## Verification

```powershell
python -m unittest test.api.test_main test.src.training.test_reranker -v
```

API tests exercise the actual ASGI routes with deterministic V3 fixtures, without a separate server or HTTP-client dependency. They cover direct-inference agreement, history isolation, exclusions, pagination, product serialization, query validation, startup failures and relocated-source fingerprint verification.

A local HTTP smoke check with the real workspace checkpoints also verified both loaded services, all feature routes and exact recommendation agreement with direct V3 inference. Its report is stored locally at `artifacts/workspace/evaluation/api_smoke.json`.

The [static frontend demo](../frontend/README.md) uses these routes directly. `CORS_ORIGINS` sets a comma-separated allowlist of frontend origins (scheme, host and port; no path). An explicitly set value replaces the defaults; an empty value disables cross-origin access. GET requests are allowed without credentials. For a different Pages account or custom domain, set its exact HTTPS origin before starting the backend; never include a repository path in an origin. The frontend guide includes the Pages workflow and HTTPS backend configuration. Authentication is not included.
