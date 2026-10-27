Run from the project root in the environment containing the training dependencies:

```powershell
python -m pip install -r api/requirements.txt
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Interactive API docs: http://127.0.0.1:8000/docs

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Model availability; status is ready, degraded, or unavailable |
| `GET /search?q=wireless%20headphones&k=10` | TF-IDF search |
| `GET /items/{item_id}/similar?k=10` | Similar products |
| `GET /users/{user_id}/recommendations?k=10` | MF recommendations |

Ranking endpoints accept repeated `exclude_items` query parameters and `k` from 1 to 100.
Pass prior interactions as exclusions; the API does not fetch user history.
Unknown users receive the inference model's item-bias fallback.
Missing models return HTTP 503 on affected endpoints; unknown similar-product IDs return 404.
Health returns HTTP 200 with explicit model availability, including when models are unavailable.

Models load once during startup on CPU. Restart the API to load a new checkpoint.
Optional environment variables: `TFIDF_MODEL_DIR`, `MF_CHECKPOINT`, `MF_USERS_PATH`, `MF_ITEMS_PATH`.
MF mappings must be the exact files used to train the checkpoint. Default paths match the training defaults.

This is a local development API; authentication and deployment configuration are not included.
