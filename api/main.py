from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel

from src.data.loader import Default_items, Default_users, PROJECT_ROOT
from src.model.cf_inference import CFRecommender
from src.model.tfidf_inference import TFIDFSearch


logger = logging.getLogger(__name__)
TopK = Annotated[int, Query(ge=1, le=100)]
Exclusions = Annotated[list[str] | None, Query()]


class ProductScore(BaseModel):
    parent_asin: str
    score: float
    title: str | None = None


class Health(BaseModel):
    status: str
    models: dict[str, bool]


@asynccontextmanager
async def lifespan(app):
    loaders = {
        "tfidf": lambda: TFIDFSearch(os.getenv("TFIDF_MODEL_DIR", str(PROJECT_ROOT / "artifacts/workspace/tfidf"))),
        "mf": lambda: CFRecommender(
            checkpoint=Path(os.getenv("MF_CHECKPOINT", str(PROJECT_ROOT / "artifacts/workspace/matrix_factorization/matrix_factorization_model.pth"))),
            users_path=Path(os.getenv("MF_USERS_PATH", str(Default_users))),
            items_path=Path(os.getenv("MF_ITEMS_PATH", str(Default_items))),
        ),
    }
    for name, load in loaders.items():
        try:
            setattr(app.state, name, load())
        except Exception:
            logger.exception("Could not load %s model", name)
            setattr(app.state, name, None)
    yield
    app.state.tfidf = app.state.mf = None


app = FastAPI(title="Product Search and Recommendations", lifespan=lifespan)


def get_model(request, name):
    model = getattr(request.app.state, name, None)
    if model is None:
        raise HTTPException(status_code=503, detail=f"{name} model unavailable")
    return model


@app.get("/health", response_model=Health)
def health(request: Request):
    models = {name: getattr(request.app.state, name, None) is not None
              for name in ("tfidf", "mf")}
    status = "ready" if all(models.values()) else "degraded" if any(models.values()) else "unavailable"
    return {"status": status, "models": models}


@app.get("/search", response_model=list[ProductScore], response_model_exclude_none=True)
def search(request: Request, q: Annotated[str, Query(min_length=1, max_length=1000)],
           k: TopK = 10, exclude_items: Exclusions = None):
    if not q.strip():
        raise HTTPException(status_code=422, detail="Query must contain non-whitespace text")
    return get_model(request, "tfidf").search(q, k=k, exclude_items=exclude_items or ())


@app.get("/items/{item_id}/similar", response_model=list[ProductScore], response_model_exclude_none=True)
def similar_items(request: Request, item_id: str, k: TopK = 10,
                  exclude_items: Exclusions = None):
    model = get_model(request, "tfidf")
    if item_id not in model.item_rows:
        raise HTTPException(status_code=404, detail="Unknown product")
    return model.similar_items(item_id, k=k, exclude_items=exclude_items or ())


@app.get("/users/{user_id}/recommendations", response_model=list[ProductScore], response_model_exclude_none=True)
def recommendations(request: Request, user_id: str, k: TopK = 10,
                    exclude_items: Exclusions = None):
    return get_model(request, "mf").recommend(user_id, k=k, exclude_items=exclude_items or ())
