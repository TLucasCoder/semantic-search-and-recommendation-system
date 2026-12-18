from contextlib import asynccontextmanager
import logging
from typing import Annotated

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import torch

from api.settings import Settings
from src.model_inference.tfidf_inference import TFIDFSearch
from src.model_inference.v3_service import V3RecommendationService, product_details


logger = logging.getLogger(__name__)
TopK = Annotated[int, Query(ge=1, le=100)]
PageSize = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]
Exclusions = Annotated[list[str] | None, Query()]
router = APIRouter()


class Product(BaseModel):
    parent_asin: str
    title: str | None = None
    main_category: str | None = None
    categories: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    description: list[str] = Field(default_factory=list)
    price: str | float | None = None
    image_url: str | None = None


class ProductScore(Product):
    score: float = Field(description="Raw endpoint ranking score; not a purchase probability.")
    retrieval_score: float | None = Field(default=None, description="V3 retrieval logit before MLP reranking.")


class UserProfile(BaseModel):
    user_id: str
    history_count: int


class HistoryProduct(Product):
    timestamp: int = Field(description="Historical review-event timestamp in milliseconds.")


class Health(BaseModel):
    status: str
    models: dict[str, bool]


def create_app(settings=None, *, loaders=None):
    """Create an isolated API; injected loaders support deterministic endpoint tests."""
    settings = settings if settings is not None else Settings.from_env()
    service_loaders = loaders if loaders is not None else {
        "tfidf": lambda: TFIDFSearch(settings.tfidf_model_dir),
        "v3": lambda: V3RecommendationService.from_checkpoints(
            settings.retrieval_checkpoint, settings.reranker_checkpoint, settings.feature_dir,
            users_path=settings.users_path, catalogue_path=settings.catalogue_path, device=settings.device),
    }

    @asynccontextmanager
    async def lifespan(app):
        torch.set_num_threads(settings.inference_threads)
        for name in ("tfidf", "v3"):
            setattr(app.state, name, None)
            try:
                setattr(app.state, name, service_loaders[name]())
            except Exception:
                logger.exception("Could not load %s model", name)
        try:
            yield
        finally:
            app.state.tfidf = app.state.v3 = None

    app = FastAPI(title="Product Search and Recommendations", version="3.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                       allow_methods=["GET"], allow_credentials=False)
    app.state.settings = settings
    app.include_router(router)
    return app


def get_model(request, name):
    model = getattr(request.app.state, name, None)
    if model is None:
        raise HTTPException(status_code=503, detail=f"{name} model unavailable")
    return model


@router.get("/health", response_model=Health)
def health(request: Request):
    models = {name: getattr(request.app.state, name, None) is not None
              for name in ("tfidf", "v3")}
    status = "ready" if all(models.values()) else "degraded" if any(models.values()) else "unavailable"
    return {"status": status, "models": models}


def enrich_search_results(model, results):
    return [{**product_details(model.metadata[model.item_rows[row["parent_asin"]]]), **row} for row in results]


@router.get("/search", response_model=list[ProductScore], response_model_exclude_none=True)
def search(request: Request, q: Annotated[str, Query(min_length=1, max_length=1000)],
           k: TopK = 10, exclude_items: Exclusions = None):
    if not q.strip():
        raise HTTPException(status_code=422, detail="Query must contain non-whitespace text")
    model = get_model(request, "tfidf")
    return enrich_search_results(model, model.search(q, k=k, exclude_items=exclude_items or ()))


@router.get("/items/{item_id}/similar", response_model=list[ProductScore], response_model_exclude_none=True)
def similar_items(request: Request, item_id: str, k: TopK = 10,
                  exclude_items: Exclusions = None):
    model = get_model(request, "tfidf")
    if item_id not in model.item_rows:
        raise HTTPException(status_code=404, detail="Unknown product")
    return enrich_search_results(model, model.similar_items(item_id, k=k, exclude_items=exclude_items or ()))


@router.get("/items/{item_id}", response_model=Product, response_model_exclude_none=True)
def product(request: Request, item_id: str):
    service = getattr(request.app.state, "v3", None)
    if service is not None:
        try:
            return service.product(item_id)
        except KeyError:
            raise HTTPException(status_code=404, detail="Unknown product") from None
    model = get_model(request, "tfidf")
    if item_id not in model.item_rows:
        raise HTTPException(status_code=404, detail="Unknown product")
    return product_details(model.metadata[model.item_rows[item_id]])


@router.get("/users", response_model=list[UserProfile])
def users(request: Request, limit: PageSize = 10, offset: Offset = 0):
    """List frozen dataset profiles in model-index order for the demo selector."""
    return get_model(request, "v3").list_users(limit, offset)


@router.get("/users/{user_id}/history", response_model=list[HistoryProduct], response_model_exclude_none=True)
def history(request: Request, user_id: str, limit: PageSize = 20, offset: Offset = 0):
    """Return training-window review events, newest first; held-out events are omitted."""
    try:
        return get_model(request, "v3").history(user_id, limit, offset)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown user") from None


@router.get("/users/{user_id}/recommendations", response_model=list[ProductScore], response_model_exclude_none=True)
def recommendations(request: Request, user_id: str, k: TopK = 15,
                    exclude_items: Exclusions = None):
    """Retrieve up to 200 candidates, then rerank with V3; exclude training history."""
    try:
        return get_model(request, "v3").recommend(user_id, k=k, exclude_items=exclude_items or ())
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown user") from None
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from None


app = create_app()
