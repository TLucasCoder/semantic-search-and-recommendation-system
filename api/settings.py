"""API asset paths; defaults use the existing trained workspace models."""

from dataclasses import dataclass
import os
from pathlib import Path

from src.data.loader import PROJECT_ROOT


@dataclass(frozen=True)
class Settings:
    tfidf_model_dir: Path = PROJECT_ROOT / "artifacts/workspace/tfidf"
    retrieval_checkpoint: Path = PROJECT_ROOT / "artifacts/workspace/v3/experiments/retrieval_v1/feature_nn/feature_two_tower_model.pth"
    reranker_checkpoint: Path = PROJECT_ROOT / "artifacts/workspace/v3/experiments/reranker_v1/reranker_mlp.pth"
    feature_dir: Path = PROJECT_ROOT / "artifacts/workspace/v3/feature_data_v1"
    users_path: Path | None = None
    catalogue_path: Path | None = None
    device: str = "cpu"
    inference_threads: int = 1

    @classmethod
    def from_env(cls):
        paths = {"tfidf_model_dir": "TFIDF_MODEL_DIR", "retrieval_checkpoint": "V3_RETRIEVAL_CHECKPOINT",
                 "reranker_checkpoint": "V3_RERANKER_CHECKPOINT", "feature_dir": "V3_FEATURE_DIR",
                 "users_path": "V3_USERS_PATH", "catalogue_path": "V3_CATALOGUE_PATH"}
        values = {field: Path(os.environ[env]) for field, env in paths.items() if os.environ.get(env)}
        values["device"] = os.getenv("V3_DEVICE", "cpu")
        values["inference_threads"] = int(os.getenv("INFERENCE_THREADS", "1"))
        if values["inference_threads"] < 1:
            raise ValueError("INFERENCE_THREADS must be a positive integer.")
        return cls(**values)
