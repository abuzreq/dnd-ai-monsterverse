"""Shared configuration and constants."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration values for the Monsterverse stack."""

    project_name: str = "Monsterverse"
    default_device: str = "cuda"  # TODO: auto-detect CUDA vs CPU
    embedding_model: str = "openai/clip-vit-large-patch14"
    vector_backend: str = "chromadb"


def ensure_directories() -> None:
    """Ensure auxiliary directories exist."""
    for directory in (DATA_DIR, MODELS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
