"""CLIP + SentenceTransformer embedding utilities backed by ChromaDB."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from chromadb import PersistentClient
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from transformers import CLIPModel, CLIPProcessor

from ..config import DATA_DIR
from .dataset import MonsterEntry

LOGGER = logging.getLogger(__name__)


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


# -----------------------------------------------------------------------------
# Embedding Pipeline
# -----------------------------------------------------------------------------


@dataclass
class EmbeddingPipeline:
    """Encapsulates text and image embedding logic for monsters."""

    clip_model_name: str = "openai/clip-vit-base-patch32"
    device: str = field(default_factory=_default_device)

    clip_model: Optional[CLIPModel] = field(init=False, default=None)
    clip_processor: Optional[CLIPProcessor] = field(init=False, default=None)
    
    '''
    text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    text_model: Optional[SentenceTransformer] = field(init=False, default=None)
    def _ensure_text_model(self) -> SentenceTransformer:
        if self.text_model is None:
            self.text_model = SentenceTransformer(
                self.text_model_name, device=self.device)
        return self.text_model
    '''
    
    def _ensure_clip_components(self) -> Tuple[CLIPModel, CLIPProcessor]:
        if self.clip_model is None or self.clip_processor is None:
            model = CLIPModel.from_pretrained(self.clip_model_name)
            self.clip_model = model.to(self.device)
            self.clip_processor = CLIPProcessor.from_pretrained(
                self.clip_model_name)
        return self.clip_model, self.clip_processor

    def embed_text(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalized text embeddings."""
        filtered = [text for text in texts if text]
        if not filtered:
            return []
        
        clip_model, clip_processor = self._ensure_clip_components()
       
        inputs = clip_processor(text=filtered, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            text_features = clip_model.get_text_features(**inputs)

        # Normalize and convert to numpy
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
        return text_features.cpu().numpy().astype("float32")
        
        
        '''
        model = self._ensure_text_model()
        embeddings = model.encode(
            filtered,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.astype("float32")
        '''

    def embed_image(self, images: Sequence[bytes]) -> np.ndarray:
        """Return CLIP image embeddings as a NumPy array (n, dim)."""
        if not images:
            return np.zeros((0, self.clip_model.config.projection_dim), dtype=np.float32)

        clip_model, clip_processor = self._ensure_clip_components()

        pil_images = [Image.open(io.BytesIO(blob)).convert("RGB") for blob in images]
        inputs = clip_processor(images=pil_images, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            features = clip_model.get_image_features(**inputs)

        # Normalize and convert to NumPy
        features = features / features.norm(p=2, dim=-1, keepdim=True)
        embeddings = features.cpu().numpy().astype("float32")

        return embeddings

    def combine_embeddings(
        self,
        text_embeddings: Sequence[List[float]],
        image_embeddings: Sequence[List[float]],
        alpha: float = 0.7,
    ) -> np.ndarray:
        """Blend text and image vectors via weighted average."""
        if not text_embeddings:
            return list(image_embeddings)
        if not image_embeddings:
            return list(text_embeddings)
        if len(text_embeddings) != len(image_embeddings):
            raise ValueError(
                "Text and image embedding batches must be equal in size")
        text_array = np.asarray(text_embeddings, dtype=np.float32)
        image_array = np.asarray(image_embeddings, dtype=np.float32)
        if text_array.ndim == 1:
            text_array = text_array[None, :]
        if image_array.ndim == 1:
            image_array = image_array[None, :]
        combined = np.concatenate((text_array, image_array), axis=1)
        return combined

    def build_text_payload(self, monster: MonsterEntry) -> str:
        description = monster.description or ""
        stats_text = ", ".join(f"{k}: {v}" for k, v in monster.stats.items())
        return f"{monster.name}. {description}. {stats_text}".strip()

    def embed_monster_entry(
        self,
        monster: MonsterEntry,
        include_image: bool = True,
        alpha: float = 0.7,
    ) -> List[float]:
        """Produce a single embedding for a monster entry."""
        text_payload = self.build_text_payload(monster)
        text_vector = self.embed_text([text_payload])[0]

        image_vector: Optional[List[float]] = None
        if include_image and monster.image_url and Path(monster.image_url).is_file():
            image_bytes = Path(monster.image_url).read_bytes()
            image_vector = self.embed_image([image_bytes])[0]

        if image_vector:
            return self.combine_embeddings([text_vector], [image_vector], alpha=alpha)[0]
        return text_vector


# -----------------------------------------------------------------------------
# ChromaDB Vector Store
# -----------------------------------------------------------------------------


@dataclass
class MonsterVectorDB:
    """Wrapper around a Chroma collection storing monster embeddings."""

    persist_dir: Path = DATA_DIR / "chroma_db"
    collection_name: str = "monsters"
    client_settings: Optional[Settings] = None

    client: PersistentClient = field(init=False)
    collection: Any = field(init=False)

    def __post_init__(self) -> None:
        persist_path = self.persist_dir.resolve()
        persist_path.mkdir(parents=True, exist_ok=True)
        base_settings = self.client_settings or Settings(anonymized_telemetry=False)
        telemetry = getattr(base_settings, "anonymized_telemetry", False)
        settings = Settings(
            anonymized_telemetry=telemetry,
        )
        self.client = PersistentClient(path=persist_path.as_posix(), settings=settings)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "D&D monster embeddings"},
        )

    def add_text_entries(
        self,
        monsters: Sequence[MonsterEntry],
        embeddings: Sequence[List[float]],
        documents: Sequence[str],
    ) -> None:
        if len(monsters) != len(embeddings):
            raise ValueError("Monsters and embeddings must be equal in length.")
        ids = [f"text::{m.id}" for m in monsters]
        metadatas = [
            {
                "name": m.name,
                "type": m.stats.get("type"),
                "challenge": m.stats.get("challenge"),
                "source_url": m.source_url,
                "modality": "text",
            }
            for m in monsters
        ]
        self.collection.add(
            ids=ids,
            embeddings=list(embeddings),
            metadatas=metadatas,
            documents=list(documents),
        )

    def add_image_entries(
        self,
        monsters: Sequence[MonsterEntry],
        embeddings: Sequence[List[float]],
        images: Sequence[bytes],
    ) -> None:
        if len(monsters) != len(embeddings):
            raise ValueError("Monsters and embeddings must be equal in length.")
        ids = [f"image::{m.id}" for m in monsters]
        metadatas = [
            {
                "name": m.name,
                "type": m.stats.get("type"),
                "challenge": m.stats.get("challenge"),
                "source_url": m.source_url,
                "image_path": m.image_url,
                "modality": "image",
            }
            for m in monsters
        ]
        self.collection.add(
            ids=ids,
            embeddings=list(embeddings),
            metadatas=metadatas,
            images=list(images),
        )

    def query_text(
        self,
        query: str,
        pipeline: EmbeddingPipeline,
        n_results: int = 5,
    ) -> List[Dict[str, Any]]:
        query_vector = pipeline.embed_text([query])[0]
        return self._format_results(
            self.collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                where={"modality": "text"},
            )
        )

    def query_image(
        self,
        image_bytes: bytes,
        pipeline: EmbeddingPipeline,
        n_results: int = 5,
    ) -> List[Dict[str, Any]]:
        query_vector = pipeline.embed_image([image_bytes])[0]
        return self._format_results(
            self.collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                where={"modality": "image"},
            )
        )

    def _format_results(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        matches: List[Dict[str, Any]] = []
        ids = results.get("ids", [[]])[0]
        distances = results.get("distances", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        documents = results.get("documents", [[]])[0]
        for idx, entry_id in enumerate(ids):
            matches.append(
                {
                    "id": entry_id,
                    "distance": float(distances[idx]),
                    "metadata": metadatas[idx],
                    "document": documents[idx],
                }
            )
        return matches


# -----------------------------------------------------------------------------
# Build Utility
# -----------------------------------------------------------------------------


def build_monster_vector_db(
    monsters: Sequence[MonsterEntry],
    pipeline: EmbeddingPipeline,
    persist_dir: Path = DATA_DIR / "chroma_db",
    include_images: bool = True,
) -> MonsterVectorDB:
    """Embed a batch of monsters and upsert them into Chroma."""
    vector_db = MonsterVectorDB(persist_dir=persist_dir)

    documents = [pipeline.build_text_payload(monster) for monster in monsters]
    text_embeddings = pipeline.embed_text(documents)
    vector_db.add_text_entries(monsters, text_embeddings, documents)

    if include_images:
        image_bytes: List[bytes] = []
        image_monsters: List[MonsterEntry] = []
        for monster in monsters:
            path = Path(monster.image_url) if monster.image_url else None
            if path and path.is_file():
                image_monsters.append(monster)
                image_bytes.append(path.read_bytes())
        if image_bytes:
            image_embeddings = pipeline.embed_image(image_bytes)
            vector_db.add_image_entries(image_monsters, image_embeddings, image_bytes)

    return vector_db
