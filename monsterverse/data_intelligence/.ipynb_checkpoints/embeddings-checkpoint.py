"""Multimodal (text + image) ChromaDB setup using OpenCLIPEmbeddingFunction.

This version removes manual embedding logic and delegates embedding to Chroma's
built-in OpenCLIPEmbeddingFunction, as suggested in:
https://dev.to/sreeni5018/enhancing-ai-chatbots-with-multimodal-capabilities-using-chromadb-and-openai-clip-1534

It stores both text captions/descriptions and image file paths as "documents"
in the same collection, with a "modality" metadata flag. Queries can be text or
images, and you can filter results by modality.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union
from PIL import Image

from chromadb import PersistentClient
from chromadb.config import Settings
from chromadb.utils.embedding_functions.open_clip_embedding_function import (
    OpenCLIPEmbeddingFunction,
)
import numpy as np

from ..config import DATA_DIR
from .dataset import MonsterEntry


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def build_text_payload(monster: MonsterEntry) -> str:
    description = monster.description or ""
    stats_text = ", ".join(f"{k}: {v}" for k, v in monster.stats.items())
    return f"{monster.name}. {description}. {stats_text}".strip()


# -----------------------------------------------------------------------------
# ChromaDB Vector Store (Multimodal, no manual embeddings)
# -----------------------------------------------------------------------------

@dataclass
class MonsterVectorDB:
    """Wrapper around a Chroma collection storing multimodal entries.

    - Uses OpenCLIPEmbeddingFunction so text and images live in the same space.
    - Documents can be either text (captions/descriptions) or image file paths.
    - We tag each row with metadata 'modality' to allow filtered queries.
    """

    persist_dir: Path = DATA_DIR / "chroma_db"
    collection_name: str = "monsters"
    client_settings: Optional[Settings] = None

    client: PersistentClient = field(init=False)
    collection: Any = field(init=False)

    def __post_init__(self) -> None:
        persist_path = Path(self.persist_dir).resolve()
        persist_path.mkdir(parents=True, exist_ok=True)

        # Initialize client and collection with the OpenCLIP embedding fn
        settings = self.client_settings or Settings(anonymized_telemetry=False)
        self.client = PersistentClient(path=persist_path.as_posix(), settings=settings)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"description": "D&D monster multimodal embeddings"},
            embedding_function=OpenCLIPEmbeddingFunction(),
        )

    # -------- Ingestion (no manual embeddings) --------

    def add_text_entries(self, monsters: Sequence[MonsterEntry]) -> None:
        ids = [f"text::{m.id}" for m in monsters]
        documents = [build_text_payload(m) for m in monsters]
        metadatas = [
            {
                "name": m.name,
                "type": m.stats.get("type"),
                "challenge": m.stats.get("challenge"),
                "source_url": m.source_url,
                "image_path": m.image_url,
                "modality": "text",
            }
            for m in monsters
        ]
        self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    def add_image_entries(self, monsters: Sequence[MonsterEntry]) -> None:
        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for m in monsters:
            if not m.image_url:
                continue
            path = Path(m.image_url)
            # We only index images that exist locally as file paths
            if path.is_file():
                ids.append(f"image::{m.id}")
                documents.append(path.as_posix())  # image file path string
                metadatas.append(
                    {
                        "name": m.name,
                        "caption": build_text_payload(m),
                        "type": m.stats.get("type"),
                        "challenge": m.stats.get("challenge"),
                        "source_url": m.source_url,
                        "image_path": path.as_posix(),
                        "modality": "image",
                    }
                )

        if ids:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)

    # -------- Query (multimodal) --------

    def query_text_to_images(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Text query, retrieve images (filter by modality='image')."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where={"modality": "image"},
        )
        return self._format_results(results)

    def query_text_to_text(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Text query, retrieve text (captions/descriptions)."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
            where={"modality": "text"},
        )
        return self._format_results(results)

    def query_image_to_images(self, image_path: Union[str, Path], n_results: int = 5) -> List[Dict[str, Any]]:
        """Image query via file path string, retrieve images."""
        query_image = np.array(Image.open(image_path))
        results = self.collection.query(
            query_images=[query_image],
            n_results=n_results,
            include=['data'],
            where={"modality": "image"},
        )
        return self._format_results(results)

    def query_image_to_text(self, image_path: Union[str, Path], n_results: int = 5) -> List[Dict[str, Any]]:
        """Image query via file path string, retrieve text."""
        query_image = np.array(Image.open(image_path))
        # include=['data']
        results = self.collection.query(
            query_images=[query_image],
            n_results=n_results,
            include=['data'],
            where={"modality": "text"},
        )
        return self._format_results(results)

    # -------- Utilities --------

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
# Build Utility (no manual embeddings)
# -----------------------------------------------------------------------------

def build_monster_vector_db(
    monsters: Sequence[MonsterEntry],
    persist_dir: Path = DATA_DIR / "chroma_db",
    include_images: bool = True,
) -> MonsterVectorDB:
    """Create a multimodal CLIP-backed Chroma collection and ingest data.

    - Adds text caption/description rows for all monsters.
    - Adds image rows for monsters that have a valid local image file.
    """
    vector_db = MonsterVectorDB(persist_dir=persist_dir)

    vector_db.add_image_entries(monsters)
    
    '''
    # Add text captions/descriptions
    vector_db.add_text_entries(monsters)

    # Optionally add images
    if include_images:
    '''       

    return vector_db
    
