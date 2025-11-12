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
import logging
import json

from chromadb import PersistentClient
from chromadb.config import Settings
from chromadb.utils.embedding_functions.open_clip_embedding_function import (
    OpenCLIPEmbeddingFunction,
)
from chromadb.utils.data_loaders import ImageLoader

import numpy as np

from ..config import DATA_DIR
from .dataset import MonsterEntry

LOGGER = logging.getLogger("monsterverse.build_embeddings")
# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def build_text_payload(monster: MonsterEntry) -> str:
    description = monster.description or ""
    stats_text = ", ".join(f"{k}: {v}" for k, v in monster.stats.items())
    return f"{monster.name}. {description}. {stats_text}".strip()


def build_dense_text_payload(monster: MonsterEntry) -> str:
    """Builds a detailed natural-language text payload for a D&D monster entry."""

    name = monster.get("name", "Unknown Creature")
    description = (monster.get("description") or "").replace("\n", " ")

    stats = monster.get("stats", {})
    ability_scores = monster.get("ability_scores", {})
    ability_modifiers = monster.get("ability_modifiers", {})
    traits = monster.get("traits", [])
    actions = monster.get("actions", [])
    metadata = monster.get("metadata", {})

    # --- Core Stats Summary ---
    stats_summary = []
    if stats:
        stats_summary.append(f"Type: {stats.get('type', 'unknown')}")
        stats_summary.append(f"Size: {stats.get('size', 'unknown')}")
        stats_summary.append(f"Alignment: {stats.get('alignment', 'unknown')}")
        stats_summary.append(f"Armor Class: {stats.get('armor_class', 'N/A')} ({stats.get('armor_class_detail', '')})")
        stats_summary.append(f"Hit Points: {stats.get('hit_points', 'N/A')} ({stats.get('hit_points_roll', '')})")
        stats_summary.append(f"Speed: {stats.get('speed_detail', stats.get('speed', 'N/A'))}")
        stats_summary.append(f"Languages: {stats.get('languages', 'unknown')}")
        stats_summary.append(f"Challenge Rating: {stats.get('challenge', 'N/A')} ({stats.get('challenge_xp', 'XP N/A')} XP)")

    # --- Ability Scores ---
    abilities = []
    if ability_scores:
        abilities = [
            f"{k}: {v} ({ability_modifiers.get(k, 0):+d})"
            for k, v in ability_scores.items()
        ]
    ability_summary = ", ".join(abilities)

    # --- Traits ---
    traits_summary = "; ".join(f"{t['name']}: {t['desc']}" for t in traits if "name" in t and "desc" in t)

    # --- Actions ---
    actions_summary = "; ".join(f"{a['name']}: {a['desc']}" for a in actions if "name" in a and "desc" in a)

    # --- Combine Everything ---
    sections = [
        f"{name}.",
        description,
        f"Stats: {', '.join(stats_summary)}.",
        f"Ability Scores: {ability_summary}.",
        f"Traits: {traits_summary}.",
        f"Actions: {actions_summary}.",
    ]

    # Remove empty sections and join into one payload
    payload = " ".join(s for s in sections if s and s.strip())

    return payload.strip()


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
            data_loader=ImageLoader()
        )

    # -------- Ingestion (no manual embeddings) --------
    # Sources:
    # https://dev.to/sreeni5018/enhancing-ai-chatbots-with-multimodal-capabilities-using-chromadb-and-openai-clip-1534
    # https://docs.trychroma.com/docs/embeddings/multimodal
    def add_entries2(self, monsters: Sequence[MonsterEntry]) -> None:
        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for m in monsters:
            if not m.image_url:
                continue
            path = Path(m.image_url)
            # We only index images that exist locally as file paths
            if path.is_file():
                ids.append(m.id)
                documents.append(path.as_posix())  # image file path string
                metadatas.append(
                    {
                        "name": m.name,
                       #"caption": build_dense_text_payload(m),   
                        "source_url": m.source_url,
                        "image_path": path.as_posix(),
                        **{str(k): str(v) for k, v in m.items()}
                    }
                )
        print(metadatas)
    
        
        if ids:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
            
    def add_entries(self, monsters: Sequence[MonsterEntry]) -> None:
        ids: List[str] = []
        uris: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        documents: List[str] = []
        
        for m in monsters:
            if not m.image_url:
                continue
            path = Path(m.image_url)
            # We only index images that exist locally as file paths
            if path.is_file():
                ids.append(m.id)
                uris.append(path.as_posix())  # image file path string
                documents.append(build_dense_text_payload(m)) 
                metadatas.append(
                    {
                        "name": m.name,
                       #"caption": build_dense_text_payload(m),   
                        "source_url": m.source_url,
                        "image_path": path.as_posix(),
                       # **{str(k): str(v) for k, v in m.items()}
                    }
                )
        print(metadatas)

        if ids:
            self.collection.add(ids=ids, uris=uris, metadatas=metadatas)     
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)  


    def monster_to_structured_text(monster: dict) -> str:
        """Convert a monster dict (like from your dataset) into a structured natural-language summary
        that can be embedded for semantic + numeric-aware search."""
        
        name = monster.get("name", "Unknown")
        desc = (monster.get("description") or "").replace("\n", " ").strip()
        
        stats = monster.get("stats", {})
        abilities = monster.get("ability_scores", {})
        traits = monster.get("traits", [])
        actions = monster.get("actions", [])

        # --- Core stats
        cr = stats.get("challenge", "Unknown")
        cr_xp = stats.get("challenge_xp", "Unknown")
        armor = stats.get("armor_class", "Unknown")
        hp = stats.get("hit_points", "Unknown")
        hp_roll = stats.get("hit_points_roll", "")
        speed = stats.get("speed_detail") or stats.get("speed", "Unknown")
        alignment = stats.get("alignment", "Unknown")
        size = stats.get("size", "Unknown")
        mtype = stats.get("type", "Unknown")

        # --- Ability scores
        ability_text = ", ".join(
            f"{k} {v} ({monster.get('ability_modifiers', {}).get(k, 0):+d})"
            for k, v in abilities.items()
        )

        # --- Skills and senses
        skills_text = ", ".join(
            f"{k} +{v}" for k, v in (stats.get("skills") or {}).items()
        ) or "None"
        senses_text = ", ".join(
            f"{k}: {v}" for k, v in (stats.get("senses") or {}).items()
        ) or "None"

        # --- Traits and actions
        traits_text = " | ".join(
            f"{t['name']}: {t['desc']}" for t in traits
        ) or "None"
        actions_text = " | ".join(
            f"{a['name']}: {a['desc']}" for a in actions
        ) or "None"

        # --- Combine into one descriptive text
        structured = (
            f"Name: {name}. "
            f"Type: {mtype}, Size: {size}, Alignment: {alignment}. "
            f"Armor Class: {armor}, Hit Points: {hp} ({hp_roll}), Speed: {speed}. "
            f"Challenge Rating: {cr} (XP {cr_xp}). "
            f"Ability Scores: {ability_text}. "
            f"Skills: {skills_text}. Senses: {senses_text}. "
            f"Traits: {traits_text}. Actions: {actions_text}. "
            f"Description: {desc}"
        )

        return structured


    # -------- Query (multimodal) --------

    def query_text_to_images(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Text query, retrieve images (filter by modality='image')."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
        )
        return self._format_results(results)

    def query_text_to_text(self, query: str, n_results: int = 5) -> List[Dict[str, Any]]:
        """Text query, retrieve text (captions/descriptions)."""
        results = self.collection.query(
            query_texts=[query],
            n_results=n_results,
        )
        return self._format_results(results)

    def query_image_to_images(self, query_image: np.ndarray, n_results: int = 5) -> List[Dict[str, Any]]:
        """Image query via file path string, retrieve images."""

        results = self.collection.query(
            query_images=[query_image],
            n_results=n_results,
        )
        return self._format_results(results)

    def query_image_to_text(self, query_image: np.ndarray, n_results: int = 5) -> List[Dict[str, Any]]:
        """Image query via file path string, retrieve text."""

        results = self.collection.query(
            query_images=[query_image],
            n_results=n_results,
        )
        return self._format_results(results)

    # -------- Utilities --------
    def _format_results(self, results: Dict[str, Any], data_type: str = "raw") -> List[Any]:
        """
        Safely format ChromaDB query results into a standardized list or filtered output.

        Args:
            results: Raw query results from ChromaDB.
            data_type: Determines what kind of data to return.
                - "raw"   → full dict entries (default)
                - "image" → only document field
                - "text"  → metadata['caption'] field (if present)

        Returns:
            A list of dicts or filtered values depending on `data_type`.
        """

        matches: List[Dict[str, Any]] = []

        if not results or not any(results.get(k) for k in ("ids", "documents", "metadatas")):
            print("⚠️ No results returned from query.")
            return matches

        # Defensive unpacking with default empty lists
        ids_list = results.get("ids", [[]])
        distances_list = results.get("distances", [[]])
        metadatas_list = results.get("metadatas", [[]])
        documents_list = results.get("documents", [[]])

        # Handle potential nesting (e.g. per-collection)
        ids = ids_list[0] if ids_list and isinstance(ids_list[0], list) else ids_list
        distances = distances_list[0] if distances_list and isinstance(distances_list[0], list) else distances_list
        metadatas = metadatas_list[0] if metadatas_list and isinstance(metadatas_list[0], list) else metadatas_list
        documents = documents_list[0] if documents_list and isinstance(documents_list[0], list) else documents_list

        # Ensure same length
        n = min(len(ids), len(distances), len(metadatas), len(documents))
        if n == 0:
            print("⚠️ Query returned no matching entries.")
            return matches

        for i in range(n):
            entry_id = ids[i] if i < len(ids) else None
            distance = float(distances[i]) if i < len(distances) else None
            metadata = metadatas[i] if i < len(metadatas) else {}
            document = documents[i] if i < len(documents) else ""

            entry = {
                "id": entry_id,
                "distance": distance,
                "metadata": metadata,
                "document": document,
            }

            matches.append(entry)

        # Filter based on requested data type
        if data_type == "image":
            return [m["document"] for m in matches]
        elif data_type == "text":
            return [m["metadata"].get("caption", "") for m in matches]
        else:  # raw (default)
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

    vector_db.add_entries(monsters)
    
    '''
    # Add text captions/descriptions
    vector_db.add_text_entries(monsters)

    # Optionally add images
    if include_images:
    '''       

    return vector_db
    
