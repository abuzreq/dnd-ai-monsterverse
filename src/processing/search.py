"""Vector search interfaces and wrappers."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

from ..config import DATA_DIR
from .dataset import MonsterDataset, MonsterEntry
from .embeddings import MonsterVectorDB

LOGGER = logging.getLogger(__name__)


@dataclass
class VectorSearch:
    """Facade for vector similarity search operations backed by ChromaDB."""

    dataset_path: Optional[Path] = None
    persist_dir: Path = DATA_DIR / "chroma_db"

    dataset: MonsterDataset = field(init=False)
    vector_db: MonsterVectorDB = field(init=False)
    _index: Dict[str, MonsterEntry] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self.dataset = MonsterDataset(storage_path=self.dataset_path)
        self.dataset.load()
        self.vector_db = MonsterVectorDB(persist_dir=self.persist_dir)
        self._index = {
            entry.id: entry for entry in self.dataset.list_entries()}

    # ------------------------------------------------------------------ public
    def search_text(self, query: str, top_k: int = 5) -> List[MonsterEntry]:
        """Return the most similar monsters for a text query."""
        if not query:
            return []
        matches: List[Dict] = []
        try:
            matches = self.vector_db.query_text_to_text(
                query,
                n_results=top_k,
            )
        except Exception as exc:  # pragma: no cover - defensive logging
            LOGGER.warning("Vector text search failed: %s", exc)
        entries = self._entries_from_matches(matches)
        if len(entries) < top_k:
            LOGGER.debug("Falling back to fuzzy search for '%s'", query)
            fallback = self._fallback_text_search(query, top_k)
            entries = self._merge_unique(entries, fallback, top_k)
        return entries

    def search_image(self, image_bytes: np.ndarray, top_k: int = 5) -> List[MonsterEntry]:
        """Search using an uploaded image."""
        print("search_image called with", image_bytes is None)
        if image_bytes is None:
            return []
        matches: List[Dict] = []
        try:
            matches = self.vector_db.query_image_to_text(
                image_bytes,
                n_results=top_k,
            )

        except Exception as exc:  # pragma: no cover - defensive logging
            LOGGER.warning("Vector image search failed: %s", exc)
        return self._entries_from_matches(matches)

    def hybrid_search(
        self,
        text_query: Optional[str] = None,
        image_bytes: Optional[np.ndarray] = None,
        top_k: int = 5,
    ) -> List[MonsterEntry]:
        """
        Hybrid search combining text similarity and image similarity.
        Strategy:
            1. Run text search if text_query is provided.
            2. Run image search if image_bytes is provided.
            3. If both are provided:
                - prioritize intersection
                - then fill remaining slots with best text, then best images
            4. Deduplicate and preserve rank ordering
            5. Return top_k results max
        """

        # -----------------------------
        # 1. Run searches
        # -----------------------------
        text_results: List[MonsterEntry] = []
        img_results: List[MonsterEntry] = []

        if text_query:
            try:
                text_results = self.search_text(text_query, top_k)
            except Exception as e:
                print(f"[WARN] text search failed: {e}")

        if image_bytes is not None:
            try:
                img_results = self.search_image(image_bytes, top_k)
            except Exception as e:
                print(f"[WARN] image search failed: {e}")

        # Convert lists to ID-indexed maps (faster lookup)
        text_by_id = {m.id: m for m in text_results}
        img_by_id = {m.id: m for m in img_results}

        # -----------------------------
        # 2. If only one modality, return that
        # -----------------------------
        if text_results and not img_results:
            return text_results[:top_k]

        if img_results and not text_results:
            return img_results[:top_k]

        if not text_results and not img_results:
            return []  # no signal at all

        # -----------------------------
        # 3. Compute intersection
        # -----------------------------
        img_ids = set(img_by_id.keys())
        intersection = [m for m in text_results if m.id in img_ids]

        # -----------------------------
        # 4. Build blended ranked results
        # -----------------------------
        blended: List[MonsterEntry] = []

        # Step 1: intersection first (best of both signals)
        blended.extend(intersection)

        # Step 2: fill remainder with text-first preference
        if len(blended) < top_k:
            for m in text_results:
                if m.id not in {x.id for x in blended}:
                    blended.append(m)
                    if len(blended) >= top_k:
                        break

        # Step 3: then fill gaps with image results
        if len(blended) < top_k:
            for m in img_results:
                if m.id not in {x.id for x in blended}:
                    blended.append(m)
                    if len(blended) >= top_k:
                        break

        # -----------------------------
        # 5. Final formatting: trim, dedupe (preserve order)
        # -----------------------------
        seen = set()
        final_results = []
        for m in blended:
            if m.id not in seen:
                final_results.append(m)
                seen.add(m.id)
            if len(final_results) >= top_k:
                break

        # -----------------------------
        # 6. Optional debug info
        # -----------------------------
        print(
            "[DEBUG] Hybrid Search",
            {
                "text_query": text_query,
                "text_results": [m.id for m in text_results],
                "img_results": [m.id for m in img_results],
                "intersection": [m.id for m in intersection],
                "final": [m.id for m in final_results],
            }
        )

        return final_results

    def get_entry(self, monster_id: str) -> Optional[MonsterEntry]:
        """Return a single entry if it exists in the dataset."""
        return self._index.get(monster_id)

    def refresh_dataset(self) -> None:
        """Reload dataset entries from disk."""
        self.dataset.load()
        self._index = {
            entry.id: entry for entry in self.dataset.list_entries()}

    # -------------------------------------------------------------- utilities
    def _entries_from_matches(self, matches: List[Dict]) -> List[MonsterEntry]:
        entries: List[MonsterEntry] = []
        for match in matches:
            metadata = match.get("metadata") or {}
            entry_id = metadata.get("monster_id")
            if not entry_id and match.get("id"):
                entry_id = str(match["id"])
            entry = self._index.get(entry_id)
            if entry:
                entries.append(entry)
        return entries

    def _fallback_text_search(self, query: str, top_k: int) -> List[MonsterEntry]:
        """Use a cheap fuzzy match over local descriptions."""
        scored: List[tuple[float, MonsterEntry]] = []
        for entry in self._index.values():
            haystack = " ".join(
                filter(
                    None,
                    [
                        entry.name,
                        entry.description,
                        " ".join(f"{k}:{v}" for k, v in entry.stats.items()),
                    ],
                )
            ).lower()
            ratio = SequenceMatcher(None, query.lower(), haystack).ratio()
            scored.append((ratio, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:top_k]]

    def _merge_unique(
        self,
        primary: Iterable[MonsterEntry],
        secondary: Iterable[MonsterEntry],
        limit: int,
    ) -> List[MonsterEntry]:
        seen = []
        result: List[MonsterEntry] = []
        for entry in list(primary) + list(secondary):
            if entry.id in seen:
                continue
            seen.append(entry.id)
            result.append(entry)
            if len(result) >= limit:
                break
        return result
