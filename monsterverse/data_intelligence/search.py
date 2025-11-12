"""Vector search interfaces and wrappers."""

from dataclasses import dataclass
from typing import List, Optional, Sequence

from ..data_intelligence.dataset import MonsterEntry


@dataclass
class VectorSearch:
    """Facade for vector similarity search operations."""

    index_name: str = "monsterverse-index"

    def search_text(
        self, query: str, top_k: int = 5
    ) -> List[MonsterEntry]:
        """Return the most similar monsters for a text query."""
        # TODO: connect to Chromadb and return enriched MonsterEntry objects
        raise NotImplementedError()

    def search_image(
        self, image_bytes: bytes, top_k: int = 5
    ) -> List[MonsterEntry]:
        """Search using an uploaded image."""
        # TODO: decode image, embed via CLIP image model, and query vector db
        raise NotImplementedError()

    def hybrid_search(
        self,
        text_query: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        top_k: int = 5,
    ) -> List[MonsterEntry]:
        """Blend text and image similarity signals."""
        # TODO: merge embeddings via weighting, fall back gracefully if missing inputs
        raise NotImplementedError()
