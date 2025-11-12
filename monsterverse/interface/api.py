"""API layer for serving the Monsterverse UI."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..generation.generator import MonsterGenerator
from ..generation.hybrid import MonsterHybridizer
from ..generation.mutation import MonsterMutator
from ..data_intelligence.dataset import MonsterEntry


@dataclass
class MonsterverseAPI:
    """Facade for backend API endpoints described in the spec."""

    generator: MonsterGenerator = MonsterGenerator()
    mutator: MonsterMutator = MonsterMutator()
    hybridizer: MonsterHybridizer = MonsterHybridizer()

    def query_text(self, prompt: str, top_k: int = 5) -> List[MonsterEntry]:
        """Return similar monsters for the text prompt."""
        # TODO: wire up to VectorSearch and RAG Q&A service
        raise NotImplementedError()

    def query_image(self, image_bytes: bytes, top_k: int = 5) -> List[MonsterEntry]:
        """Return similar monsters based on an uploaded image."""
        # TODO: reuse embedding pipeline + vector database
        raise NotImplementedError()

    def ask(self, question: str, context_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """Answer a question via RAG."""
        # TODO: integrate LLM retrieval pipeline
        raise NotImplementedError()

    def generate_monster(self, payload: Dict[str, Any]) -> MonsterEntry:
        """API wrapper for generation endpoint."""
        return self.generator.generate_monster(
            prompt=payload.get("prompt", ""),
            traits=payload.get("traits", {}),
        )

    def mutate_monster(self, payload: Dict[str, Any]) -> MonsterEntry:
        """API wrapper for mutation endpoint."""
        # TODO: fetch entry by ID and apply deltas
        raise NotImplementedError()

    def hybridize(
        self, payload: Dict[str, List[str]]
    ) -> MonsterEntry:
        """Combine multiple monsters."""
        # TODO: map IDs to entries before hybridizing
        raise NotImplementedError()
