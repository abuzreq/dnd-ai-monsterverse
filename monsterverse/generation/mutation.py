"""Mutation helpers for existing monsters."""

from dataclasses import dataclass
from typing import Dict, Optional

from ..data_intelligence.dataset import MonsterEntry


@dataclass
class MonsterMutator:
    """Provides mutation APIs for existing monster entries."""

    def mutate_stats(self, entry: MonsterEntry, deltas: Dict[str, int]) -> MonsterEntry:
        """Adjust stats while preserving template constraints."""
        # TODO: apply domain rules and recalc derived values
        raise NotImplementedError()

    def mutate_visual(self, entry: MonsterEntry, control_image: bytes) -> bytes:
        """Mutate the monster's image using ControlNet or image-to-image."""
        # TODO: condition diffusion model on existing visuals
        raise NotImplementedError()

    def mutate_description(
        self, entry: MonsterEntry, prompt: str
    ) -> MonsterEntry:
        """Update the textual description to mirror new stats."""
        # TODO: rerun RAG pipeline for context-aware rewrite
        raise NotImplementedError()
