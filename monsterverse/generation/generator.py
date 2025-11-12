"""Top-level generation entrypoints."""

from dataclasses import dataclass
from typing import Dict, List

from ..data_intelligence.dataset import MonsterEntry


@dataclass
class MonsterGenerator:
    """Handles monster generation workflows."""

    def generate_monster(self, prompt: str, traits: Dict[str, str]) -> MonsterEntry:
        """Generate a new monster from scratch."""
        # TODO: integrate RAG-augmented LLM and diffusion pipeline
        raise NotImplementedError()

    def generate_image(self, prompt: str) -> bytes:
        """Generate an image for a prompt."""
        # TODO: call Stable Diffusion/Flux through diffusers and return image bytes
        raise NotImplementedError()

    def validate_consistency(self, entry: MonsterEntry) -> bool:
        """Ensure stats, description, and visuals align."""
        # TODO: implement heuristics or LLM-based validator
        raise NotImplementedError()
