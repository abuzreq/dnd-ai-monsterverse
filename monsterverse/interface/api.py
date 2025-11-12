"""API layer for serving the Monsterverse UI."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


from ..config import DATA_DIR
from ..data_intelligence.dataset import MonsterEntry
from ..data_intelligence.search import VectorSearch
from ..generation.generator import MonsterGenerator
from ..generation.hybrid import MonsterHybridizer
from ..generation.mutation import MonsterMutator

from openai import OpenAI
client = OpenAI()

@dataclass
class MonsterverseAPI:
    """Facade for backend API endpoints described in the spec."""

    dataset_path: Optional[Path] = None
    vector_dir: Path = DATA_DIR / "chroma_db"

    generator: MonsterGenerator = field(default_factory=MonsterGenerator)
    mutator: MonsterMutator = field(default_factory=MonsterMutator)
    hybridizer: MonsterHybridizer = field(default_factory=MonsterHybridizer)
    search: VectorSearch = field(init=False)

    def __post_init__(self) -> None:
        self.search = VectorSearch(
            dataset_path=self.dataset_path,
            persist_dir=self.vector_dir,
        )

    # ------------------------------------------------------------------ search
    def query_text(self, prompt: str, top_k: int = 5) -> List[MonsterEntry]:
        """Return similar monsters for the text prompt."""
        return self.search.search_text(prompt, top_k=top_k)

    def query_image(self, image_bytes: np.ndarray, top_k: int = 5) -> List[MonsterEntry]:
        """Return similar monsters based on an uploaded image."""
        return self.search.search_image(image_bytes, top_k=top_k)

    def ask(
        self,
        question: str,
        top_k: int = 3,
    ) -> Dict[str, List[MonsterEntry]]:
        """Answer a question via a lightweight RAG-style lookup."""
        if not question:
            return {"answer": "Please provide a question.", "context": []}
        context_entries: List[MonsterEntry] = []
        context_entries = self.query_text(question, top_k=15)
        #answer = self._compose_answer(question, context_entries)
        
        # Step 2: compose context
        context_text = "\n".join(json.dumps(e) for e in context_entries)
        print("context_text", context_text)

        # Step 3: ask the LLM to filter and reason
        prompt = f"""
        You are a D&D monster expert.
        Here are some monster entries:\n\n{context_text}

        The user asked: "{question}"

        Based on the data above, select which monsters best fit the query
        and explain your reasoning briefly.
        Be strict about numerical constraints (e.g., challenge rating > 5).
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
        )

        return {
            "answer": response.choices[0].message.content,
            "context": context_entries,
        }
        

    # ----------------------------------------------------------- forge stubs
    def generate_monster(self, payload: Dict[str, Any]) -> MonsterEntry:
        """API wrapper for generation endpoint."""
        return self.generator.generate_monster(
            prompt=payload.get("prompt", ""),
            traits=payload.get("traits", {}),
        )

    def mutate_monster(self, payload: Dict[str, Any]) -> MonsterEntry:
        """API wrapper for mutation endpoint."""
        raise NotImplementedError("Mutation API not implemented yet.")

    def hybridize(self, payload: Dict[str, List[str]]) -> MonsterEntry:
        """Combine multiple monsters."""
        raise NotImplementedError("Hybrid API not implemented yet.")

    # ---------------------------------------------------------------- helpers
    def _compose_answer(
        self,
        question: str,
        context_entries: List[MonsterEntry],
    ) -> str:
        if not context_entries:
            return "No matching monsters were found."

        bullet_points = []
        for entry in context_entries:
            print("Entry in context for answer:", entry)
            name = entry.get("name", "Unknown")
            description = entry.get("description") or "No description available."
            description = " ".join(description.split())

            stats_data = entry.get("stats", {}) or {}
            cr = stats_data.get("challenge", "N/A")

            print(name, cr, stats_data.get("challenge"), stats_data)
            bullet_points.append(f"- **{name}** (CR {cr}): {description}")

        summary = "\n".join(bullet_points)
        return (
            f"Based on {len(context_entries)} similar monsters related to '{question}', "
            f"here is what I found:\n{summary}"
        )


    def _entry_to_dict(self, entry: MonsterEntry) -> Dict[str, Any]:
        return {
            "id": entry.id,
            "name": entry.name,
            "type": entry.type,
            "size": entry.size,
            "alignment": entry.alignment,
            "challenge_rating": entry.challenge_rating,
            "armor_class": entry.armor_class,
            "hit_points": entry.hit_points,
            "speed": entry.speed,
            "description": entry.description,
            "traits": entry.traits,
            "actions": entry.actions,
            "image_url": entry.image_url,
        }

