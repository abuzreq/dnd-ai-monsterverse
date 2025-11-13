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


from pydantic import BaseModel

class MonsterFilterResult(BaseModel):
    matching_monster_ids: List[str]  # or List[int] depending on your data
    reasoning: str
        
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
        num_monsters: int = 3,
        image_bytes: Optional[np.ndarray] = None,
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

        Here are some monster entries:
        {context_text}

        The user asked for: "{question}"

        Your task:
        1. Decide which monsters best fit the user's request.
        2. Be strict about numerical constraints (CR, HP, AC, etc).
        3. If nothing fits, return an empty list and explain that you couldn't find any.
        4. Pick at most {num_monsters} monsters that best match the criteria.

        Return your answer in this JSON format only:

        {{
        "matching_monster_ids": [/* array of monster IDs that match */],
        "reasoning": "short explanation of why those IDs were chosen"
        }}
        """

        response = client.beta.chat.completions.parse(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format=MonsterFilterResult,
        )

        result: MonsterFilterResult = response.choices[0].message.parsed

        matching_ids = result.matching_monster_ids  # <-- just the IDs
        reasoning = result.reasoning                # <-- reasoning as a separate string

        print("IDs:", matching_ids)
        print("Reasoning:", reasoning)

        return {
            "answer": reasoning,
            "context": matching_ids,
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

