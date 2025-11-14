"""API layer for serving the Monsterverse UI."""

from __future__ import annotations

import base64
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

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain.agents import create_agent
from langchain.messages import HumanMessage, AIMessage, SystemMessage

from pydantic import BaseModel

from openai import OpenAI
client = OpenAI()


class MonsterFilterResult(BaseModel):
    matching_monster_ids: List[str]  # or List[int] depending on your data
    reasoning: str


class MonsterverseAPI:
    """Facade for backend API endpoints described in the spec."""

    dataset_path: Optional[Path] = None
    vector_dir: Path = DATA_DIR / "chroma_db"

    generator: MonsterGenerator = field(default_factory=MonsterGenerator)
    mutator: MonsterMutator = field(default_factory=MonsterMutator)
    hybridizer: MonsterHybridizer = field(default_factory=MonsterHybridizer)
    search: VectorSearch = field(init=False)

    def __init__(self) -> None:
        self.search = VectorSearch(
            dataset_path=self.dataset_path,
            persist_dir=self.vector_dir,
        )
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

        # Wrap tools for LangChain
        @tool
        def query_tool(text: str = "Find similar", image: str = None) -> str:
            """Return monster entries whether using a text and/or an image."""
            print("USING THE TOOL query_tool with text:",
                  text, "and image:", image is not None)
            results = self.search.hybrid_search(text, image, top_k=15)
            print([m.id for m in results])
            return json.dumps([e for e in results])

        self.tools = [query_tool]
        print("INIT")
        # Create a LangChain agent that can call these tools
        self.agent = create_agent(
            tools=self.tools,
            model=self.llm,
            system_prompt="You are a Dungeons & Dragons monster expert.",
        #     response_format=MonsterFilterResult
        )

    def ask(
        self,
        question: str,
        top_k: int = 3,
        image_bytes: bytes = None,
    ) -> Dict[str, List[str]]:
        """Answer a question via a tool-using LangChain agent."""

        if not question:
            question = "Find similar monsters."

        '''
        context_entries: List[MonsterEntry] = self.search.hybrid_search(
            text_query=question if question else None,
            image_bytes=image_bytes,
            top_k=top_k)

        context_text = "\n".join(json.dumps(e) for e in context_entries)
        print("context_text", context_text)
        '''

        # LLM prompt
        prompt = f"""
        The user asked for CRITERIA="{question}"
 
        Your task:
        1. Call `query_tool` to retrieve relevant monsters. Use CRITERIA as the text parameter, and well as an image if it was provided by the system.
        2. Decide which at most {top_k} monsters best fit the user's CRITERIA.
        3. Be strict about numerical constraints (CR, HP, AC, etc).
        4. If nothing fits, return an empty list and explain that you couldn't find any.

        Return your answer in this JSON format only:

        {{
          "matching_monster_ids": [/* array of monster IDs that match */],
          "reasoning": "short explanation of why those IDs were chosen"
        }}
        """
    
        messages = {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "base64": base64.b64encode(image_bytes).decode("utf-8"),
                    "mime_type": "image/jpg",
                } if image_bytes is not None else {},
            ]
        }
        
                # Use the agent to allow tool usage if needed
        response_text = self.agent.invoke(messages)
        print("response_text", response_text)

        parsed_response: MonsterFilterResult = response_text.get("structured_response", "{}")
        matching_ids = parsed_response.matching_monster_ids
        reasoning = parsed_response.reasoning

        print("IDs:", matching_ids)
        print("Reasoning:", reasoning)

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
            description = entry.get(
                "description") or "No description available."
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
