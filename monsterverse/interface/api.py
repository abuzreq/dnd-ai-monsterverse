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


class MonsterFilterResult(BaseModel):
    matching_monster_ids: List[str]  # or List[int] depending on your data
    reasoning: str


class MonsterGenerationResult(BaseModel):
    updated_monster_json: str
    image_prompt: str
    reasoning: str
    generated_image_url: str


class MonsterverseAPI:
    """Facade for backend API endpoints described in the spec."""

    dataset_path: Optional[Path] = None
    vector_dir: Path = DATA_DIR / "chroma_db"

    generator: MonsterGenerator = field(default_factory=MonsterGenerator)
    mutator: MonsterMutator = field(default_factory=MonsterMutator)
    hybridizer: MonsterHybridizer = field(default_factory=MonsterHybridizer)
    search: VectorSearch = field(init=False)

    def __init__(self) -> None:
        print("INIT")
        self.client = OpenAI()
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.reasoning_llm = ChatOpenAI(
            model="gpt-5-mini-2025-08-07")

        # --------------- tools -------------------------
        @tool("create_monster_variant")
        def create_monster_variant(monster_json: str, image_url: str, user_instructions: str) -> dict:
            """
            Takes in json describing a monster (monster_json), a monster image url (monster_image_url), and a user request for modifications (user_instructions).
            Returns: { "updated_monster_json": ..., "image_prompt": ..., "reasoning": ... }
            """
            image_bytes = Path(image_url).read_bytes()
            monster_image_b64 = base64.b64encode(image_bytes).decode("utf-8")
            monster_image_b64_url = f"data:image/jpeg;base64,{monster_image_b64}"

            response = self.client.chat.completions.create(
                model="gpt-5",
                reasoning_effort="low",
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are an expert D&D monster designer. "
                            "Modify the monster according to the user_instructions."
                        )
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": monster_json},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": monster_image_b64_url
                                }
                            },
                            {
                                "type": "text",
                                "text": (
                                    f"""
                                    Generate a new monster variation using these instructions:\n{user_instructions}\n\n
                                    Return your answer in this JSON format only:
                                    {{
                                        "updated_monster_json": "{{JSON object representing the new monster}}",
                                        "image_prompt": "a text prompt for generating an image of the new monster",
                                        "reasoning": "short explanation of your reasoning"
                                    }}
                                    """
                                )
                            }
                        ]
                    }
                ]
            )
            print("create_monster_variant response", response)
            return response.choices[0].message.content

        @tool("generate_monster_image")
        def generate_monster_image(image_prompt: str) -> str:
            """
            Generates a monster image using OpenAI's image model using an image_prompt.
            Returns url of the generated image (generated_image_url).
            """
            img = self.client.images.generate(
                model="dall-e-3",
                prompt=image_prompt,
                size="1024x1024",
            )
            print(img)
            '''
            image_bytes = base64.b64decode(img.data[0].b64_json)

            with open("output.png", "wb") as f:
                f.write(image_bytes)
    
            return img.data[0].b64_json
            '''

            return img.data[0].url

        @tool
        def query_monsters(text: str = "Find similar") -> str:
            """Return monster entries from vectordb of monsters using a text query."""
            print("tool query_monsters response",)
            results = self.search.hybrid_search(text, None, top_k=20)
            return json.dumps([e for e in results])

        # Create a LangChain agent that can call these tools
        self.search_agent = create_agent(
            tools=[],
            model=self.llm,
            system_prompt="You are a Dungeons & Dragons monster expert.",
            response_format=MonsterFilterResult
        )

        self.generation_agent = create_agent(
            tools=[
                create_monster_variant,
                generate_monster_image,
            ],
            model=self.reasoning_llm,
            system_prompt="You are an expert D&D monster designer.",
            response_format=MonsterGenerationResult,
            debug=True,
        )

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

    def query_both(self, prompt: str, image_bytes: np.ndarray, top_k: int = 5) -> List[MonsterEntry]:
        """Return similar monsters based on an uploaded image."""
        return self.search.hybrid_search(prompt, image_bytes, top_k=top_k)

    def ask(
        self,
        question: str,
        top_k: int = 3,
        image_bytes: np.ndarray = None,
    ) -> Dict[str, List[str]]:
        """Answer a question via a tool-using LangChain agent."""

        if not question and image_bytes is None:
            return {"answer": "Please provide a question or an image.", "context": []}

        if not question:
            question = "Find similar monsters."

        context_entries: List[MonsterEntry] = self.search.hybrid_search(
            text_query=question,
            image_bytes=image_bytes,
            top_k=40)

        context_text = "\n".join(json.dumps(e) for e in context_entries)
        ids = [c.id for c in context_entries]
        print("context", len(ids), ids)

        # LLM prompt
        prompt = f"""
        You are a D&D monster expert.

        
        Here are some monster entries as context:
        {context_text}

        The user asked for: "{question}"

        Your task:
        1. Decide which monsters best fit the user's request.
        2. Be strict about numerical constraints (CR, HP, AC, etc).
        3. If nothing fits, return an empty list and explain that you couldn't find any.
        4. Pick at most {top_k} monsters that best match the criteria.

        Return your answer in this JSON format only:

        {{
          "matching_monster_ids": [/* array of monster IDs that match */],
          "reasoning": "short explanation of why those IDs were chosen"
        }}
        """
        inputs = {"messages": [{"role": "user", "content": prompt}]}

        # Use the agent to allow tool usage if needed
        response_text = self.search_agent.invoke(inputs)

        parsed_response: MonsterFilterResult = response_text.get(
            "structured_response", "{}")
        matching_ids = parsed_response.matching_monster_ids
        reasoning = parsed_response.reasoning

        print("IDs:", matching_ids)
        print("Reasoning:", reasoning)

        return {
            "answer": reasoning,
            "context": matching_ids,
        }

    def generate_monster_variant(self,
                                 base_monster: MonsterEntry,
                                 user_instructions: str,
                                 ) -> Dict[str, Any]:

        monster_json = json.dumps(base_monster)
        print("---------------------", monster_json)
        inputs = {"messages": [{"role": "user", "content": [
            {"type": "text",
                "text":
                    (f"""
                     You are expert D&D monster designer. Modify the monster according to the user instructions. 
                     Use the tool create_monster_variant to create a new monster variant.
                     Then use the tool generate_monster_image to create an image for the new monster.
                     Return the final results of both create_monster_variant and generate_monster_image, namely:
                       {{
                                        "updated_monster_json": "{{JSON object representing the new monster}}",
                                        "image_prompt": "a text prompt for generating an image of the new monster",
                                        "reasoning": "short explanation of your reasoning",
                                        "generated_image_url": "url of the generated monster image"
                        }}
                     """
                     )},
            {"type": "text",
                "text": f"monster_json: {monster_json}"},
            {"type": "text", "text": f"user_instructions: {user_instructions}"},

        ]}]}

        result = self.generation_agent.invoke(inputs)
        
        print("generate_monster_variant result", result)
        return result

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
