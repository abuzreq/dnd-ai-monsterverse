"""API layer for serving the Monsterverse UI."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
import requests
from google import genai
from google.genai import types
from langchain.agents import create_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from pydantic import BaseModel, ValidationError

from ..config import DATA_DIR
from ..processing.dataset import MonsterEntry
from ..processing.search import VectorSearch

LOGGER = logging.getLogger(__name__)
GENERATED_IMAGE_DIR = DATA_DIR / "generated"


class MonsterFilterResult(BaseModel):
    matching_monster_ids: List[str]  # or List[int] depending on your data
    reasoning: str


class MonsterGenerationResult(BaseModel):
    updated_monster_json: str
    image_prompt: str
    reasoning: str
    generated_image_local_path: str


class MonsterverseAPI:
    """Facade for backend API endpoints described in the spec."""

    def __init__(
        self,
        dataset_path: Optional[Path] = None,
        vector_dir: Optional[Path] = None,
        *,
        search: Optional[VectorSearch] = None,
        google_client: Optional[genai.Client] = None,
    ) -> None:
        self.dataset_path = dataset_path
        self.vector_dir = vector_dir or DATA_DIR / "chroma_db"
        self.search = search or VectorSearch(
            dataset_path=self.dataset_path,
            persist_dir=self.vector_dir,
        )
        self.google_client = google_client or genai.Client()

        self.reasoning_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            max_tokens=None,
            max_retries=2,
        )

        self._init_agents()

    def _init_agents(self) -> None:
        """Configure the LangChain agents and their supporting tools."""

        @tool("generate_monster_image")
        def generate_monster_image(image_prompt: str, original_image_url: str) -> str:
            """Generate a new monster image anchored on the original art."""
            LOGGER.debug(
                "Generating monster image with prompt '%s' for %s",
                image_prompt,
                original_image_url,
            )
            image_bytes = self._read_reference_image(original_image_url)

            response = self.google_client.models.generate_content(
                model="gemini-2.5-flash-image",
                contents=[
                    (
                        image_prompt
                        + " Keep the style and background consistent with the original image."
                    ),
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type="image/jpeg",
                    ),
                ],
            )
            generated_path = self._persist_generated_image(response)
            LOGGER.info("Generated monster variant saved to %s",
                        generated_path)
            return str(generated_path)

        @tool
        def query_monsters(text: str = "Find similar") -> str:
            """Return monster entries from vectordb of monsters using a text query."""
            LOGGER.debug("query_monsters tool invoked with text='%s'", text)
            results = self.search.hybrid_search(text, None, top_k=20)
            return json.dumps([e for e in results])

        self.search_agent = create_agent(
            tools=[],
            model=self.reasoning_llm,
            system_prompt="You are a Dungeons & Dragons monster expert.",
            response_format=MonsterFilterResult,
        )

        self.generation_agent = create_agent(
            tools=[generate_monster_image],
            model=self.reasoning_llm,
            system_prompt="You are an expert D&D monster designer.",
            response_format=MonsterGenerationResult,
            debug=True,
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

        prompt_text = question or "Find similar monsters."
        context_entries: List[MonsterEntry] = self.search.hybrid_search(
            text_query=prompt_text,
            image_bytes=image_bytes,
            top_k=40,
        )

        context_text = "\n".join(json.dumps(e) for e in context_entries)
        ids = [c.id for c in context_entries if c and getattr(c, "id", None)]
        LOGGER.debug(
            "Assembling ask() prompt with %d context entries.", len(ids))

        prompt = f"""
        You are a D&D monster expert.

        Here are some monster entries as context:
        {context_text}

        The user asked for: "{prompt_text}"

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

        try:
            response_text = self.search_agent.invoke(inputs)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception("Search agent failed to respond: %s", exc)
            fallback_reasoning = (
                "The reasoning agent was unavailable, so returning the closest matches instead."
            )
            return {"answer": fallback_reasoning, "context": ids[:top_k]}

        parsed_response = self._extract_filter_response(response_text)
        if parsed_response is None:
            LOGGER.warning("Search agent returned no structured response.")
            reasoning = (
                "Unable to parse the reasoning model output, showing closest matches instead."
            )
            matching_ids = ids[:top_k]
        else:
            reasoning = parsed_response.reasoning
            matching_ids = parsed_response.matching_monster_ids[:top_k]

        return {"answer": reasoning, "context": matching_ids}

    def generate_monster_variant(self,
                                 base_monster: MonsterEntry,
                                 user_instructions: str,
                                 ) -> Dict[str, Any]:

        monster_json = json.dumps(base_monster)
        inputs = {"messages": [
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
                            {
                                "type": "text",
                                "text": (
                                    f"""
                                    Given the following monster description:
                                    monster_json: {monster_json}"
                                    Generate a new monster variation following these instructions:\n{user_instructions}\n\n
                                    First create a JSON object (updated_monster_json) representing the new monster with updated fields.
                                    Second, create an image_prompt for generating an image of the new monster. Keep the style and background consistent with the original image.
                                    This should result in an updated_monster_json and an image_prompt for generating a new monster image as well as reasoning for the updates. 
                                    Next, use the tool generate_monster_image to create an image for the new monster given the image_prompt, and the monster image_url (found in monster_json). 
                                    This will return a path which you should return as generated_image_local_path.
                                    Return the final results in this JSON format only:
                                    {{
                                                        "updated_monster_json": "{{JSON object representing the new monster}}",
                                                        "image_prompt": "a text prompt for generating an image of the new monster",
                                                        "reasoning": "short explanation of your reasoning",
                                                        "generated_image_local_path": "url of the generated monster image"
                                        }}
                                    """
                                )
                            }
                        ]
            },
        ]}

        try:
            result = self.generation_agent.invoke(inputs)
        except Exception as exc:  # pragma: no cover - defensive
            LOGGER.exception(
                "Generation agent failed for monster %s: %s",
                base_monster.get("id"),
                exc,
            )
            raise

        payload: Dict[str, Any] = {}
        if isinstance(result, dict):
            payload.update(result)
        payload["raw_response"] = result
        payload["structured_response"] = self._extract_generation_response(
            result)

        LOGGER.debug(
            "Generated monster variant for %s with instructions '%s'",
            base_monster.get("id"),
            user_instructions,
        )
        return payload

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
            name = entry.get("name", "Unknown")
            description = entry.get(
                "description") or "No description available."
            description = " ".join(description.split())

            stats_data = entry.get("stats", {}) or {}
            cr = stats_data.get("challenge", "N/A")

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

    def _read_reference_image(self, original_image_url: str) -> bytes:
        """Return bytes for a local or remote monster image."""
        if not original_image_url:
            raise ValueError(
                "original_image_url is required for image generation.")

        path = Path(original_image_url)
        if path.is_file():
            return path.read_bytes()
        elif original_image_url.startswith(("http://", "https://")):
            try:
                response = requests.get(original_image_url, timeout=10)
                response.raise_for_status()
            except requests.RequestException as exc:  # pragma: no cover - network
                raise RuntimeError(
                    f"Failed to download reference image from {original_image_url}"
                ) from exc
            return response.content

        raise FileNotFoundError(
            f"Monster reference image '{original_image_url}' is not accessible."
        )

    def _persist_generated_image(self, response: Any) -> Path:
        """Persist the last binary payload from the multimodal response."""
        GENERATED_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
        saved_path: Optional[Path] = None
        for part in getattr(response, "parts", []):
            if getattr(part, "text", None):
                LOGGER.debug("Gemini image response text: %s", part.text)
                continue
            if getattr(part, "inline_data", None):
                image = part.as_image()
                saved_path = GENERATED_IMAGE_DIR / f"monster_{uuid4().hex}.png"
                image.save(saved_path)
        if saved_path is None:
            raise RuntimeError(
                "Image generation response did not include binary data.")
        return saved_path

    def _extract_filter_response(
        self, agent_response: Any
    ) -> Optional[MonsterFilterResult]:
        """Normalize agent responses into MonsterFilterResult objects."""
        candidate: Any = None
        if isinstance(agent_response, MonsterFilterResult):
            return agent_response
        if isinstance(agent_response, dict):
            candidate = (
                agent_response.get("structured_response")
                or agent_response.get("structured_output")
                or agent_response.get("output")
            )
            if isinstance(candidate, MonsterFilterResult):
                return candidate
        if isinstance(candidate, dict):
            try:
                return MonsterFilterResult(**candidate)
            except ValidationError:
                LOGGER.debug("Unable to coerce filter response: %s", candidate)
        return None

    def _extract_generation_response(
        self, agent_response: Any
    ) -> Optional[MonsterGenerationResult]:
        """Normalize generation agent responses into Pydantic models."""
        candidate: Any = None
        if isinstance(agent_response, MonsterGenerationResult):
            return agent_response
        if isinstance(agent_response, dict):
            candidate = (
                agent_response.get("structured_response")
                or agent_response.get("structured_output")
                or agent_response.get("output")
            )
            if isinstance(candidate, MonsterGenerationResult):
                return candidate
        if isinstance(candidate, dict):
            try:
                return MonsterGenerationResult(**candidate)
            except ValidationError:
                LOGGER.debug(
                    "Unable to coerce generation response: %s", candidate)
        return None