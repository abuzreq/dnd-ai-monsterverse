"""Structures and utilities for the monster dataset."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import DATA_DIR


@dataclass
class MonsterEntry(dict):
    id: str = ""
    name: str = ""
    source_url: str = ""
    type: Optional[str] = None
    size: Optional[str] = None
    alignment: Optional[str] = None
    challenge_rating: Optional[float] = None
    armor_class: Optional[int] = None
    hit_points: Optional[int] = None
    speed: Optional[int] = None
    description: str = ""
    stats: Dict[str, Any] = field(default_factory=dict)
    ability_scores: Dict[str, int] = field(default_factory=dict)
    ability_modifiers: Dict[str, int] = field(default_factory=dict)
    traits: List[Dict[str, str]] = field(default_factory=list)
    actions: List[Dict[str, str]] = field(default_factory=list)
    image_url: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Populate the dict part of this object
        super().__init__(asdict(self))


class MonsterDataset:
    """Data store for scraped and generated monsters."""

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self.storage_path = storage_path or DATA_DIR / "monsters.json"
        self._entries: Dict[str, MonsterEntry] = {}

    def load(self) -> None:
        """Load entries from disk if they exist."""
        if not self.storage_path.exists():
            return
        with self.storage_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        for entry_data in payload:
            entry = self._entry_from_dict(entry_data)
            self._entries[entry.id] = entry

    def save(self) -> None:
        """Persist the current dataset."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [self._entry_to_dict(entry) for entry in self.list_entries()]
        with self.storage_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)

    def add_entry(self, entry: MonsterEntry) -> None:
        """Add or update an entry."""
        self._entries[entry.id] = entry

    def list_entries(self) -> List[MonsterEntry]:
        """Return current entries."""
        return list(self._entries.values())

    def _entry_from_dict(self, payload: Dict[str, Any]) -> MonsterEntry:
        """Construct an entry while ensuring missing fields are filled."""
        ability_scores = payload.get("ability_scores")
        if ability_scores is None:
            ability_scores = payload.get("abilities", {})
        metadata = payload.get("metadata", {}) or {}
        ability_modifiers = payload.get(
            "ability_modifiers") or metadata.get("ability_modifiers", {})

        return MonsterEntry(
            id=payload["id"],
            name=payload.get("name", ""),
            source_url=payload.get("source_url", ""),
            type=payload.get("type"),
            size=payload.get("size"),
            alignment=payload.get("alignment"),
            challenge_rating=_coerce_float(payload.get("challenge_rating")),
            armor_class=_coerce_int(payload.get("armor_class")),
            hit_points=_coerce_int(payload.get("hit_points")),
            speed=_coerce_int(payload.get("speed")),
            description=payload.get("description", ""),
            stats=payload.get("stats", {}),
            ability_scores=ability_scores or {},
            ability_modifiers=_coerce_dict(ability_modifiers),
            traits=payload.get("traits", []),
            actions=payload.get("actions", []),
            image_url=payload.get("image_url"),
            metadata=metadata,
        )

    def _entry_to_dict(self, entry: MonsterEntry) -> Dict[str, Any]:
        """Clean dataclass into primitives for JSON serialization."""
        payload = asdict(entry)
        for field in (
            "armor_class",
            "hit_points",
            "speed",
            "challenge_rating",
            "size",
            "alignment",
        ):
            payload.pop(field, None)
        return payload


def _coerce_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coerce_int(value: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _coerce_dict(value: Any) -> Dict[str, int]:
    if isinstance(value, dict):
        return value
    return {}
