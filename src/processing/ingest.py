"""Ingestion orchestration for monster data sources."""

from dataclasses import dataclass
from datetime import datetime
import logging
from pathlib import Path
from typing import Iterable, List, Optional

from ..config import ensure_directories
from .dataset import MonsterDataset, MonsterEntry
from .scraper import scrape_monster

LOGGER = logging.getLogger(__name__)


@dataclass
class IngestOptions:
    names: Iterable[str]
    dataset_path: Optional[Path] = None
    continue_on_error: bool = True


class MonsterIngestor:
    """Coordinates ingestion runs and persists the dataset."""

    def __init__(self, options: IngestOptions) -> None:
        ensure_directories()
        self.options = options
        self.dataset = MonsterDataset(storage_path=options.dataset_path)
        self.dataset.load()

    def ingest(self) -> List[MonsterEntry]:
        """Run ingestion for every monster name provided."""
        ingested: List[MonsterEntry] = []
        total = len(self.options.names)
        for i, raw_name in enumerate(self.options.names):
            name = raw_name.strip()
            if not name:
                continue
            try:
                entry = scrape_monster(name)
            except Exception as exc:
                LOGGER.warning("Failed to ingest %s: %s", name, exc)
                if not self.options.continue_on_error:
                    raise
                continue
            entry.metadata.setdefault(
                "ingestion_time", datetime.utcnow().isoformat() + "Z")
            entry.metadata.setdefault("ingested_input", name)
            self.dataset.add_entry(entry)
            ingested.append(entry)
            LOGGER.info("Ingested %s", entry.id)
        if ingested:
            self.dataset.save()
        return ingested
