"""Visualization helpers for the Monsterverse UI."""

from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class VisualizationPipeline:
    """Builds 2D semantic maps and exportable data."""

    def compute_projection(self, embeddings: Sequence[Sequence[float]]) -> List[Dict[str, float]]:
        """Project embeddings into 2D space using UMAP/t-SNE."""
        # TODO: implement UMAP pipeline with caching support
        raise NotImplementedError()

    def format_for_ui(self, projection: List[Dict[str, float]], entries: List[Dict[str, float]]) -> Dict[str, List[Dict]]:
        """Prepare map payload for the UI."""
        # TODO: add cluster labels, metadata, and hover hints
        raise NotImplementedError()
