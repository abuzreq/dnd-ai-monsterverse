"""Build CLIP-based embeddings for all known monsters and store them in Chroma."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from monsterverse.data_intelligence.dataset import MonsterDataset
from monsterverse.data_intelligence.embeddings import (
    MonsterVectorDB,
    build_monster_vector_db,
)

LOGGER = logging.getLogger("monsterverse.build_embeddings")


def _load_dataset(path: Path | None) -> Sequence:
    dataset = MonsterDataset(storage_path=path)
    dataset.load()
    monsters = dataset.list_entries()
    if not monsters:
        raise SystemExit("No monsters found in the dataset. Ingest data first.")
    return monsters


def build_embeddings(
    dataset_path: Path | None,
    persist_dir: Path,
    include_images: bool,
) -> MonsterVectorDB:
    monsters = _load_dataset(dataset_path)
    LOGGER.info("Generating embeddings for %d monsters...", len(monsters))
    vector_db = build_monster_vector_db(
        monsters,
        persist_dir=persist_dir,
        include_images=include_images,
    )
    LOGGER.info("Embeddings persisted to %s", persist_dir)
    return vector_db


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to the monsters.json dataset (defaults to config DATA_DIR).",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=Path("data/chroma_db"),
        help="Directory where the ChromaDB collection will be stored.",
    )
    parser.add_argument(
        "--text-model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="SentenceTransformer model identifier for text embeddings.",
    )
    parser.add_argument(
        "--clip-model",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="CLIP model identifier for image embeddings.",
    )
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Disable image embeddings and only index text.",
    )
    parser.add_argument(
        "--query",
        "--query-text",
        dest="query_text",
        type=str,
        default=None,
        help="Run a sample text similarity query after building embeddings.",
    )
    parser.add_argument(
        "--query-image",
        type=Path,
        default=None,
        help="Run an image similarity query using the given image path.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to show for the sample query.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    vector_db = build_embeddings(
        dataset_path=args.dataset,
        persist_dir=args.persist_dir,
        include_images=not args.no_images,
    )
    if args.query_text:
        LOGGER.info("Running sample text query: %s", args.query_text)
        results = vector_db.query_text_to_text(
            args.query_text, n_results=args.top_k
        )
        _print_results("Text", results)
    if args.query_image:
        if not args.query_image.is_file():
            raise SystemExit(f"Image path not found: {args.query_image}")
        LOGGER.info("Running sample image query: %s", args.query_image)
        image_bytes = args.query_image.read_bytes()
        results = vector_db.query_image_to_text(
            image_bytes, n_results=args.top_k
        )
        _dump_image_results(results)
        _print_results("Image", results)


def _dump_image_results(results) -> None:
    temp_dir: Path | None = None
    for idx, match in enumerate(results, start=1):
        metadata = match.get("metadata") or {}
        image_path = metadata.get("image_path")
        if not image_path:
            continue
        source_path = Path(image_path)
        if not source_path.is_file():
            LOGGER.warning(
                "Image path %s for result %s is not accessible",
                image_path,
                match.get("id"),
            )
            continue
        if temp_dir is None:
            temp_dir = Path(tempfile.mkdtemp(prefix="monsterverse_images_"))
            LOGGER.info("Dumping image query results to %s", temp_dir)
        suffix = source_path.suffix or ".img"
        dest_path = temp_dir / f"result_{idx:02d}{suffix}"
        try:
            shutil.copyfile(source_path, dest_path)
        except OSError as exc:
            LOGGER.warning(
                "Failed to copy %s to %s: %s",
                source_path,
                dest_path,
                exc,
            )
            continue
        LOGGER.info("Result %d image saved to %s", idx, dest_path)
    if temp_dir is None:
        LOGGER.info("No query result images were written.")


def _print_results(label: str, results) -> None:
    if not results:
        print(f"{label} query returned no results.")
        return
    for idx, match in enumerate(results, start=1):
        metadata = match.get("metadata") or {}
        name = metadata.get("name", "unknown")
        challenge = metadata.get("challenge", "N/A")
        modality = metadata.get("modality", "unknown")
        print(
            f"{idx}. [{modality}] {name} (CR {challenge}) - distance {match['distance']:.4f}"
        )


if __name__ == "__main__":
    main()
