# Monsterverse AI System

Skeleton project for the **Monsterverse Explorer & Generator** described in `specs.md`.

## Structure

- `monsterverse/` – Core package for the intelligence, forge, and interface subsystems.
- `scripts/` – Entry scripts to run ingestion, embedding builds, and API bootstrapping.
- `tests/` – Placeholder tests validating importability.
- `docs/overview.md` – High-level architecture summary.

## Next Steps (TODO)

1. Implement the data pipeline (scraper, parser, JSON/DB persistence, CLIP embeddings, and Chromadb indexing).
2. Wire the generation layer to RAG-enabled LLMs and diffusion models (Stable Diffusion + LoRA), ensuring stat/image consistency.
3. Build out the interface (FastAPI/Streamlit) with map visualizations, query endpoints, and UI interactions described in the spec.

```bash
python -m monsterverse      # currently prints skeleton notice
python scripts/ingest_data.py
python scripts/build_embeddings.py
python scripts/start_api.py
```

> **Note:** `requirements.txt` pins `torch>=2.1.2`. To install the CUDA-enabled build, specify the wheel directly:
>
> ```bash
> pip install torch==2.1.2+cu118 -f https://download.pytorch.org/whl/torch_stable.html
> ```
> 
> Pip cannot combine `>=` with build metadata (the `+cu118` suffix), so the CUDA wheel must be chosen explicitly.

## Data ingestion

Trigger the scraper with `scripts/ingest_data.py` to populate `data/monsters.json` from the `aidedd.org` source.

```bash
python scripts/ingest_data.py --names "Mezzoloth,Nalfeshnee"
python scripts/ingest_data.py --file seeds.txt --output data/custom-monsters.json
```

The script can also read newline-separated names from a file, respects `--strict` to fail fast, and defaults to a curated sample list when no input is provided.

## Gradio interface

Once you have populated the dataset and built embeddings, launch the interactive explorer:

```bash
python scripts/start_api.py
```

The UI exposes:

- **Text search** → Calls `MonsterverseAPI.query_text`.
- **Image search** → Sends uploaded art through `MonsterverseAPI.query_image`.
- **Ask** → Uses `MonsterverseAPI.ask` to assemble a lightweight RAG answer with contextual cards.
