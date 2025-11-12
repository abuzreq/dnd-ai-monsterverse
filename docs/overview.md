# Monsterverse Architecture Overview

This document captures the high-level layers that the skeleton prepares:

1. **Data Intelligence Layer**
   - `monsterverse.data_intelligence` handles dataset ingestion, CLIP embedding generation, and similarity search abstractions.
   - TODO: implement real scraping, embedding, and vector database connectors.

2. **Generation Layer**
   - `monsterverse.generation` exposes generator, mutator, and hybridizer stubs that will wrap LLM + diffusion workflows.
   - TODO: add RAG integration, Stable Diffusion + LoRA hooks, and consistency validators.

3. **Interface Layer**
   - `monsterverse.interface` will serve API endpoints, deliver 2D map data, and supply visualization helpers for hover/highlight interactions.
   - TODO: connect to FastAPI/Streamlit, wire query endpoints, and build map payload producers.

The `scripts/` folder holds plumbing scripts for ingestion, embeddings, and API bootstrapping. The `tests/` folder has a minimal import test as a placeholder.
