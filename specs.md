# 🐉 Monsterverse AI System — Project Specification

## Overview
Build an AI-powered **Monsterverse Explorer & Generator** that allows users to explore, search, and generate *Dungeons & Dragons* monsters using multimodal AI techniques.  
The system combines **CLIP embeddings**, **vector databases**, **RAG (Retrieval-Augmented Generation)**, **LLMs**, **LoRAs**, and **diffusion models** to create an interactive 2D semantic map of monsters with generation and mutation capabilities.


---

## Objectives

### 1. Data Intelligence Layer (Monster Intelligence System)
- Collect, preprocess, and structure monster data (images, text, stats).
- Generate multimodal embeddings (text + image) using CLIP.
- Enable similarity search (text-to-image, image-to-image, hybrid queries).
- Provide an LLM interface for semantic Q&A about monsters.

### 2. Generation Layer (Monster Forge System)
- Generate new monsters (text + stats + image) as variations or hybrids.
- Modify existing monsters (e.g., change stats → update visuals).
- Use a diffusion model (Stable Diffusion / FLUX) optionally fine-tuned with LoRA.
- Maintain consistency between description, stats, and visuals.

### 3. Interface Layer (Monsterverse UI)
- Display monsters on a 2D semantic map (UMAP/t-SNE projection).
- Enable hover-based similarity highlighting.
- Support search by text or image.
- Provide interactive generation and mutation controls.

---

## System Architecture

### 🧠 Monster Intelligence System
**Purpose:** Knowledge representation, semantic search, and LLM Q&A.

**Components:**
- Web scraper for monster pages:  
  `https://www.aidedd.org/dnd/monstres.php?vo=<monster_name>`
- Preprocessing module for extracting text, stats, and images.
- CLIP embedding generator (`openai/clip-vit-large-patch14` or similar).
- Vector database (Chromadb).
- LLM retrieval layer (RAG) for question answering. Which used the context provided by the vectordb.

**Deliverables:**
- Structured monster dataset (JSON or DB).
- Embedding + indexing pipeline.
- Query service supporting:
  - text → image similarity
  - image → image similarity
  - text-based Q&A via RAG

---

### 🧬 Monster Forge System
**Purpose:** Controlled generation and mutation of monsters.

**Components:**
- RAG-augmented LLM (GPT-4, LLaMA 3, etc.) for generating new monsters.
- Diffusion model (Stable Diffusion / SDXL / FLUX) for image generation. Could use the diffusers library.
- Optional LoRA for D&D-style visual domain adaptation. 
- Image-to-image or ControlNet conditioning for visual mutation.
- Reintegration of generated monsters into database (embedding + indexing).

**Deliverables:**
- API endpoints for:
  - `generate_monster`
  - `mutate_monster`
  - `hybridize_monsters`
- Diffusion generation pipeline with prompt templates.
- Stat–description consistency validator.
- Auto re-indexing of generated monsters.

---

### 🌐 Monsterverse Interface
**Purpose:** Interactive exploration, search, and generation.

**Components:**
- Web app (Streamlit / Gradio / Dash).
- UMAP/t-SNE projection of embeddings for 2D visualization.
- Interactive map with hover highlighting and cluster navigation.
- Search by text or uploaded image.
- Generation and mutation controls connected to backend APIs.

**Deliverables:**
- Visual monster map.
- Monster cards (image + stats + description).
- Search and filter tools.
- Integrated controls for generation and mutation.

---

## Technical Stack

| Layer | Suggested Tools / Libraries |
|-------|-----------------------------|
| **Scraping / Preprocessing** | `requests`, `BeautifulSoup`, `pandas` |
| **Embeddings** | `HuggingFace Transformers`, `OpenAI CLIP` |
| **Vector Storage** | `Chromadb` |
| **RAG + LLM** | `Start wth langchain with an openai backend, I will switch to a local llm later` |
| **Image Generation** | `Stable Diffusion`, `Diffusers` |
| **Visualization** | `UMAP`, `Plotly`, `Streamlit`, `Gradio` |
| **Storage / Persistence** | JSON / SQLite / MongoDB |

---

## API Overview

### Monster Intelligence API

| Endpoint | Method | Description |
|-----------|--------|-------------|
| `/query_text` | POST | Return top-N similar monsters to a text description. |
| `/query_image` | POST | Return top-N similar monsters to an image. |
| `/get_monster/<id>` | GET | Retrieve full monster metadata. |
| `/ask` | POST | LLM Q&A with RAG retrieval. |

### Monster Forge API

| Endpoint | Method | Description |
|-----------|--------|-------------|
| `/generate_monster` | POST | Generate a new monster (text + image). |
| `/mutate_monster` | POST | Modify an existing monster’s stats/traits. |
| `/hybridize` | POST | Combine traits of two or more monsters. |

### Monsterverse Interface API

| Endpoint | Method | Description |
|-----------|--------|-------------|
| `/map_data` | GET | Return 2D projection + metadata for visualization. |
| `/upload_query` | POST | Handle uploaded images for similarity search. |

---

## Data Model Example
Create a data representation and storage subsystem for D&D monsters that will serve as the foundation for the Monsterverse AI system.  
It must support:
- clean structured storage of monster attributes,
- efficient embedding updates and retrieval,
- compatibility with vector databases and JSON APIs,
- and easy integration into RAG + generation pipelines.

{
  "id": "mezzoloth",
  "name": "Mezzoloth",
  "source_url": "https://www.aidedd.org/dnd/monstres.php?vo=mezzoloth",
  "type": "Fiend (Yugoloth)",
  "size": "Medium",
  "alignment": "Neutral Evil",
  "challenge_rating": 5,
  "armor_class": 18,
  "hit_points": 75,
  "speed": "40 ft.",
  "abilities": {"STR": 16, "DEX": 10, "CON": 15, "INT": 11, "WIS": 10, "CHA": 10},
  "traits": [
    {"name": "Magic Resistance", "desc": "The mezzoloth has advantage on saving throws against spells."}
  ],
  "actions": [
    {"name": "Multiattack", "desc": "The mezzoloth makes two claw attacks."}
  ],
  "description": "Insectoid fiends from the lower planes, mercenaries of the yugoloth legions.",
  "image_url": "https://www.aidedd.org/dnd/images/mezzoloth.jpg",
  "embeddings": {
    "text": [0.021, -0.103, ...],
    "image": [0.034, 0.012, ...],
    "combined": [0.028, -0.055, ...]
  },
  "visualization": {"umap_x": -1.25, "umap_y": 3.42, "cluster": "fiends"},
  "metadata": {
    "created_at": "2025-11-11T10:30:00Z",
    "source": "aidedd.org",
    "embedding_model": "openai/clip-vit-large-patch14",
    "revision": 1
  }
}


## Non-Functional Requirements
- Modularity: Each subsystem must be independently operable and replaceable. Clean file system.
- Extensibility: New monsters or embeddings can be added without retraining.
- Reproducibility: Deterministic scripts for scraping, embedding, and visualization.
- Scalability: CLIP + chromadb pipeline supports at least 5,000 monsters.
- GPU Utilization: Diffusion and CLIP must use CUDA if available.