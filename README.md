# Monsterverse AI System

AI-powered explorer and generator for *Dungeons & Dragons* monsters. 
Search for monsters by image or describe what you want then generate variations on the monster you find, all with a new image and description.

This project combines a multimodal vector database with an LLM to power RAG-style search over D&D monsters, using shared embeddings for both text and images. It uses LangChain to build tool-using agents and to abstract away the underlying model provider, so reasoning, retrieval, and image generation can swap between vendors with minimal code changes. 

## Project layout

- `src/` – Core package for the intelligence, generation, and interface layers.
- `scripts/` – Entry scripts for data ingestion, embedding builds, and API/UI startup.
- `data/` – Persistent data directory; includes the example monster dataset used by this repo.

Because the example dataset is small, a prebuilt dataset is checked into the repository for convenience. In a larger deployment you would typically not commit this file; instead you would re-run ingestion to regenerate it.

## Environment setup (uv recommended)

This project targets Python 3.10+. The easiest way to manage dependencies is via [uv](https://github.com/astral-sh/uv), a fast Python package/dependency manager.

```bash
# Create and activate a virtual environment
uv venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate

# Install project dependencies
uv pip install -r requirements.txt
```

You can still use `pip` directly if you prefer:

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To enable CUDA, first install pytorch from the [official source](https://pytorch.org/get-started/locally/)
My installation cmd was: 
```
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Data ingestion

The ingestion pipeline scrapes monster pages from `aidedd.org`, parses their rules text, stats, and images, and writes everything into a single JSON dataset file. This file is what downstream components (embeddings, search, and the UI) operate on.

The main entry point is `scripts/ingest_data.py`, which coordinates scraping via the processing layer:

```bash
# Ingest a specific list of monsters by name
uv run scripts/ingest_data.py --names "Mezzoloth,Nalfeshnee"
or 
python scripts/ingest_data.py --names "Mezzoloth,Nalfeshnee"

# Read monster URLs from a CSV (with a `url` column) and override the output path
uv run scripts/ingest_data.py --file seeds.csv --output data/custom-monsters.json
```

If you do not pass any names or file, the script falls back to a curated sample list, which is what was used to build the example dataset in this repository. 

**Note:** to make things easier I am keeping the dataset I downloaded in the repository (found under data/images). But I don't own these images and are using them for learning purposes. If you intend to use them you should search-replace the absolute local paths in the image_url property inside the data/monsters.json file to match your file system. e.g. *[LOCAL_PATH]\\monsterverse\\data\\images\\mezzoloth.jpg* then run the build_embeddings.py script (see next)

## Building embeddings

Once you have a dataset file (either the bundled example or one you ingested yourself), you can build multimodal CLIP-based embeddings and persist them to a ChromaDB collection using `scripts/build_embeddings.py`:

```bash
# Build embeddings from the default dataset into data/chroma_db
uv run scripts/build_embeddings.py

# Explicitly select a dataset and a different persist directory
uv run scripts/build_embeddings.py \
  --dataset data/monsters.json \
  --persist-dir data/chroma_db
```

This script loads all monsters, builds a multi-modal text/image embedding, and stores them in a persistent ChromaDB collection under `data/chroma_db`. The search layer uses this collection to serve text, image, and hybrid similarity queries.

## Running the interface

After you have a dataset and built embeddings, you can launch the interactive Gradio explorer:

```bash
uv run scripts/start_api.py
```

- Note: The backend (langchain_google_genai and google-genai) will read GOOGLE_API_KEY automatically when you start the Gradio interface. Be sure to set it up in your system envirounment variables.

### Search:
- **Text search** – Similar monsters by description or attributes.
- **Image search** – Visual similarity search over monster art.
- **Ask Monsterverse** – Combines RAG reslts with LLM reasoning to aswer your questions.

### Generate (Prompt) 
Based on the monster you select in the Search tab, you can describe how you wish this monster to change and the system will use a combination of calls to LLMs and image generation to create a new monster with new monster stats and a new image.

### Generate (Stats)
By changing sliders reflecting a monster's stats (e.g. intelligence from 6 to 12), the system will apply changes to the monster's description as well as its image to reflect that change.



