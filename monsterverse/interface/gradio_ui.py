"""Gradio interface for the Monsterverse search experience."""

from __future__ import annotations

import numpy as np

import gradio as gr

from .api import MonsterverseAPI
from ..data_intelligence.dataset import MonsterEntry


def _entry_summary(entry: dict) -> str:
    print("\nEntry------", entry.get("name"))

    # Extract description and create a short snippet
    description = (entry.get("description") or "No description available.").strip()
    snippet = description.split(".")[0][:240]

    # Access nested stats safely
    stats_data = entry.get("stats", {}) or {}
    type_ = stats_data.get("type") or entry.get("type") or "Unknown"
    cr = (
        stats_data.get("challenge")
        or stats_data.get("challenge_rating")
        or entry.get("challenge_rating")
        or "N/A"
    )
    hp = stats_data.get("hit_points") or entry.get("hit_points") or "N/A"
    ac = stats_data.get("armor_class") or entry.get("armor_class") or "N/A"

    # Build summary line
    stats = [
        f"Type: {type_}",
        f"CR: {cr}",
        f"HP: {hp}",
        f"AC: {ac}",
    ]
    stats_line = ", ".join(stats)

    # Return formatted markdown summary
    return f"### {entry.get('name')}\n{stats_line}\n\n{snippet}..."



def _entries_to_markdown(entries: list[MonsterEntry]) -> str:
    if not entries:
        return "No matching monsters were found."
    return "\n\n".join(_entry_summary(entry) for entry in entries)


def build_interface(api: MonsterverseAPI | None = None) -> gr.Blocks:
    api = api or MonsterverseAPI()

    def handle_text_search(query: str, top_k: int) -> str:
        if not query:
            return "Enter a description to search."
        return _entries_to_markdown(api.query_text(query, top_k=top_k))

    def handle_image_search(image_bytes: np.ndarray, top_k: int) -> str:
        if image_bytes is None:
            return "Upload an image to search."
        return _entries_to_markdown(api.query_image(image_bytes, top_k=top_k))

    def handle_question(question: str, top_k: int) -> tuple[str, str]:
        response = api.ask(question, top_k=top_k)
        context_entries = [
            api.search.get_entry(item["id"]) or item
            for item in response.get("context", [])
        ]
        return response.get("answer", ""), _entries_to_markdown(context_entries)

    with gr.Blocks(title="Monsterverse Explorer") as demo:
        gr.Markdown(
            "## Monsterverse Explorer\n"
            "Search, compare, and ask questions about D&D monsters using CLIP embeddings."
        )
        with gr.Tab("Text Search"):
            text_input = gr.Textbox(label="Describe a monster", placeholder="fire-breathing dragon with high AC")
            topk_slider = gr.Slider(1, 10, value=5, step=1, label="Top K")
            text_button = gr.Button("Search")
            text_results = gr.Markdown()
            text_button.click(
                handle_text_search,
                inputs=[text_input, topk_slider],
                outputs=text_results,
            )
        with gr.Tab("Image Search"):
            image_input = gr.Image(type="numpy", label="Upload reference art")
            image_topk = gr.Slider(1, 10, value=5, step=1, label="Top K")
            image_button = gr.Button("Search by Image")
            image_results = gr.Markdown()
            image_button.click(
                handle_image_search,
                inputs=[image_input, image_topk],
                outputs=image_results,
            )
        with gr.Tab("Ask"):
            question_box = gr.Textbox(label="Question", placeholder="Which fiends resist fire damage?")
            ask_topk = gr.Slider(1, 10, value=3, step=1, label="Context size")
            ask_button = gr.Button("Ask Monsterverse")
            answer_box = gr.Markdown()
            context_md = gr.Markdown()
            ask_button.click(
                handle_question,
                inputs=[question_box, ask_topk],
                outputs=[answer_box, context_md],
            )
    return demo


def launch(api: MonsterverseAPI | None = None, **kwargs: object) -> None:
    """Launch the Gradio Blocks app."""
    interface = build_interface(api)
    interface.queue().launch(**kwargs)
