"""Gradio interface for the Monsterverse search experience."""

from __future__ import annotations

import numpy as np

import gradio as gr

from .api import MonsterverseAPI
from ..data_intelligence.dataset import MonsterEntry

PLACEHOLDER_IMAGE = "https://via.placeholder.com/512x384.png?text=Monsterverse"


def _entry_to_gallery_item(entry: MonsterEntry | dict) -> tuple[str, str]:
    """Build a gallery tuple (image, caption) for a monster entry."""
    if isinstance(entry, MonsterEntry):
        name = entry.name or "Unknown"
        image = entry.image_url or PLACEHOLDER_IMAGE
        type_ = entry.type or "Unknown"
        cr = entry.challenge_rating if entry.challenge_rating is not None else "N/A"
        ac = entry.armor_class if entry.armor_class is not None else "N/A"
        hp = entry.hit_points if entry.hit_points is not None else "N/A"
    else:
        name = entry.get("name", "Unknown")
        image = entry.get("image_url") or PLACEHOLDER_IMAGE
        stats = entry.get("stats", {}) or {}
        type_ = entry.get("type") or stats.get("type", "Unknown")
        cr = entry.get("challenge_rating", stats.get("challenge", "N/A"))
        ac = entry.get("armor_class", stats.get("armor_class", "N/A"))
        hp = entry.get("hit_points", stats.get("hit_points", "N/A"))
    caption = f"{name} — Type: {type_} | CR: {cr} | AC: {ac} | HP: {hp}"
    return image, caption


def _entries_to_gallery(entries: list[MonsterEntry | dict]) -> list[tuple[str, str]]:
    """Convert entries into gallery payloads (image, caption)."""
    if not entries:
        return []
    return [_entry_to_gallery_item(entry) for entry in entries]


def build_interface(api: MonsterverseAPI | None = None) -> gr.Blocks:
    api = api or MonsterverseAPI()

    def handle_text_search(query: str, top_k: int):
        if not query:
            return []
        return _entries_to_gallery(api.query_text(query, top_k=top_k))

    def handle_image_search(image_bytes, top_k: int):
        if image_bytes is None:
            return []
        return _entries_to_gallery(api.query_image(image_bytes, top_k=top_k))

    def handle_question(question: str, image_bytes: np.ndarray, top_k: int):
        response = api.ask(question, top_k=top_k, image_bytes=image_bytes)
        context_entries: list[MonsterEntry | dict] = []
        for item in response.get("context", []):
            if isinstance(item, MonsterEntry):
                context_entries.append(item)
            elif isinstance(item, dict):
                monster_id = item.get("id")
                context_entries.append(api.search.get_entry(monster_id) or item)
            else:
                context_entries.append(item)
        return "Reasoning:\n" + response.get("answer", ""), _entries_to_gallery(context_entries)

    with gr.Blocks(title="Monsterverse Explorer", fill_height=True) as demo:
        gr.Markdown(
            "## Monsterverse Explorer\n"
            "Search, compare, and ask questions about D&D monsters."
        )
        with gr.Tab("Ask"):
            question_box = gr.Textbox(label="Criteria", placeholder="Which fiends resist fire damage?")
            image_input = gr.Image(type="numpy", label="Optional reference image")
            ask_topk = gr.Slider(1, 10, value=3, step=1, label="Top K")
            ask_button = gr.Button("Ask Monsterverse")
            answer_box = gr.Markdown()
            context_md = gr.Gallery(label="Results", columns=5, height=520, object_fit="contain")
            ask_button.click(
                handle_question,
                inputs=[question_box, image_input, ask_topk],
                outputs=[answer_box, context_md],
            )
        with gr.Tab("Text Search"):
            text_input = gr.Textbox(label="Describe a monster", placeholder="fire-breathing dragon with high AC")
            topk_slider = gr.Slider(1, 10, value=5, step=1, label="Top K")
            text_button = gr.Button("Search")
            text_results = gr.Gallery(label="Results", columns=5, height=520, object_fit="contain")
            text_button.click(
                handle_text_search,
                inputs=[text_input, topk_slider],
                outputs=text_results,
            )
        with gr.Tab("Image Search"):
            image_input = gr.Image(type="numpy", label="Upload reference art")
            image_topk = gr.Slider(1, 10, value=5, step=1, label="Top K")
            image_button = gr.Button("Search by Image")
            image_results = gr.Gallery(label="Results", columns=5, height=520, object_fit="contain")
            image_button.click(
                handle_image_search,
                inputs=[image_input, image_topk],
                outputs=image_results,
            )
    return demo


def launch(api: MonsterverseAPI | None = None, **kwargs: object) -> None:
    """Launch the Gradio Blocks app."""
    interface = build_interface(api)
    interface.queue().launch(**kwargs)
