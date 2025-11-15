"""Gradio interface for the Monsterverse search experience."""

from __future__ import annotations
import base64
import json
from pathlib import Path

import numpy as np

import gradio as gr
from PIL import Image
import requests
from io import BytesIO
from .api import MonsterGenerationResult, MonsterverseAPI
from ..data_intelligence.dataset import MonsterEntry
import re

# Regex that matches a backslash NOT followed by a valid JSON escape sequence

INVALID_ESCAPE_RE = re.compile(
    r'\\(?!["\\/bfnrtu])'   # Anything like \x where x is NOT a valid escape
)



PLACEHOLDER_IMAGE = "https://via.placeholder.com/512x384.png?text=Monsterverse"


def _entry_to_gallery_item(entry: MonsterEntry | dict) -> tuple[str, str]:
    """Build a gallery tuple (image, caption) for a monster entry."""
    id = entry.get("id", "unknown_id")
    image = entry.get("image_url") or PLACEHOLDER_IMAGE
    stats = entry.get("stats", {}) or {}
    type_ = entry.get("type") or stats.get("type", "Unknown")
    cr = entry.get("challenge_rating", stats.get("challenge", "N/A"))
    ac = entry.get("armor_class", stats.get("armor_class", "N/A"))
    hp = entry.get("hit_points", stats.get("hit_points", "N/A"))
    caption = f"{id} - Type: {type_} | CR: {cr} | AC: {ac} | HP: {hp}"
    return image, caption,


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
        gallery_items = _entries_to_gallery(api.query_text(query, top_k=top_k))
        return "Retrieving similar monsters by description/attributes...", gallery_items, gallery_items

    def handle_image_search(image_bytes: np.ndarray, top_k: int):
        if image_bytes is None:
            return []
        gallery_items = _entries_to_gallery(
            api.query_image(image_bytes, top_k=top_k))
        return "Retrieving similar monsters by image...", gallery_items, gallery_items

    def handle_question(question: str, image_bytes: np.ndarray, top_k: int):
        response = api.ask(question, top_k=top_k, image_bytes=image_bytes)
        context_entries: list[MonsterEntry | dict] = []
        for item in response.get("context", []):
            if isinstance(item, MonsterEntry):
                context_entries.append(item)
            elif isinstance(item, dict):
                monster_id = item.get("id")
                context_entries.append(
                    api.search.get_entry(monster_id) or item)
            else:  # assume it's an ID
                context_entries.append(api.search.get_entry(item))
        context_entries = context_entries[:top_k]
        gallery_items = _entries_to_gallery(context_entries)
        return "LLM Reasoning:\n" + response.get("answer", ""), gallery_items, gallery_items

    def generate_monster(monster_id: str, user_description: str):
        print("generate_monster", monster_id, user_description)

        entry = api.search.get_entry(monster_id)
        if entry is None:
            return [], []
        response = api.generate_monster_variant(
            entry, user_description)

        return response

    with gr.Blocks(title="Monsterverse Explorer", fill_height=True) as demo:
        gr.Markdown(
            "## Monsterverse Explorer\n"
            "Search, compare, and ask questions about D&D monsters."
        )
        imgs = gr.State()
        selected_id = gr.Textbox(visible=False)
        selected_path = gr.Textbox(visible=False)
        selected_monster = gr.State()
        selected_monster_image = gr.State()
        with gr.Tabs() as tabs:
            with gr.TabItem("Search", id=0):
                with gr.Row():
                    with gr.Column():
                        question_box = gr.Textbox(
                            label="Criteria", placeholder="Which fiends resist fire damage?")
                        ask_topk = gr.Slider(
                            1, 10, value=3, step=1, label="Top K")
                        with gr.Row():
                            ask_button = gr.Button("Ask Monsterverse")
                            text_button = gr.Button("Search by Text")
                            image_button = gr.Button("Search by Image")
                        answer_box = gr.Markdown()
                    image_input = gr.Image(
                        type="numpy", label="Image Query",  height=300)

                with gr.Row():
                    with gr.Column(scale=5, min_width=300):
                        gallery = gr.Gallery(label="Results", columns=5, rows=1,
                                             height=620, object_fit="contain", allow_preview=False)
                    with gr.Column(scale=2, min_width=350):
                        monster_details = gr.JSON(label="Monster Details")
                        generate_switch_btn = gr.Button(
                            "Generate Variation ==>")

                def change_to_generate_tab():
                    return gr.Tabs(selected=1)

                def change_to_search_tab():
                    return gr.Tabs(selected=0)

                generate_switch_btn.click(change_to_generate_tab, None, tabs)

                ask_button.click(
                    handle_question,
                    inputs=[question_box, image_input, ask_topk],
                    outputs=[answer_box, gallery, imgs],
                )
                text_button.click(
                    handle_text_search,
                    inputs=[question_box, ask_topk],
                    outputs=[answer_box, gallery, imgs],
                )

                image_button.click(
                    handle_image_search,
                    inputs=[image_input, ask_topk],
                    outputs=[answer_box, gallery, imgs],
                )

                def get_select_index(imgs, evt: gr.SelectData):
                    index = int(evt.index)
                    monster_caption = imgs[index][1]
                    monster_id = monster_caption.split(" - ")[0]
                    entry = api.search.get_entry(monster_id)
                    monster_json = json.dumps(entry)
                    return monster_id, evt.value['image']['path'], monster_json, monster_json, evt.value['image']['path']

                gallery.select(get_select_index, [imgs], [
                    selected_id, selected_path, monster_details, selected_monster, selected_monster_image])

            with gr.TabItem("Generate", id=1):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("## Selected Monster")
                        current_image = gr.Image(height=382)
                        monster_details = gr.JSON(
                            label="Monster Details", height=400)
                        generation_desc = gr.Textbox(
                            label="Describe how you wish to change it?", placeholder="Stronger, with wings")

                        generate_btn = gr.Button(
                            value="Generate Variant", variant="primary")
                        selected_monster.change(
                            lambda x: x, inputs=selected_monster, outputs=[monster_details])
                        selected_monster_image.change(
                            lambda x: x, inputs=selected_monster_image, outputs=[current_image])
                    with gr.Column(scale=1):
                        gr.Markdown("## Generated Monster")
                        generated_image = gr.Image(height=382)
                        generated_monster_details = gr.JSON(
                            label="New Monster Details", height=400)
                        generate_switch_btn = gr.Button("Add to Collection")

                        def handle_generate_monster(imgs, monster_id, generation_desc_text):
                            # print("handle_generate_monster", monster_id, image_path, generation_desc_text)
                            result = generate_monster(
                                monster_id, generation_desc_text)
                            structured_response: MonsterGenerationResult = result.get(
                                "structured_response", {})
                            result_image_path = structured_response.generated_image_local_path
                            if result_image_path is not None:
                                image = Image.open(result_image_path)
                            
                            return image, clean_invalid_escapes(structured_response.updated_monster_json)

                        generate_btn.click(handle_generate_monster, [
                            imgs, selected_id, generation_desc], [generated_image, generated_monster_details])

    return demo

def clean_invalid_escapes(json_text: str) -> str:
    """
    Replace invalid escape sequences in a JSON string
    by doubling the backslash.
    """
    return INVALID_ESCAPE_RE.sub(r'\\\\', json_text)

def launch(api: MonsterverseAPI | None = None, **kwargs: object) -> None:
    """Launch the Gradio Blocks app."""
    interface = build_interface(api)
    interface.queue().launch(**kwargs)
