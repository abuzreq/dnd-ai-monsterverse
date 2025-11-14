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
        return _entries_to_gallery(api.query_text(query, top_k=top_k))

    def handle_image_search(image_bytes: np.ndarray, top_k: int):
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
                context_entries.append(
                    api.search.get_entry(monster_id) or item)
            else:  # assume it's an ID
                context_entries.append(api.search.get_entry(item))
        context_entries = context_entries[:top_k]
        gallery_items = _entries_to_gallery(context_entries)
        return "Reasoning:\n" + response.get("answer", ""), gallery_items, gallery_items
    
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
        with gr.Tab("Ask"):
            imgs = gr.State()
            with gr.Row():
                with gr.Column():
                    question_box = gr.Textbox(
                        label="Criteria", placeholder="Which fiends resist fire damage?")
                    ask_topk = gr.Slider(1, 10, value=3, step=1, label="Top K")
                    ask_button = gr.Button("Ask Monsterverse")
                image_input = gr.Image(
                    type="numpy", label="Optional ref image",  height=300)
            
            with gr.Row():
                with gr.Column(scale=3, min_width=300):
                    answer_box = gr.Markdown()
                    gallery = gr.Gallery(label="Results", columns=5, rows=1,
                                        height=620, object_fit="contain", allow_preview=False)
                with gr.Column(scale=1, min_width=300):
                    monster_details = gr.Markdown(height=300, label="Monster Details")
                    
                    generation_desc = gr.Textbox(
                            label="Describe how you wish to change it?", placeholder="Stronger, with wings")
                    selected_id = gr.Textbox(visible=False)
                    selected_path= gr.Textbox(visible=False)
                    generate_btn = gr.Button("Generate Variant")
                    generated_image = gr.Image()
                    
            ask_button.click(
                handle_question,
                inputs=[question_box, image_input, ask_topk],
                outputs=[answer_box, gallery, imgs],
            )

            def get_select_index(imgs, evt: gr.SelectData):
                print("get_select_index evt", evt.value)
                index = int(evt.index)
                monster_caption = imgs[index][1]
                monster_id = monster_caption.split(" - ")[0]
                entry = api.search.get_entry(monster_id)
                 
                return monster_id, evt.value['image']['path'], json.dumps(entry)
    
            gallery.select(get_select_index, [imgs], [selected_id, selected_path, monster_details])

            def handle_generate_monster(imgs, monster_id, generation_desc_text):
                #print("handle_generate_monster", monster_id, image_path, generation_desc_text)
                result = generate_monster(monster_id, generation_desc_text)

                print("handle_generate_monster result", result)
                '''
                result_image_base64 = result.get("generated_image_base64", None)
                image_bytes = base64.b64decode(result_image_base64)
                image_numpy = np.frombuffer(image_bytes, dtype=np.uint8)
                
                '''
                structured_response : MonsterGenerationResult = result.get("structured_response", {})
                result_image_url = structured_response.generated_image_url
                if result_image_url is not None:
                    response = requests.get(result_image_url)
                    image = Image.open(BytesIO(response.content))                

                return image

            generate_btn.click(handle_generate_monster, [imgs, selected_id, generation_desc], [generated_image])

        with gr.Tab("Text Search"):
            text_input = gr.Textbox(
                label="Describe a monster", placeholder="fire-breathing dragon with high AC")
            topk_slider = gr.Slider(1, 10, value=5, step=1, label="Top K")
            text_button = gr.Button("Search")
            text_results = gr.Gallery(
                label="Results", columns=5, rows=1, height=520, object_fit="contain")
            text_button.click(
                handle_text_search,
                inputs=[text_input, topk_slider],
                outputs=text_results,
            )
        with gr.Tab("Image Search"):
            image_input = gr.Image(
                type="numpy", label="Upload reference", height=500)
            image_topk = gr.Slider(1, 10, value=5, step=1, label="Top K")
            image_button = gr.Button("Search by Image")
            image_results = gr.Gallery(
                label="Results", columns=5, rows=1, height=520, object_fit="contain")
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
