"""Gradio interface for the Monsterverse search experience."""

from __future__ import annotations
import base64
import json
from pathlib import Path
from typing import Dict

import numpy as np
import plotly.graph_objects as go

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

ABILITY_ORDER = ["STR", "DEX", "CON", "INT", "WIS", "CHA"]
ABILITY_SUMMARY = {
    "STR": "raw physical strength",
    "DEX": "agility and reflexive accuracy",
    "CON": "endurance and toughness",
    "INT": "tactical acumen",
    "WIS": "perception and instinct",
    "CHA": "charismatic or spellcasting presence",
}
ABILITY_THEME = {
    "STR": "a brutish melee bruiser",
    "DEX": "a nimble aerial or skirmisher",
    "CON": "a tough endurance specialist",
    "INT": "a clever tactician or spellcaster",
    "WIS": "a perceptive predator",
    "CHA": "a commanding spellcaster or leader",
}


def _empty_ability_figure() -> go.Figure:
    fig = go.Figure()
    fig.update_layout(
        title="Ability score scatter",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            dict(
                text="Select a monster to visualize its ability scores.",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16),
            )
        ],
    )
    return fig


def _extract_ability_scores(monster_json: str) -> Dict[str, int]:
    if not monster_json:
        return {}
    try:
        payload = json.loads(monster_json)
    except json.JSONDecodeError:
        return {}

    ability_scores = payload.get("ability_scores") or {}
    if not ability_scores:
        stats = payload.get("stats") or {}
        ability_scores = stats.get("ability_scores") or stats.get("abilities") or {}

    parsed: Dict[str, int] = {}
    if isinstance(ability_scores, dict):
        for stat, value in ability_scores.items():
            clean = stat.upper()
            if isinstance(value, (int, float)):
                parsed[clean] = int(value)
            else:
                try:
                    parsed[clean] = int(float(value))
                except (TypeError, ValueError):
                    continue
    return parsed


def _build_stat_scatter(
    base_scores: Dict[str, int], mutated_scores: Dict[str, int]
) -> go.Figure:
    stats = ABILITY_ORDER
    base_vals = [base_scores.get(stat, 10) for stat in stats]
    mutated_vals = [
        mutated_scores.get(stat, base_vals[idx]) for idx, stat in enumerate(stats)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=stats,
            y=base_vals,
            mode="lines+markers",
            name="Base",
            line=dict(dash="dash", color="#888"),
            marker=dict(size=10),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=stats,
            y=mutated_vals,
            mode="lines+markers+text",
            name="Dragged",
            marker=dict(size=14, color="#ff7f0e"),
            text=mutated_vals,
            textposition="top center",
        )
    )
    ceiling = max(30, max(base_vals + mutated_vals) + 2)
    fig.update_layout(
        title="Interactive ability scatter (drag sliders to move points)",
        xaxis=dict(title="Ability"),
        yaxis=dict(range=[0, ceiling], title="Score"),
        hovermode="x unified",
    )
    return fig


def _format_delta_summary(
    base_scores: Dict[str, int], mutated_scores: Dict[str, int]
) -> str:
    if not base_scores:
        return "Select a monster to visualize its abilities."

    lines: list[str] = []
    for stat in ABILITY_ORDER:
        base = base_scores.get(stat, 10)
        target = mutated_scores.get(stat, base)
        delta = target - base
        if delta == 0:
            continue
        direction = "Increase" if delta > 0 else "Decrease"
        lines.append(
            f"{direction} {stat} ({ABILITY_SUMMARY[stat]}) "
            f"by {abs(delta)} to end up at {target}."
        )

    if not lines:
        return "No adjustments yet; drag a point or use the sliders to explore stat variants."
    return "Ability delta summary:\n" + "\n".join(lines)


def _compose_stat_instruction(
    base_scores: Dict[str, int], mutated_scores: Dict[str, int]
) -> str:
    deltas = {}
    for stat in ABILITY_ORDER:
        base = base_scores.get(stat, 10)
        mutated = mutated_scores.get(stat, base)
        delta = mutated - base
        if delta != 0:
            deltas[stat] = delta

    if not deltas:
        return "No stat changes were made; keep the monster as-is."

    steps: list[str] = []
    for stat, delta in sorted(deltas.items(), key=lambda item: abs(item[1]), reverse=True):
        direction = "Increase" if delta > 0 else "Decrease"
        target = base_scores.get(stat, 10) + delta
        steps.append(
            f"{direction} {stat} ({ABILITY_SUMMARY[stat]}) by {abs(delta)} "
            f"so that it lands at {target}."
        )

    primary_stat = max(deltas.items(), key=lambda item: abs(item[1]))[0]
    theme = ABILITY_THEME.get(primary_stat, "a nuanced variant")
    instruction = (
        "Use these stat shifts to craft a new monster variation:\n"
        + "\n".join(steps)
        + f"\nEmphasize {theme} to reflect the relative stat changes."
    )
    return instruction


def _default_slider_values(monster_json: str) -> list[int]:
    ability_scores = _extract_ability_scores(monster_json)
    if not ability_scores:
        return [10] * len(ABILITY_ORDER)
    return [ability_scores.get(stat, 10) for stat in ABILITY_ORDER]


def _update_stat_visualization(
    monster_json: str,
    str_val: int,
    dex_val: int,
    con_val: int,
    int_val: int,
    wis_val: int,
    cha_val: int,
) -> tuple[go.Figure, str]:
    if not monster_json:
        return _empty_ability_figure(), "Select a monster to visualize its abilities."

    base_scores = _extract_ability_scores(monster_json)
    if not base_scores:
        return _empty_ability_figure(), "Selected monster has no recorded ability scores."

    mutated_scores = {
        "STR": str_val,
        "DEX": dex_val,
        "CON": con_val,
        "INT": int_val,
        "WIS": wis_val,
        "CHA": cha_val,
    }
    figure = _build_stat_scatter(base_scores, mutated_scores)
    summary = _format_delta_summary(base_scores, mutated_scores)
    return figure, summary


def _sync_stats_on_selection(monster_json: str):
    slider_values = _default_slider_values(monster_json)
    figure, summary = _update_stat_visualization(monster_json, *slider_values)
    return (*slider_values, figure, summary)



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

    def handle_visualize_generate(
        monster_json: str,
        monster_id: str,
        str_val: int,
        dex_val: int,
        con_val: int,
        int_val: int,
        wis_val: int,
        cha_val: int,
    ):
        if not monster_json or not monster_id:
            return "Select a monster before visualizing stats.", {"error": "monster not selected"}
        base_scores = _extract_ability_scores(monster_json)
        if not base_scores:
            return "Unable to read the selected monster's abilities.", {"error": "missing ability data"}
        mutated_scores = {
            "STR": str_val,
            "DEX": dex_val,
            "CON": con_val,
            "INT": int_val,
            "WIS": wis_val,
            "CHA": cha_val,
        }
        instructions = _compose_stat_instruction(base_scores, mutated_scores)
        result = generate_monster(monster_id, instructions)
        
        structured_response: MonsterGenerationResult = result.get("structured_response", {})
        result_image_path = structured_response.generated_image_local_path
        if result_image_path is not None:
            image = Image.open(result_image_path)

        return f"Generating variant with:\n{instructions}", image, clean_invalid_escapes(structured_response.updated_monster_json)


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

            with gr.TabItem("Visualize", id=2):
                with gr.Row():
                    with gr.Column(scale=3, min_width=360):
                        gr.Markdown("## Stat Explorer")
                        stat_plot = gr.Plot(
                            value=_empty_ability_figure(),
                            label="Ability scatter",
                        )
                        stat_summary = gr.Markdown(
                            "Select a monster to begin dragging stats."
                        )
                        visualize_generate_img = gr.Image(  
                            label="Generated Monster Image", height=382)
                    with gr.Column(scale=2, min_width=280):
                        gr.Markdown(
                            "## Drag and regenerate\n"
                            "Move the sliders to push the scatter points; "
                            "larger moves will be reflected in the generated monster."
                        )
                        stat_sliders = []
                        for stat in ABILITY_ORDER:
                            stat_sliders.append(
                                gr.Slider(
                                    minimum=1,
                                    maximum=30,
                                    step=1,
                                    value=10,
                                    label=f"{stat} target",
                                )
                            )
                        visualize_generate_btn = gr.Button(
                            value="Generate variant from stat edits",
                            variant="primary",
                        )
                        visualize_generation_log = gr.Markdown(
                            "Adjust the sliders, then hit the button to send the changes to Monsterverse."
                        )

                        visualize_generation_result = gr.JSON(
                            label="Visual generation response", height=400
                        )

                selected_monster.change(
                    _sync_stats_on_selection,
                    inputs=[selected_monster],
                    outputs=[*stat_sliders, stat_plot, stat_summary],
                )
                for slider in stat_sliders:
                    slider.change(
                        _update_stat_visualization,
                        inputs=[selected_monster, *stat_sliders],
                        outputs=[stat_plot, stat_summary],
                    )

                visualize_generate_btn.click(
                    handle_visualize_generate,
                    inputs=[selected_monster, selected_id, *stat_sliders],
                    outputs=[visualize_generation_log, visualize_generate_img, visualize_generation_result],
                )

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
