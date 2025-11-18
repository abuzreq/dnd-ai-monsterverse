"""Web scraper for monster entries on aidedd.org."""

import logging
import re
from fractions import Fraction
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote_plus, urljoin, urlsplit

import requests
from bs4 import BeautifulSoup
from bs4.element import Tag

from ..config import DATA_DIR
from .dataset import MonsterEntry

LOGGER = logging.getLogger(__name__)
BASE_URL = "https://www.aidedd.org/dnd/monstres.php?vo={}"


def slugify(name: str) -> str:
    """Turn the monster name into a filesystem-friendly identifier."""
    normalized = unescape(name).lower()
    normalized = re.sub(r"[^a-z0-9]+", "-", normalized)
    return normalized.strip("-")


def fetch_monster_page(name: str) -> Tuple[str, str]:
    """Retrieve the monster page HTML for the given name."""
    encoded = quote_plus(name)
    url = BASE_URL.format(encoded)
    LOGGER.debug("Fetching %s", url)
    response = requests.get(url, timeout=15)
    response.raise_for_status()
    return response.url, response.text


def scrape_monster(name: str) -> MonsterEntry:
    """Fetch and parse a monster entry from the configured source."""
    source_url, html = fetch_monster_page(name)
    return parse_monster_page(html, source_url, name)


# ---------------------------------------------------------------------------
# Main Parser
# ---------------------------------------------------------------------------

def parse_monster_page(html: str, source_url: str, fallback_name: str) -> MonsterEntry:
    """Convert the raw HTML into a MonsterEntry dataclass."""
    soup = BeautifulSoup(html, "html.parser")

    # Title
    title = soup.find("h1") or soup.find("title")
    monster_name = title.get_text(" ", strip=True) if title else fallback_name

    # Stats extraction
    stats = _extract_primary_stats(soup)
    ability_scores = stats.pop("ability_scores", {})
    ability_modifiers = stats.pop("ability_modifiers", {})

    traits, actions = _extract_feature_blocks(soup)

    # Image handling
    image_url = _find_image_url(soup, source_url)
    local_image_path = _download_monster_image(
        image_url, slugify(monster_name)) if image_url else None

    # Description
    description_nodes = soup.find_all("div", class_="description")
    description = ""
    if description_nodes:
        description = " ".join(
            _normalize_text(p.get_text(" ", strip=True))
            for p in description_nodes if p.get_text(strip=True)
        )
    if not description:
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all(
            "p") if len(p.get_text(strip=True)) > 20]
        description = "\n\n".join(paragraphs[:2])

    entry = MonsterEntry(
        id=slugify(monster_name),
        name=monster_name,
        source_url=source_url,
        description=description,
        stats=stats,
        ability_scores=ability_scores,
        ability_modifiers=ability_modifiers,
        traits=traits,
        actions=actions,
        image_url=local_image_path or image_url,
        metadata={"parsed_from": "aidedd.org"},
    )

    return entry


# ---------------------------------------------------------------------------
# Extraction Helpers
# ---------------------------------------------------------------------------

SIZE_KEYWORDS = ("tiny", "small", "medium", "large", "huge", "gargantuan")
SPECIAL_STAT_DETAILS = {
    "armor_class": "armor_class_detail",
    "hit_points": "hit_points_roll",
}


def _extract_primary_stats(soup: BeautifulSoup) -> Dict[str, Any]:
    """Extract monster core stats from the AideDD 'red' section."""
    stats: Dict[str, Any] = {}

    # Type / size / alignment
    type_div = soup.find("div", class_="type")
    if type_div:
        type_text = _normalize_text(type_div.get_text(" ", strip=True))
        if type_text:
            parts = [p.strip() for p in type_text.split(",")]
            if parts:
                stats["type"] = parts[0]
                size_label = _extract_size_label(parts[0])
                if size_label:
                    stats["size"] = size_label
            if len(parts) > 1:
                stats["alignment"] = parts[-1]

    red_section = soup.find("div", class_="red")
    if not red_section:
        return stats

    # Armor Class, Hit Points, Speed, Challenge, etc.
    strong_tags = red_section.find_all("strong")
    for strong in strong_tags:
        label = strong.get_text(" ", strip=True)
        value = ""
        for sibling in strong.next_siblings:
            if isinstance(sibling, Tag) and sibling.name in {"br", "strong", "div"}:
                break
            if isinstance(sibling, str):
                value += sibling.strip() + " "
            elif isinstance(sibling, Tag):
                value += sibling.get_text(" ", strip=True) + " "
        value = _normalize_text(value)
        if label and value:
            _store_stat(stats, label, value)

    # Ability scores (STR, DEX, etc.)
    ability_scores, ability_mods = {}, {}
    for carac in red_section.find_all("div", class_="carac"):
        name = carac.find("strong")
        if not name:
            continue
        label = name.get_text(strip=True).upper()
        match = re.search(r"(\d+)\s*\(([+-]?\d+)\)", carac.get_text())
        if match:
            ability_scores[label] = int(match.group(1))
            ability_mods[label] = int(match.group(2))
        else:
            score_match = re.search(r"(\d+)", carac.get_text())
            if score_match:
                ability_scores[label] = int(score_match.group(1))
    if ability_scores:
        stats["ability_scores"] = ability_scores
        stats["ability_modifiers"] = ability_mods

    return stats


def _extract_feature_blocks(soup: BeautifulSoup) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    """Parse traits and actions separated by <div class='rub'> headers."""
    traits: List[Dict[str, str]] = []
    actions: List[Dict[str, str]] = []
    current = traits

    for element in soup.find_all(["div", "p"]):
        # Section headers like "Actions"
        if element.name == "div" and "rub" in element.get("class", []):
            header_text = element.get_text(" ", strip=True).lower()
            if "action" in header_text:
                current = actions
            else:
                current = traits
            continue

        # Actual content
        if element.name == "p":
            bold = element.find("strong") or element.find("b")
            if not bold:
                continue
            name = bold.get_text(" ", strip=True).rstrip(".")
            raw_text = element.get_text(" ", strip=True)
            description = raw_text.replace(
                bold.get_text(" ", strip=True), "", 1).strip(" .")
            description = re.sub(r"\s+", " ", description)
            if name and description:
                current.append({"name": name, "desc": description})
    return traits, actions


# ---------------------------------------------------------------------------
# Utility Parsers
# ---------------------------------------------------------------------------

def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip())


def _normalize_stat_key(label: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return normalized


def _extract_size_label(text: str) -> Optional[str]:
    lower = text.lower().strip()
    for size in SIZE_KEYWORDS:
        if lower.startswith(size):
            return size.capitalize()
    return None


def _store_stat(stats: Dict[str, Any], label: str, value: str) -> None:
    key = _normalize_stat_key(label)
    if not key or not value:
        return
    if key in stats:
        return
    _record_stat_value(stats, key, value)


def _record_stat_value(stats: Dict[str, Any], key: str, value: str) -> None:
    """Normalize and parse known stat types into structured forms."""
    normalized_value = _normalize_text(value)

    # --- Challenge Rating ---
    if key == "challenge":
        rating, xp = _parse_challenge_value(normalized_value)
        if rating is not None:
            stats[key] = rating
        else:
            stats[key] = normalized_value
        if xp is not None:
            stats["challenge_xp"] = xp
        return

    # --- Speed ---
    if key == "speed":
        speed_value = _parse_speed_value(normalized_value)
        if speed_value is not None:
            stats[key] = speed_value
        stats["speed_detail"] = normalized_value
        return

    # --- Skills ---
    if key == "skills":
        skills = _parse_bonus_list(normalized_value, for_saving_throws=False)
        if skills:
            stats[key] = skills
        else:
            stats[key] = normalized_value
        return

    # --- Saving Throws ---
    if key == "saving_throws":
        saves = _parse_bonus_list(normalized_value, for_saving_throws=True)
        if saves:
            stats[key] = saves
        else:
            stats[key] = normalized_value
        return

    # --- Damage & Condition Lists ---
    if key in {
        "damage_resistances",
        "damage_immunities",
        "damage_vulnerabilities",
        "condition_immunities",
    }:
        items = _parse_comma_list(normalized_value)
        if items:
            stats[key] = items
        else:
            stats[key] = normalized_value
        return

    # --- Senses ---
    if key == "senses":
        parsed_senses = _parse_senses(normalized_value)
        stats[key] = parsed_senses or normalized_value
        return

    # --- Armor Class / Hit Points ---
    if key in SPECIAL_STAT_DETAILS:
        number, detail = _parse_numeric_and_detail(normalized_value)
        if number is not None:
            stats[key] = number
        else:
            stats[key] = normalized_value
        if detail:
            stats[SPECIAL_STAT_DETAILS[key]] = detail
        return

    # Default
    stats[key] = normalized_value


def _parse_numeric_and_detail(value: str) -> Tuple[Optional[int], Optional[str]]:
    match = re.match(r"(-?\d+)(?:\s*\((.*?)\))?", value)
    if not match:
        return None, None
    number = int(match.group(1))
    detail = match.group(2)
    if detail:
        detail = _normalize_text(detail)
    return number, detail


def _parse_challenge_value(value: str) -> Tuple[Optional[float], Optional[int]]:
    """Parse Challenge Rating and XP from a string like '5 (1800 XP)'.
    Returns (rating, xp) where rating is a float (e.g. 5.0, 0.5) and xp is an int.
    """
    match = re.match(r"([^()]+?)(?:\s*\((.*?)\))?$", value)
    if not match:
        return None, None

    rating_text = match.group(1).strip()
    xp_text = match.group(2)
    rating = _parse_fractional_stat(rating_text)

    xp_value: Optional[int] = None
    if xp_text:
        xp_clean = _normalize_text(xp_text)
        # Remove "XP" and commas
        xp_clean = re.sub(r"\bXP\b", "", xp_clean, flags=re.IGNORECASE)
        xp_clean = xp_clean.replace(",", "").strip()
        # Try converting to integer
        try:
            xp_value = int(xp_clean)
        except ValueError:
            xp_value = None

    return rating, xp_value


def _parse_bonus_list(value: str, for_saving_throws: bool = False) -> Optional[Dict[str, int]]:
    """
    Parse comma-separated bonuses like:
      'Perception +3, History +5'  → {'Perception': 3, 'History': 5}
      'Con +6, Wis +4' (when for_saving_throws=True) → {'CON': 6, 'WIS': 4}
    """
    bonuses: Dict[str, int] = {}
    for chunk in re.split(r",|;", value):
        part = chunk.strip()
        if not part:
            continue
        match = re.match(r"([A-Za-z'’\- ]+)\s*([+-]?\d+)", part)
        if not match:
            continue

        name = match.group(1).strip()
        bonus = match.group(2)

        # Normalize name format
        if for_saving_throws:
            name = name.upper()
        else:
            name = name.title()

        try:
            bonuses[name] = int(bonus)
        except ValueError:
            continue

    return bonuses or None


def _parse_comma_list(value: str) -> Optional[List[str]]:
    """
    Parse comma/semicolon separated lists of terms like:
      'cold, fire, lightning; bludgeoning, piercing, and slashing from nonmagical attacks'
    into ['cold', 'fire', 'lightning', 'bludgeoning', 'piercing', 'slashing from nonmagical attacks'].
    """
    if not value:
        return None

    # Split on commas/semicolons and normalize
    chunks = re.split(r",|;", value)
    items: List[str] = []

    for chunk in chunks:
        cleaned = chunk.strip()
        if not cleaned:
            continue
        # Remove leading "and" or "or"
        cleaned = re.sub(r"^(and|or)\s+", "", cleaned, flags=re.IGNORECASE)
        items.append(cleaned)

    return items or None


def _parse_senses(value: str) -> Dict[str, int]:
    senses: Dict[str, int] = {}
    for chunk in re.split(r",|;", value):
        part = chunk.strip()
        if not part:
            continue
        match = re.match(r"([a-zA-Z ]+?)\s*(\d+)", part)
        if not match:
            continue
        name = match.group(1).strip().lower()
        distance = int(match.group(2))
        senses[name] = distance
    return senses


def _parse_speed_value(value: str) -> Optional[int]:
    match = re.search(r"(\d+)", value)
    if not match:
        return None
    return int(match.group(1))


def _parse_fractional_stat(value: Optional[str]) -> Optional[float]:
    if not value:
        return None
    value = value.strip()
    try:
        return float(value)
    except ValueError:
        if "/" in value:
            try:
                return float(Fraction(value))
            except (ValueError, ZeroDivisionError):
                return None
    return None


# ---------------------------------------------------------------------------
# Image Utilities
# ---------------------------------------------------------------------------

def _find_image_url(soup: BeautifulSoup, base_url: str) -> Optional[str]:
    image = soup.find("img")
    if not image:
        return None
    src = image.get("src")
    if not src:
        return None
    return urljoin(base_url, src)


def _download_monster_image(image_url: str, slug: str) -> Optional[str]:
    images_dir = DATA_DIR / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    parsed = urlsplit(image_url)
    extension = Path(parsed.path).suffix or ".jpg"
    local_path = images_dir / f"{slug}{extension}"
    try:
        response = requests.get(image_url, timeout=20)
        response.raise_for_status()
        local_path.write_bytes(response.content)
        LOGGER.debug("Downloaded image for %s to %s", slug, local_path)
        return str(local_path)
    except requests.RequestException as exc:
        LOGGER.warning("Unable to download image %s: %s", image_url, exc)
        return None
