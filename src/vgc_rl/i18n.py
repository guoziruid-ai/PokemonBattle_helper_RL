"""Bilingual (Chinese & English) localization engine for all Pokemon VGC entities and battle terms.

Supports three display modes everywhere in the system:
- ``"zh"``        : Simplified Chinese (e.g., ``密勒顿``, ``闪电猛冲``, ``讲究眼镜``)
- ``"en"``        : Official English   (e.g., ``Miraidon``, ``Electro Drift``, ``Choice Specs``)
- ``"bilingual"`` : Chinese + English  (e.g., ``密勒顿 (Miraidon)``)

Backed by the complete Gen 1-9 offline official lexicon ``data/i18n/pokemon_zh_en.json`` plus
dynamic form-suffix rules (Alola/Galar/Hisui/Paldea/Mega/Tera) and reverse zh -> en ID lookup.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

from vgc_rl.config import PROJECT_ROOT

LangMode = Literal["zh", "en", "bilingual"]

LEXICON_PATH = PROJECT_ROOT / "data" / "i18n" / "pokemon_zh_en.json"

# Complete battle state & mechanics dictionaries (zh & en)
STATUS_MAP: dict[str, tuple[str, str]] = {
    "brn": ("灼伤", "Burn"),
    "par": ("麻痹", "Paralysis"),
    "slp": ("睡眠", "Sleep"),
    "psn": ("中毒", "Poison"),
    "tox": ("剧毒", "Badly Poisoned"),
    "frz": ("冰冻", "Freeze"),
    "fnt": ("濒死", "Fainted"),
}

STAT_MAP: dict[str, tuple[str, str]] = {
    "hp": ("HP", "HP"),
    "atk": ("攻击", "Atk"),
    "def": ("防御", "Def"),
    "spa": ("特攻", "SpA"),
    "spd": ("特防", "SpD"),
    "spe": ("速度", "Spe"),
    "accuracy": ("命中", "Acc"),
    "evasion": ("闪避", "Eva"),
}

WEATHER_MAP: dict[str, tuple[str, str]] = {
    "sunnyday": ("晴朗", "Sun"),
    "desolateland": ("大日照", "Harsh Sun"),
    "raindance": ("下雨", "Rain"),
    "primordialsea": ("大雨", "Heavy Rain"),
    "sandstorm": ("沙暴", "Sandstorm"),
    "snowscape": ("下雪", "Snow"),
    "snow": ("下雪", "Snow"),
    "hail": ("冰雹", "Hail"),
    "deltastream": ("乱流", "Strong Winds"),
}

FIELD_MAP: dict[str, tuple[str, str]] = {
    "electricterrain": ("电气场地", "Electric Terrain"),
    "grassyterrain": ("青草场地", "Grassy Terrain"),
    "psychicterrain": ("精神场地", "Psychic Terrain"),
    "mistyterrain": ("薄雾场地", "Misty Terrain"),
    "trickroom": ("戏法空间", "Trick Room"),
    "gravity": ("重力", "Gravity"),
    "wonderroom": ("奇妙空间", "Wonder Room"),
    "magicroom": ("魔法空间", "Magic Room"),
    "neutralizinggas": ("化学变化气体", "Neutralizing Gas"),
}

SIDE_CONDITION_MAP: dict[str, tuple[str, str]] = {
    "tailwind": ("顺风", "Tailwind"),
    "reflect": ("反射壁", "Reflect"),
    "lightscreen": ("光墙", "Light Screen"),
    "auroraveil": ("极光幕", "Aurora Veil"),
    "wideguard": ("广域防守", "Wide Guard"),
    "quickguard": ("快速防守", "Quick Guard"),
    "safeguard": ("神秘守护", "Safeguard"),
    "mist": ("白雾", "Mist"),
    "stealthrock": ("隐形岩", "Stealth Rock"),
    "spikes": ("撒菱", "Spikes"),
    "toxicspikes": ("毒菱", "Toxic Spikes"),
    "stickyweb": ("黏黏网", "Sticky Web"),
}

FORM_SUFFIX_ZH: list[tuple[str, str, str]] = [
    ("alola", "阿罗拉", "Alola"),
    ("galar", "伽勒尔", "Galar"),
    ("hisui", "洗翠", "Hisui"),
    ("paldea", "帕底亚", "Paldea"),
    ("therian", "灵兽", "Therian"),
    ("incarnate", "化身", "Incarnate"),
    ("origin", "起源", "Origin"),
    ("crowned", "王形态", "Crowned"),
    ("megax", "超级X", "Mega-X"),
    ("megay", "超级Y", "Mega-Y"),
    ("mega", "超级", "Mega"),
    ("gmax", "超极巨化", "Gmax"),
    ("f", "雌性", "F"),
]

# Built-in fallback for core types even if offline JSON hasn't been generated yet
FALLBACK_TYPES: dict[str, tuple[str, str]] = {
    "normal": ("一般", "Normal"),
    "fire": ("火", "Fire"),
    "water": ("水", "Water"),
    "electric": ("电", "Electric"),
    "grass": ("草", "Grass"),
    "ice": ("冰", "Ice"),
    "fighting": ("格斗", "Fighting"),
    "poison": ("毒", "Poison"),
    "ground": ("地面", "Ground"),
    "flying": ("飞行", "Flying"),
    "psychic": ("超能力", "Psychic"),
    "bug": ("虫", "Bug"),
    "rock": ("岩石", "Rock"),
    "ghost": ("幽灵", "Ghost"),
    "dragon": ("龙", "Dragon"),
    "dark": ("恶", "Dark"),
    "steel": ("钢", "Steel"),
    "fairy": ("妖精", "Fairy"),
    "stellar": ("星晶", "Stellar"),
}


def norm_key(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(raw).lower())


def format_pair(zh: str, en: str, lang: LangMode = "bilingual") -> str:
    if lang == "zh":
        return zh
    if lang == "en":
        return en
    if zh == en or not zh:
        return en
    return f"{zh} ({en})"


@lru_cache(maxsize=1)
def _load_lexicon() -> dict[str, dict[str, dict[str, str]]]:
    if not LEXICON_PATH.exists():
        return {
            "species": {},
            "moves": {},
            "abilities": {},
            "items": {},
            "types": {k: {"zh": v[0], "en": v[1]} for k, v in FALLBACK_TYPES.items()},
            "natures": {},
        }
    return json.loads(LEXICON_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _build_reverse_index() -> dict[str, dict[str, str]]:
    """Map Chinese names and normalized English names back to canonical Showdown IDs."""
    lex = _load_lexicon()
    rev: dict[str, dict[str, str]] = {}
    for category in ("species", "moves", "abilities", "items", "types", "natures"):
        cmap: dict[str, str] = {}
        for key, pair in lex.get(category, {}).items():
            cmap[key] = key
            zh = pair.get("zh", "")
            en = pair.get("en", "")
            if zh:
                cmap[zh] = key
            if en:
                cmap[en.lower()] = key
                cmap[norm_key(en)] = key
        rev[category] = cmap
    return rev


def _lookup_entry(category: str, raw: Optional[str]) -> Optional[tuple[str, str]]:
    if not raw:
        return None
    lex = _load_lexicon().get(category, {})
    k = norm_key(raw)
    if k in lex:
        return lex[k]["zh"], lex[k]["en"]

    # Try Chinese direct reverse match
    rev_cat = _build_reverse_index().get(category, {})
    if raw in rev_cat:
        k2 = rev_cat[raw]
        if k2 in lex:
            return lex[k2]["zh"], lex[k2]["en"]

    # Dynamic species form suffix decomposition (e.g. "mukalola" -> 臭臭泥-阿罗拉)
    if category == "species":
        for suf, zh_suf, en_suf in FORM_SUFFIX_ZH:
            if k.endswith(suf) and len(k) > len(suf) + 2:
                base_k = k[: -len(suf)]
                if base_k in lex:
                    base_zh = lex[base_k]["zh"]
                    base_en = lex[base_k]["en"]
                    return f"{base_zh}-{zh_suf}", f"{base_en}-{en_suf}"

    return None


def get_species_pair(raw: str) -> tuple[str, str]:
    found = _lookup_entry("species", raw)
    if found:
        return found
    return str(raw), str(raw)


def get_move_pair(raw: str) -> tuple[str, str]:
    found = _lookup_entry("moves", raw)
    if found:
        return found
    return str(raw), str(raw)


def get_ability_pair(raw: str) -> tuple[str, str]:
    found = _lookup_entry("abilities", raw)
    if found:
        return found
    return str(raw), str(raw)


def get_item_pair(raw: str) -> tuple[str, str]:
    if not raw or raw == "unknown_item":
        return "未知道具", "Unknown Item"
    found = _lookup_entry("items", raw)
    if found:
        return found
    return str(raw), str(raw)


def get_type_pair(raw: str) -> tuple[str, str]:
    found = _lookup_entry("types", raw)
    if found:
        return found
    k = norm_key(raw)
    if k in FALLBACK_TYPES:
        return FALLBACK_TYPES[k]
    return str(raw), str(raw)


def get_nature_pair(raw: str) -> tuple[str, str]:
    found = _lookup_entry("natures", raw)
    if found:
        return found
    return str(raw), str(raw)


def tr_species(raw: str, lang: LangMode = "bilingual") -> str:
    zh, en = get_species_pair(raw)
    return format_pair(zh, en, lang)


def tr_move(raw: str, lang: LangMode = "bilingual") -> str:
    zh, en = get_move_pair(raw)
    return format_pair(zh, en, lang)


def tr_ability(raw: str, lang: LangMode = "bilingual") -> str:
    zh, en = get_ability_pair(raw)
    return format_pair(zh, en, lang)


def tr_item(raw: str, lang: LangMode = "bilingual") -> str:
    zh, en = get_item_pair(raw)
    return format_pair(zh, en, lang)


def tr_type(raw: str, lang: LangMode = "bilingual") -> str:
    zh, en = get_type_pair(raw)
    return format_pair(zh, en, lang)


def tr_nature(raw: str, lang: LangMode = "bilingual") -> str:
    zh, en = get_nature_pair(raw)
    return format_pair(zh, en, lang)


def tr_status(raw: str, lang: LangMode = "bilingual") -> str:
    k = norm_key(raw)
    if k in STATUS_MAP:
        return format_pair(*STATUS_MAP[k], lang)
    return str(raw)


def tr_stat(raw: str, lang: LangMode = "bilingual") -> str:
    k = norm_key(raw)
    if k in STAT_MAP:
        return format_pair(*STAT_MAP[k], lang)
    return str(raw)


def tr_weather(raw: str, lang: LangMode = "bilingual") -> str:
    k = norm_key(raw)
    if k in WEATHER_MAP:
        return format_pair(*WEATHER_MAP[k], lang)
    return str(raw)


def tr_field(raw: str, lang: LangMode = "bilingual") -> str:
    k = norm_key(raw)
    if k in FIELD_MAP:
        return format_pair(*FIELD_MAP[k], lang)
    return str(raw)


def tr_side_condition(raw: str, lang: LangMode = "bilingual") -> str:
    k = norm_key(raw)
    if k in SIDE_CONDITION_MAP:
        return format_pair(*SIDE_CONDITION_MAP[k], lang)
    return str(raw)


def to_english_id(category: str, name_zh_or_en: str) -> str:
    """Resolve either Chinese or English Pokemon/move/ability/item name to Showdown ID."""
    rev_cat = _build_reverse_index().get(category, {})
    if name_zh_or_en in rev_cat:
        return rev_cat[name_zh_or_en]
    nk = norm_key(name_zh_or_en)
    if nk in rev_cat:
        return rev_cat[nk]
    return nk


def lexicon_stats() -> dict[str, int]:
    lex = _load_lexicon()
    return {k: len(lex.get(k, {})) for k in ("species", "moves", "abilities", "items", "types", "natures")}
