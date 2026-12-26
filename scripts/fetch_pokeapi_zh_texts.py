"""Fetch official Nintendo Simplified Chinese (zh-Hans, id=12) and English (en, id=9)
Pokédex entries, genus labels, move descriptions, item descriptions, and ability descriptions
from PokeAPI CSVs and cache them locally to `data/i18n/pokeapi_zh_descriptions.json`.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path

BASE_URLS = [
    "https://cdn.jsdelivr.net/gh/PokeAPI/pokeapi@master/data/v2/csv",
    "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv",
]
LANG_EN = "9"
LANG_ZH_HANS = "12"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "i18n" / "pokeapi_zh_descriptions.json"


def norm_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def clean_flavor(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\f", " ").replace("\n", " ")).strip()


def fetch_csv(filename: str) -> list[dict[str, str]]:
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if proxy:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        )
    else:
        opener = urllib.request.build_opener()
    last_err: Exception | None = None
    for base in BASE_URLS:
        url = f"{base}/{filename}"
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "vgc-rl-db-builder/1.0"})
                with opener.open(req, timeout=30) as resp:
                    text = resp.read().decode("utf-8")
                return list(csv.DictReader(io.StringIO(text)))
            except Exception as exc:
                last_err = exc
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {filename}: {last_err}")


def build_flavor_map(
    base_csv: str,
    flavor_csv: str,
    fk_col: str,
    text_col: str = "flavor_text",
    version_col: str = "version_group_id",
) -> dict[str, dict[str, str]]:
    base_rows = fetch_csv(base_csv)
    flavor_rows = fetch_csv(flavor_csv)
    id_to_key = {row["id"]: norm_id(row["identifier"]) for row in base_rows}

    best: dict[tuple[str, str], tuple[int, str]] = {}
    for row in flavor_rows:
        lang = row.get("language_id") or row.get("local_language_id")
        if lang not in (LANG_EN, LANG_ZH_HANS):
            continue
        key = id_to_key.get(row.get(fk_col, ""))
        if not key:
            continue
        txt = clean_flavor(row.get(text_col, ""))
        if not txt:
            continue
        try:
            ver = int(row.get(version_col, "0") or 0)
        except ValueError:
            ver = 0
        prev = best.get((key, lang))
        if prev is None or ver >= prev[0]:
            best[(key, lang)] = (ver, txt)

    out: dict[str, dict[str, str]] = {}
    for (key, lang), (_, txt) in best.items():
        slot = out.setdefault(key, {"zh": "", "en": ""})
        if lang == LANG_ZH_HANS:
            slot["zh"] = txt
        else:
            slot["en"] = txt
    return out


def build_species_genus_and_flavor() -> dict[str, dict[str, str]]:
    sp_rows = fetch_csv("pokemon_species.csv")
    name_rows = fetch_csv("pokemon_species_names.csv")
    flavor_rows = fetch_csv("pokemon_species_flavor_text.csv")

    id_to_num = {row["id"]: int(row["id"]) for row in sp_rows if row.get("id", "").isdigit()}
    id_to_key = {row["id"]: norm_id(row["identifier"]) for row in sp_rows}

    out: dict[str, dict[str, str]] = {}
    for row in name_rows:
        lang = row.get("local_language_id")
        if lang not in (LANG_EN, LANG_ZH_HANS):
            continue
        sid = row.get("pokemon_species_id", "")
        key = id_to_key.get(sid)
        if not key:
            continue
        genus = clean_flavor(row.get("genus", ""))
        if not genus:
            continue
        slot = out.setdefault(key, {"num": str(id_to_num.get(sid, 0)), "genus_zh": "", "genus_en": "", "flavor_zh": "", "flavor_en": ""})
        if lang == LANG_ZH_HANS:
            slot["genus_zh"] = genus
        else:
            slot["genus_en"] = genus

    best_f: dict[tuple[str, str], tuple[int, str]] = {}
    for row in flavor_rows:
        lang = row.get("language_id")
        if lang not in (LANG_EN, LANG_ZH_HANS):
            continue
        key = id_to_key.get(row.get("species_id", ""))
        if not key:
            continue
        txt = clean_flavor(row.get("flavor_text", ""))
        if not txt:
            continue
        try:
            ver = int(row.get("version_id", "0") or 0)
        except ValueError:
            ver = 0
        prev = best_f.get((key, lang))
        if prev is None or ver >= prev[0]:
            best_f[(key, lang)] = (ver, txt)

    for (key, lang), (_, txt) in best_f.items():
        slot = out.setdefault(key, {"num": "0", "genus_zh": "", "genus_en": "", "flavor_zh": "", "flavor_en": ""})
        if lang == LANG_ZH_HANS:
            slot["flavor_zh"] = txt
        else:
            slot["flavor_en"] = txt
    return out


def main() -> None:
    print("Fetching official PokeAPI zh-Hans / en descriptions...")
    moves = build_flavor_map("moves.csv", "move_flavor_text.csv", "move_id")
    items = build_flavor_map("items.csv", "item_flavor_text.csv", "item_id")
    abilities = build_flavor_map("abilities.csv", "ability_flavor_text.csv", "ability_id")
    species = build_species_genus_and_flavor()

    payload = {
        "meta": {
            "source": "PokeAPI official zh-Hans (id=12) & en (id=9) flavor texts & genera",
            "counts": {
                "species": len(species),
                "moves": len(moves),
                "items": len(items),
                "abilities": len(abilities),
            },
        },
        "species": species,
        "moves": moves,
        "items": items,
        "abilities": abilities,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) | counts={payload['meta']['counts']}")


if __name__ == "__main__":
    main()
