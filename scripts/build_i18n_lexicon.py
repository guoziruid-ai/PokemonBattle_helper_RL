"""Build offline Gen 1-9 Official Simplified Chinese <-> English Pokemon lexicon from PokeAPI CSVs.

Fetches official Nintendo zh-Hans (language_id=12) and en (language_id=9) names from
https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv/ and merges curated
Gen 9 VGC competitive form names (e.g., Calyrex-Shadow, Urshifu-Rapid-Strike, Ogerpon masks).
Outputs: data/i18n/pokemon_zh_en.json
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import urllib.request
from pathlib import Path

import time

BASE_URLS = [
    "https://cdn.jsdelivr.net/gh/PokeAPI/pokeapi@master/data/v2/csv",
    "https://raw.githubusercontent.com/PokeAPI/pokeapi/master/data/v2/csv",
]
LANG_EN = "9"
LANG_ZH_HANS = "12"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = PROJECT_ROOT / "data" / "i18n" / "pokemon_zh_en.json"


def norm_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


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
                req = urllib.request.Request(url, headers={"User-Agent": "vgc-rl-lexicon-builder/1.0"})
                with opener.open(req, timeout=30) as resp:
                    text = resp.read().decode("utf-8")
                return list(csv.DictReader(io.StringIO(text)))
            except Exception as exc:
                last_err = exc
                time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch {filename} from all mirrors: {last_err}")


def build_pair_table(
    base_csv: str,
    names_csv: str,
    fk_col: str,
) -> dict[str, dict[str, str]]:
    base_rows = fetch_csv(base_csv)
    name_rows = fetch_csv(names_csv)

    id_to_slug = {row["id"]: row["identifier"] for row in base_rows}
    en_map: dict[str, str] = {}
    zh_map: dict[str, str] = {}

    for row in name_rows:
        eid = row[fk_col]
        lang = row["local_language_id"]
        if lang == LANG_EN:
            en_map[eid] = row["name"].strip()
        elif lang == LANG_ZH_HANS:
            zh_map[eid] = row["name"].strip()

    result: dict[str, dict[str, str]] = {}
    for eid, slug in id_to_slug.items():
        en = en_map.get(eid)
        zh = zh_map.get(eid)
        if not en:
            continue
        key = norm_id(slug)
        entry = {"en": en, "zh": zh or en}
        result[key] = entry
        en_key = norm_id(en)
        if en_key and en_key not in result:
            result[en_key] = entry
    return result


# Curated Gen 9 VGC competitive forms & Showdown-specific names not listed as separate base species
VGC_FORM_SPECIES_OVERLAY: dict[str, dict[str, str]] = {
    "calyrexshadow": {"en": "Calyrex-Shadow", "zh": "蕾冠王-骑黑马"},
    "calyrexice": {"en": "Calyrex-Ice", "zh": "蕾冠王-骑白马"},
    "urshifurapidstrike": {"en": "Urshifu-Rapid-Strike", "zh": "武道熊师-连击流"},
    "urshifusinglestrike": {"en": "Urshifu-Single-Strike", "zh": "武道熊师-一击流"},
    "ursalunabloodmoon": {"en": "Ursaluna-Bloodmoon", "zh": "月月熊-赫月"},
    "indeedeef": {"en": "Indeedee-F", "zh": "爱管侍-雌性"},
    "indeedeem": {"en": "Indeedee-M", "zh": "爱管侍-雄性"},
    "ogerponhearthflame": {"en": "Ogerpon-Hearthflame", "zh": "厄诡椪-火灶面具"},
    "ogerponwellspring": {"en": "Ogerpon-Wellspring", "zh": "厄诡椪-水井面具"},
    "ogerponcornerstone": {"en": "Ogerpon-Cornerstone", "zh": "厄诡椪-础石面具"},
    "ogerponteal": {"en": "Ogerpon-Teal", "zh": "厄诡椪-碧草面具"},
    "ogerponhearthflametera": {"en": "Ogerpon-Hearthflame-Tera", "zh": "厄诡椪-火灶太晶"},
    "ogerponwellspringtera": {"en": "Ogerpon-Wellspring-Tera", "zh": "厄诡椪-水井太晶"},
    "ogerponcornerstonetera": {"en": "Ogerpon-Cornerstone-Tera", "zh": "厄诡椪-础石太晶"},
    "ogerpontealtera": {"en": "Ogerpon-Teal-Tera", "zh": "厄诡椪-碧草太晶"},
    "terapagosterastal": {"en": "Terapagos-Terastal", "zh": "太乐巴戈斯-太晶形态"},
    "terapagosstellar": {"en": "Terapagos-Stellar", "zh": "太乐巴戈斯-星晶形态"},
    "landorustherian": {"en": "Landorus-Therian", "zh": "土地云-灵兽"},
    "landorusincarnate": {"en": "Landorus-Incarnate", "zh": "土地云-化身"},
    "tornadustherian": {"en": "Tornadus-Therian", "zh": "龙卷云-灵兽"},
    "tornadusincarnate": {"en": "Tornadus-Incarnate", "zh": "龙卷云-化身"},
    "thundurustherian": {"en": "Thundurus-Therian", "zh": "雷电云-灵兽"},
    "thundurusincarnate": {"en": "Thundurus-Incarnate", "zh": "雷电云-化身"},
    "enamorustherian": {"en": "Enamorus-Therian", "zh": "眷恋云-灵兽"},
    "zaciancrowned": {"en": "Zacian-Crowned", "zh": "苍响-剑之王"},
    "zamazentacrowned": {"en": "Zamazenta-Crowned", "zh": "藏玛然特-盾之王"},
    "dialgaorigin": {"en": "Dialga-Origin", "zh": "帝牙卢卡-起源"},
    "palkiaorigin": {"en": "Palkia-Origin", "zh": "帕路奇亚-起源"},
    "giratinaorigin": {"en": "Giratina-Origin", "zh": "骑拉帝纳-起源"},
    "necrozmaduskmane": {"en": "Necrozma-Dusk-Mane", "zh": "奈克洛兹玛-黄昏之鬃"},
    "necrozmadawnwings": {"en": "Necrozma-Dawn-Wings", "zh": "奈克洛兹玛-拂晓之翼"},
    "kyuremwhite": {"en": "Kyurem-White", "zh": "焰白酋雷姆"},
    "kyuremblack": {"en": "Kyurem-Black", "zh": "暗黑酋雷姆"},
    "mausholdfour": {"en": "Maushold-Four", "zh": "一家鼠-四口"},
    "basculegionf": {"en": "Basculegion-F", "zh": "幽尾玄鱼-雌性"},
    "palafinhero": {"en": "Palafin-Hero", "zh": "海豚侠-全能形态"},
    "tatsugiricurly": {"en": "Tatsugiri-Curly", "zh": "米立龙-上弓"},
    "tatsugiridroopy": {"en": "Tatsugiri-Droopy", "zh": "米立龙-下垂"},
    "tatsugiristretchy": {"en": "Tatsugiri-Stretchy", "zh": "米立龙-平挺"},
    "rotomwash": {"en": "Rotom-Wash", "zh": "洛托姆-清洗"},
    "rotomheat": {"en": "Rotom-Heat", "zh": "洛托姆-加热"},
    "rotommow": {"en": "Rotom-Mow", "zh": "洛托姆-切割"},
    "ninetalesalola": {"en": "Ninetales-Alola", "zh": "九尾-阿罗拉"},
    "arcaninehisui": {"en": "Arcanine-Hisui", "zh": "风速狗-洗翠"},
    "lilliganthisui": {"en": "Lilligant-Hisui", "zh": "裙儿小姐-洗翠"},
    "weezinggalar": {"en": "Weezing-Galar", "zh": "双弹瓦斯-伽勒尔"},
    "moltresgalar": {"en": "Moltres-Galar", "zh": "火焰鸟-伽勒尔"},
    "articunogalar": {"en": "Articuno-Galar", "zh": "急冻鸟-伽勒尔"},
    "zapdosgalar": {"en": "Zapdos-Galar", "zh": "闪电鸟-伽勒尔"},
    "taurospaldeablaze": {"en": "Tauros-Paldea-Blaze", "zh": "肯泰罗-火炽种"},
    "taurospaldeaaqua": {"en": "Tauros-Paldea-Aqua", "zh": "肯泰罗-水澜种"},
    "taurospaldeacombat": {"en": "Tauros-Paldea-Combat", "zh": "肯泰罗-斗战种"},
    "sinistchamasterpiece": {"en": "Sinistcha-Masterpiece", "zh": "来悲粗茶-杰作"},
}

VGC_ABILITY_OVERLAY: dict[str, dict[str, str]] = {
    "asonespectrier": {"en": "As One (Spectrier)", "zh": "人马一体（灵幽马）"},
    "asoneglastrier": {"en": "As One (Glastrier)", "zh": "人马一体（雪暴马）"},
    "embodyaspecthearthflame": {"en": "Embody Aspect (Hearthflame)", "zh": "面影辉映（火灶）"},
    "embodyaspectwellspring": {"en": "Embody Aspect (Wellspring)", "zh": "面影辉映（水井）"},
    "embodyaspectcornerstone": {"en": "Embody Aspect (Cornerstone)", "zh": "面影辉映（础石）"},
    "embodyaspectteal": {"en": "Embody Aspect (Teal)", "zh": "面影辉映（碧草）"},
}

VGC_TYPE_OVERLAY: dict[str, dict[str, str]] = {
    "stellar": {"en": "Stellar", "zh": "星晶"},
}


def main() -> None:
    print("Fetching official PokeAPI zh-Hans / en tables...")
    species = build_pair_table("pokemon_species.csv", "pokemon_species_names.csv", "pokemon_species_id")
    species.update(VGC_FORM_SPECIES_OVERLAY)

    moves = build_pair_table("moves.csv", "move_names.csv", "move_id")
    abilities = build_pair_table("abilities.csv", "ability_names.csv", "ability_id")
    abilities.update(VGC_ABILITY_OVERLAY)

    items = build_pair_table("items.csv", "item_names.csv", "item_id")
    types = build_pair_table("types.csv", "type_names.csv", "type_id")
    types.update(VGC_TYPE_OVERLAY)

    natures = build_pair_table("natures.csv", "nature_names.csv", "nature_id")

    payload = {
        "meta": {
            "source": "PokeAPI official zh-Hans (id=12) & en (id=9) + Gen 9 VGC competitive form overlays",
            "counts": {
                "species": len(species),
                "moves": len(moves),
                "abilities": len(abilities),
                "items": len(items),
                "types": len(types),
                "natures": len(natures),
            },
        },
        "species": species,
        "moves": moves,
        "abilities": abilities,
        "items": items,
        "types": types,
        "natures": natures,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote offline lexicon to {OUT_PATH}")
    print(f"Counts: {payload['meta']['counts']}")


if __name__ == "__main__":
    main()
