"""Level 1 Simulation Engine: Deep Tactical Scenario Sandbox (custom board -> DoubleBattle -> AI inference).

Allows users to configure ANY mid-battle, endgame, or opening Gen 9 VGC board state directly:
- Active slots (P1 Left/Right & P2 Left/Right): species, HP%, fainted, all 6 statuses (BRN/PAR/SLP/PSN/TOX/FRZ),
  stat boosts (Atk/Def/SpA/SpD/Spe -6..+6), Tera type & active state, item, ability, 4 moves,
  first_turn (Fake Out eligibility), protect_counter (1/3^k consecutive Protect decay), Nature & EV profile.
- Bench slots (P1 Back #1/#2 & P2 Back #1/#2, plus optional unbrought roster slots): species, HP%, fainted,
  status conditions, Tera status, item, ability, moves, and opponent `revealed` toggle (for CTS/OTS belief).
- Field & Side Environment with explicit remaining timers: Weather + turns, Terrain + turns,
  Trick Room + turns, P1/P2 Tailwind + turns, Reflect, Light Screen, and Tera availability.

All configured details are injected faithfully into an authentic poke-env DoubleBattle so the
1224-dim RL observation, Bayesian belief tracker, Monte Carlo RNG projector, and Multi-Step
Max-Min/Nash solver operate over the full deep state space.
"""

from __future__ import annotations

import logging
from typing import Any

from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.move import Move
from poke_env.battle.pokemon import MoveSet
from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle.status import Status
from poke_env.data import GenData

from vgc_rl.database import VGCDatabase
from vgc_rl.i18n import to_english_id
from vgc_rl.live.team_builder import compute_lv50_stats
from vgc_rl.vgc_mechanics import is_champions_format, is_mega_species, is_mega_stone

_GEN9_MOVES = GenData.from_gen(9).moves
_GEN9_POKEDEX = GenData.from_gen(9).pokedex
_DB = VGCDatabase()

_STATUS_TO_SHOWDOWN = {
    "": "",
    "none": "",
    "brn": "brn",
    "par": "par",
    "slp": "slp",
    "psn": "psn",
    "tox": "tox",
    "frz": "frz",
}

_STATUS_TO_ENUM = {
    "brn": Status.BRN,
    "par": Status.PAR,
    "slp": Status.SLP,
    "psn": Status.PSN,
    "tox": Status.TOX,
    "frz": Status.FRZ,
}

_WEATHER_TO_SHOWDOWN = {
    "none": None,
    "sun": "SunnyDay",
    "rain": "RainDance",
    "sand": "Sandstorm",
    "snow": "Snow",
}

_TERRAIN_TO_SHOWDOWN = {
    "none": None,
    "electric": "move: Electric Terrain",
    "grassy": "move: Grassy Terrain",
    "psychic": "move: Psychic Terrain",
    "misty": "move: Misty Terrain",
}

EV_PRESETS: dict[str, tuple[str, dict[str, int], dict[str, int]]] = {
    "fast_spa": ("Timid", {"hp": 4, "atk": 0, "def": 0, "spa": 252, "spd": 0, "spe": 252}, {}),
    "modest_spa": ("Modest", {"hp": 252, "atk": 0, "def": 0, "spa": 252, "spd": 4, "spe": 0}, {}),
    "fast_atk": ("Jolly", {"hp": 4, "atk": 252, "def": 0, "spa": 0, "spd": 0, "spe": 252}, {}),
    "adamant_atk": ("Adamant", {"hp": 252, "atk": 252, "def": 0, "spa": 0, "spd": 4, "spe": 0}, {}),
    "bulky_support": ("Careful", {"hp": 252, "atk": 0, "def": 124, "spa": 0, "spd": 132, "spe": 0}, {}),
    "trick_room_0spe": ("Brave", {"hp": 252, "atk": 252, "def": 0, "spa": 0, "spd": 4, "spe": 0}, {"spe": 0}),
    "tr_spa_0spe": ("Quiet", {"hp": 252, "atk": 0, "def": 0, "spa": 252, "spd": 4, "spe": 0}, {"spe": 0}),
}


def _canonical_species_name(raw: str) -> str:
    text = str(raw or "").strip()
    if text:
        det = _DB.get_pokemon_detail(text)
        if det and det.get("name_en"):
            return str(det["name_en"])
    sid = to_english_id("species", text or "Miraidon")
    entry = _GEN9_POKEDEX.get(sid)
    if entry and entry.get("name"):
        return str(entry["name"])
    return text or "Miraidon"


def _canonical_move_id(raw: str) -> str:
    mid = to_english_id("moves", raw or "protect")
    return mid if mid in _GEN9_MOVES else "protect"


def _move_request_obj(move_id: str) -> dict[str, Any]:
    info = _GEN9_MOVES.get(move_id, {})
    pp = int(info.get("pp", 10) or 10)
    return {
        "move": str(info.get("name", move_id)),
        "id": move_id,
        "pp": pp,
        "maxpp": pp,
        "target": str(info.get("target", "normal")),
        "disabled": False,
    }


def _resolve_ev_nature(ms: dict[str, Any]) -> tuple[str, dict[str, int], dict[str, int]]:
    preset = str(ms.get("ev_preset") or "").strip().lower()
    if preset in EV_PRESETS:
        nat, evs, ivs = EV_PRESETS[preset]
        return (
            str(ms.get("nature") or nat),
            dict(ms.get("evs") or evs),
            dict(ms.get("ivs") or ivs),
        )
    return (
        str(ms.get("nature") or "Timid"),
        dict(ms.get("evs") or {"spa": 252, "spe": 252, "hp": 4}),
        dict(ms.get("ivs") or {}),
    )


SCENARIO_PRESETS: list[dict[str, Any]] = [
    {
        "preset_id": "miraidon_electric_endgame",
        "name_zh": "密勒顿电场地先手博弈局（含后备残血/状态）",
        "name_en": "Miraidon Electric Terrain Midgame (Bench States)",
        "description_zh": "密勒顿 + 风妖精 对阵 龙卷云 + 炽焰咆哮虎(刚出场可击掌奇袭)，己方后备铁臂膀已吃威吓残血、水熊师满血待命，考验控速与轮转深度推理。",
        "description_en": "Miraidon + Whimsicott vs Tornadus + Incineroar (first turn Fake Out), with damaged bench Iron Hands and healthy Urshifu.",
        "battle_format": "gen9vgc2025regi",
        "ots_mode": True,
        "turn": 2,
        "weather": "none",
        "weather_turns": 0,
        "terrain": "electric",
        "terrain_turns": 4,
        "trick_room": False,
        "trick_room_turns": 0,
        "my_tailwind": False,
        "my_tailwind_turns": 0,
        "opp_tailwind": False,
        "opp_tailwind_turns": 0,
        "my_reflect": False,
        "my_lightscreen": False,
        "opp_reflect": False,
        "opp_lightscreen": False,
        "my_used_tera": False,
        "opp_used_tera": False,
        "my_team": [
            {
                "species": "Miraidon", "hp_pct": 100, "fainted": False, "status": "", "item": "Choice Specs",
                "ability": "Hadron Engine", "tera_type": "Fairy", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Electro Drift", "Draco Meteor", "Dazzling Gleam", "Volt Switch"],
            },
            {
                "species": "Whimsicott", "hp_pct": 100, "fainted": False, "status": "", "item": "Covert Cloak",
                "ability": "Prankster", "tera_type": "Dark", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Tailwind", "Moonblast", "Encore", "Light Screen"],
            },
            {
                "species": "Iron Hands", "hp_pct": 64, "fainted": False, "status": "brn", "item": "Assault Vest",
                "ability": "Quark Drive", "tera_type": "Bug", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "adamant_atk", "nature": "Adamant",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Drain Punch", "Wild Charge", "Heavy Slam"],
            },
            {
                "species": "Urshifu-Rapid-Strike", "hp_pct": 100, "fainted": False, "status": "", "item": "Focus Sash",
                "ability": "Unseen Fist", "tera_type": "Stellar", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_atk", "nature": "Jolly",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Surging Strikes", "Close Combat", "Aqua Jet", "Detect"],
            },
        ],
        "opp_team": [
            {
                "species": "Tornadus", "hp_pct": 100, "fainted": False, "status": "", "item": "Covert Cloak",
                "ability": "Prankster", "tera_type": "Dark", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Bleakwind Storm", "Tailwind", "Rain Dance", "Protect"],
                "revealed": True,
            },
            {
                "species": "Incineroar", "hp_pct": 85, "fainted": False, "status": "", "item": "Safety Goggles",
                "ability": "Intimidate", "tera_type": "Ghost", "is_tera": False,
                "first_turn": True, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Careful",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
                "revealed": True,
            },
            {
                "species": "Calyrex-Shadow", "hp_pct": 100, "fainted": False, "status": "", "item": "Focus Sash",
                "ability": "As One (Spectrier)", "tera_type": "Ghost", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Astral Barrage", "Psychic", "Nasty Plot", "Protect"],
                "revealed": False,
            },
            {
                "species": "Rillaboom", "hp_pct": 72, "fainted": False, "status": "par", "item": "Assault Vest",
                "ability": "Grassy Surge", "tera_type": "Fire", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "adamant_atk", "nature": "Adamant",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Grassy Glide", "Wood Hammer", "U-turn"],
                "revealed": True,
            },
        ],
    },
    {
        "preset_id": "calyrex_ice_trickroom_setup",
        "name_zh": "白马蕾冠王戏法空间压制局（+1物攻 / 剩3回合空间）",
        "name_en": "Calyrex-Ice Trick Room Sweep (+1 Atk, 3T TR Left)",
        "description_zh": "戏法空间剩 3 回合，+1 物攻白马蕾冠王 + 败露球菇 对阵 黑马蕾冠王 + 轰擂金刚猩，检验空间内雪矛范围压制、蘑菇孢子控场与后备赫月月熊收尾。",
        "description_en": "3T Trick Room active: +1 Atk Calyrex-Ice + Amoonguss vs Calyrex-Shadow + Rillaboom, Bloodmoon Ursaluna on bench.",
        "battle_format": "gen9vgc2025regi",
        "ots_mode": True,
        "turn": 3,
        "weather": "none",
        "weather_turns": 0,
        "terrain": "grassy",
        "terrain_turns": 3,
        "trick_room": True,
        "trick_room_turns": 3,
        "my_tailwind": False,
        "my_tailwind_turns": 0,
        "opp_tailwind": True,
        "opp_tailwind_turns": 2,
        "my_reflect": False,
        "my_lightscreen": False,
        "opp_reflect": False,
        "opp_lightscreen": False,
        "my_used_tera": False,
        "opp_used_tera": False,
        "my_team": [
            {
                "species": "Calyrex-Ice", "hp_pct": 88, "fainted": False, "status": "", "item": "Clear Amulet",
                "ability": "As One (Glastrier)", "tera_type": "Fire", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "trick_room_0spe", "nature": "Brave",
                "boosts": {"atk": 1, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Glacial Lance", "High Horsepower", "Trick Room", "Protect"],
            },
            {
                "species": "Amoonguss", "hp_pct": 92, "fainted": False, "status": "", "item": "Rocky Helmet",
                "ability": "Regenerator", "tera_type": "Water", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Relaxed",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Spore", "Rage Powder", "Pollen Puff", "Protect"],
            },
            {
                "species": "Ursaluna-Bloodmoon", "hp_pct": 100, "fainted": False, "status": "", "item": "Life Orb",
                "ability": "Mind's Eye", "tera_type": "Normal", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "tr_spa_0spe", "nature": "Quiet",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Blood Moon", "Earth Power", "Hyper Voice", "Protect"],
            },
            {
                "species": "Indeedee-F", "hp_pct": 0, "fainted": True, "status": "", "item": "Psychic Seed",
                "ability": "Psychic Surge", "tera_type": "Fairy", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Relaxed",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Follow Me", "Helping Hand", "Trick Room", "Psychic"],
            },
        ],
        "opp_team": [
            {
                "species": "Calyrex-Shadow", "hp_pct": 100, "fainted": False, "status": "", "item": "Focus Sash",
                "ability": "As One (Spectrier)", "tera_type": "Ghost", "is_tera": False,
                "first_turn": False, "protect_counter": 1, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Astral Barrage", "Psychic", "Nasty Plot", "Protect"],
                "revealed": True,
            },
            {
                "species": "Rillaboom", "hp_pct": 70, "fainted": False, "status": "slp", "item": "Assault Vest",
                "ability": "Grassy Surge", "tera_type": "Fire", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "adamant_atk", "nature": "Adamant",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Grassy Glide", "Wood Hammer", "U-turn"],
                "revealed": True,
            },
            {
                "species": "Incineroar", "hp_pct": 82, "fainted": False, "status": "", "item": "Safety Goggles",
                "ability": "Intimidate", "tera_type": "Ghost", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Careful",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
                "revealed": True,
            },
            {
                "species": "Urshifu-Rapid-Strike", "hp_pct": 0, "fainted": True, "status": "", "item": "Mystic Water",
                "ability": "Unseen Fist", "tera_type": "Water", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_atk", "nature": "Jolly",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Surging Strikes", "Close Combat", "Aqua Jet", "Detect"],
                "revealed": True,
            },
        ],
    },
    {
        "preset_id": "kyogre_rain_endgame",
        "name_zh": "盖欧卡雨天残局（85%命中风险 vs 连守/换人博弈）",
        "name_en": "Kyogre Rain Endgame (Accuracy RNG vs Safe Pivot)",
        "description_zh": "雨天下盖欧卡残血（62%）+ 龙卷云（55%，已连守1次）对阵 密勒顿 + 猛雷鼓，后备各存 1 存活 1 濒死，权衡根源波动 85% 命中风险与稳健收割。",
        "description_en": "Rain endgame: 62% HP Kyogre + 55% Tornadus (Protect=1) vs Miraidon + Raging Bolt, 3v3 remaining.",
        "battle_format": "gen9vgc2025regi",
        "ots_mode": True,
        "turn": 4,
        "weather": "rain",
        "weather_turns": 3,
        "terrain": "electric",
        "terrain_turns": 2,
        "trick_room": False,
        "trick_room_turns": 0,
        "my_tailwind": True,
        "my_tailwind_turns": 2,
        "opp_tailwind": False,
        "opp_tailwind_turns": 0,
        "my_reflect": False,
        "my_lightscreen": False,
        "opp_reflect": False,
        "opp_lightscreen": False,
        "my_used_tera": False,
        "opp_used_tera": False,
        "my_team": [
            {
                "species": "Kyogre", "hp_pct": 62, "fainted": False, "status": "", "item": "Mystic Water",
                "ability": "Drizzle", "tera_type": "Grass", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "modest_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Water Spout", "Origin Pulse", "Ice Beam", "Protect"],
            },
            {
                "species": "Tornadus", "hp_pct": 55, "fainted": False, "status": "", "item": "Covert Cloak",
                "ability": "Prankster", "tera_type": "Dark", "is_tera": False,
                "first_turn": False, "protect_counter": 1, "ev_preset": "bulky_support", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Bleakwind Storm", "Tailwind", "Rain Dance", "Protect"],
            },
            {
                "species": "Amoonguss", "hp_pct": 78, "fainted": False, "status": "", "item": "Sitrus Berry",
                "ability": "Regenerator", "tera_type": "Water", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Calm",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Spore", "Rage Powder", "Pollen Puff", "Protect"],
            },
            {
                "species": "Archaludon", "hp_pct": 0, "fainted": True, "status": "", "item": "Assault Vest",
                "ability": "Stamina", "tera_type": "Grass", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "modest_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Electro Shot", "Flash Cannon", "Dragon Pulse", "Body Press"],
            },
        ],
        "opp_team": [
            {
                "species": "Miraidon", "hp_pct": 58, "fainted": False, "status": "", "item": "Choice Specs",
                "ability": "Hadron Engine", "tera_type": "Fairy", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": -2, "spd": 0, "spe": 0},
                "moves": ["Electro Drift", "Draco Meteor", "Dazzling Gleam", "Volt Switch"],
                "revealed": True,
            },
            {
                "species": "Raging Bolt", "hp_pct": 74, "fainted": False, "status": "", "item": "Booster Energy",
                "ability": "Protosynthesis", "tera_type": "Electric", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "modest_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 1, "spd": 0, "spe": 0},
                "moves": ["Thunderclap", "Draco Meteor", "Thunderbolt", "Protect"],
                "revealed": True,
            },
            {
                "species": "Incineroar", "hp_pct": 45, "fainted": False, "status": "par", "item": "Safety Goggles",
                "ability": "Intimidate", "tera_type": "Ghost", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Careful",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
                "revealed": True,
            },
            {
                "species": "Whimsicott", "hp_pct": 0, "fainted": True, "status": "", "item": "Covert Cloak",
                "ability": "Prankster", "tera_type": "Dark", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Tailwind", "Moonblast", "Encore", "Light Screen"],
                "revealed": True,
            },
        ],
    },
    {
        "preset_id": "koraidon_sun_cts_unknown",
        "name_zh": "故勒顿晴天 CTS 闭表未知后排局",
        "name_en": "Koraidon Sun vs Hidden CTS Opponent",
        "description_zh": "模拟天梯 CTS 闭表环境（对手未明牌道具/太晶，2只后备未现身），检验贝叶斯信念与稳健 Max-Min 推理。",
        "description_en": "Closed Team Sheet (CTS) ladder scenario with hidden opponent items/Tera and 2 unrevealed backline Pokemon.",
        "battle_format": "gen9vgc2025regi",
        "ots_mode": False,
        "turn": 2,
        "weather": "sun",
        "weather_turns": 4,
        "terrain": "none",
        "terrain_turns": 0,
        "trick_room": False,
        "trick_room_turns": 0,
        "my_tailwind": False,
        "my_tailwind_turns": 0,
        "opp_tailwind": False,
        "opp_tailwind_turns": 0,
        "my_reflect": False,
        "my_lightscreen": False,
        "opp_reflect": False,
        "opp_lightscreen": False,
        "my_used_tera": False,
        "opp_used_tera": False,
        "my_team": [
            {
                "species": "Koraidon", "hp_pct": 100, "fainted": False, "status": "", "item": "Clear Amulet",
                "ability": "Orichalcum Pulse", "tera_type": "Fire", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_atk", "nature": "Jolly",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Collision Course", "Flare Blitz", "Flame Charge", "Protect"],
            },
            {
                "species": "Flutter Mane", "hp_pct": 100, "fainted": False, "status": "", "item": "Focus Sash",
                "ability": "Protosynthesis", "tera_type": "Fairy", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Moonblast", "Shadow Ball", "Icy Wind", "Protect"],
            },
            {
                "species": "Chi-Yu", "hp_pct": 100, "fainted": False, "status": "", "item": "Choice Scarf",
                "ability": "Beads of Ruin", "tera_type": "Ghost", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Heat Wave", "Dark Pulse", "Overheat", "Snarl"],
            },
            {
                "species": "Raging Bolt", "hp_pct": 100, "fainted": False, "status": "", "item": "Assault Vest",
                "ability": "Protosynthesis", "tera_type": "Electric", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "modest_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Thunderclap", "Draco Meteor", "Electroweb", "Volt Switch"],
            },
        ],
        "opp_team": [
            {
                "species": "Calyrex-Shadow", "hp_pct": 90, "fainted": False, "status": "", "item": "",
                "ability": "As One (Spectrier)", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Astral Barrage", "Protect"],
                "revealed": True,
            },
            {
                "species": "Urshifu-Rapid-Strike", "hp_pct": 100, "fainted": False, "status": "", "item": "",
                "ability": "Unseen Fist", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_atk", "nature": "Jolly",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Surging Strikes", "Detect"],
                "revealed": True,
            },
            {
                "species": "Incineroar", "hp_pct": 100, "fainted": False, "status": "", "item": "",
                "ability": "", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Careful",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": [],
                "revealed": False,
            },
            {
                "species": "Tornadus", "hp_pct": 100, "fainted": False, "status": "", "item": "",
                "ability": "", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": [],
                "revealed": False,
            },
        ],
    },
    {
        "preset_id": "champions_md_mega_dragon_clash",
        "name_zh": "【宝可梦冠军 Reg M-D】超级快龙 + 雷丘 vs 超级烈咬陆鲨Z + 咆哮虎",
        "name_en": "[Champions Reg M-D] Mega Dragonite + Raichu vs Mega Garchomp Z + Incineroar",
        "description_zh": "《宝可梦冠军》VGC 2026 Reg M-D 单方限1次超级进化实战残局：我方已超级进化的超级快龙(满血多重鳞片) + 避雷针雷丘(击掌奇袭/电网辅助) 对阵敌方已超级进化的超级烈咬陆鲨Z(纯龙·漂浮) + 刚登场的炽焰咆哮虎，后备席含普通戟脊龙与轰擂金刚猩（严格遵守单场每方仅1只 Mega 规则）。",
        "description_en": "Pokémon Champions VGC 2026 Reg M-D clash (strict 1 Mega per side): Mega Dragonite (Multiscale) + Lightning Rod Raichu (Fake Out/Electroweb) vs pure-Dragon Levitate Mega Garchomp Z + first-turn Fake Out Incineroar, with regular Baxcalibur and Rillaboom in the back.",
        "battle_format": "gen9championsvgc2026regmd",
        "ots_mode": True,
        "turn": 2,
        "weather": "none",
        "weather_turns": 0,
        "terrain": "electric",
        "terrain_turns": 4,
        "trick_room": False,
        "trick_room_turns": 0,
        "my_tailwind": False,
        "my_tailwind_turns": 0,
        "opp_tailwind": False,
        "opp_tailwind_turns": 0,
        "my_reflect": False,
        "my_lightscreen": False,
        "opp_reflect": False,
        "opp_lightscreen": False,
        "my_used_tera": True,
        "opp_used_tera": True,
        "my_used_mega": True,
        "opp_used_mega": True,
        "my_team": [
            {
                "species": "Dragonite-Mega", "hp_pct": 100, "fainted": False, "status": "", "item": "Dragoninite",
                "ability": "Multiscale", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Draco Meteor", "Hurricane", "Heat Wave", "Protect"],
            },
            {
                "species": "Raichu", "hp_pct": 88, "fainted": False, "status": "", "item": "Focus Sash",
                "ability": "Lightning Rod", "tera_type": "", "is_tera": False,
                "first_turn": True, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Thunderbolt", "Electroweb", "Protect"],
            },
            {
                "species": "Rillaboom", "hp_pct": 76, "fainted": False, "status": "", "item": "Assault Vest",
                "ability": "Grassy Surge", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "adamant_atk", "nature": "Adamant",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Grassy Glide", "Wood Hammer", "U-turn"],
            },
            {
                "species": "Heatran", "hp_pct": 100, "fainted": False, "status": "", "item": "Charcoal",
                "ability": "Flash Fire", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "modest_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Heat Wave", "Earth Power", "Flash Cannon", "Protect"],
            },
        ],
        "opp_team": [
            {
                "species": "Garchomp-Mega-Z", "hp_pct": 100, "fainted": False, "status": "", "item": "Garchompite Z",
                "ability": "Levitate", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Draco Meteor", "Earth Power", "Scale Shot", "Protect"],
                "revealed": True,
            },
            {
                "species": "Incineroar", "hp_pct": 90, "fainted": False, "status": "", "item": "Sitrus Berry",
                "ability": "Intimidate", "tera_type": "", "is_tera": False,
                "first_turn": True, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Careful",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Flare Blitz", "Darkest Lariat", "Parting Shot"],
                "revealed": True,
            },
            {
                "species": "Baxcalibur", "hp_pct": 100, "fainted": False, "status": "", "item": "Loaded Dice",
                "ability": "Thermal Exchange", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_atk", "nature": "Jolly",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Glaive Rush", "Icicle Spear", "Ice Shard", "Protect"],
                "revealed": True,
            },
            {
                "species": "Whimsicott", "hp_pct": 62, "fainted": False, "status": "", "item": "Focus Sash",
                "ability": "Prankster", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Tailwind", "Moonblast", "Encore", "Protect"],
                "revealed": False,
            },
        ],
    },
    {
        "preset_id": "champions_md_mega_sun_vs_snow",
        "name_zh": "【宝可梦冠军 Reg M-D】喷火龙 + 超级大竺葵(超级日光) vs 超级戟脊龙 + 阿罗拉九尾",
        "name_en": "[Champions Reg M-D] Charizard + Mega Meganium (Mega Sol) vs Mega Baxcalibur + Ninetales-A",
        "description_zh": "晴雪天气争夺战（严格遵守单方仅1只 Mega 规则）：我方超级大竺葵凭借《宝可梦冠军》全新特性「超级日光」（无视雪天始终按晴天结算）配合普通喷火龙输出压制，对手阿罗拉九尾已开启极光幕掩护超级戟脊龙，后备普通席多蓝恩待命。",
        "description_en": "Champions Sun vs Snow showdown (strict 1 Mega per side): Mega Meganium (new Mega Sol ability acting as permanent Sun) + base Charizard vs Aurora Veil Alolan Ninetales + 700-BST Mega Baxcalibur, with non-Mega Heatran in reserve.",
        "battle_format": "gen9championsvgc2026regmd",
        "ots_mode": True,
        "turn": 3,
        "weather": "snow",
        "weather_turns": 3,
        "terrain": "none",
        "terrain_turns": 0,
        "trick_room": False,
        "trick_room_turns": 0,
        "my_tailwind": True,
        "my_tailwind_turns": 2,
        "opp_tailwind": False,
        "opp_tailwind_turns": 0,
        "my_reflect": False,
        "my_lightscreen": False,
        "opp_reflect": True,
        "opp_lightscreen": True,
        "my_used_tera": True,
        "opp_used_tera": True,
        "my_used_mega": True,
        "opp_used_mega": True,
        "my_team": [
            {
                "species": "Charizard", "hp_pct": 82, "fainted": False, "status": "", "item": "Charcoal",
                "ability": "Solar Power", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Heat Wave", "Solar Beam", "Hurricane", "Protect"],
            },
            {
                "species": "Meganium-Mega", "hp_pct": 100, "fainted": False, "status": "", "item": "Meganiumite",
                "ability": "Mega Sol", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "modest_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Solar Beam", "Dazzling Gleam", "Earth Power", "Protect"],
            },
            {
                "species": "Gholdengo", "hp_pct": 100, "fainted": False, "status": "", "item": "Life Orb",
                "ability": "Good as Gold", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Make It Rain", "Shadow Ball", "Nasty Plot", "Protect"],
            },
            {
                "species": "Clefable", "hp_pct": 54, "fainted": False, "status": "", "item": "Sitrus Berry",
                "ability": "Unaware", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "bulky_support", "nature": "Bold",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Follow Me", "Moonblast", "Icy Wind", "Protect"],
            },
        ],
        "opp_team": [
            {
                "species": "Baxcalibur-Mega", "hp_pct": 100, "fainted": False, "status": "", "item": "Baxcalibrite",
                "ability": "Thermal Exchange", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_atk", "nature": "Jolly",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Glaive Rush", "Icicle Crash", "Ice Shard", "Protect"],
                "revealed": True,
            },
            {
                "species": "Ninetales-Alola", "hp_pct": 70, "fainted": False, "status": "", "item": "Light Clay",
                "ability": "Snow Warning", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "fast_spa", "nature": "Timid",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Aurora Veil", "Blizzard", "Moonblast", "Protect"],
                "revealed": True,
            },
            {
                "species": "Heatran", "hp_pct": 100, "fainted": False, "status": "", "item": "Charcoal",
                "ability": "Flash Fire", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "modest_spa", "nature": "Modest",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Heat Wave", "Earth Power", "Flash Cannon", "Protect"],
                "revealed": True,
            },
            {
                "species": "Golisopod", "hp_pct": 100, "fainted": False, "status": "", "item": "Choice Band",
                "ability": "Emergency Exit", "tera_type": "", "is_tera": False,
                "first_turn": False, "protect_counter": 0, "ev_preset": "adamant_atk", "nature": "Adamant",
                "boosts": {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["First Impression", "Liquidation", "Close Combat", "Sucker Punch"],
                "revealed": False,
            },
        ],
    },
]


def list_scenario_presets() -> list[dict[str, Any]]:
    return SCENARIO_PRESETS


def build_battle_from_scenario(spec: dict[str, Any]) -> DoubleBattle:
    """Construct an authentic poke-env DoubleBattle directly from a deep user scenario spec."""
    logger = logging.getLogger("vgc_rl.scenario")
    logger.setLevel(logging.WARNING)
    fmt = str(spec.get("battle_format") or "gen9vgc2025regi")
    turn = max(1, int(spec.get("turn") or 1))
    ots_mode = bool(spec.get("ots_mode", True))

    battle = DoubleBattle(
        battle_tag=f"scenario-{fmt}-t{turn}",
        username="ScenarioP1",
        logger=logger,
        gen=9,
    )
    battle._format = fmt
    battle._player_role = "p1"

    my_specs = list(spec.get("my_team") or [])[:6]
    opp_specs = list(spec.get("opp_team") or [])[:6]
    if len(my_specs) < 2 or len(opp_specs) < 2:
        raise ValueError("Scenario requires at least 2 Pokemon on each side.")

    # Strict official VGC / Pokémon Champions gimmick validation:
    # At most 1 Mega-Evolved Pokemon per side, and at most 1 Terastallized Pokemon per side!
    is_champ = is_champions_format(fmt)
    my_mega_list = [str(m.get("species", "")) for m in my_specs if is_mega_species(m.get("species"))]
    opp_mega_list = [str(m.get("species", "")) for m in opp_specs if is_mega_species(m.get("species"))]
    if len(my_mega_list) > 1:
        raise ValueError(
            f"规则校验失败：单场对战每方最多只能有 1 只宝可梦触发超级进化，"
            f"己方(P1)当前配置了 {len(my_mega_list)} 只 Mega 形态 ({', '.join(my_mega_list)})。"
            f" / Rule violation: at most 1 Mega-Evolved Pokémon per side (P1 has {len(my_mega_list)})."
        )
    if len(opp_mega_list) > 1:
        raise ValueError(
            f"规则校验失败：单场对战每方最多只能有 1 只宝可梦触发超级进化，"
            f"对手(P2)当前配置了 {len(opp_mega_list)} 只 Mega 形态 ({', '.join(opp_mega_list)})。"
            f" / Rule violation: at most 1 Mega-Evolved Pokémon per side (P2 has {len(opp_mega_list)})."
        )
    if not is_champ:
        my_tera_cnt = sum(1 for m in my_specs if bool(m.get("is_tera")))
        opp_tera_cnt = sum(1 for m in opp_specs if bool(m.get("is_tera")))
        if my_tera_cnt > 1:
            raise ValueError(
                f"规则校验失败：单场对战每方最多只能有 1 只宝可梦太晶化，己方(P1)配置了 {my_tera_cnt} 只。"
                f" / Rule violation: at most 1 Terastallized Pokémon per side (P1 has {my_tera_cnt})."
            )
        if opp_tera_cnt > 1:
            raise ValueError(
                f"规则校验失败：单场对战每方最多只能有 1 只宝可梦太晶化，对手(P2)配置了 {opp_tera_cnt} 只。"
                f" / Rule violation: at most 1 Terastallized Pokémon per side (P2 has {opp_tera_cnt})."
            )

    # Normalize fainted <-> hp_pct consistency
    def _effective_hp(m: dict[str, Any]) -> float:
        if m.get("fainted"):
            return 0.0
        return max(0.0, min(100.0, float(m.get("hp_pct", 100))))

    # 1. Register players & teampreview rosters
    battle.parse_message(["", "player", "p1", "ScenarioP1", "1", ""])
    battle.parse_message(["", "player", "p2", "ScenarioP2", "2", ""])
    battle.parse_message(["", "gametype", "doubles"])
    battle.parse_message(["", "gen", "9"])
    battle.parse_message(["", "tier", f"[Gen 9] {fmt}"])
    battle.parse_message(["", "teamsize", "p1", str(len(my_specs))])
    battle.parse_message(["", "teamsize", "p2", str(len(opp_specs))])

    for m in my_specs:
        sp = _canonical_species_name(m.get("species", "Miraidon"))
        battle.parse_message(["", "poke", "p1", f"{sp}, L50", ""])
    for m in opp_specs:
        sp = _canonical_species_name(m.get("species", "Incineroar"))
        battle.parse_message(["", "poke", "p2", f"{sp}, L50", ""])

    battle.parse_message(["", "start"])

    # 2. Switch in initial active 2 on each side via Showdown protocol
    def _cond_str(hp_pct: float, status_str: str) -> str:
        hp_i = max(0, min(100, int(round(hp_pct))))
        if hp_i <= 0:
            return "0 fnt"
        st = _STATUS_TO_SHOWDOWN.get((status_str or "").lower(), "")
        return f"{hp_i}/100 {st}".strip()

    for slot_i, slot_letter in ((0, "a"), (1, "b")):
        ms = my_specs[slot_i]
        sp = _canonical_species_name(ms.get("species", "Miraidon"))
        hp_p1 = _effective_hp(ms)
        cond = _cond_str(hp_p1, str(ms.get("status", "")))
        battle.parse_message(["", "switch", f"p1{slot_letter}: {sp}", f"{sp}, L50", cond])
        if hp_p1 <= 0:
            battle.parse_message(["", "faint", f"p1{slot_letter}: {sp}"])

        os_m = opp_specs[slot_i]
        osp = _canonical_species_name(os_m.get("species", "Incineroar"))
        hp_p2 = _effective_hp(os_m)
        ocond = _cond_str(hp_p2, str(os_m.get("status", "")))
        battle.parse_message(["", "switch", f"p2{slot_letter}: {osp}", f"{osp}, L50", ocond])
        if hp_p2 <= 0:
            battle.parse_message(["", "faint", f"p2{slot_letter}: {osp}"])

    # 3. Apply Weather, Terrain, Trick Room, Side Conditions & Turn number
    w_key = _WEATHER_TO_SHOWDOWN.get(str(spec.get("weather", "none")).lower())
    if w_key:
        battle.parse_message(["", "-weather", w_key])
    t_key = _TERRAIN_TO_SHOWDOWN.get(str(spec.get("terrain", "none")).lower())
    if t_key:
        battle.parse_message(["", "-fieldstart", t_key])
    if spec.get("trick_room"):
        battle.parse_message(["", "-fieldstart", "move: Trick Room"])
    if spec.get("my_tailwind"):
        battle.parse_message(["", "-sidestart", "p1: ScenarioP1", "move: Tailwind"])
    if spec.get("opp_tailwind"):
        battle.parse_message(["", "-sidestart", "p2: ScenarioP2", "move: Tailwind"])
    if spec.get("my_reflect"):
        battle.parse_message(["", "-sidestart", "p1: ScenarioP1", "Reflect"])
    if spec.get("my_lightscreen"):
        battle.parse_message(["", "-sidestart", "p1: ScenarioP1", "Light Screen"])
    if spec.get("opp_reflect"):
        battle.parse_message(["", "-sidestart", "p2: ScenarioP2", "Reflect"])
    if spec.get("opp_lightscreen"):
        battle.parse_message(["", "-sidestart", "p2: ScenarioP2", "Light Screen"])

    battle.parse_message(["", "turn", str(turn)])

    # Persist custom scenario remaining timers so MultiStepMinimaxPlanner honors exact turns left
    def _timer_val(enabled: bool, key: str, default_t: int) -> int:
        if not enabled:
            return 0
        raw = spec.get(key)
        if raw is None or int(raw) <= 0:
            return default_t
        return max(1, min(8, int(raw)))

    battle._scenario_timers = {
        "weather_turns": _timer_val(bool(w_key), "weather_turns", 4),
        "terrain_turns": _timer_val(bool(t_key), "terrain_turns", 4),
        "trick_room_turns": _timer_val(bool(spec.get("trick_room")), "trick_room_turns", 4),
        "my_tailwind_turns": _timer_val(bool(spec.get("my_tailwind")), "my_tailwind_turns", 3),
        "opp_tailwind_turns": _timer_val(bool(spec.get("opp_tailwind")), "opp_tailwind_turns", 3),
        "my_reflect_turns": _timer_val(bool(spec.get("my_reflect")), "my_reflect_turns", 4),
        "my_lightscreen_turns": _timer_val(bool(spec.get("my_lightscreen")), "my_lightscreen_turns", 4),
        "opp_reflect_turns": _timer_val(bool(spec.get("opp_reflect")), "opp_reflect_turns", 4),
        "opp_lightscreen_turns": _timer_val(bool(spec.get("opp_lightscreen")), "opp_lightscreen_turns", 4),
    }

    # 4. Populate full side request JSON for P1 (active + bench stats, HP%, status, moves, items, abilities, tera/mega)
    side_pokemon_req: list[dict[str, Any]] = []
    active_req: list[dict[str, Any]] = []
    my_used_tera = is_champ or bool(spec.get("my_used_tera", False)) or any(bool(m.get("is_tera")) for m in my_specs)
    my_used_mega = (not is_champ) or bool(spec.get("my_used_mega", False)) or (len(my_mega_list) >= 1)
    for idx, ms in enumerate(my_specs):
        sp = _canonical_species_name(ms.get("species", "Miraidon"))
        nat, evs, ivs = _resolve_ev_nature(ms)
        if is_champ and sum(evs.values()) > 66:
            # Convert EV preset (252/252/4) cleanly into exact Champions SP (32/32/2)
            evs = {k: (32 if v >= 248 else min(32, max(0, round(v / 8.0)))) for k, v in evs.items()}
        lv50 = compute_lv50_stats(sp, evs, ivs, nature=nat, level=50, champions_sp=is_champ)
        max_hp = max(1, int(lv50["hp"]))
        hp_pct = _effective_hp(ms)
        cur_hp = 0 if hp_pct <= 0 else max(1, int(round(max_hp * hp_pct / 100.0)))
        st_code = _STATUS_TO_SHOWDOWN.get(str(ms.get("status", "")).lower(), "")
        cond = "0 fnt" if cur_hp <= 0 else f"{cur_hp}/{max_hp} {st_code}".strip()
        mids = [_canonical_move_id(mv) for mv in (ms.get("moves") or ["Protect"])[:4] if str(mv).strip()]
        if not mids:
            mids = ["protect"]
        tera_str = "" if is_champ else str(ms.get("tera_type") or "Stellar").strip()
        item_id = to_english_id("items", str(ms.get("item") or ""))
        is_act = idx < 2 and cur_hp > 0
        side_pokemon_req.append(
            {
                "ident": f"p1: {sp}",
                "details": f"{sp}, L50",
                "condition": cond,
                "active": is_act,
                "stats": {k: int(lv50[k]) for k in ("atk", "def", "spa", "spd", "spe")},
                "moves": mids,
                "baseAbility": to_english_id("abilities", str(ms.get("ability") or "")),
                "item": item_id,
                "teraType": tera_str,
                "terastallized": tera_str if (not is_champ and ms.get("is_tera")) else "",
            }
        )
        if idx < 2:
            if cur_hp > 0:
                act_entry: dict[str, Any] = {"moves": [_move_request_obj(m) for m in mids]}
                if not is_champ and not my_used_tera and not ms.get("is_tera"):
                    act_entry["canTerastallize"] = tera_str
                if is_champ and not my_used_mega and not is_mega_species(sp) and is_mega_stone(item_id):
                    act_entry["canMegaEvo"] = True
                active_req.append(act_entry)
            else:
                active_req.append({"moves": [_move_request_obj("protect")]})

    battle.parse_request(
        {
            "active": active_req,
            "side": {"name": "ScenarioP1", "id": "p1", "pokemon": side_pokemon_req},
            "rqid": turn,
        },
        strict_battle_tracking=False,
    )

    # Mark brought & apply deep state (boosts, status, fainted, first_turn, protect_counter, Tera/Mega) on P1 active + bench
    my_team_list = list(battle.team.values())
    for idx, ms in enumerate(my_specs):
        if idx >= len(my_team_list):
            break
        mon = my_team_list[idx]
        mon._selected_in_teampreview = idx < 4
        hp_pct = _effective_hp(ms)
        st_enum = _STATUS_TO_ENUM.get(str(ms.get("status", "")).lower())
        if hp_pct <= 0:
            mon.faint()
        else:
            mon._status = st_enum

        is_first = bool(ms.get("first_turn", turn == 1 and idx < 2))
        mon._active_turns = 1 if (idx < 2 and is_first) else 2
        mon._protect_counter = max(0, min(3, int(ms.get("protect_counter", 0) or 0))) if idx < 2 else 0

        if idx < 2:
            for bk, bv in (ms.get("boosts") or {}).items():
                if bk in mon._boosts:
                    mon._boosts[bk] = max(-6, min(6, int(bv)))
        if not is_champ and ms.get("is_tera") and ms.get("tera_type"):
            mon.terastallize(str(ms["tera_type"]))
            battle._used_tera = True
    if my_used_tera:
        battle._used_tera = True
    if my_used_mega:
        battle._used_mega_evolve = True
        if isinstance(getattr(battle, "_can_mega_evolve", None), list):
            battle._can_mega_evolve = [False] * len(battle._can_mega_evolve)

    # 5. Populate opponent active + bench deep state (HP%, fainted, status, boosts, first_turn, protect_counter, revealed)
    opp_used_tera = is_champ or bool(spec.get("opp_used_tera", False)) or any(bool(m.get("is_tera")) for m in opp_specs)
    opp_used_mega = (not is_champ) or bool(spec.get("opp_used_mega", False)) or (len(opp_mega_list) >= 1)
    for idx, os_m in enumerate(opp_specs):
        osp = _canonical_species_name(os_m.get("species", "Incineroar"))
        is_active = idx < 2
        hp_pct = _effective_hp(os_m)
        is_fainted = hp_pct <= 0
        # A fainted or active opponent mon is necessarily revealed; bench mons obey explicit revealed flag
        is_rev = is_active or is_fainted or bool(os_m.get("revealed", False))
        mon = battle.get_pokemon(f"p2: {osp}", details=f"{osp}, L50")
        mon._revealed = is_rev
        is_first = bool(os_m.get("first_turn", turn == 1 and is_active))
        mon._active_turns = 1 if (is_active and is_first) else 2
        mon._protect_counter = max(0, min(3, int(os_m.get("protect_counter", 0) or 0))) if is_active else 0

        st_enum = _STATUS_TO_ENUM.get(str(os_m.get("status", "")).lower())
        if is_rev:
            hp_i = max(0, min(100, int(round(hp_pct))))
            mon._max_hp = 100
            mon._current_hp = hp_i
            if hp_i <= 0:
                mon.faint()
            else:
                mon._status = st_enum
        else:
            mon._max_hp = 0
            mon._current_hp = 0
            mon._status = None

        # Populate moves/item/ability/tera when revealed OR OTS mode is enabled
        if is_rev or ots_mode:
            m_dict = {}
            for raw_mv in (os_m.get("moves") or [])[:4]:
                if str(raw_mv).strip():
                    mid = _canonical_move_id(str(raw_mv))
                    m_dict[mid] = Move(mid, gen=9)
            if m_dict:
                mon._moves = MoveSet(m_dict)
            if os_m.get("item"):
                mon._item = to_english_id("items", str(os_m["item"]))
            if os_m.get("ability"):
                mon._ability = to_english_id("abilities", str(os_m["ability"]))
            if not is_champ and os_m.get("tera_type"):
                try:
                    mon._terastallized_type = PokemonType.from_name(str(os_m["tera_type"]))
                except Exception:
                    pass

        if is_active:
            for bk, bv in (os_m.get("boosts") or {}).items():
                if bk in mon._boosts:
                    mon._boosts[bk] = max(-6, min(6, int(bv)))
        if not is_champ and os_m.get("is_tera") and os_m.get("tera_type"):
            mon.terastallize(str(os_m["tera_type"]))
            battle._opponent_used_tera = True
    if opp_used_tera:
        battle._opponent_used_tera = True
    if opp_used_mega:
        battle._opponent_used_mega_evolve = True

    return battle
