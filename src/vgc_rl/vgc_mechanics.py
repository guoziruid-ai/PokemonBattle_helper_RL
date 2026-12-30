"""Canonical Gen 9 VGC Doubles mechanics ruleset shared by encoder, heuristics, and projector.

Implements official Scarlet/Violet VGC Level-50 rules:
- Effective Tera type resolution (including own team's pre-Tera request JSON fallback)
- Stellar Tera defensive preservation + offensive Tera Starstorm & STAB rules
- Exact Level-50 stat usage (own mon.stats) vs OTS opponent estimation
- Burn physical halving, Paralysis speed halving, Tailwind 2x, Trick Room reversal
- Core Gen 9 VGC abilities (Ruin quartet, Hadron Engine, Orichalcum Pulse, Tera Shell,
  Armor Tail / Queenly Majesty / Dazzling, Prankster vs Dark, Unseen Fist, Protosynthesis/Quark Drive)
- Core VGC items (Choice items, Assault Vest, Life Orb, Focus Sash, Covert Cloak, Safety Goggles,
  Clear Amulet, type-boosting items)
- Special VGC moves (Grassy Glide priority, Fake Out restrictions, Spore immunities,
  Foul Play, Body Press, Electro Drift / Collision Course, Surging Strikes, Water Spout / Eruption)
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Iterable, Optional

import numpy as np

from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.effect import Effect
from poke_env.battle.field import Field
from poke_env.battle.move import Move
from poke_env.battle.move_category import MoveCategory
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.status import Status
from poke_env.battle.target import Target
from poke_env.battle.weather import Weather
from poke_env.data import GenData

VGC_BROUGHT_TEAM_SIZE = 4
CHAMPIONS_MAX_SP_PER_STAT = 32
CHAMPIONS_MAX_SP_TOTAL = 66

SLICING_MOVES = {
    "aerialace", "aircutter", "airslash", "aquacutter", "behemothblade",
    "bitterblade", "ceaselessedge", "crosspoison", "cut", "furycutter",
    "kowtowcleave", "leafblade", "mightycleave", "nightslash", "populationbomb",
    "psychocut", "razorshell", "razorleaf", "sacredsword", "secretsword",
    "slash", "solarblade", "stoneaxe", "tachyoncutter", "xscissor",
}


def _norm_id(value: Optional[str]) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def is_champions_format(battle_format: Optional[str]) -> bool:
    """Return True if battle_format belongs to Pokémon Champions (Omni Ring Mega + SP Stat Points)."""
    return "champions" in str(battle_format or "").lower()


def get_format_brought_size(battle: Optional[DoubleBattle]) -> int:
    """Return brought team size for the battle's format (4 for VGC, 3 for BSS, 6 for 6v6 Doubles OU)."""
    if battle is None:
        return VGC_BROUGHT_TEAM_SIZE
    max_ts = getattr(battle, "max_team_size", None)
    if isinstance(max_ts, int) and 1 <= max_ts <= 6:
        return max_ts
    fmt = str(getattr(battle, "format", "") or "").lower()
    if "vgc" in fmt or "battlestadiumdoubles" in fmt or "bsd" in fmt:
        return 4
    if "bss" in fmt or "battlestadiumsingles" in fmt:
        return 3
    if any(tok in fmt for tok in ("doublesou", "doublesubers", "doublesuu", "doublesru", "doublesnu", "6v6")):
        return 6
    return VGC_BROUGHT_TEAM_SIZE


@lru_cache(maxsize=1)
def _mega_lookup_tables() -> tuple[frozenset[str], dict[str, str], dict[tuple[str, str], str], dict[str, str]]:
    """Build O(1) lookup tables for all Mega species and Mega Stones directly from Gen 9 GenData."""
    pokedex = GenData.from_gen(9).pokedex
    mega_species: set[str] = set()
    stone_to_mega: dict[str, str] = {}
    base_stone_to_mega: dict[tuple[str, str], str] = {}
    base_to_megas: dict[str, list[str]] = {}

    for sid, entry in pokedex.items():
        forme = str(entry.get("forme", "") or "")
        if forme.startswith("Mega"):
            mega_species.add(sid)
            base_id = _norm_id(entry.get("baseSpecies", sid))
            base_to_megas.setdefault(base_id, []).append(sid)
            req_item = entry.get("requiredItem")
            if req_item:
                item_id = _norm_id(req_item)
                stone_to_mega[item_id] = sid
                base_stone_to_mega[(base_id, item_id)] = sid
            for alt_item in entry.get("requiredItems") or []:
                item_id = _norm_id(alt_item)
                stone_to_mega[item_id] = sid
                base_stone_to_mega[(base_id, item_id)] = sid

    base_to_default = {
        base_id: sorted(mids)[0]
        for base_id, mids in base_to_megas.items()
        if len(mids) == 1
    }
    return frozenset(mega_species), stone_to_mega, base_stone_to_mega, base_to_default


def is_mega_species(species: Optional[str]) -> bool:
    """Return True if species name/ID corresponds to an already Mega-Evolved form."""
    if not species:
        return False
    raw = str(species).strip().lower()
    if "-mega" in raw:
        return True
    sid = _norm_id(raw)
    mega_set, _, _, _ = _mega_lookup_tables()
    return sid in mega_set


def is_mega_stone(item: Optional[str]) -> bool:
    """Return True if item name/ID is a known Mega Stone."""
    if not item:
        return False
    iid = _norm_id(item)
    _, stone_to_mega, _, _ = _mega_lookup_tables()
    return iid in stone_to_mega


def get_mega_target_species(
    species: Optional[str],
    item: Optional[str] = None,
) -> Optional[str]:
    """Resolve the canonical Gen 9 Mega Evolution species ID for (base_species, mega_stone)."""
    mega_set, stone_to_mega, base_stone_to_mega, base_to_default = _mega_lookup_tables()
    sid = _norm_id(species)
    if sid in mega_set:
        return sid

    pokedex = GenData.from_gen(9).pokedex
    base_id = sid
    if sid in pokedex and pokedex[sid].get("baseSpecies"):
        base_id = _norm_id(pokedex[sid]["baseSpecies"])

    iid = _norm_id(item)
    if iid:
        exact = base_stone_to_mega.get((base_id, iid))
        if exact:
            return exact
        # If item uniquely identifies a Mega Stone, verify its base species matches (or species omitted)
        by_stone = stone_to_mega.get(iid)
        if by_stone:
            st_base = _norm_id(pokedex.get(by_stone, {}).get("baseSpecies", ""))
            if not base_id or st_base == base_id:
                return by_stone
        # Fallback for X/Y/Z suffix when item string is partial
        if iid[-1:] in ("x", "y", "z"):
            cand = f"{base_id}mega{iid[-1]}"
            if cand in mega_set:
                return cand

    # Only fall back to default single-Mega form when no conflicting item is given
    if not iid:
        return base_to_default.get(base_id)
    if base_id == "rayquaza":
        return "rayquazamega"
    return None


def get_mega_forme_info(
    species: Optional[str],
    item: Optional[str] = None,
) -> Optional[dict[str, object]]:
    """Return canonical Mega form metadata (species, base_stats, types, ability) for simulation."""
    target_id = get_mega_target_species(species, item)
    if not target_id:
        return None
    entry = GenData.from_gen(9).pokedex.get(target_id)
    if not entry:
        return None
    types = [PokemonType.from_name(t) for t in entry.get("types", [])]
    ab_raw = (entry.get("abilities") or {}).get("0", "")
    return {
        "species": target_id,
        "base_stats": dict(entry.get("baseStats") or {}),
        "types": types,
        "ability": _norm_id(ab_raw),
    }


def has_team_mega_evolved(mons: Iterable[Optional[Pokemon]]) -> bool:
    """Return True if any Pokemon in the provided roster is currently in a Mega-Evolved form."""
    for mon in mons:
        if mon is None:
            continue
        if is_mega_species(getattr(mon, "species", None)):
            return True
    return False


def compute_champions_sp_stat(
    base: int,
    sp: int,
    *,
    is_hp: bool = False,
    nature_mult: float = 1.0,
) -> int:
    """Exact Pokémon Champions Lv.50 stat formula (perfect IVs + 0..32 SP per stat)."""
    sp_c = max(0, min(CHAMPIONS_MAX_SP_PER_STAT, int(sp)))
    if is_hp:
        return 1 if base == 1 else int(base + sp_c + 75)
    raw = int(base + sp_c + 20)
    return int(math.floor(raw * nature_mult))

PROTECT_MOVES = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark"}
SPREAD_TARGETS = {Target.ALL_ADJACENT_FOES, Target.ALL_ADJACENT, Target.ALL}
SPEED_CONTROL_MOVES = {"tailwind", "trickroom", "icywind", "electroweb"}
REDIRECTION_MOVES = {"followme", "ragepowder"}
POWDER_MOVES = {"spore", "sleeppowder", "stunspore", "poisonpowder", "ragepowder"}
PRIORITY_BLOCKING_ABILITIES = {"armortail", "queenlymajesty", "dazzling"}
MULTI_HIT_MOVES = {"surgingstrikes", "populationbomb", "iciclespear", "bulletseed", "rockblast", "scaleshot", "tripleaxel", "watershuriken"}
GUARANTEED_CRIT_MOVES = {"surgingstrikes", "wickedblow", "flowertrick", "frostbreath", "stormthrow"}
HIGH_CRIT_MOVES = {"stoneedge", "crosschop", "leafblade", "spacialrend", "aquacutter", "shadowclaw", "nightslash", "blazekick", "aircutter", "drillrun", "ivycudgel", "snipeshot"}
FLINCH_SECONDARY_PROBS: dict[str, float] = {
    "fakeout": 1.0,
    "rockslide": 0.30,
    "iciclecrash": 0.30,
    "airslash": 0.30,
    "ironhead": 0.30,
    "waterfall": 0.20,
    "darkpulse": 0.20,
    "zenheadbutt": 0.20,
    "astonish": 0.30,
    "bite": 0.30,
    "headbutt": 0.30,
    "snore": 0.30,
}
STATUS_SECONDARY_PROBS: dict[str, tuple[str, float]] = {
    "scald": ("BRN", 0.30),
    "sacredfire": ("BRN", 0.50),
    "heatwave": ("BRN", 0.10),
    "flamethrower": ("BRN", 0.10),
    "flareblitz": ("BRN", 0.10),
    "thunderbolt": ("PAR", 0.10),
    "discharge": ("PAR", 0.30),
    "bodySlam".lower(): ("PAR", 0.30),
    "nuzzle": ("PAR", 1.00),
    "icebeam": ("FRZ", 0.10),
    "blizzard": ("FRZ", 0.10),
    "sludgebomb": ("PSN", 0.30),
    "direclaw": ("SLP", 0.17),
}
DAMAGE_ROLLS_16 = np.linspace(0.85, 1.00, 16, dtype=np.float64)

TYPE_BOOST_ITEMS: dict[str, PokemonType] = {
    "mysticwater": PokemonType.WATER,
    "charcoal": PokemonType.FIRE,
    "miracleseed": PokemonType.GRASS,
    "magnet": PokemonType.ELECTRIC,
    "nevermeltice": PokemonType.ICE,
    "blackbelt": PokemonType.FIGHTING,
    "poisonbarb": PokemonType.POISON,
    "softsand": PokemonType.GROUND,
    "sharpbeak": PokemonType.FLYING,
    "twistedspoon": PokemonType.PSYCHIC,
    "silverpowder": PokemonType.BUG,
    "hardstone": PokemonType.ROCK,
    "spelltag": PokemonType.GHOST,
    "dragonfang": PokemonType.DRAGON,
    "blackglasses": PokemonType.DARK,
    "metalcoat": PokemonType.STEEL,
    "fairyfeather": PokemonType.FAIRY,
    "silkscarf": PokemonType.NORMAL,
}


def normalize_accuracy(acc: object) -> float:
    """Normalize poke-env move.accuracy (bool True, None, 0..1 float, or 0..100) into [0.0, 1.0]."""
    if acc is True or acc is None:
        return 1.0
    val = float(acc)
    if val > 1.0:
        val /= 100.0
    return float(np.clip(val, 0.0, 1.0))


def get_protect_success_prob(protect_counter: int) -> float:
    """Official Gen 9 consecutive Protect/Detect success probability: 1 / 3^k."""
    k = max(0, int(protect_counter))
    return float(1.0 / (3.0 ** k))


def is_opponent_mon_revealed(mon: Pokemon, battle: Optional[DoubleBattle] = None) -> bool:
    """Return True iff an opponent Pokemon has actually appeared on the battlefield.

    In Open Team Sheet (OTS) VGC battles, poke-env populates ``battle.opponent_team`` with all
    6 roster Pokemon upon receiving ``|showteam|``, leaving unbrought Pokemon with
    ``revealed=False, active=False, fainted=False, current_hp=0``. Only Pokemon that have
    actually switched in (``switch_in``) or fainted should count as revealed/brought.
    """
    if getattr(mon, "fainted", False) or getattr(mon, "active", False):
        return True
    if hasattr(mon, "revealed"):
        if bool(mon.revealed):
            return True
    else:
        # Fallback for lightweight mock objects in unit tests
        if float(getattr(mon, "current_hp_fraction", 0.0) or 0.0) > 0.0:
            return True

    if battle is not None:
        b_sp = getattr(mon, "base_species", "")
        for act in getattr(battle, "opponent_active_pokemon", []) or []:
            if act is not None and getattr(act, "base_species", None) == b_sp:
                return True
    return False


def get_merged_opponent_roster(battle: DoubleBattle) -> list[Pokemon]:
    """Merge teampreview opponent roster with live/OTS opponent_team keyed by base_species.

    Matching by ``base_species`` resolves Showdown's masked preview forms (e.g. ``Urshifu-*``
    in ``teampreview_opponent_team`` -> ``Urshifu-Rapid-Strike`` in OTS/live ``opponent_team``)
    while preserving teampreview slot ordering.
    """
    by_base: dict[str, Pokemon] = {}
    for mon in getattr(battle, "teampreview_opponent_team", []) or []:
        key = (getattr(mon, "base_species", None) or getattr(mon, "species", "")).lower()
        if key:
            by_base[key] = mon
    for mon in getattr(battle, "opponent_team", {}).values():
        key = (getattr(mon, "base_species", None) or getattr(mon, "species", "")).lower()
        if key:
            by_base[key] = mon
    return list(by_base.values())[:6]


def get_revealed_opponent_mons(battle: DoubleBattle) -> list[Pokemon]:
    """Return strictly the opponent Pokemon that have actually entered the battlefield (<= brought team size)."""
    seen: dict[str, Pokemon] = {}
    for mon in getattr(battle, "opponent_team", {}).values():
        if is_opponent_mon_revealed(mon, battle):
            key = (getattr(mon, "base_species", None) or getattr(mon, "species", "")).lower()
            if key:
                seen[key] = mon
    for act in getattr(battle, "opponent_active_pokemon", []) or []:
        if act is not None:
            key = (getattr(act, "base_species", None) or getattr(act, "species", "")).lower()
            if key and key not in seen:
                seen[key] = act
    return list(seen.values())[: get_format_brought_size(battle)]


def _speed_multiplier(mon: Pokemon, battle: DoubleBattle, *, is_own: bool) -> float:
    """Compute live VGC/Champions speed multiplier (boosts, status, items, Tailwind, weather, terrain, Paradox)."""
    mult = boost_multiplier((mon.boosts or {}).get("spe", 0))
    ab = (mon.ability or "").lower()
    if ab == "quickfeet" and mon.status is not None:
        mult *= 1.5
    elif mon.status == Status.PAR:
        mult *= 0.5
    item = (mon.item or "").lower()
    if item == "choicescarf":
        mult *= 1.5
    elif item == "ironball":
        mult *= 0.5
    sc = battle.side_conditions if is_own else battle.opponent_side_conditions
    if SideCondition.TAILWIND in sc:
        mult *= 2.0
    wkeys = set(battle.weather.keys())
    fkeys = set(battle.fields.keys())
    if ab == "chlorophyll" and (Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys):
        mult *= 2.0
    elif ab == "swiftswim" and (Weather.RAINDANCE in wkeys or Weather.PRIMORDIALSEA in wkeys):
        mult *= 2.0
    elif ab == "sandrush" and Weather.SANDSTORM in wkeys:
        mult *= 2.0
    elif ab == "slushrush" and (Weather.SNOWSCAPE in wkeys or Weather.HAIL in wkeys):
        mult *= 2.0
    elif ab == "surgesurfer" and Field.ELECTRIC_TERRAIN in fkeys:
        mult *= 2.0
    elif ab == "unburden" and mon.active and mon.item is None:
        mult *= 2.0

    effects = getattr(mon, "effects", None) or {}
    if Effect.PROTOSYNTHESISSPE in effects or Effect.QUARKDRIVESPE in effects:
        mult *= 1.5
    return mult


def get_speed_ev_bounds(
    mon: Pokemon,
    battle: DoubleBattle,
    *,
    is_own: bool,
    observed_low: Optional[float] = None,
    observed_high: Optional[float] = None,
) -> tuple[float, float, float]:
    """Return (min_eff_speed, est_eff_speed, max_eff_speed) under hidden opponent EVs/SP/Natures.

    Even in VGC Open Team Sheets, EVs/SP/IVs/Natures are hidden. For own Pokemon with known stats,
    min == est == max. For opponents:
    - Mainline Gen 9 VGC spans [0 IV/0 EV/-nature, 31 IV/252 EV/+nature].
    - Pokémon Champions spans [31 IV/0 SP/-nature, 31 IV/32 SP/+nature].
    """
    mult = _speed_multiplier(mon, battle, is_own=is_own)

    stats = mon.stats or {}
    exact_raw = stats.get("spe")
    if is_own and exact_raw is not None and exact_raw > 0:
        val = float(exact_raw) * mult
        return val, val, val

    base = int((mon.base_stats or {}).get("spe", 95))
    if is_champions_format(getattr(battle, "format", None)):
        raw_min = float(compute_champions_sp_stat(base, 0, is_hp=False, nature_mult=0.9))
        raw_est = float(compute_champions_sp_stat(base, 24, is_hp=False, nature_mult=1.0))
        raw_max = float(compute_champions_sp_stat(base, CHAMPIONS_MAX_SP_PER_STAT, is_hp=False, nature_mult=1.1))
    else:
        raw_min = float(math.floor((math.floor(((2 * base + 0 + 0) * 50) / 100) + 5) * 0.9))
        raw_est = float(estimate_lv50_stat(base, is_hp=False, ev_invest=180))
        raw_max = float(math.floor((math.floor(((2 * base + 31 + 63) * 50) / 100) + 5) * 1.1))

    if observed_low is not None:
        raw_min = max(raw_min, float(observed_low))
    if observed_high is not None:
        raw_max = min(raw_max, float(observed_high))
    if raw_min > raw_max:
        mid = 0.5 * (raw_min + raw_max)
        raw_min = raw_max = mid
    raw_est = float(np.clip(raw_est, raw_min, raw_max))
    return raw_min * mult, raw_est * mult, raw_max * mult


def compute_outspeed_probability(
    my_spe: float,
    opp_min: float,
    opp_max: float,
    *,
    trick_room: bool = False,
) -> float:
    """Analytical probability P(my_mon moves before opp_mon) over opponent Speed EV interval."""
    if opp_max <= opp_min + 1e-6:
        if abs(my_spe - opp_min) <= 1e-6:
            return 0.5
        faster = my_spe > opp_min
        return float(0.0 if (faster and trick_room) else (1.0 if (faster or trick_room) else 0.0))

    # P(opp_spe < my_spe) for Uniform[opp_min, opp_max]
    p_strictly_faster = float(np.clip((my_spe - opp_min) / (opp_max - opp_min), 0.0, 1.0))
    return float(1.0 - p_strictly_faster) if trick_room else p_strictly_faster


def get_move_crit_prob(move: Move) -> float:
    """Official Gen 9 critical hit probability (1/24 base, 1/8 high-crit, 1.0 guaranteed)."""
    mid = move.id
    if mid in GUARANTEED_CRIT_MOVES:
        return 1.0
    if mid in HIGH_CRIT_MOVES:
        return 1.0 / 8.0
    return 1.0 / 24.0


def estimate_vgc_damage_distribution(
    attacker: Pokemon,
    defender: Pokemon,
    move: Move,
    battle: DoubleBattle,
    type_chart: dict[str, dict[str, float]],
    *,
    attacker_tera: bool = False,
    defender_tera: bool = False,
    spread_targets_alive: int = 1,
    attacker_is_own: bool = True,
    target_side_active: Optional[list[Optional[Pokemon]]] = None,
) -> dict[str, float]:
    """Compute exact Gen 9 16-roll damage range, crit distribution, accuracy, and OHKO prob."""
    mean_frac = estimate_vgc_damage_fraction(
        attacker,
        defender,
        move,
        battle,
        type_chart,
        attacker_tera=attacker_tera,
        defender_tera=defender_tera,
        spread_targets_alive=spread_targets_alive,
        attacker_is_own=attacker_is_own,
        target_side_active=target_side_active,
    )
    acc = normalize_accuracy(move.accuracy)
    crit_prob = get_move_crit_prob(move)
    flinch_prob = FLINCH_SECONDARY_PROBS.get(move.id, 0.0)
    if move.id == "fakeout" and not attacker.first_turn:
        flinch_prob = 0.0
    _, status_prob = STATUS_SECONDARY_PROBS.get(move.id, ("", 0.0))

    if mean_frac <= 0.0:
        return {
            "mean": 0.0,
            "min_roll": 0.0,
            "max_roll": 0.0,
            "crit_mean": 0.0,
            "acc": acc,
            "crit_prob": crit_prob,
            "ko_prob": 0.0,
            "flinch_prob": flinch_prob,
            "status_prob": status_prob,
        }

    # Un-average the 0.925 multiplier to reconstruct all 16 official rolls [0.85 .. 1.00]
    base_max = mean_frac / 0.925
    rolls = base_max * DAMAGE_ROLLS_16
    def_item = (defender.item or "").lower()
    sash_active = (
        def_item == "focussash"
        and defender.current_hp_fraction >= 0.999
        and move.id not in MULTI_HIT_MOVES
    )
    if sash_active:
        rolls = np.minimum(rolls, 0.99)

    # Guaranteed-crit moves already include 1.5x and boost/screen bypass inside estimate_vgc_damage_fraction
    if move.id in GUARANTEED_CRIT_MOVES:
        crit_rolls = rolls
    else:
        # Accurate Gen 9 critical hit: 1.5x damage AND ignores attacker negative Atk/SpA,
        # defender positive Def/SpD, and Reflect/Light Screen/Aurora Veil!
        crit_base_mean = estimate_vgc_damage_fraction(
            attacker,
            defender,
            move,
            battle,
            type_chart,
            attacker_tera=attacker_tera,
            defender_tera=defender_tera,
            spread_targets_alive=spread_targets_alive,
            attacker_is_own=attacker_is_own,
            target_side_active=target_side_active,
            ignore_crit_penalties=True,
        )
        crit_max = (crit_base_mean / 0.925) * 1.5
        crit_rolls = np.minimum(crit_max * DAMAGE_ROLLS_16, 0.99 if sash_active else 2.5)

    def_hp = 1.0 if (not defender.fainted and not is_opponent_mon_revealed(defender, battle) and attacker_is_own) else float(defender.current_hp_fraction)
    if defender.fainted or def_hp <= 0.0:
        ko_prob = 0.0
    else:
        ko_non_crit = float(np.mean(rolls >= def_hp))
        ko_crit = float(np.mean(crit_rolls >= def_hp))
        if move.id in GUARANTEED_CRIT_MOVES:
            ko_on_hit = ko_non_crit
        else:
            ko_on_hit = (1.0 - crit_prob) * ko_non_crit + crit_prob * ko_crit
        ko_prob = float(np.clip(acc * ko_on_hit, 0.0, 1.0))

    return {
        "mean": float(np.mean(rolls)),
        "min_roll": float(rolls[0]),
        "max_roll": float(rolls[-1]),
        "crit_mean": float(np.mean(crit_rolls)),
        "acc": acc,
        "crit_prob": crit_prob,
        "ko_prob": ko_prob,
        "flinch_prob": flinch_prob,
        "status_prob": status_prob,
    }


def boost_multiplier(stage: int) -> float:
    stage = int(np.clip(stage, -6, 6))
    return (2.0 + stage) / 2.0 if stage >= 0 else 2.0 / (2.0 - stage)


def estimate_lv50_stat(base: int, *, is_hp: bool = False, ev_invest: int = 128) -> float:
    val = math.floor(((2 * base + 31 + ev_invest // 4) * 50) / 100)
    return float(val + 60 if is_hp else val + 5)


def get_effective_tera_type(
    mon: Optional[Pokemon],
    battle: Optional[DoubleBattle] = None,
) -> Optional[PokemonType]:
    """Resolve a Pokemon's Tera Type reliably, including own Pokemon before Terastallizing.

    poke-env 0.17.0 does not copy ``teraType`` from request["side"]["pokemon"] onto own Pokemon;
    this inspects both ``mon.tera_type``, ``mon._last_request``, and ``battle._last_request``.
    """
    if mon is None:
        return None
    if mon.tera_type is not None:
        return mon.tera_type

    last_req = getattr(mon, "_last_request", None)
    if isinstance(last_req, dict):
        tt = last_req.get("teraType")
        if tt:
            try:
                return PokemonType.from_name(str(tt))
            except Exception:
                pass

    if battle is not None:
        breq = getattr(battle, "_last_request", None)
        if isinstance(breq, dict):
            side_mons = breq.get("side", {}).get("pokemon", [])
            for idx, pdict in enumerate(side_mons):
                ident = str(pdict.get("ident", ""))
                details = str(pdict.get("details", "")).lower().replace("-", "").replace(" ", "")
                sp_key = mon.base_species.lower().replace("-", "").replace(" ", "")
                if sp_key and (sp_key in ident.lower().replace("-", "").replace(" ", "") or sp_key in details):
                    tt = pdict.get("teraType")
                    if tt:
                        try:
                            return PokemonType.from_name(str(tt))
                        except Exception:
                            pass
                    if idx < len(breq.get("active", [])):
                        can_t = breq["active"][idx].get("canTerastallize")
                        if isinstance(can_t, str) and can_t:
                            try:
                                return PokemonType.from_name(can_t)
                            except Exception:
                                pass
    return None


def get_defensive_types(
    mon: Pokemon,
    *,
    battle: Optional[DoubleBattle] = None,
    assume_tera: bool = False,
) -> tuple[PokemonType, Optional[PokemonType]]:
    """Return accurate Gen 9 defensive (type_1, type_2), preserving base types under Stellar Tera."""
    tera_t = get_effective_tera_type(mon, battle)
    is_tera = mon.is_terastallized or assume_tera
    if is_tera and tera_t is not None and tera_t != PokemonType.STELLAR:
        return tera_t, None

    # Stellar Tera (or non-Terastallized): use original base types!
    base_types = mon.base_types or []
    if len(base_types) >= 2:
        return base_types[0], base_types[1]
    if len(base_types) == 1:
        return base_types[0], None
    return mon.type_1, mon.type_2


def compute_type_multiplier(
    move_type: Optional[PokemonType],
    defender: Optional[Pokemon],
    type_chart: dict[str, dict[str, float]],
    *,
    battle: Optional[DoubleBattle] = None,
    defender_assume_tera: bool = False,
    move_id: str = "",
    attacker_is_stellar: bool = False,
) -> float:
    """Gen 9 accurate type effectiveness multiplier (handles Stellar Tera & Tera Starstorm)."""
    if move_type is None or defender is None:
        return 1.0

    # Tera Starstorm while Terapagos-Stellar: 2x vs Terastallized foes, 1x vs everyone else
    if move_id == "terastarstorm" and attacker_is_stellar:
        return 2.0 if (defender.is_terastallized or defender_assume_tera) else 1.0

    if move_type == PokemonType.STELLAR:
        return 2.0 if (defender.is_terastallized or defender_assume_tera) else 1.0

    t1, t2 = get_defensive_types(defender, battle=battle, assume_tera=defender_assume_tera)
    if t1 is None or t1 == PokemonType.STELLAR:
        return 1.0

    # Levitate / Eelevate (Champions) / Earth Eater / Flash Fire / Water Absorb / Lightning Rod / Well-Baked Body / Sap Sipper immunities
    ab = (defender.ability or "").lower()
    if move_type == PokemonType.GROUND and ab in {"levitate", "eelevate", "eartheater"}:
        return 0.0
    if move_type == PokemonType.WATER and ab in {"waterabsorb", "stormdrain", "dryskin"}:
        return 0.0
    if move_type == PokemonType.FIRE and ab in {"flashfire", "wellbakedbody"}:
        return 0.0
    if move_type == PokemonType.ELECTRIC and ab in {"lightningrod", "voltabsorb", "motordrive"}:
        return 0.0
    if move_type == PokemonType.GRASS and ab == "sapsipper":
        return 0.0

    try:
        return float(move_type.damage_multiplier(t1, t2, type_chart=type_chart))
    except Exception:
        return 1.0


def compute_stab_multiplier(
    attacker: Pokemon,
    move_type: Optional[PokemonType],
    *,
    battle: Optional[DoubleBattle] = None,
    assume_tera: bool = False,
) -> float:
    """Gen 9 STAB calculation including Adaptability, Tera 2.0x boost, and Stellar 2.0x/1.2x."""
    if move_type is None:
        return 1.0
    orig_types = list(attacker.base_types or [])
    if not orig_types:
        orig_types = [t for t in (attacker.type_1, attacker.type_2) if t is not None]
    is_adaptability = (attacker.ability or "").lower() == "adaptability"

    tera_t = get_effective_tera_type(attacker, battle)
    is_tera = attacker.is_terastallized or assume_tera
    if is_tera and tera_t is not None:
        if tera_t == PokemonType.STELLAR:
            return 2.0 if move_type in orig_types else 1.2
        if move_type == tera_t:
            if move_type in orig_types:
                return 2.25 if is_adaptability else 2.0
            return 2.0 if is_adaptability else 1.5
        if move_type in orig_types:
            return 1.5
        return 1.0

    if move_type in orig_types:
        return 2.0 if is_adaptability else 1.5
    return 1.0


def get_effective_stat(
    mon: Pokemon,
    stat_key: str,
    *,
    apply_boosts: bool = True,
    battle_format: Optional[str] = None,
    boost_clamp_min: int = -6,
    boost_clamp_max: int = 6,
) -> float:
    """Return exact Level-50 stat from mon.stats when available, otherwise VGC/Champions Level-50 estimate."""
    stats = mon.stats or {}
    raw = stats.get(stat_key)
    if raw is not None and raw > 0:
        val = float(raw)
    elif stat_key == "hp" and mon.max_hp and mon.max_hp > 0:
        val = float(mon.max_hp)
    else:
        base = int((mon.base_stats or {}).get(stat_key, 95))
        if is_champions_format(battle_format):
            sp = 24 if stat_key in {"atk", "spa", "spe"} else 16
            val = float(compute_champions_sp_stat(base, sp, is_hp=(stat_key == "hp"), nature_mult=1.0))
        else:
            ev = 180 if stat_key in {"atk", "spa", "spe"} else 120
            val = estimate_lv50_stat(base, is_hp=(stat_key == "hp"), ev_invest=ev)

    if apply_boosts and stat_key != "hp":
        stage = int((mon.boosts or {}).get(stat_key, 0))
        stage = max(boost_clamp_min, min(boost_clamp_max, stage))
        val *= boost_multiplier(stage)
    return val


def get_effective_speed(mon: Pokemon, battle: DoubleBattle, *, is_own: bool) -> float:
    """Compute effective Gen 9 VGC / Champions Speed including boosts, status, items, Tailwind, weather, terrain."""
    spe = get_effective_stat(
        mon,
        "spe",
        apply_boosts=False,
        battle_format=getattr(battle, "format", None),
    )
    return spe * _speed_multiplier(mon, battle, is_own=is_own)


def get_move_effective_priority(move: Move, user: Pokemon, battle: DoubleBattle) -> int:
    """Compute Gen 9 VGC effective priority (Grassy Glide, Prankster, Gale Wings, Triage)."""
    prio = int(move.priority)
    ab = (user.ability or "").lower()
    if move.id == "grassyglide" and Field.GRASSY_TERRAIN in battle.fields:
        prio += 1
    if ab == "prankster" and move.category == MoveCategory.STATUS:
        prio += 1
    if ab == "galewings" and move.type == PokemonType.FLYING and user.current_hp_fraction >= 0.999:
        prio += 1
    if ab == "triage" and move.id in {"drainingkiss", "gigadrain", "drainpunch", "hornleech", "leechlife", "oblivionwing", "paraboliccharge", "synthesis", "recover", "roost", "moonlight", "morningsun", "floralhealing", "strengthsap"}:
        prio += 3
    return prio


def is_mon_grounded(mon: Pokemon, battle: Optional[DoubleBattle] = None) -> bool:
    if battle is not None and Field.GRAVITY in battle.fields:
        return True
    if (mon.item or "").lower() == "ironball":
        return True
    t1, t2 = get_defensive_types(mon, battle=battle)
    if PokemonType.FLYING in (t1, t2):
        return False
    if (mon.ability or "").lower() in {"levitate", "eelevate"}:
        return False
    if (mon.item or "").lower() == "airballoon":
        return False
    return True


def is_priority_blocked(
    move: Move,
    user: Pokemon,
    target: Pokemon,
    battle: DoubleBattle,
    *,
    target_side_active: list[Optional[Pokemon]],
) -> bool:
    """Check if Gen 9 VGC priority blockers (Psychic Terrain, Armor Tail, Prankster vs Dark) stop this move."""
    prio = get_move_effective_priority(move, user, battle)
    if prio <= 0:
        return False

    # Prankster status moves targeting Dark-type foes fail in Gen 7-9
    ab = (user.ability or "").lower()
    if ab == "prankster" and move.category == MoveCategory.STATUS:
        t1, t2 = get_defensive_types(target, battle=battle)
        if PokemonType.DARK in (t1, t2):
            return True

    # Psychic Terrain blocks opposing priority targeting grounded mons
    if Field.PSYCHIC_TERRAIN in battle.fields and is_mon_grounded(target, battle):
        return True

    # Armor Tail / Queenly Majesty / Dazzling on either active partner on target's side blocks priority
    for ally in target_side_active:
        if ally is not None and not ally.fainted and (ally.ability or "").lower() in PRIORITY_BLOCKING_ABILITIES:
            return True

    return False


def is_spore_blocked(
    target: Pokemon,
    battle: DoubleBattle,
    *,
    target_assume_tera: bool = False,
) -> bool:
    """Check official Gen 9 immunities to Spore / Powder moves."""
    if target.status is not None:
        return True
    t1, t2 = get_defensive_types(target, battle=battle, assume_tera=target_assume_tera)
    if PokemonType.GRASS in (t1, t2):
        return True
    if (target.item or "").lower() == "safetygoggles":
        return True
    if (target.ability or "").lower() in {"overcoat", "insomnia", "vitalspirit", "sweetveil", "purifyingsalt", "goodasgold"}:
        return True
    if is_mon_grounded(target, battle) and (
        Field.ELECTRIC_TERRAIN in battle.fields or Field.MISTY_TERRAIN in battle.fields
    ):
        return True
    return False


def is_protect_bypassed(attacker: Pokemon, move: Move) -> bool:
    """Check if an attack bypasses Protect/Detect (Urshifu's Unseen Fist, Mega Excadrill's Piercing Drill, Feint)."""
    if move.id in {"feint", "hyperspacefury", "hyperspacehole", "phantomforce", "shadowforce"}:
        return True
    ab = (attacker.ability or "").lower()
    if ab in {"unseenfist", "piercingdrill"} and move.category == MoveCategory.PHYSICAL:
        if move.id not in {"earthquake", "rockslide", "stoneedge"}:
            return True
    return False


def _active_ruin_abilities(battle: DoubleBattle) -> set[str]:
    ruins: set[str] = set()
    for m in list(battle.active_pokemon) + list(battle.opponent_active_pokemon):
        if m is not None and not m.fainted and m.ability:
            ab = m.ability.lower()
            if ab in {"beadsofruin", "swordofruin", "tabletsofruin", "vesselofruin"}:
                ruins.add(ab)
    return ruins


def estimate_vgc_damage_fraction(
    attacker: Pokemon,
    defender: Pokemon,
    move: Move,
    battle: DoubleBattle,
    type_chart: dict[str, dict[str, float]],
    *,
    attacker_tera: bool = False,
    defender_tera: bool = False,
    spread_targets_alive: int = 1,
    attacker_is_own: bool = True,
    target_side_active: Optional[list[Optional[Pokemon]]] = None,
    ignore_crit_penalties: bool = False,
) -> float:
    """Gen 9 Level-50 VGC / Champions damage fraction estimate incorporating official combat modifiers."""
    if move.category == MoveCategory.STATUS:
        return 0.0

    # Priority blockers (Psychic Terrain, Armor Tail, etc.)
    t_side = target_side_active if target_side_active is not None else (
        battle.opponent_active_pokemon if attacker_is_own else battle.active_pokemon
    )
    if is_priority_blocked(move, attacker, defender, battle, target_side_active=t_side):
        return 0.0

    att_tera_type = get_effective_tera_type(attacker, battle)
    is_stellar = (attacker.is_terastallized or attacker_tera) and att_tera_type == PokemonType.STELLAR

    att_ab = (attacker.ability or "").lower()
    def_ab = (defender.ability or "").lower()

    # Pokémon Champions new ability: Dragonize (Normal moves -> Dragon with 1.2x power)
    eff_move_type = move.type
    dragonize_mult = 1.0
    if att_ab == "dragonize" and move.type == PokemonType.NORMAL:
        eff_move_type = PokemonType.DRAGON
        dragonize_mult = 1.2

    eff = compute_type_multiplier(
        eff_move_type,
        defender,
        type_chart,
        battle=battle,
        defender_assume_tera=defender_tera,
        move_id=move.id,
        attacker_is_stellar=is_stellar,
    )
    if eff <= 0.0:
        return 0.0

    mid = move.id
    bp = float(move.base_power or 60)
    if mid in {"waterspout", "eruption"}:
        bp = max(1.0, 150.0 * attacker.current_hp_fraction)
    elif mid == "surgingstrikes":
        bp = 112.5  # 3 hits x 25 BP x 1.5 guaranteed crit
    elif mid == "wickedblow":
        bp = 112.5  # 75 BP x 1.5 guaranteed crit
    elif mid == "fakeout":
        if not attacker.first_turn:
            return 0.0
        bp = 40.0
    elif mid == "terastarstorm" and is_stellar:
        bp = 120.0
    elif mid == "facade" and attacker.status is not None:
        bp = 140.0
    if bp <= 0.0:
        return 0.0

    if att_ab == "technician" and bp <= 60.0 and mid not in {"surgingstrikes", "wickedblow"}:
        bp *= 1.5
    if att_ab == "sharpness" and mid in SLICING_MOVES:
        bp *= 1.5
    if att_ab == "sheerforce" and (
        mid in FLINCH_SECONDARY_PROBS
        or mid in STATUS_SECONDARY_PROBS
        or bool(getattr(move, "secondary", None))
    ):
        bp *= 1.3

    is_crit_like = bool(ignore_crit_penalties or mid in GUARANTEED_CRIT_MOVES)
    atk_min_stage = 0 if is_crit_like else -6
    def_max_stage = 0 if is_crit_like else 6
    bfmt = getattr(battle, "format", None)

    # Special attack-stat overrides (Foul Play uses defender's Atk; Body Press uses attacker's Def)
    if mid == "foulplay":
        atk = get_effective_stat(defender, "atk", apply_boosts=True, battle_format=bfmt, boost_clamp_min=atk_min_stage)
        dfn = get_effective_stat(defender, "def", apply_boosts=True, battle_format=bfmt, boost_clamp_max=def_max_stage)
    elif mid == "bodypress":
        atk = get_effective_stat(attacker, "def", apply_boosts=True, battle_format=bfmt, boost_clamp_min=atk_min_stage)
        dfn = get_effective_stat(defender, "def", apply_boosts=True, battle_format=bfmt, boost_clamp_max=def_max_stage)
    elif move.category == MoveCategory.PHYSICAL:
        atk = get_effective_stat(attacker, "atk", apply_boosts=True, battle_format=bfmt, boost_clamp_min=atk_min_stage)
        dfn = get_effective_stat(defender, "def", apply_boosts=True, battle_format=bfmt, boost_clamp_max=def_max_stage)
    else:
        atk = get_effective_stat(attacker, "spa", apply_boosts=True, battle_format=bfmt, boost_clamp_min=atk_min_stage)
        dfn = get_effective_stat(defender, "spd", apply_boosts=True, battle_format=bfmt, boost_clamp_max=def_max_stage)

    # Ruin quartet aura modifiers (apply to everyone except holder of that Ruin ability)
    ruins = _active_ruin_abilities(battle)
    if "beadsofruin" in ruins and move.category == MoveCategory.SPECIAL and def_ab != "beadsofruin":
        dfn *= 0.75
    if "swordofruin" in ruins and move.category == MoveCategory.PHYSICAL and def_ab != "swordofruin":
        dfn *= 0.75
    if "tabletsofruin" in ruins and move.category == MoveCategory.PHYSICAL and att_ab != "tabletsofruin":
        atk *= 0.75
    if "vesselofruin" in ruins and move.category == MoveCategory.SPECIAL and att_ab != "vesselofruin":
        atk *= 0.75

    # Signature Gen 9 + Pokémon Champions offensive/defensive abilities & weather stat boosts
    wkeys = set(battle.weather.keys())
    fkeys = set(battle.fields.keys())
    att_effects = getattr(attacker, "effects", None) or {}
    def_effects = getattr(defender, "effects", None) or {}
    if att_ab == "hadronengine" and move.category == MoveCategory.SPECIAL and Field.ELECTRIC_TERRAIN in fkeys:
        atk *= 1.333
    if att_ab == "orichalcumpulse" and move.category == MoveCategory.PHYSICAL and (Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys):
        atk *= 1.333
    if att_ab == "firemane" and eff_move_type == PokemonType.FIRE:
        atk *= 1.5
    if att_ab in {"hugepower", "purepower"} and move.category == MoveCategory.PHYSICAL:
        atk *= 2.0
    if att_ab == "guts" and move.category == MoveCategory.PHYSICAL and attacker.status is not None:
        atk *= 1.5

    if move.category == MoveCategory.PHYSICAL:
        if Effect.PROTOSYNTHESISATK in att_effects or Effect.QUARKDRIVEATK in att_effects:
            atk *= 1.3
        if Effect.PROTOSYNTHESISDEF in def_effects or Effect.QUARKDRIVEDEF in def_effects:
            dfn *= 1.3
    else:
        if Effect.PROTOSYNTHESISSPA in att_effects or Effect.QUARKDRIVESPA in att_effects:
            atk *= 1.3
        if Effect.PROTOSYNTHESISSPD in def_effects or Effect.QUARKDRIVESPD in def_effects:
            dfn *= 1.3

    # Sandstorm Rock SpD 1.5x & Snow Ice Def 1.5x
    def_t1, def_t2 = get_defensive_types(defender, battle=battle, assume_tera=defender_tera)
    if move.category == MoveCategory.SPECIAL and Weather.SANDSTORM in wkeys and PokemonType.ROCK in (def_t1, def_t2):
        dfn *= 1.5
    if move.category == MoveCategory.PHYSICAL and Weather.SNOWSCAPE in wkeys and PokemonType.ICE in (def_t1, def_t2):
        dfn *= 1.5

    # Items affecting Attack / Defense / Damage
    att_item = (attacker.item or "").lower()
    def_item = (defender.item or "").lower()
    if att_item == "choicespecs" and move.category == MoveCategory.SPECIAL:
        atk *= 1.5
    elif att_item == "choiceband" and move.category == MoveCategory.PHYSICAL:
        atk *= 1.5
    if def_item == "assaultvest" and move.category == MoveCategory.SPECIAL:
        dfn *= 1.5

    def_max_hp = get_effective_stat(defender, "hp", apply_boosts=False, battle_format=bfmt)

    # Official Level-50 damage formula (average 0.925 roll)
    raw_dmg = (((22.0 * bp * (atk / max(dfn, 1.0))) / 50.0) + 2.0) * 0.925

    stab = compute_stab_multiplier(attacker, eff_move_type, battle=battle, assume_tera=attacker_tera)

    # Spread modifier (0.75x when 2+ targets alive; Tera Starstorm Stellar is also spread)
    is_spread_move = (move.target in SPREAD_TARGETS) or (mid == "terastarstorm" and is_stellar)
    spread = 0.75 if (spread_targets_alive >= 2 and is_spread_move) else 1.0

    # Weather modifiers (Pokémon Champions Mega Sol treats attacker's moves as if Sun is active)
    weather_mult = 1.0
    sun_effective = (Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys or att_ab == "megasol")
    rain_effective = (Weather.RAINDANCE in wkeys or Weather.PRIMORDIALSEA in wkeys) and att_ab != "megasol"
    if eff_move_type == PokemonType.FIRE:
        if sun_effective:
            weather_mult = 1.5
        elif rain_effective:
            weather_mult = 0.5
    elif eff_move_type == PokemonType.WATER:
        if rain_effective:
            weather_mult = 1.5
        elif sun_effective:
            weather_mult = 0.5

    # Terrain modifiers (for grounded attackers/defenders)
    terrain_mult = 1.0
    if is_mon_grounded(attacker, battle):
        if eff_move_type == PokemonType.ELECTRIC and Field.ELECTRIC_TERRAIN in fkeys:
            terrain_mult = 1.3
        elif eff_move_type == PokemonType.GRASS and Field.GRASSY_TERRAIN in fkeys:
            terrain_mult = 1.3
        elif eff_move_type == PokemonType.PSYCHIC and Field.PSYCHIC_TERRAIN in fkeys:
            terrain_mult = 1.3
    if is_mon_grounded(defender, battle) and eff_move_type == PokemonType.DRAGON and Field.MISTY_TERRAIN in fkeys:
        terrain_mult *= 0.5

    # Burn physical halving (ignores Facade / Guts)
    burn_mult = 0.5 if (
        attacker.status == Status.BRN
        and move.category == MoveCategory.PHYSICAL
        and mid != "facade"
        and att_ab != "guts"
    ) else 1.0

    # Screens (2v2 doubles screen multiplier is ~2/3 = 0.667, ignored by crits)
    screen_mult = 1.0
    if not is_crit_like:
        def_sc = battle.opponent_side_conditions if attacker_is_own else battle.side_conditions
        if move.category == MoveCategory.PHYSICAL and (
            SideCondition.REFLECT in def_sc or SideCondition.AURORA_VEIL in def_sc
        ):
            screen_mult = 0.667
        elif move.category == MoveCategory.SPECIAL and (
            SideCondition.LIGHT_SCREEN in def_sc or SideCondition.AURORA_VEIL in def_sc
        ):
            screen_mult = 0.667

    # Life Orb, Type Boost items, Electro Drift / Collision Course super-effective bonus, Tera Shell, Champions Aura Guard
    item_mult = 1.0
    if att_item == "lifeorb":
        item_mult = 1.3
    elif att_item in TYPE_BOOST_ITEMS and eff_move_type == TYPE_BOOST_ITEMS[att_item]:
        item_mult = 1.2

    sig_mult = 1.333 if (mid in {"electrodrift", "collisioncourse"} and eff >= 2.0) else 1.0
    tera_shell_mult = 0.5 if (def_ab == "terashell" and defender.current_hp_fraction >= 0.999) else 1.0
    is_contact = move.category == MoveCategory.PHYSICAL and mid not in {"earthquake", "rockslide", "stoneedge", "bulldoze", "scaleshot", "iciclespear", "precipiceblades", "glaciallance"}
    aura_guard_mult = 0.5 if (def_ab == "auraguard" and is_contact) else 1.0
    multiscale_mult = 0.5 if (def_ab in {"multiscale", "shadowshield"} and defender.current_hp_fraction >= 0.999) else 1.0

    final_dmg = (
        raw_dmg
        * stab
        * eff
        * spread
        * weather_mult
        * terrain_mult
        * burn_mult
        * screen_mult
        * item_mult
        * sig_mult
        * dragonize_mult
        * tera_shell_mult
        * aura_guard_mult
        * multiscale_mult
    )
    frac = float(np.clip(final_dmg / max(def_max_hp, 1.0), 0.0, 1.5))

    # Focus Sash prevents OHKO from full HP on non-multi-hit moves
    if def_item == "focussash" and defender.current_hp_fraction >= 0.999 and mid not in MULTI_HIT_MOVES:
        frac = min(frac, 0.99)

    return frac
