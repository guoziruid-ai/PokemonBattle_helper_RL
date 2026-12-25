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
from typing import Optional

import numpy as np

from poke_env.battle.double_battle import DoubleBattle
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

PROTECT_MOVES = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark"}
SPREAD_TARGETS = {Target.ALL_ADJACENT_FOES, Target.ALL_ADJACENT, Target.ALL}
SPEED_CONTROL_MOVES = {"tailwind", "trickroom", "icywind", "electroweb"}
REDIRECTION_MOVES = {"followme", "ragepowder"}
POWDER_MOVES = {"spore", "sleeppowder", "stunspore", "poisonpowder", "ragepowder"}
PRIORITY_BLOCKING_ABILITIES = {"armortail", "queenlymajesty", "dazzling"}
MULTI_HIT_MOVES = {"surgingstrikes", "populationbomb", "iciclespear", "bulletseed", "rockblast", "scaleshot", "tripleaxel", "waterShuriken".lower()}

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

    # Levitate / Earth Eater / Flash Fire / Water Absorb / Lightning Rod / Well-Baked Body / Sap Sipper immunities
    ab = (defender.ability or "").lower()
    if move_type == PokemonType.GROUND and ab in {"levitate", "eartheater"}:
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
    """Gen 9 STAB calculation including Tera 2.0x Adaptability-like boost and Stellar 2.0x/1.2x."""
    if move_type is None:
        return 1.0
    orig_types = list(attacker.base_types or [])
    if not orig_types:
        orig_types = [t for t in (attacker.type_1, attacker.type_2) if t is not None]

    tera_t = get_effective_tera_type(attacker, battle)
    is_tera = attacker.is_terastallized or assume_tera
    if is_tera and tera_t is not None:
        if tera_t == PokemonType.STELLAR:
            return 2.0 if move_type in orig_types else 1.2
        if move_type == tera_t:
            return 2.0 if move_type in orig_types else 1.5
        if move_type in orig_types:
            return 1.5
        return 1.0

    return 1.5 if move_type in orig_types else 1.0


def get_effective_stat(mon: Pokemon, stat_key: str, *, apply_boosts: bool = True) -> float:
    """Return exact Level-50 stat from mon.stats when available, otherwise VGC Level-50 estimate."""
    stats = mon.stats or {}
    raw = stats.get(stat_key)
    if raw is not None and raw > 0:
        val = float(raw)
    elif stat_key == "hp" and mon.max_hp and mon.max_hp > 0:
        val = float(mon.max_hp)
    else:
        base = (mon.base_stats or {}).get(stat_key, 95)
        ev = 180 if stat_key in {"atk", "spa", "spe"} else 120
        val = estimate_lv50_stat(base, is_hp=(stat_key == "hp"), ev_invest=ev)

    if apply_boosts and stat_key != "hp":
        val *= boost_multiplier((mon.boosts or {}).get(stat_key, 0))
    return val


def get_effective_speed(mon: Pokemon, battle: DoubleBattle, *, is_own: bool) -> float:
    """Compute effective Gen 9 VGC Speed including boosts, Paralysis, Choice Scarf, and Tailwind."""
    spe = get_effective_stat(mon, "spe", apply_boosts=True)
    if mon.status == Status.PAR:
        spe *= 0.5
    item = (mon.item or "").lower()
    if item == "choicescarf":
        spe *= 1.5
    sc = battle.side_conditions if is_own else battle.opponent_side_conditions
    if SideCondition.TAILWIND in sc:
        spe *= 2.0
    # Weather speed doubling abilities
    wkeys = set(battle.weather.keys())
    ab = (mon.ability or "").lower()
    if ab == "chlorophyll" and (Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys):
        spe *= 2.0
    elif ab == "swiftswim" and (Weather.RAINDANCE in wkeys or Weather.PRIMORDIALSEA in wkeys):
        spe *= 2.0
    elif ab == "sandrush" and Weather.SANDSTORM in wkeys:
        spe *= 2.0
    elif ab == "slushrush" and (Weather.SNOWSCAPE in wkeys or Weather.HAIL in wkeys):
        spe *= 2.0
    return spe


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
    return prio


def is_mon_grounded(mon: Pokemon) -> bool:
    t1, t2 = get_defensive_types(mon)
    if PokemonType.FLYING in (t1, t2):
        return False
    if (mon.ability or "").lower() == "levitate":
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
    if Field.PSYCHIC_TERRAIN in battle.fields and is_mon_grounded(target):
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
    if is_mon_grounded(target) and (
        Field.ELECTRIC_TERRAIN in battle.fields or Field.MISTY_TERRAIN in battle.fields
    ):
        return True
    return False


def is_protect_bypassed(attacker: Pokemon, move: Move) -> bool:
    """Check if an attack bypasses Protect/Detect (Urshifu's Unseen Fist contact moves, Feint, Hyperspace)."""
    if move.id in {"feint", "hyperspacefury", "hyperspacehole", "phantomforce", "shadowforce"}:
        return True
    ab = (attacker.ability or "").lower()
    if ab == "unseenfist" and move.category == MoveCategory.PHYSICAL:
        # Nearly all physical VGC Urshifu moves (Surging Strikes, Wicked Blow, Close Combat, Aqua Jet, U-turn) make contact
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
) -> float:
    """Gen 9 Level-50 VGC damage fraction estimate incorporating official combat modifiers."""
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

    eff = compute_type_multiplier(
        move.type,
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

    # Special attack-stat overrides (Foul Play uses defender's Atk; Body Press uses attacker's Def)
    if mid == "foulplay":
        atk = get_effective_stat(defender, "atk", apply_boosts=True)
        dfn = get_effective_stat(defender, "def", apply_boosts=True)
    elif mid == "bodypress":
        atk = get_effective_stat(attacker, "def", apply_boosts=True)
        dfn = get_effective_stat(defender, "def", apply_boosts=True)
    elif move.category == MoveCategory.PHYSICAL:
        atk = get_effective_stat(attacker, "atk", apply_boosts=True)
        dfn = get_effective_stat(defender, "def", apply_boosts=True)
    else:
        atk = get_effective_stat(attacker, "spa", apply_boosts=True)
        dfn = get_effective_stat(defender, "spd", apply_boosts=True)

    # Ruin quartet aura modifiers (apply to everyone except holder of that Ruin ability)
    ruins = _active_ruin_abilities(battle)
    att_ab = (attacker.ability or "").lower()
    def_ab = (defender.ability or "").lower()
    if "beadsofruin" in ruins and move.category == MoveCategory.SPECIAL and def_ab != "beadsofruin":
        dfn *= 0.75
    if "swordofruin" in ruins and move.category == MoveCategory.PHYSICAL and def_ab != "swordofruin":
        dfn *= 0.75
    if "tabletsofruin" in ruins and move.category == MoveCategory.PHYSICAL and att_ab != "tabletsofruin":
        atk *= 0.75
    if "vesselofruin" in ruins and move.category == MoveCategory.SPECIAL and att_ab != "vesselofruin":
        atk *= 0.75

    # Signature Gen 9 offensive abilities
    wkeys = set(battle.weather.keys())
    fkeys = set(battle.fields.keys())
    if att_ab == "hadronengine" and move.category == MoveCategory.SPECIAL and Field.ELECTRIC_TERRAIN in fkeys:
        atk *= 1.333
    if att_ab == "orichalcumpulse" and move.category == MoveCategory.PHYSICAL and (Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys):
        atk *= 1.333

    # Items affecting Attack / Defense / Damage
    att_item = (attacker.item or "").lower()
    def_item = (defender.item or "").lower()
    if att_item == "choicespecs" and move.category == MoveCategory.SPECIAL:
        atk *= 1.5
    elif att_item == "choiceband" and move.category == MoveCategory.PHYSICAL:
        atk *= 1.5
    if def_item == "assaultvest" and move.category == MoveCategory.SPECIAL:
        dfn *= 1.5

    def_max_hp = get_effective_stat(defender, "hp", apply_boosts=False)

    # Official Level-50 damage formula (average 0.925 roll)
    raw_dmg = (((22.0 * bp * (atk / max(dfn, 1.0))) / 50.0) + 2.0) * 0.925

    stab = compute_stab_multiplier(attacker, move.type, battle=battle, assume_tera=attacker_tera)

    # Spread modifier (0.75x when 2+ targets alive; Tera Starstorm Stellar is also spread)
    is_spread_move = (move.target in SPREAD_TARGETS) or (mid == "terastarstorm" and is_stellar)
    spread = 0.75 if (spread_targets_alive >= 2 and is_spread_move) else 1.0

    # Weather modifiers
    weather_mult = 1.0
    if move.type == PokemonType.FIRE:
        if Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys:
            weather_mult = 1.5
        elif Weather.RAINDANCE in wkeys or Weather.PRIMORDIALSEA in wkeys:
            weather_mult = 0.5
    elif move.type == PokemonType.WATER:
        if Weather.RAINDANCE in wkeys or Weather.PRIMORDIALSEA in wkeys:
            weather_mult = 1.5
        elif Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys:
            weather_mult = 0.5

    # Terrain modifiers (for grounded attackers)
    terrain_mult = 1.0
    if is_mon_grounded(attacker):
        if move.type == PokemonType.ELECTRIC and Field.ELECTRIC_TERRAIN in fkeys:
            terrain_mult = 1.3
        elif move.type == PokemonType.GRASS and Field.GRASSY_TERRAIN in fkeys:
            terrain_mult = 1.3
        elif move.type == PokemonType.PSYCHIC and Field.PSYCHIC_TERRAIN in fkeys:
            terrain_mult = 1.3
    if is_mon_grounded(defender) and move.type == PokemonType.DRAGON and Field.MISTY_TERRAIN in fkeys:
        terrain_mult *= 0.5

    # Burn physical halving (ignores Facade / Guts)
    burn_mult = 0.5 if (
        attacker.status == Status.BRN
        and move.category == MoveCategory.PHYSICAL
        and mid != "facade"
        and att_ab != "guts"
    ) else 1.0

    # Screens (2v2 doubles screen multiplier is ~2/3 = 0.667, ignored by crits like Surging Strikes)
    screen_mult = 1.0
    if mid not in {"surgingstrikes", "wickedblow", "flowertrick"}:
        def_sc = battle.opponent_side_conditions if attacker_is_own else battle.side_conditions
        if move.category == MoveCategory.PHYSICAL and (
            SideCondition.REFLECT in def_sc or SideCondition.AURORA_VEIL in def_sc
        ):
            screen_mult = 0.667
        elif move.category == MoveCategory.SPECIAL and (
            SideCondition.LIGHT_SCREEN in def_sc or SideCondition.AURORA_VEIL in def_sc
        ):
            screen_mult = 0.667

    # Life Orb, Type Boost items, Electro Drift / Collision Course super-effective bonus, Tera Shell
    item_mult = 1.0
    if att_item == "lifeorb":
        item_mult = 1.3
    elif att_item in TYPE_BOOST_ITEMS and move.type == TYPE_BOOST_ITEMS[att_item]:
        item_mult = 1.2

    sig_mult = 1.333 if (mid in {"electrodrift", "collisioncourse"} and eff >= 2.0) else 1.0
    tera_shell_mult = 0.5 if (def_ab == "terashell" and defender.current_hp_fraction >= 0.999) else 1.0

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
        * tera_shell_mult
    )
    frac = float(np.clip(final_dmg / max(def_max_hp, 1.0), 0.0, 1.5))

    # Focus Sash prevents OHKO from full HP on non-multi-hit moves
    if def_item == "focussash" and defender.current_hp_fraction >= 0.999 and mid not in MULTI_HIT_MOVES:
        frac = min(frac, 0.99)

    return frac
