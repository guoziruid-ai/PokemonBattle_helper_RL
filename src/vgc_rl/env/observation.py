"""Structured entity-centric state encoder for Gen 9 VGC Doubles battles."""

from __future__ import annotations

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
from poke_env.battle.weather import Weather
from poke_env.data import GenData

from vgc_rl.vgc_mechanics import (
    VGC_BROUGHT_TEAM_SIZE,
    compute_type_multiplier,
    get_defensive_types,
    get_effective_tera_type,
    normalize_accuracy,
)

# 18 standard Pokemon types (excluding THREE_QUESTION_MARKS and STELLAR handled separately)
STANDARD_TYPES: list[PokemonType] = [
    PokemonType.BUG,
    PokemonType.DARK,
    PokemonType.DRAGON,
    PokemonType.ELECTRIC,
    PokemonType.FAIRY,
    PokemonType.FIGHTING,
    PokemonType.FIRE,
    PokemonType.FLYING,
    PokemonType.GHOST,
    PokemonType.GRASS,
    PokemonType.GROUND,
    PokemonType.ICE,
    PokemonType.NORMAL,
    PokemonType.POISON,
    PokemonType.PSYCHIC,
    PokemonType.ROCK,
    PokemonType.STEEL,
    PokemonType.WATER,
]
TYPE_TO_IDX: dict[PokemonType, int] = {t: i for i, t in enumerate(STANDARD_TYPES)}
NUM_TYPES = len(STANDARD_TYPES)  # 18

STATUS_LIST: list[Status] = [
    Status.BRN,
    Status.FRZ,
    Status.PAR,
    Status.PSN,
    Status.SLP,
    Status.TOX,
]
STATUS_TO_IDX: dict[Status, int] = {s: i for i, s in enumerate(STATUS_LIST)}

BOOST_KEYS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")

GLOBAL_DIM = 32
MOVE_DIM = 9
MON_BASE_DIM = 46  # 10 status/pos + 6 stats + 7 boosts + 18 types + 5 tera/misc
# Total per-Pokemon entity dim: 46 + 4 * 9 = 82
MON_DIM = MON_BASE_DIM + 4 * MOVE_DIM  # 82
NUM_SLOTS_PER_SIDE = 6
OBS_DIM = GLOBAL_DIM + 2 * NUM_SLOTS_PER_SIDE * MON_DIM  # 32 + 12 * 82 = 1016


def _encode_move(
    move: Optional[Move],
    opp_active: list[Optional[Pokemon]],
    type_chart: dict[str, dict[str, float]],
    battle: DoubleBattle,
    attacker: Optional[Pokemon] = None,
) -> np.ndarray:
    vec = np.zeros(MOVE_DIM, dtype=np.float32)
    if move is None:
        return vec
    vec[0] = 1.0  # present
    vec[1] = min(float(move.base_power or 0), 200.0) / 200.0
    vec[2] = normalize_accuracy(move.accuracy)
    vec[3] = 1.0 if move.category == MoveCategory.PHYSICAL else 0.0
    vec[4] = 1.0 if move.category == MoveCategory.SPECIAL else 0.0
    vec[5] = 1.0 if move.category == MoveCategory.STATUS else 0.0
    vec[6] = float(np.clip(move.priority, -6, 6)) / 6.0

    # Real-time Gen 9 type effectiveness against both opposing active slots (handles Stellar Tera & immunities)
    if move.category != MoveCategory.STATUS:
        is_stellar = bool(
            attacker is not None
            and attacker.is_terastallized
            and get_effective_tera_type(attacker, battle) == PokemonType.STELLAR
        )
        m0 = compute_type_multiplier(
            move.type, opp_active[0], type_chart, battle=battle, move_id=move.id, attacker_is_stellar=is_stellar
        )
        m1 = compute_type_multiplier(
            move.type, opp_active[1], type_chart, battle=battle, move_id=move.id, attacker_is_stellar=is_stellar
        )
        vec[7] = float(np.clip(m0, 0.0, 4.0)) / 4.0
        vec[8] = float(np.clip(m1, 0.0, 4.0)) / 4.0
    else:
        # For status moves, flag utility moves like protect/tailwind/trickroom/redirection
        mid = move.id
        vec[7] = 1.0 if mid in {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "burningbulwark"} else 0.0
        vec[8] = 1.0 if mid in {"tailwind", "trickroom", "followme", "ragepowder", "helpinghand", "spore"} else 0.0
    return vec


class VGCStateEncoder:
    """Encodes a poke-env DoubleBattle into a fixed-size float32 observation vector.

    Layout: ``[global(32), my_team(6 x 82), opp_team(6 x 82)]`` -> total ``1016`` floats.
    The policy network reshapes this cleanly into 13 entity tokens (1 global + 12 Pokemon).
    """

    def __init__(self, gen: int = 9) -> None:
        self.gen = gen
        self.type_chart = GenData.from_gen(gen).type_chart

    @property
    def obs_dim(self) -> int:
        return OBS_DIM

    def _encode_global(self, battle: DoubleBattle) -> np.ndarray:
        g = np.zeros(GLOBAL_DIM, dtype=np.float32)
        selected_count = sum(1 for p in battle.team.values() if p.selected_in_teampreview)

        g[0] = 1.0 if battle.teampreview else 0.0
        g[1] = 1.0 if (battle.teampreview and selected_count >= 2) else 0.0
        g[2] = min(float(battle.turn), 30.0) / 30.0
        g[3] = 1.0 if battle.force_switch[0] else 0.0
        g[4] = 1.0 if battle.force_switch[1] else 0.0
        g[5] = 1.0 if battle.trapped[0] else 0.0
        g[6] = 1.0 if battle.trapped[1] else 0.0
        g[7] = 1.0 if battle.can_tera[0] else 0.0
        g[8] = 1.0 if battle.can_tera[1] else 0.0
        g[9] = 1.0 if battle.used_tera else 0.0
        g[10] = 1.0 if battle.opponent_used_tera else 0.0

        # Weather (4)
        weather_keys = set(battle.weather.keys())
        g[11] = 1.0 if (Weather.SUNNYDAY in weather_keys or Weather.DESOLATELAND in weather_keys) else 0.0
        g[12] = 1.0 if (Weather.RAINDANCE in weather_keys or Weather.PRIMORDIALSEA in weather_keys) else 0.0
        g[13] = 1.0 if Weather.SANDSTORM in weather_keys else 0.0
        g[14] = 1.0 if (Weather.SNOWSCAPE in weather_keys or Weather.HAIL in weather_keys) else 0.0

        # Fields / Terrains / Speed control (6)
        fields = set(battle.fields.keys())
        g[15] = 1.0 if Field.ELECTRIC_TERRAIN in fields else 0.0
        g[16] = 1.0 if Field.GRASSY_TERRAIN in fields else 0.0
        g[17] = 1.0 if Field.PSYCHIC_TERRAIN in fields else 0.0
        g[18] = 1.0 if Field.MISTY_TERRAIN in fields else 0.0
        g[19] = 1.0 if Field.TRICK_ROOM in fields else 0.0
        g[20] = 1.0 if Field.GRAVITY in fields else 0.0

        # Own side conditions (5)
        sc = battle.side_conditions
        g[21] = 1.0 if SideCondition.TAILWIND in sc else 0.0
        g[22] = 1.0 if SideCondition.REFLECT in sc else 0.0
        g[23] = 1.0 if SideCondition.LIGHT_SCREEN in sc else 0.0
        g[24] = 1.0 if SideCondition.AURORA_VEIL in sc else 0.0
        g[25] = 1.0 if SideCondition.STEALTH_ROCK in sc else 0.0

        # Opponent side conditions (5)
        osc = battle.opponent_side_conditions
        g[26] = 1.0 if SideCondition.TAILWIND in osc else 0.0
        g[27] = 1.0 if SideCondition.REFLECT in osc else 0.0
        g[28] = 1.0 if SideCondition.LIGHT_SCREEN in osc else 0.0
        g[29] = 1.0 if SideCondition.AURORA_VEIL in osc else 0.0
        g[30] = 1.0 if SideCondition.STEALTH_ROCK in osc else 0.0

        # Alive ratio difference summary (strictly VGC 4 brought Pokemon per side)
        if battle.teampreview:
            g[31] = 0.0
        else:
            brought_own = [p for p in battle.team.values() if p.selected_in_teampreview]
            if len(brought_own) < VGC_BROUGHT_TEAM_SIZE:
                brought_own = list(battle.team.values())[:VGC_BROUGHT_TEAM_SIZE]
            my_alive = sum(1 for p in brought_own[:VGC_BROUGHT_TEAM_SIZE] if not p.fainted)
            opp_known_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)
            g[31] = (my_alive - max(0, VGC_BROUGHT_TEAM_SIZE - opp_known_fainted)) / float(VGC_BROUGHT_TEAM_SIZE)
        return g

    def _encode_pokemon(
        self,
        mon: Optional[Pokemon],
        battle: DoubleBattle,
        *,
        is_own: bool,
        active_pair: list[Optional[Pokemon]],
        opp_active_pair: list[Optional[Pokemon]],
    ) -> np.ndarray:
        vec = np.zeros(MON_DIM, dtype=np.float32)
        if mon is None:
            return vec

        # Position / status flags (10) — match via base_species to stay stable across forme changes
        vec[0] = 1.0  # slot occupied
        vec[1] = 1.0 if is_own else 0.0
        vec[2] = 1.0 if (active_pair[0] is not None and active_pair[0].base_species == mon.base_species) else 0.0
        vec[3] = 1.0 if (active_pair[1] is not None and active_pair[1].base_species == mon.base_species) else 0.0
        vec[4] = 1.0 if mon.fainted else 0.0
        vec[5] = 1.0 if mon.selected_in_teampreview else 0.0
        vec[6] = float(np.clip(mon.current_hp_fraction, 0.0, 1.0)) if not mon.fainted else 0.0
        vec[7] = 1.0 if mon.revealed else 0.0
        vec[8] = min(float(mon.protect_counter), 3.0) / 3.0
        vec[9] = 1.0 if mon.must_recharge else 0.0

        # Base stats (6)
        base_stats = mon.base_stats or {}
        for i, key in enumerate(STAT_KEYS):
            vec[10 + i] = min(float(base_stats.get(key, 80)), 255.0) / 255.0

        # Stat boosts (7)
        boosts = mon.boosts or {}
        for i, key in enumerate(BOOST_KEYS):
            vec[16 + i] = float(np.clip(boosts.get(key, 0), -6, 6)) / 6.0

        # Active defensive types (18 multi-hot: preserves base types under Stellar Tera!)
        dt1, dt2 = get_defensive_types(mon, battle=battle)
        if dt1 is not None and dt1 in TYPE_TO_IDX:
            vec[23 + TYPE_TO_IDX[dt1]] = 1.0
        if dt2 is not None and dt2 in TYPE_TO_IDX:
            vec[23 + TYPE_TO_IDX[dt2]] = 1.0

        # Tera & status summary (5) -> indices 41..45 (resolves own pre-Tera type from request!)
        tera_t = get_effective_tera_type(mon, battle)
        vec[41] = 1.0 if mon.is_terastallized else 0.0
        vec[42] = 1.0 if tera_t == PokemonType.STELLAR else (
            (TYPE_TO_IDX[tera_t] + 1) / float(NUM_TYPES + 1)
            if tera_t in TYPE_TO_IDX
            else 0.0
        )
        vec[43] = 1.0 if (mon.status is not None and mon.status != Status.FNT) else 0.0
        vec[44] = (
            (STATUS_TO_IDX[mon.status] + 1) / float(len(STATUS_LIST))
            if mon.status in STATUS_TO_IDX
            else 0.0
        )
        vec[45] = 1.0 if (mon.item is not None and mon.item != "unknown_item") else 0.0

        # Up to 4 moves (4 x 9 = 36) -> indices 46..81
        moves = list(mon.moves.values())[:4]
        target_pair = opp_active_pair if is_own else active_pair
        for m_idx in range(4):
            mv = moves[m_idx] if m_idx < len(moves) else None
            start = MON_BASE_DIM + m_idx * MOVE_DIM
            vec[start : start + MOVE_DIM] = _encode_move(
                mv, target_pair, self.type_chart, battle, attacker=mon
            )

        return vec

    def _collect_opponent_roster(self, battle: DoubleBattle) -> list[Pokemon]:
        """Combine live revealed opponent Pokemon with unrevealed teampreview roster."""
        by_species: dict[str, Pokemon] = {}
        # Start with teampreview roster (contains all 6 in VGC, including OTS metadata)
        for mon in battle.teampreview_opponent_team:
            by_species[mon.base_species] = mon
        # Override with live battle Pokemon objects (updated HP, boosts, tera, revealed moves)
        for mon in battle.opponent_team.values():
            by_species[mon.base_species] = mon
        return list(by_species.values())[:NUM_SLOTS_PER_SIDE]

    def encode(self, battle: DoubleBattle) -> np.ndarray:
        out = np.zeros(OBS_DIM, dtype=np.float32)
        out[:GLOBAL_DIM] = self._encode_global(battle)

        my_active = list(battle.active_pokemon)
        opp_active = list(battle.opponent_active_pokemon)

        my_team = list(battle.team.values())[:NUM_SLOTS_PER_SIDE]
        opp_team = self._collect_opponent_roster(battle)

        offset = GLOBAL_DIM
        for i in range(NUM_SLOTS_PER_SIDE):
            mon = my_team[i] if i < len(my_team) else None
            out[offset : offset + MON_DIM] = self._encode_pokemon(
                mon, battle, is_own=True, active_pair=my_active, opp_active_pair=opp_active
            )
            offset += MON_DIM

        for i in range(NUM_SLOTS_PER_SIDE):
            mon = opp_team[i] if i < len(opp_team) else None
            out[offset : offset + MON_DIM] = self._encode_pokemon(
                mon, battle, is_own=False, active_pair=opp_active, opp_active_pair=my_active
            )
            offset += MON_DIM

        return out
