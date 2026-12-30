"""Structured entity-centric, belief- & RNG-aware state encoder for Gen 9 VGC Doubles."""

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

from vgc_rl.env.belief import BattleBeliefSnapshot, PokemonBelief, VGCBeliefTracker
from vgc_rl.vgc_mechanics import (
    FLINCH_SECONDARY_PROBS,
    STATUS_SECONDARY_PROBS,
    VGC_BROUGHT_TEAM_SIZE,
    compute_outspeed_probability,
    compute_type_multiplier,
    get_defensive_types,
    get_effective_tera_type,
    get_format_brought_size,
    get_move_crit_prob,
    get_protect_success_prob,
    get_revealed_opponent_mons,
    get_speed_ev_bounds,
    has_team_mega_evolved,
    is_champions_format,
    is_opponent_mon_revealed,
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

# v2 Belief- & RNG-aware observation layout:
# - Global: 32 core + 7 field timers + 9 imperfect-info / tempo summaries = 48
# - Move: 9 core + 1 RNG volatility indicator = 10
# - Mon base: 46 core + 12 belief / speed-range / RNG-protect / CTS-threat features = 58
# - Mon total: 58 + 4 * 10 = 98
# - Total OBS_DIM = 48 + 12 * 98 = 1224
GLOBAL_DIM = 48
MOVE_DIM = 10
MON_BASE_DIM = 58
MON_DIM = MON_BASE_DIM + 4 * MOVE_DIM  # 98
NUM_SLOTS_PER_SIDE = 6
OBS_DIM = GLOBAL_DIM + 2 * NUM_SLOTS_PER_SIDE * MON_DIM  # 1224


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
    acc = normalize_accuracy(move.accuracy)
    vec[0] = 1.0  # present
    vec[1] = min(float(move.base_power or 0), 200.0) / 200.0
    vec[2] = acc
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

    # RNG variance / secondary-effect volatility index in [0, 1]
    flinch_p = FLINCH_SECONDARY_PROBS.get(move.id, 0.0)
    _, status_p = STATUS_SECONDARY_PROBS.get(move.id, ("", 0.0))
    crit_p = get_move_crit_prob(move)
    miss_risk = max(0.0, 1.0 - acc) * 2.2
    crit_var = 0.25 if (0.10 < crit_p < 0.99) else 0.0
    vec[9] = float(np.clip(miss_risk + flinch_p + status_p + crit_var, 0.0, 1.0))
    return vec


class VGCStateEncoder:
    """Encodes a poke-env DoubleBattle into a belief- & RNG-aware float32 observation vector.

    Layout: ``[global(48), my_team(6 x 98), opp_team(6 x 98)]`` -> total ``1224`` floats.
    Supports CTS observability dropout (``mask_unrevealed_opp=True``) during training so the
    policy generalizes cleanly across both Open Team Sheet (OTS) and Closed Team Sheet (CTS).
    """

    def __init__(
        self,
        gen: int = 9,
        belief_tracker: Optional[VGCBeliefTracker] = None,
    ) -> None:
        self.gen = gen
        self.type_chart = GenData.from_gen(gen).type_chart
        self.belief_tracker = belief_tracker or VGCBeliefTracker()

    @property
    def obs_dim(self) -> int:
        return OBS_DIM

    def reset_battle(self, battle_tag: str) -> None:
        self.belief_tracker.reset_battle(battle_tag)

    def _encode_global(
        self,
        battle: DoubleBattle,
        belief: BattleBeliefSnapshot,
    ) -> np.ndarray:
        g = np.zeros(GLOBAL_DIM, dtype=np.float32)
        selected_count = sum(1 for p in battle.team.values() if p.selected_in_teampreview)

        g[0] = 1.0 if battle.teampreview else 0.0
        g[1] = 1.0 if (battle.teampreview and selected_count >= 2) else 0.0
        g[2] = min(float(battle.turn), 30.0) / 30.0
        g[3] = 1.0 if battle.force_switch[0] else 0.0
        g[4] = 1.0 if battle.force_switch[1] else 0.0
        g[5] = 1.0 if battle.trapped[0] else 0.0
        g[6] = 1.0 if battle.trapped[1] else 0.0
        is_champ = is_champions_format(getattr(battle, "format", None))
        brought_size = get_format_brought_size(battle)
        my_used_mega = bool(getattr(battle, "used_mega_evolve", False)) or has_team_mega_evolved(battle.team.values())
        opp_used_mega = bool(getattr(battle, "opponent_used_mega_evolve", False)) or has_team_mega_evolved(battle.opponent_team.values())
        if is_champ:
            can_m = getattr(battle, "can_mega_evolve", [False, False]) or [False, False]
            g[7] = 1.0 if (len(can_m) > 0 and can_m[0] and not my_used_mega) else 0.0
            g[8] = 1.0 if (len(can_m) > 1 and can_m[1] and not my_used_mega) else 0.0
            g[9] = 1.0 if my_used_mega else 0.0
            g[10] = 1.0 if opp_used_mega else 0.0
        else:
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

        # Alive & HP summary strictly over the brought Pokemon per side (4 in VGC, 6 in Doubles OU)
        if battle.teampreview:
            g[31] = 0.0
            my_hp_ratio = 1.0
            opp_hp_ratio = 1.0
        else:
            brought_own = [p for p in battle.team.values() if p.selected_in_teampreview]
            if len(brought_own) < brought_size:
                brought_own = list(battle.team.values())[:brought_size]
            my_alive = sum(1 for p in brought_own[:brought_size] if not p.fainted)
            opp_revealed = get_revealed_opponent_mons(battle)
            opp_known_fainted = sum(1 for p in opp_revealed if p.fainted)
            g[31] = (my_alive - max(0, brought_size - opp_known_fainted)) / float(brought_size)

            my_hp_sum = sum(0.0 if p.fainted else float(np.clip(p.current_hp_fraction, 0.0, 1.0)) for p in brought_own[:brought_size])
            opp_unrev = max(0, brought_size - len(opp_revealed))
            opp_hp_sum = sum(0.0 if p.fainted else float(np.clip(p.current_hp_fraction, 0.0, 1.0)) for p in opp_revealed) + float(opp_unrev)
            my_hp_ratio = my_hp_sum / float(brought_size)
            opp_hp_ratio = opp_hp_sum / float(brought_size)

        # Field / Tempo remaining duration fractions (7) -> indices 32..38
        ft = belief.field_timers
        g[32] = ft["weather_rem"]
        g[33] = ft["terrain_rem"]
        g[34] = ft["trick_room_rem"]
        g[35] = ft["my_tailwind_rem"]
        g[36] = ft["opp_tailwind_rem"]
        g[37] = ft["my_screen_rem"]
        g[38] = ft["opp_screen_rem"]

        # Imperfect-information & speed-uncertainty summaries (9) -> indices 39..47
        g[39] = belief.opp_revealed_count / float(brought_size)
        g[40] = belief.opp_hidden_back_count / float(brought_size)
        g[41] = belief.avg_opp_info_completeness
        g[42] = 1.0 if belief.is_ots_mode else 0.0
        opp_gimmick_avail = (not opp_used_mega) if is_champ else (not battle.opponent_used_tera)
        g[43] = 1.0 if (opp_gimmick_avail and not battle.teampreview) else 0.0

        # Average P(my_active[slot] outspeeds active opposing Pokemon) under hidden Speed EVs
        opp_active_indices: list[int] = []
        for opp_act in battle.opponent_active_pokemon:
            if opp_act is None or opp_act.fainted:
                continue
            akey = (opp_act.base_species or opp_act.species).lower()
            for r_idx, r_mon in enumerate(belief.opp_roster[:NUM_SLOTS_PER_SIDE]):
                if (r_mon.base_species or r_mon.species).lower() == akey:
                    opp_active_indices.append(r_idx)
                    break
        if opp_active_indices:
            g[44] = float(np.mean([belief.outspeed_probs_my_vs_opp[0, j] for j in opp_active_indices]))
            g[45] = float(np.mean([belief.outspeed_probs_my_vs_opp[1, j] for j in opp_active_indices]))
        else:
            g[44] = 0.5
            g[45] = 0.5

        g[46] = float(np.clip(my_hp_ratio, 0.0, 1.0))
        g[47] = float(np.clip(opp_hp_ratio, 0.0, 1.0))
        return g

    def _encode_pokemon(
        self,
        mon: Optional[Pokemon],
        battle: DoubleBattle,
        *,
        is_own: bool,
        active_pair: list[Optional[Pokemon]],
        opp_active_pair: list[Optional[Pokemon]],
        belief: BattleBeliefSnapshot,
        mon_belief: Optional[PokemonBelief] = None,
        mask_unrevealed_opp: bool = False,
    ) -> np.ndarray:
        vec = np.zeros(MON_DIM, dtype=np.float32)
        if mon is None:
            return vec

        revealed = True if is_own else is_opponent_mon_revealed(mon, battle)
        hide_details = (not is_own) and mask_unrevealed_opp and (not revealed)

        # Position / status flags (10) — match via base_species to stay stable across forme changes
        vec[0] = 1.0  # slot occupied
        vec[1] = 1.0 if is_own else 0.0
        vec[2] = 1.0 if (active_pair[0] is not None and active_pair[0].base_species == mon.base_species) else 0.0
        vec[3] = 1.0 if (active_pair[1] is not None and active_pair[1].base_species == mon.base_species) else 0.0
        vec[4] = 1.0 if mon.fainted else 0.0
        vec[5] = 1.0 if mon.selected_in_teampreview else 0.0
        # Crucial VGC OTS fix: unrevealed opponent mons have current_hp_fraction=0.0 in poke-env
        # even though they are at 100% HP in the back!
        if mon.fainted:
            vec[6] = 0.0
        elif (not is_own) and (not revealed):
            vec[6] = 1.0
        else:
            vec[6] = float(np.clip(mon.current_hp_fraction, 0.0, 1.0))
        vec[7] = 1.0 if revealed else 0.0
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

        # Tera & status summary (5) -> indices 41..45 (masked if CTS dropout active on unrevealed opp)
        tera_t = None if hide_details else get_effective_tera_type(mon, battle)
        vec[41] = 1.0 if mon.is_terastallized else 0.0
        vec[42] = (
            1.0
            if tera_t == PokemonType.STELLAR
            else ((TYPE_TO_IDX[tera_t] + 1) / float(NUM_TYPES + 1) if tera_t in TYPE_TO_IDX else 0.0)
        )
        vec[43] = 1.0 if (mon.status is not None and mon.status != Status.FNT) else 0.0
        vec[44] = (
            (STATUS_TO_IDX[mon.status] + 1) / float(len(STATUS_LIST))
            if mon.status in STATUS_TO_IDX
            else 0.0
        )
        vec[45] = 0.0 if hide_details else (1.0 if (mon.item is not None and mon.item != "unknown_item") else 0.0)

        # v2 Belief, Speed-Uncertainty, Protect-RNG, & CTS Threat features (12) -> indices 46..57
        tr_active = Field.TRICK_ROOM in battle.fields
        if is_own:
            selected_cnt = sum(1 for p in battle.team.values() if p.selected_in_teampreview)
            brought_p = 1.0 if mon.selected_in_teampreview else (0.0 if (not battle.teampreview and selected_cnt >= 4) else 0.67)
            eliminated = (not battle.teampreview) and (selected_cnt >= 4) and (not mon.selected_in_teampreview)
            min_s, est_s, max_s = get_speed_ev_bounds(mon, battle, is_own=True)
            out0 = 0.5
            out1 = 0.5
            for s_idx in range(2):
                oa = opp_active_pair[s_idx] if s_idx < len(opp_active_pair) else None
                if oa is not None and not oa.fainted:
                    okey = (oa.base_species or oa.species).lower()
                    ob = belief.opp_beliefs.get(okey)
                    if ob is not None:
                        val_p = compute_outspeed_probability(est_s, ob.min_eff_speed, ob.max_eff_speed, trick_room=tr_active)
                        if s_idx == 0:
                            out0 = val_p
                        else:
                            out1 = val_p
            own_mids = {m.id for m in mon.moves.values()}
            vec[46] = brought_p
            vec[47] = 1.0 if eliminated else 0.0
            vec[48] = 1.0  # own team has 100% complete information
            vec[49] = get_protect_success_prob(mon.protect_counter)
            vec[50] = min(min_s, 500.0) / 500.0
            vec[51] = min(max_s, 500.0) / 500.0
            vec[52] = out0
            vec[53] = out1
            vec[54] = 1.0 if (own_mids & {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "burningbulwark"}) else 0.0
            vec[55] = 1.0 if any((m.priority or 0) > 0 or m.id == "fakeout" for m in mon.moves.values()) else 0.0
            vec[56] = 1.0 if (own_mids & {"tailwind", "trickroom", "icywind", "electroweb"}) else 0.0
            vec[57] = 1.0 if (mon.item or "").lower() in {"focussash", "choicescarf"} else 0.0
        else:
            mb = mon_belief
            if mb is not None:
                min_s, max_s = mb.min_eff_speed, mb.max_eff_speed
                vec[46] = mb.brought_prob
                vec[47] = 1.0 if mb.eliminated else 0.0
                vec[48] = mb.info_completeness
                vec[49] = get_protect_success_prob(mon.protect_counter)
                vec[50] = min(min_s, 500.0) / 500.0
                vec[51] = min(max_s, 500.0) / 500.0
                # P(my_active[0/1] outspeeds this opponent mon)
                out0 = 0.5
                out1 = 0.5
                for s_idx in range(2):
                    ma = opp_active_pair[s_idx] if s_idx < len(opp_active_pair) else None
                    if ma is not None and not ma.fainted:
                        _, ma_spe, _ = get_speed_ev_bounds(ma, battle, is_own=True)
                        p_fast = compute_outspeed_probability(ma_spe, min_s, max_s, trick_room=tr_active)
                        if s_idx == 0:
                            out0 = p_fast
                        else:
                            out1 = p_fast
                vec[52] = out0
                vec[53] = out1
                vec[54] = mb.p_threat_protect
                vec[55] = mb.p_threat_priority
                vec[56] = mb.p_threat_speed_ctrl
                vec[57] = mb.p_threat_sash_scarf
            else:
                vec[46] = 1.0 if revealed else 0.67
                vec[49] = get_protect_success_prob(mon.protect_counter)
                vec[52] = 0.5
                vec[53] = 0.5

        # Up to 4 moves (4 x 10 = 40) -> indices 58..97
        moves = [] if hide_details else list(mon.moves.values())[:4]
        target_pair = opp_active_pair if is_own else active_pair
        for m_idx in range(4):
            mv = moves[m_idx] if m_idx < len(moves) else None
            start = MON_BASE_DIM + m_idx * MOVE_DIM
            vec[start : start + MOVE_DIM] = _encode_move(
                mv, target_pair, self.type_chart, battle, attacker=mon
            )

        return vec

    def encode_with_belief(
        self,
        battle: DoubleBattle,
        *,
        mask_unrevealed_opp: bool = False,
        ots_mode: Optional[bool] = None,
    ) -> tuple[np.ndarray, BattleBeliefSnapshot]:
        belief = self.belief_tracker.infer(
            battle,
            hide_unrevealed_opp=mask_unrevealed_opp,
            ots_mode=ots_mode,
        )
        out = np.zeros(OBS_DIM, dtype=np.float32)
        out[:GLOBAL_DIM] = self._encode_global(battle, belief)

        my_active = list(battle.active_pokemon)
        opp_active = list(battle.opponent_active_pokemon)

        my_team = list(battle.team.values())[:NUM_SLOTS_PER_SIDE]
        opp_team = belief.opp_roster[:NUM_SLOTS_PER_SIDE]

        offset = GLOBAL_DIM
        for i in range(NUM_SLOTS_PER_SIDE):
            mon = my_team[i] if i < len(my_team) else None
            out[offset : offset + MON_DIM] = self._encode_pokemon(
                mon,
                battle,
                is_own=True,
                active_pair=my_active,
                opp_active_pair=opp_active,
                belief=belief,
                mask_unrevealed_opp=False,
            )
            offset += MON_DIM

        for i in range(NUM_SLOTS_PER_SIDE):
            mon = opp_team[i] if i < len(opp_team) else None
            mb = None
            if mon is not None:
                mb = belief.opp_beliefs.get((mon.base_species or mon.species).lower())
            out[offset : offset + MON_DIM] = self._encode_pokemon(
                mon,
                battle,
                is_own=False,
                active_pair=opp_active,
                opp_active_pair=my_active,
                belief=belief,
                mon_belief=mb,
                mask_unrevealed_opp=mask_unrevealed_opp,
            )
            offset += MON_DIM

        return out, belief

    def encode(
        self,
        battle: DoubleBattle,
        *,
        mask_unrevealed_opp: bool = False,
    ) -> np.ndarray:
        obs, _ = self.encode_with_belief(battle, mask_unrevealed_opp=mask_unrevealed_opp)
        return obs
