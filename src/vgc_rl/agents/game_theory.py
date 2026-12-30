"""Game-theoretic matrix analysis (IESDS + Zero-Sum Nash Max-Min) and multi-step VGC lookahead.

Enhances the RL policy with explicit game-theoretic and multi-turn tactical reasoning:
1. Iterated Elimination of Strictly Dominated Strategies (IESDS) for both players (maximizing
   row player P1 and minimizing column player P2), recording elimination rounds and dominators.
2. Exact Zero-Sum Matrix Nash Equilibrium / Max-Min solver via SciPy HiGHS Linear Programming:
       v* = max_{p in Delta} min_{q in Delta} p^T M q
   yielding optimal mixed strategy weights p*, rational opponent response q*, and pure Max-Min
   security floors.
3. Multi-Step Simultaneous-Move Minimax-Nash Lookahead (1..3 plies) over a compact VGC forward
   transition model tracking HP, KOs, boosts, status, Protect decay (1/3^k), Fake Out first_turn,
   Tera usage, and decrementing Tailwind / Trick Room / Weather / Terrain / Screen timers,
   with Principal Variation (PV) bilingual trajectory explanations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.optimize import linprog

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

from vgc_rl.i18n import tr_move, tr_species
from vgc_rl.vgc_mechanics import (
    FLINCH_SECONDARY_PROBS,
    PROTECT_MOVES,
    REDIRECTION_MOVES,
    SLICING_MOVES,
    SPEED_CONTROL_MOVES,
    SPREAD_TARGETS,
    STATUS_SECONDARY_PROBS,
    TYPE_BOOST_ITEMS,
    VGC_BROUGHT_TEAM_SIZE,
    boost_multiplier,
    compute_champions_sp_stat,
    compute_stab_multiplier,
    compute_type_multiplier,
    estimate_lv50_stat,
    get_format_brought_size,
    get_mega_forme_info,
    has_team_mega_evolved,
    is_champions_format,
    is_mega_species,
    is_mega_stone,
    get_effective_tera_type,
    get_merged_opponent_roster,
    get_move_effective_priority,
    get_protect_success_prob,
    get_revealed_opponent_mons,
    is_opponent_mon_revealed,
    is_protect_bypassed,
    is_spore_blocked,
    normalize_accuracy,
)


@dataclass
class EliminatedStrategy:
    index: int
    dominated_by: int
    round_num: int


@dataclass
class MatrixGameAnalysis:
    """Complete IESDS + Zero-Sum Nash Max-Min analysis for an m x n payoff matrix."""

    num_rows: int
    num_cols: int
    surviving_rows: list[int]
    surviving_cols: list[int]
    eliminated_rows: list[EliminatedStrategy]
    eliminated_cols: list[EliminatedStrategy]
    game_value: float
    row_nash_probs: list[float]  # length num_rows (0 for eliminated)
    col_nash_probs: list[float]  # length num_cols (0 for eliminated)
    row_maxmin_values: list[float]  # min_j M[i, j] over surviving cols
    row_nash_evs: list[float]  # sum_j M[i, j] * col_nash_probs[j]
    col_minmax_values: list[float]  # max_i M[i, j] over surviving rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_rows": self.num_rows,
            "num_cols": self.num_cols,
            "surviving_rows": self.surviving_rows,
            "surviving_cols": self.surviving_cols,
            "eliminated_rows": [
                {"index": e.index, "dominated_by": e.dominated_by, "round": e.round_num}
                for e in self.eliminated_rows
            ],
            "eliminated_cols": [
                {"index": e.index, "dominated_by": e.dominated_by, "round": e.round_num}
                for e in self.eliminated_cols
            ],
            "game_value": round(float(self.game_value), 4),
            "row_nash_probs": [round(float(x), 4) for x in self.row_nash_probs],
            "col_nash_probs": [round(float(x), 4) for x in self.col_nash_probs],
            "row_maxmin_values": [round(float(x), 4) for x in self.row_maxmin_values],
            "row_nash_evs": [round(float(x), 4) for x in self.row_nash_evs],
            "col_minmax_values": [round(float(x), 4) for x in self.col_minmax_values],
        }


def iesds_prune_matrix(
    payoff_matrix: np.ndarray,
    *,
    eps: float = 1e-4,
    allow_weak_fallback: bool = False,
) -> tuple[list[int], list[int], list[EliminatedStrategy], list[EliminatedStrategy]]:
    """Iterated Elimination of Strictly Dominated Strategies (IESDS) for a 2-player zero-sum game.

    Row player (P1) maximizes M[i, j]; Column player (P2) minimizes M[i, j].
    A row i is strictly dominated by row k iff M[k, j] > M[i, j] + eps for all surviving j.
    A col j is strictly dominated by col l iff M[i, l] < M[i, j] - eps for all surviving i.
    """
    M = np.asarray(payoff_matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        return [], [], [], []

    surv_r = list(range(M.shape[0]))
    surv_c = list(range(M.shape[1]))
    elim_r: list[EliminatedStrategy] = []
    elim_c: list[EliminatedStrategy] = []

    round_num = 1
    while True:
        changed = False

        # 1. Eliminate strictly dominated rows (P1 maximizer)
        if len(surv_r) > 1:
            to_drop_r: list[EliminatedStrategy] = []
            for r in list(surv_r):
                if len(surv_r) - len(to_drop_r) <= 1:
                    break
                row_vals = M[r, surv_c]
                dom_by: Optional[int] = None
                for other in surv_r:
                    if other == r or any(e.index == other for e in to_drop_r):
                        continue
                    other_vals = M[other, surv_c]
                    if np.all(other_vals > row_vals + eps):
                        dom_by = other
                        break
                    if allow_weak_fallback and np.all(other_vals >= row_vals - eps) and np.any(other_vals > row_vals + eps):
                        dom_by = other
                        break
                if dom_by is not None:
                    to_drop_r.append(EliminatedStrategy(index=r, dominated_by=dom_by, round_num=round_num))
            if to_drop_r:
                drop_set = {e.index for e in to_drop_r}
                surv_r = [r for r in surv_r if r not in drop_set]
                elim_r.extend(to_drop_r)
                changed = True

        # 2. Eliminate strictly dominated columns (P2 minimizer)
        if len(surv_c) > 1:
            to_drop_c: list[EliminatedStrategy] = []
            for c in list(surv_c):
                if len(surv_c) - len(to_drop_c) <= 1:
                    break
                col_vals = M[surv_r, c]
                dom_by = None
                for other in surv_c:
                    if other == c or any(e.index == other for e in to_drop_c):
                        continue
                    other_vals = M[surv_r, other]
                    if np.all(other_vals < col_vals - eps):
                        dom_by = other
                        break
                    if allow_weak_fallback and np.all(other_vals <= col_vals + eps) and np.any(other_vals < col_vals - eps):
                        dom_by = other
                        break
                if dom_by is not None:
                    to_drop_c.append(EliminatedStrategy(index=c, dominated_by=dom_by, round_num=round_num))
            if to_drop_c:
                drop_set = {e.index for e in to_drop_c}
                surv_c = [c for c in surv_c if c not in drop_set]
                elim_c.extend(to_drop_c)
                changed = True

        if not changed:
            break
        round_num += 1

    return surv_r, surv_c, elim_r, elim_c


def solve_zero_sum_nash(payoff_matrix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve exact zero-sum matrix game max_p min_q p^T M q via HiGHS linear programming.

    Returns:
        ``(game_value, row_mixed_strategy, col_mixed_strategy)``
    """
    M = np.asarray(payoff_matrix, dtype=np.float64)
    m, n = M.shape
    if m == 0 or n == 0:
        return 0.0, np.zeros(m, dtype=np.float64), np.zeros(n, dtype=np.float64)
    if m == 1 and n == 1:
        return float(M[0, 0]), np.array([1.0]), np.array([1.0])
    if m == 1:
        best_j = int(np.argmin(M[0]))
        q = np.zeros(n, dtype=np.float64)
        q[best_j] = 1.0
        return float(M[0, best_j]), np.array([1.0]), q
    if n == 1:
        best_i = int(np.argmax(M[:, 0]))
        p = np.zeros(m, dtype=np.float64)
        p[best_i] = 1.0
        return float(M[best_i, 0]), p, np.array([1.0])

    # Shift matrix strictly positive to avoid numerical scaling issues near 0
    shift = float(abs(np.min(M)) + 1.0)
    Ms = M + shift

    # Row player LP: maximize v s.t. sum_i p_i Ms[i, j] >= v for all j, sum p_i = 1, p_i >= 0
    # Variables x = [p_0, ..., p_{m-1}, v] -> minimize -v
    c_row = np.zeros(m + 1, dtype=np.float64)
    c_row[-1] = -1.0
    A_ub_row = np.zeros((n, m + 1), dtype=np.float64)
    A_ub_row[:, :m] = -Ms.T
    A_ub_row[:, -1] = 1.0
    b_ub_row = np.zeros(n, dtype=np.float64)
    A_eq_row = np.zeros((1, m + 1), dtype=np.float64)
    A_eq_row[0, :m] = 1.0
    b_eq_row = np.array([1.0], dtype=np.float64)
    bounds_row = [(0.0, 1.0)] * m + [(None, None)]

    res_row = linprog(c_row, A_ub=A_ub_row, b_ub=b_ub_row, A_eq=A_eq_row, b_eq=b_eq_row, bounds=bounds_row, method="highs")

    # Column player LP: minimize w s.t. sum_j Ms[i, j] q_j <= w for all i, sum q_j = 1, q_j >= 0
    # Variables y = [q_0, ..., q_{n-1}, w] -> minimize w
    c_col = np.zeros(n + 1, dtype=np.float64)
    c_col[-1] = 1.0
    A_ub_col = np.zeros((m, n + 1), dtype=np.float64)
    A_ub_col[:, :n] = Ms
    A_ub_col[:, -1] = -1.0
    b_ub_col = np.zeros(m, dtype=np.float64)
    A_eq_col = np.zeros((1, n + 1), dtype=np.float64)
    A_eq_col[0, :n] = 1.0
    b_eq_col = np.array([1.0], dtype=np.float64)
    bounds_col = [(0.0, 1.0)] * n + [(None, None)]

    res_col = linprog(c_col, A_ub=A_ub_col, b_ub=b_ub_col, A_eq=A_eq_col, b_eq=b_eq_col, bounds=bounds_col, method="highs")

    if res_row.success and res_col.success:
        p = np.clip(res_row.x[:m], 0.0, 1.0)
        p /= max(float(np.sum(p)), 1e-12)
        q = np.clip(res_col.x[:n], 0.0, 1.0)
        q /= max(float(np.sum(q)), 1e-12)
        v_star = float(res_row.x[-1] - shift)
        return v_star, p, q

    # Fallback: pure Max-Min / Min-Max
    row_mins = np.min(M, axis=1)
    best_i = int(np.argmax(row_mins))
    col_maxs = np.max(M, axis=0)
    best_j = int(np.argmin(col_maxs))
    p = np.zeros(m, dtype=np.float64)
    p[best_i] = 1.0
    q = np.zeros(n, dtype=np.float64)
    q[best_j] = 1.0
    return float(row_mins[best_i]), p, q


def analyze_payoff_matrix(
    payoff_matrix: np.ndarray,
    *,
    eps: float = 1e-4,
) -> MatrixGameAnalysis:
    """Run full IESDS pruning + exact Zero-Sum Nash Equilibrium on ``payoff_matrix``."""
    M = np.asarray(payoff_matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[0] == 0 or M.shape[1] == 0:
        return MatrixGameAnalysis(0, 0, [], [], [], [], 0.0, [], [], [], [], [])

    m, n = M.shape
    surv_r, surv_c, elim_r, elim_c = iesds_prune_matrix(M, eps=eps)
    sub_M = M[np.ix_(surv_r, surv_c)]
    game_val, p_sub, q_sub = solve_zero_sum_nash(sub_M)

    row_p = np.zeros(m, dtype=np.float64)
    for local_i, orig_i in enumerate(surv_r):
        row_p[orig_i] = float(p_sub[local_i])
    col_q = np.zeros(n, dtype=np.float64)
    for local_j, orig_j in enumerate(surv_c):
        col_q[orig_j] = float(q_sub[local_j])

    # Pure Max-Min floor (over surviving rational opponent columns) & Nash EV for every row
    row_maxmin = [float(np.min(M[i, surv_c])) for i in range(m)]
    row_nash_ev = [float(np.dot(M[i, :], col_q)) for i in range(m)]
    col_minmax = [float(np.max(M[surv_r, j])) for j in range(n)]

    return MatrixGameAnalysis(
        num_rows=m,
        num_cols=n,
        surviving_rows=surv_r,
        surviving_cols=surv_c,
        eliminated_rows=elim_r,
        eliminated_cols=elim_c,
        game_value=game_val,
        row_nash_probs=row_p.tolist(),
        col_nash_probs=col_q.tolist(),
        row_maxmin_values=row_maxmin,
        row_nash_evs=row_nash_ev,
        col_minmax_values=col_minmax,
    )


# ---------------------------------------------------------------------------
# Multi-Step Simultaneous-Move VGC Forward Lookahead (Minimax-Nash Tree Search)
# ---------------------------------------------------------------------------

@dataclass
class _SimMon:
    species: str
    base_species: str
    hp: float
    fainted: bool
    stats: dict[str, float]
    boosts: dict[str, int]
    base_types: tuple[PokemonType, Optional[PokemonType]]
    tera_type: Optional[PokemonType]
    is_tera: bool
    status: Optional[Status]
    item: str
    ability: str
    moves: list[Move]
    protect_counter: int
    first_turn: bool
    is_own: bool
    is_mega: bool = False

    def clone(self) -> "_SimMon":
        return _SimMon(
            species=self.species,
            base_species=self.base_species,
            hp=self.hp,
            fainted=self.fainted,
            stats=dict(self.stats),
            boosts=dict(self.boosts),
            base_types=self.base_types,
            tera_type=self.tera_type,
            is_tera=self.is_tera,
            status=self.status,
            item=self.item,
            ability=self.ability,
            moves=self.moves,
            protect_counter=self.protect_counter,
            first_turn=self.first_turn,
            is_own=self.is_own,
            is_mega=self.is_mega,
        )

    def defensive_types(self) -> tuple[PokemonType, Optional[PokemonType]]:
        if self.is_tera and self.tera_type is not None and self.tera_type != PokemonType.STELLAR:
            return self.tera_type, None
        return self.base_types


@dataclass
class _SimState:
    my_active: list[Optional[_SimMon]]
    opp_active: list[Optional[_SimMon]]
    my_bench: list[_SimMon]
    opp_bench: list[_SimMon]
    my_used_tera: bool
    opp_used_tera: bool
    weather: Optional[str]
    weather_turns: int
    terrain: Optional[str]
    terrain_turns: int
    trick_room_turns: int
    my_tailwind_turns: int
    opp_tailwind_turns: int
    my_reflect_turns: int
    my_lightscreen_turns: int
    opp_reflect_turns: int
    opp_lightscreen_turns: int
    my_fainted_total: int
    opp_fainted_total: int
    my_used_mega: bool = False
    opp_used_mega: bool = False
    is_champions: bool = False
    brought_size: int = VGC_BROUGHT_TEAM_SIZE

    def clone(self) -> "_SimState":
        return _SimState(
            my_active=[m.clone() if m is not None else None for m in self.my_active],
            opp_active=[m.clone() if m is not None else None for m in self.opp_active],
            my_bench=[m.clone() for m in self.my_bench],
            opp_bench=[m.clone() for m in self.opp_bench],
            my_used_tera=self.my_used_tera,
            opp_used_tera=self.opp_used_tera,
            weather=self.weather,
            weather_turns=self.weather_turns,
            terrain=self.terrain,
            terrain_turns=self.terrain_turns,
            trick_room_turns=self.trick_room_turns,
            my_tailwind_turns=self.my_tailwind_turns,
            opp_tailwind_turns=self.opp_tailwind_turns,
            my_reflect_turns=self.my_reflect_turns,
            my_lightscreen_turns=self.my_lightscreen_turns,
            opp_reflect_turns=self.opp_reflect_turns,
            opp_lightscreen_turns=self.opp_lightscreen_turns,
            my_fainted_total=self.my_fainted_total,
            opp_fainted_total=self.opp_fainted_total,
            my_used_mega=self.my_used_mega,
            opp_used_mega=self.opp_used_mega,
            is_champions=self.is_champions,
            brought_size=self.brought_size,
        )


@dataclass
class _SimSlotAction:
    kind: str  # "pass" | "move" | "switch"
    move: Optional[Move] = None
    target_slot: Optional[int] = None  # 0/1 or -1 for spread
    target_is_ally: bool = False
    tera: bool = False
    mega: bool = False
    switch_bench_idx: Optional[int] = None
    label_zh: str = "跳过"
    label_en: str = "Pass"


@dataclass
class MultiStepPVLine:
    root_candidate_idx: int
    depth: int
    nash_value: float
    maxmin_value: float
    steps_zh: list[str]
    steps_en: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_candidate_idx": self.root_candidate_idx,
            "depth": self.depth,
            "nash_value": round(float(self.nash_value), 3),
            "maxmin_value": round(float(self.maxmin_value), 3),
            "steps_zh": self.steps_zh,
            "steps_en": self.steps_en,
        }


def _build_sim_mon(mon: Pokemon, battle: DoubleBattle, *, is_own: bool) -> _SimMon:
    stats_out: dict[str, float] = {}
    raw_stats = mon.stats or {}
    base_stats = mon.base_stats or {}
    is_champ = is_champions_format(getattr(battle, "format", None))
    for sk in ("hp", "atk", "def", "spa", "spd", "spe"):
        if is_own and raw_stats.get(sk):
            stats_out[sk] = float(raw_stats[sk])
        elif sk == "hp" and is_own and mon.max_hp:
            stats_out[sk] = float(mon.max_hp)
        else:
            bval = int(base_stats.get(sk, 90))
            if is_champ:
                sp = 24 if sk in {"atk", "spa", "spe"} else 16
                stats_out[sk] = float(compute_champions_sp_stat(bval, sp, is_hp=(sk == "hp")))
            else:
                ev = 180 if sk in {"atk", "spa", "spe"} else 120
                stats_out[sk] = estimate_lv50_stat(bval, is_hp=(sk == "hp"), ev_invest=ev)

    base_types_list = list(mon.base_types or [])
    if len(base_types_list) >= 2:
        bt = (base_types_list[0], base_types_list[1])
    elif len(base_types_list) == 1:
        bt = (base_types_list[0], None)
    else:
        bt = (mon.type_1, mon.type_2)

    revealed = True if is_own else is_opponent_mon_revealed(mon, battle)
    hp_val = 0.0 if mon.fainted else (1.0 if (not is_own and not revealed) else float(np.clip(mon.current_hp_fraction, 0.0, 1.0)))

    return _SimMon(
        species=mon.species,
        base_species=(mon.base_species or mon.species).lower(),
        hp=hp_val,
        fainted=bool(mon.fainted),
        stats=stats_out,
        boosts={k: int(v) for k, v in (mon.boosts or {}).items()},
        base_types=bt,
        tera_type=get_effective_tera_type(mon, battle),
        is_tera=bool(mon.is_terastallized),
        status=mon.status,
        item=(mon.item or "").lower() if (mon.item and mon.item != "unknown_item") else "",
        ability=(mon.ability or "").lower() if mon.ability else "",
        moves=list(mon.moves.values())[:4],
        protect_counter=int(getattr(mon, "protect_counter", 0) or 0),
        first_turn=bool(getattr(mon, "first_turn", False)),
        is_own=is_own,
        is_mega=is_mega_species(mon.species),
    )


def build_sim_state_from_battle(battle: DoubleBattle) -> _SimState:
    brought_size = get_format_brought_size(battle)
    is_champ = is_champions_format(getattr(battle, "format", None))
    my_active_raw = list(battle.active_pokemon)
    opp_active_raw = list(battle.opponent_active_pokemon)
    my_active_bases = {(m.base_species or m.species).lower() for m in my_active_raw if m is not None}
    opp_active_bases = {(m.base_species or m.species).lower() for m in opp_active_raw if m is not None}

    my_active = [_build_sim_mon(m, battle, is_own=True) if m is not None else None for m in my_active_raw]
    opp_active = [_build_sim_mon(m, battle, is_own=False) if m is not None else None for m in opp_active_raw]

    # Own bench: strictly from brought roster (4 in VGC, 6 in Doubles OU)
    own_brought = [m for m in battle.team.values() if m.selected_in_teampreview]
    if len(own_brought) < brought_size:
        own_brought = list(battle.team.values())[:brought_size]
    my_bench = [
        _build_sim_mon(m, battle, is_own=True)
        for m in own_brought[:brought_size]
        if not m.fainted and (m.base_species or m.species).lower() not in my_active_bases
    ]
    my_fainted_total = sum(1 for m in own_brought[:brought_size] if m.fainted)

    # Opponent bench: revealed alive back mons + highest-priority unrevealed roster mons up to brought_size
    opp_revealed = get_revealed_opponent_mons(battle)
    opp_fainted_total = sum(1 for m in opp_revealed if m.fainted)
    opp_alive_need = max(0, brought_size - opp_fainted_total - sum(1 for m in opp_active if m is not None and not m.fainted))
    opp_bench: list[_SimMon] = []
    seen_bench: set[str] = set(opp_active_bases)
    for m in opp_revealed:
        k = (m.base_species or m.species).lower()
        if not m.fainted and k not in seen_bench and len(opp_bench) < opp_alive_need:
            opp_bench.append(_build_sim_mon(m, battle, is_own=False))
            seen_bench.add(k)
    if len(opp_bench) < opp_alive_need:
        for m in get_merged_opponent_roster(battle):
            k = (m.base_species or m.species).lower()
            if not m.fainted and k not in seen_bench and len(opp_bench) < opp_alive_need:
                opp_bench.append(_build_sim_mon(m, battle, is_own=False))
                seen_bench.add(k)

    wkeys = set(battle.weather.keys())
    weather = None
    if Weather.SUNNYDAY in wkeys or Weather.DESOLATELAND in wkeys:
        weather = "sun"
    elif Weather.RAINDANCE in wkeys or Weather.PRIMORDIALSEA in wkeys:
        weather = "rain"
    elif Weather.SANDSTORM in wkeys:
        weather = "sand"
    elif Weather.SNOWSCAPE in wkeys or Weather.HAIL in wkeys:
        weather = "snow"

    fkeys = set(battle.fields.keys())
    terrain = None
    if Field.ELECTRIC_TERRAIN in fkeys:
        terrain = "electric"
    elif Field.GRASSY_TERRAIN in fkeys:
        terrain = "grassy"
    elif Field.PSYCHIC_TERRAIN in fkeys:
        terrain = "psychic"
    elif Field.MISTY_TERRAIN in fkeys:
        terrain = "misty"

    sc = battle.side_conditions
    osc = battle.opponent_side_conditions
    timers = getattr(battle, "_scenario_timers", None) or {}
    my_used_mega = (not is_champ) or bool(getattr(battle, "used_mega_evolve", False)) or has_team_mega_evolved(battle.team.values())
    opp_used_mega = (not is_champ) or bool(getattr(battle, "opponent_used_mega_evolve", False)) or has_team_mega_evolved(battle.opponent_team.values())

    return _SimState(
        my_active=my_active,
        opp_active=opp_active,
        my_bench=my_bench,
        opp_bench=opp_bench,
        my_used_tera=is_champ or bool(battle.used_tera),
        opp_used_tera=is_champ or bool(battle.opponent_used_tera),
        weather=weather,
        weather_turns=int(timers.get("weather_turns", 3 if weather else 0)) if weather else 0,
        terrain=terrain,
        terrain_turns=int(timers.get("terrain_turns", 3 if terrain else 0)) if terrain else 0,
        trick_room_turns=int(timers.get("trick_room_turns", 3 if Field.TRICK_ROOM in fkeys else 0)) if Field.TRICK_ROOM in fkeys else 0,
        my_tailwind_turns=int(timers.get("my_tailwind_turns", 3 if SideCondition.TAILWIND in sc else 0)) if SideCondition.TAILWIND in sc else 0,
        opp_tailwind_turns=int(timers.get("opp_tailwind_turns", 3 if SideCondition.TAILWIND in osc else 0)) if SideCondition.TAILWIND in osc else 0,
        my_reflect_turns=int(timers.get("my_reflect_turns", 3)) if (SideCondition.REFLECT in sc or SideCondition.AURORA_VEIL in sc) else 0,
        my_lightscreen_turns=int(timers.get("my_lightscreen_turns", 3)) if (SideCondition.LIGHT_SCREEN in sc or SideCondition.AURORA_VEIL in sc) else 0,
        opp_reflect_turns=int(timers.get("opp_reflect_turns", 3)) if (SideCondition.REFLECT in osc or SideCondition.AURORA_VEIL in osc) else 0,
        opp_lightscreen_turns=int(timers.get("opp_lightscreen_turns", 3)) if (SideCondition.LIGHT_SCREEN in osc or SideCondition.AURORA_VEIL in osc) else 0,
        my_fainted_total=my_fainted_total,
        opp_fainted_total=opp_fainted_total,
        my_used_mega=my_used_mega,
        opp_used_mega=opp_used_mega,
        is_champions=is_champ,
        brought_size=brought_size,
    )


class MultiStepMinimaxPlanner:
    """Simultaneous-move Minimax-Nash multi-turn tactical lookahead planner (1..3 plies)."""

    def __init__(self, gen: int = 9) -> None:
        self.gen = gen
        self.type_chart = GenData.from_gen(gen).type_chart

    def _eff_speed(self, mon: _SimMon, st: _SimState) -> float:
        spe = mon.stats["spe"] * boost_multiplier(mon.boosts.get("spe", 0))
        if mon.status == Status.PAR:
            spe *= 0.5
        if mon.item == "choicescarf":
            spe *= 1.5
        if (mon.is_own and st.my_tailwind_turns > 0) or ((not mon.is_own) and st.opp_tailwind_turns > 0):
            spe *= 2.0
        if mon.ability == "chlorophyll" and st.weather == "sun":
            spe *= 2.0
        elif mon.ability == "swiftswim" and st.weather == "rain":
            spe *= 2.0
        elif mon.ability == "sandrush" and st.weather == "sand":
            spe *= 2.0
        elif mon.ability == "slushrush" and st.weather == "snow":
            spe *= 2.0
        return spe

    def _move_priority(self, mv: Move, mon: _SimMon, st: _SimState) -> int:
        p = int(mv.priority)
        if mv.id == "grassyglide" and st.terrain == "grassy":
            p += 1
        if mon.ability == "prankster" and mv.category == MoveCategory.STATUS:
            p += 1
        return p

    def _sim_damage(
        self,
        atk: _SimMon,
        dfn: _SimMon,
        mv: Move,
        st: _SimState,
        *,
        spread_alive: int = 1,
    ) -> float:
        if mv.category == MoveCategory.STATUS or dfn.fainted or dfn.hp <= 0.0:
            return 0.0
        prio = self._move_priority(mv, atk, st)
        if prio > 0:
            target_side = st.opp_active if atk.is_own else st.my_active
            if st.terrain == "psychic" and PokemonType.FLYING not in dfn.defensive_types() and dfn.ability not in {"levitate", "eelevate"}:
                return 0.0
            if any(m is not None and not m.fainted and m.ability in {"armortail", "queenlymajesty", "dazzling"} for m in target_side):
                return 0.0

        mid = mv.id
        if mid == "fakeout" and not atk.first_turn:
            return 0.0

        # Pokémon Champions Dragonize: Normal moves -> Dragon with 1.2x power
        eff_move_type = mv.type
        dragonize_mult = 1.0
        if atk.ability == "dragonize" and mv.type == PokemonType.NORMAL:
            eff_move_type = PokemonType.DRAGON
            dragonize_mult = 1.2

        # Type effectiveness
        t1, t2 = dfn.defensive_types()
        if eff_move_type is None:
            eff = 1.0
        elif mid == "terastarstorm" and atk.is_tera and atk.tera_type == PokemonType.STELLAR:
            eff = 2.0 if dfn.is_tera else 1.0
        elif eff_move_type == PokemonType.GROUND and dfn.ability in {"levitate", "eelevate", "eartheater"}:
            return 0.0
        elif eff_move_type == PokemonType.WATER and dfn.ability in {"waterabsorb", "stormdrain", "dryskin"}:
            return 0.0
        elif eff_move_type == PokemonType.FIRE and dfn.ability in {"flashfire", "wellbakedbody"}:
            return 0.0
        elif eff_move_type == PokemonType.ELECTRIC and dfn.ability in {"lightningrod", "voltabsorb", "motordrive"}:
            return 0.0
        elif eff_move_type == PokemonType.GRASS and dfn.ability == "sapsipper":
            return 0.0
        else:
            try:
                eff = float(eff_move_type.damage_multiplier(t1, t2, type_chart=self.type_chart))
            except Exception:
                eff = 1.0
        if eff <= 0.0:
            return 0.0

        bp = float(mv.base_power or 60)
        if mid in {"waterspout", "eruption"}:
            bp = max(1.0, 150.0 * atk.hp)
        elif mid in {"surgingstrikes", "wickedblow"}:
            bp = 112.5
        elif mid == "fakeout":
            bp = 40.0
        elif mid == "terastarstorm" and atk.is_tera and atk.tera_type == PokemonType.STELLAR:
            bp = 120.0
        elif mid == "facade" and atk.status is not None:
            bp = 140.0

        if atk.ability == "technician" and bp <= 60.0 and mid not in {"surgingstrikes", "wickedblow"}:
            bp *= 1.5
        if atk.ability == "sharpness" and mid in SLICING_MOVES:
            bp *= 1.5
        if atk.ability == "sheerforce" and (mid in FLINCH_SECONDARY_PROBS or mid in STATUS_SECONDARY_PROBS or bool(getattr(mv, "secondary", None))):
            bp *= 1.3

        if mid == "foulplay":
            a_stat = dfn.stats["atk"] * boost_multiplier(dfn.boosts.get("atk", 0))
            d_stat = dfn.stats["def"] * boost_multiplier(dfn.boosts.get("def", 0))
        elif mid == "bodypress":
            a_stat = atk.stats["def"] * boost_multiplier(atk.boosts.get("def", 0))
            d_stat = dfn.stats["def"] * boost_multiplier(dfn.boosts.get("def", 0))
        elif mv.category == MoveCategory.PHYSICAL:
            a_stat = atk.stats["atk"] * boost_multiplier(atk.boosts.get("atk", 0))
            d_stat = dfn.stats["def"] * boost_multiplier(dfn.boosts.get("def", 0))
        else:
            a_stat = atk.stats["spa"] * boost_multiplier(atk.boosts.get("spa", 0))
            d_stat = dfn.stats["spd"] * boost_multiplier(dfn.boosts.get("spd", 0))

        # Ruin quartet auras
        ruins = {
            m.ability for m in (st.my_active + st.opp_active)
            if m is not None and not m.fainted and m.ability in {"beadsofruin", "swordofruin", "tabletsofruin", "vesselofruin"}
        }
        if "beadsofruin" in ruins and mv.category == MoveCategory.SPECIAL and dfn.ability != "beadsofruin":
            d_stat *= 0.75
        if "swordofruin" in ruins and mv.category == MoveCategory.PHYSICAL and dfn.ability != "swordofruin":
            d_stat *= 0.75
        if "tabletsofruin" in ruins and mv.category == MoveCategory.PHYSICAL and atk.ability != "tabletsofruin":
            a_stat *= 0.75
        if "vesselofruin" in ruins and mv.category == MoveCategory.SPECIAL and atk.ability != "vesselofruin":
            a_stat *= 0.75

        # Key VGC & Champions items/abilities/weather defense boosts
        if atk.item == "choicespecs" and mv.category == MoveCategory.SPECIAL:
            a_stat *= 1.5
        elif atk.item == "choiceband" and mv.category == MoveCategory.PHYSICAL:
            a_stat *= 1.5
        if dfn.item == "assaultvest" and mv.category == MoveCategory.SPECIAL:
            d_stat *= 1.5
        if atk.ability == "hadronengine" and mv.category == MoveCategory.SPECIAL and st.terrain == "electric":
            a_stat *= 1.333
        if atk.ability == "orichalcumpulse" and mv.category == MoveCategory.PHYSICAL and st.weather == "sun":
            a_stat *= 1.333
        if atk.ability == "firemane" and eff_move_type == PokemonType.FIRE:
            a_stat *= 1.5
        if atk.ability in {"hugepower", "purepower"} and mv.category == MoveCategory.PHYSICAL:
            a_stat *= 2.0
        if atk.ability == "guts" and mv.category == MoveCategory.PHYSICAL and atk.status is not None:
            a_stat *= 1.5
        if mv.category == MoveCategory.SPECIAL and st.weather == "sand" and PokemonType.ROCK in (t1, t2):
            d_stat *= 1.5
        if mv.category == MoveCategory.PHYSICAL and st.weather == "snow" and PokemonType.ICE in (t1, t2):
            d_stat *= 1.5

        raw = (((22.0 * bp * (a_stat / max(d_stat, 1.0))) / 50.0) + 2.0) * 0.925

        # STAB (with Adaptability)
        orig = [t for t in atk.base_types if t is not None]
        is_adapt = atk.ability == "adaptability"
        if atk.is_tera and atk.tera_type is not None:
            if atk.tera_type == PokemonType.STELLAR:
                stab = 2.0 if eff_move_type in orig else 1.2
            elif eff_move_type == atk.tera_type:
                stab = (2.25 if is_adapt else 2.0) if eff_move_type in orig else (2.0 if is_adapt else 1.5)
            else:
                stab = 1.5 if eff_move_type in orig else 1.0
        else:
            stab = (2.0 if is_adapt else 1.5) if eff_move_type in orig else 1.0

        is_spread = (mv.target in SPREAD_TARGETS) or (mid == "terastarstorm" and atk.is_tera and atk.tera_type == PokemonType.STELLAR)
        spread = 0.75 if (spread_alive >= 2 and is_spread) else 1.0

        w_mult = 1.0
        sun_eff = st.weather == "sun" or atk.ability == "megasol"
        rain_eff = st.weather == "rain" and atk.ability != "megasol"
        if eff_move_type == PokemonType.FIRE:
            w_mult = 1.5 if sun_eff else (0.5 if rain_eff else 1.0)
        elif eff_move_type == PokemonType.WATER:
            w_mult = 1.5 if rain_eff else (0.5 if sun_eff else 1.0)

        t_mult = 1.0
        if PokemonType.FLYING not in atk.defensive_types() and atk.ability not in {"levitate", "eelevate"}:
            if eff_move_type == PokemonType.ELECTRIC and st.terrain == "electric":
                t_mult = 1.3
            elif eff_move_type == PokemonType.GRASS and st.terrain == "grassy":
                t_mult = 1.3
            elif eff_move_type == PokemonType.PSYCHIC and st.terrain == "psychic":
                t_mult = 1.3
        if PokemonType.FLYING not in dfn.defensive_types() and dfn.ability not in {"levitate", "eelevate"} and eff_move_type == PokemonType.DRAGON and st.terrain == "misty":
            t_mult *= 0.5

        burn_mult = 0.5 if (atk.status == Status.BRN and mv.category == MoveCategory.PHYSICAL and mid != "facade" and atk.ability != "guts") else 1.0
        scr_mult = 1.0
        if mid not in {"surgingstrikes", "wickedblow", "flowertrick"}:
            if mv.category == MoveCategory.PHYSICAL and ((dfn.is_own and st.my_reflect_turns > 0) or (not dfn.is_own and st.opp_reflect_turns > 0)):
                scr_mult = 0.667
            elif mv.category == MoveCategory.SPECIAL and ((dfn.is_own and st.my_lightscreen_turns > 0) or (not dfn.is_own and st.opp_lightscreen_turns > 0)):
                scr_mult = 0.667
        item_mult = 1.3 if atk.item == "lifeorb" else (1.2 if (atk.item in TYPE_BOOST_ITEMS and eff_move_type == TYPE_BOOST_ITEMS[atk.item]) else 1.0)
        sig_mult = 1.333 if (mid in {"electrodrift", "collisioncourse"} and eff >= 2.0) else 1.0
        shell_mult = 0.5 if (dfn.ability in {"terashell", "multiscale", "shadowshield"} and dfn.hp >= 0.999) else 1.0
        is_contact = mv.category == MoveCategory.PHYSICAL and mid not in {"earthquake", "rockslide", "stoneedge", "bulldoze", "scaleshot", "iciclespear", "precipiceblades", "glaciallance"}
        aura_mult = 0.5 if (dfn.ability == "auraguard" and is_contact) else 1.0

        acc = normalize_accuracy(mv.accuracy)
        dmg_frac = float(np.clip((raw * stab * eff * spread * w_mult * t_mult * burn_mult * scr_mult * item_mult * sig_mult * dragonize_mult * shell_mult * aura_mult) / max(dfn.stats["hp"], 1.0), 0.0, 1.5))
        if dfn.item == "focussash" and dfn.hp >= 0.999 and mid not in {"surgingstrikes", "iciclespear", "bulletseed", "rockblast", "scaleshot"}:
            dmg_frac = min(dmg_frac, 0.99)
        return dmg_frac * acc

    def _evaluate_state(self, st: _SimState, root_state: _SimState) -> float:
        """Positional + material advantage delta relative to ``root_state`` (positive favors P1)."""
        my_hp_now = sum(m.hp for m in st.my_active if m is not None and not m.fainted) + sum(m.hp for m in st.my_bench if not m.fainted)
        opp_hp_now = sum(m.hp for m in st.opp_active if m is not None and not m.fainted) + sum(m.hp for m in st.opp_bench if not m.fainted)
        my_hp_0 = sum(m.hp for m in root_state.my_active if m is not None and not m.fainted) + sum(m.hp for m in root_state.my_bench if not m.fainted)
        opp_hp_0 = sum(m.hp for m in root_state.opp_active if m is not None and not m.fainted) + sum(m.hp for m in root_state.opp_bench if not m.fainted)

        hp_delta = (my_hp_now - my_hp_0) - (opp_hp_now - opp_hp_0)
        ko_delta = (st.opp_fainted_total - root_state.opp_fainted_total) - (st.my_fainted_total - root_state.my_fainted_total)

        # Terminal win/loss bonus
        term = 0.0
        if st.opp_fainted_total >= st.brought_size and st.my_fainted_total < st.brought_size:
            term = 2.5
        elif st.my_fainted_total >= st.brought_size and st.opp_fainted_total < st.brought_size:
            term = -2.5

        # Tempo & Speed-control valuation (captures why Tailwind/TR on T1 pays off on T2!)
        tempo = 0.0
        if st.my_tailwind_turns > 0 and st.opp_tailwind_turns == 0:
            tempo += 0.16 * min(st.my_tailwind_turns, 3) / 3.0
        elif st.opp_tailwind_turns > 0 and st.my_tailwind_turns == 0:
            tempo -= 0.16 * min(st.opp_tailwind_turns, 3) / 3.0

        # Active speed advantage
        my_spes = [self._eff_speed(m, st) for m in st.my_active if m is not None and not m.fainted]
        opp_spes = [self._eff_speed(m, st) for m in st.opp_active if m is not None and not m.fainted]
        if my_spes and opp_spes:
            tr = st.trick_room_turns > 0
            my_best = min(my_spes) if tr else max(my_spes)
            opp_best = min(opp_spes) if tr else max(opp_spes)
            if (tr and my_best < opp_best) or ((not tr) and my_best > opp_best):
                tempo += 0.12
            elif (tr and my_best > opp_best) or ((not tr) and my_best < opp_best):
                tempo -= 0.12

        # Stat boost & status valuation
        boost_score = 0.0
        for m in st.my_active:
            if m is not None and not m.fainted:
                boost_score += 0.08 * (m.boosts.get("atk", 0) + m.boosts.get("spa", 0) + 0.5 * m.boosts.get("spe", 0))
                if m.status in {Status.SLP, Status.FRZ}:
                    boost_score -= 0.25
        for m in st.opp_active:
            if m is not None and not m.fainted:
                boost_score -= 0.08 * (m.boosts.get("atk", 0) + m.boosts.get("spa", 0) + 0.5 * m.boosts.get("spe", 0))
                if m.status in {Status.SLP, Status.FRZ}:
                    boost_score += 0.25

        # Tera conservation tiny tiebreaker
        tera_res = (0.04 if not st.my_used_tera else 0.0) - (0.04 if not st.opp_used_tera else 0.0)
        return float(hp_delta + 0.55 * ko_delta + tempo + boost_score + tera_res + term)

    def _step_state(
        self,
        st: _SimState,
        my_pair: tuple[_SimSlotAction, _SimSlotAction],
        opp_pair: tuple[_SimSlotAction, _SimSlotAction],
    ) -> _SimState:
        nxt = st.clone()

        # Apply switches & Tera before move execution
        for side, pair, actives, bench in (
            ("my", my_pair, nxt.my_active, nxt.my_bench),
            ("opp", opp_pair, nxt.opp_active, nxt.opp_bench),
        ):
            for idx, act in enumerate(pair):
                if act.kind == "switch" and act.switch_bench_idx is not None and 0 <= act.switch_bench_idx < len(bench):
                    incoming = bench[act.switch_bench_idx]
                    outgoing = actives[idx]
                    if outgoing is not None and not outgoing.fainted:
                        outgoing.protect_counter = 0
                        outgoing.first_turn = False
                        bench[act.switch_bench_idx] = outgoing
                    else:
                        bench.pop(act.switch_bench_idx)
                    incoming.first_turn = True
                    incoming.protect_counter = 0
                    actives[idx] = incoming
                    # Entry abilities (Intimidate / Drizzle / Drought / Hadron Engine / Grassy Surge)
                    if incoming.ability == "intimidate":
                        foes = nxt.opp_active if side == "my" else nxt.my_active
                        for f in foes:
                            if f is not None and not f.fainted and f.item != "clearamulet":
                                f.boosts["atk"] = max(-6, f.boosts.get("atk", 0) - 1)
                    elif incoming.ability == "drizzle":
                        nxt.weather, nxt.weather_turns = "rain", 5
                    elif incoming.ability in {"drought", "orichalcumpulse"}:
                        nxt.weather, nxt.weather_turns = "sun", 5
                    elif incoming.ability == "hadronengine":
                        nxt.terrain, nxt.terrain_turns = "electric", 5
                    elif incoming.ability == "grassysurge":
                        nxt.terrain, nxt.terrain_turns = "grassy", 5
                    elif incoming.ability == "psychicsurge":
                        nxt.terrain, nxt.terrain_turns = "psychic", 5
                elif act.kind == "move" and act.tera and actives[idx] is not None and not nxt.is_champions:
                    if side == "my" and not nxt.my_used_tera:
                        actives[idx].is_tera = True
                        nxt.my_used_tera = True
                    elif side == "opp" and not nxt.opp_used_tera:
                        actives[idx].is_tera = True
                        nxt.opp_used_tera = True
                elif act.kind == "move" and act.mega and actives[idx] is not None:
                    can_side_mega = (not nxt.my_used_mega) if side == "my" else (not nxt.opp_used_mega)
                    if can_side_mega and not actives[idx].is_mega:
                        m_info = get_mega_forme_info(actives[idx].species, actives[idx].item)
                        if m_info is not None:
                            mon_m = actives[idx]
                            mon_m.species = str(m_info["species"])
                            mon_m.is_mega = True
                            m_types = list(m_info["types"])
                            if len(m_types) >= 2:
                                mon_m.base_types = (m_types[0], m_types[1])
                            elif len(m_types) == 1:
                                mon_m.base_types = (m_types[0], None)
                            mon_m.ability = str(m_info["ability"] or mon_m.ability)
                            b_stats = dict(m_info["base_stats"] or {})
                            for sk in ("atk", "def", "spa", "spd", "spe"):
                                if sk in b_stats:
                                    if nxt.is_champions:
                                        sp = 24 if sk in {"atk", "spa", "spe"} else 16
                                        mon_m.stats[sk] = float(compute_champions_sp_stat(int(b_stats[sk]), sp, is_hp=False))
                                    else:
                                        ev = 180 if sk in {"atk", "spa", "spe"} else 120
                                        mon_m.stats[sk] = estimate_lv50_stat(int(b_stats[sk]), is_hp=False, ev_invest=ev)
                            if side == "my":
                                nxt.my_used_mega = True
                            else:
                                nxt.opp_used_mega = True
                            # Trigger Mega entry abilities
                            if mon_m.ability == "drought":
                                nxt.weather, nxt.weather_turns = "sun", 5
                            elif mon_m.ability == "drizzle":
                                nxt.weather, nxt.weather_turns = "rain", 5
                            elif mon_m.ability == "sandstream":
                                nxt.weather, nxt.weather_turns = "sand", 5
                            elif mon_m.ability == "snowwarning":
                                nxt.weather, nxt.weather_turns = "snow", 5
                            elif mon_m.ability == "electricsurge":
                                nxt.terrain, nxt.terrain_turns = "electric", 5
                            elif mon_m.ability == "intimidate":
                                foes = nxt.opp_active if side == "my" else nxt.my_active
                                for f in foes:
                                    if f is not None and not f.fainted and f.item != "clearamulet":
                                        f.boosts["atk"] = max(-6, f.boosts.get("atk", 0) - 1)

        # Protect states (weighted by 1 / 3^k)
        my_prot_prob = [
            get_protect_success_prob(nxt.my_active[i].protect_counter)
            if (my_pair[i].kind == "move" and my_pair[i].move is not None and my_pair[i].move.id in PROTECT_MOVES and nxt.my_active[i] is not None)
            else 0.0
            for i in range(2)
        ]
        opp_prot_prob = [
            get_protect_success_prob(nxt.opp_active[i].protect_counter)
            if (opp_pair[i].kind == "move" and opp_pair[i].move is not None and opp_pair[i].move.id in PROTECT_MOVES and nxt.opp_active[i] is not None)
            else 0.0
            for i in range(2)
        ]

        my_redirect = next((i for i, a in enumerate(my_pair) if a.move is not None and a.move.id in REDIRECTION_MOVES and nxt.my_active[i] is not None and not nxt.my_active[i].fainted), None)
        opp_redirect = next((i for i, a in enumerate(opp_pair) if a.move is not None and a.move.id in REDIRECTION_MOVES and nxt.opp_active[i] is not None and not nxt.opp_active[i].fainted), None)

        tr = nxt.trick_room_turns > 0
        actors: list[tuple[int, float, str, int, _SimSlotAction]] = []
        for idx, act in enumerate(my_pair):
            m = nxt.my_active[idx]
            if act.kind == "move" and act.move is not None and m is not None and not m.fainted:
                spe = self._eff_speed(m, nxt)
                actors.append((self._move_priority(act.move, m, nxt), -spe if tr else spe, "my", idx, act))
        for idx, act in enumerate(opp_pair):
            m = nxt.opp_active[idx]
            if act.kind == "move" and act.move is not None and m is not None and not m.fainted:
                spe = self._eff_speed(m, nxt)
                actors.append((self._move_priority(act.move, m, nxt), -spe if tr else spe, "opp", idx, act))
        actors.sort(key=lambda x: (x[0], x[1]), reverse=True)

        my_flinch = [False, False]
        opp_flinch = [False, False]

        for _, _, side, idx, act in actors:
            mon = nxt.my_active[idx] if side == "my" else nxt.opp_active[idx]
            if mon is None or mon.fainted or mon.hp <= 0.0 or act.move is None:
                continue
            if (side == "my" and my_flinch[idx]) or (side == "opp" and opp_flinch[idx]):
                continue
            if mon.status == Status.SLP:
                continue

            mv = act.move
            mid = mv.id
            if mid in PROTECT_MOVES:
                mon.protect_counter += 1
                continue
            mon.protect_counter = 0

            if mv.category == MoveCategory.STATUS:
                if mid == "tailwind":
                    if side == "my":
                        nxt.my_tailwind_turns = 4
                    else:
                        nxt.opp_tailwind_turns = 4
                elif mid == "trickroom":
                    nxt.trick_room_turns = 0 if nxt.trick_room_turns > 0 else 5
                elif mid == "reflect":
                    if side == "my":
                        nxt.my_reflect_turns = 5
                    else:
                        nxt.opp_reflect_turns = 5
                elif mid == "lightscreen":
                    if side == "my":
                        nxt.my_lightscreen_turns = 5
                    else:
                        nxt.opp_lightscreen_turns = 5
                elif mid == "nastyplot":
                    mon.boosts["spa"] = min(6, mon.boosts.get("spa", 0) + 2)
                elif mid == "swordsdance":
                    mon.boosts["atk"] = min(6, mon.boosts.get("atk", 0) + 2)
                elif mid == "calmmind":
                    mon.boosts["spa"] = min(6, mon.boosts.get("spa", 0) + 1)
                    mon.boosts["spd"] = min(6, mon.boosts.get("spd", 0) + 1)
                elif mid == "spore":
                    tgt = act.target_slot if act.target_slot in (0, 1) else 0
                    foes = nxt.opp_active if side == "my" else nxt.my_active
                    prot_p = opp_prot_prob[tgt] if side == "my" else my_prot_prob[tgt]
                    f = foes[tgt]
                    if f is not None and not f.fainted and prot_p < 0.5 and f.status is None:
                        if PokemonType.GRASS not in f.defensive_types() and f.item != "safetygoggles" and nxt.terrain != "electric":
                            f.status = Status.SLP
                continue

            # Damaging move
            if act.target_is_ally:
                continue
            foes = nxt.opp_active if side == "my" else nxt.my_active
            foe_prot = opp_prot_prob if side == "my" else my_prot_prob
            foe_redirect = opp_redirect if side == "my" else my_redirect
            foe_flinch = opp_flinch if side == "my" else my_flinch

            targets = [0, 1] if act.target_slot == -1 else [
                foe_redirect if foe_redirect is not None else (act.target_slot if act.target_slot in (0, 1) else 0)
            ]
            alive_tgts = sum(1 for t in targets if foes[t] is not None and not foes[t].fainted and foes[t].hp > 0.0)
            for t in targets:
                dfn = foes[t]
                if dfn is None or dfn.fainted or dfn.hp <= 0.0:
                    continue
                bypass = (mon.ability in {"unseenfist", "piercingdrill"} and mv.category == MoveCategory.PHYSICAL and mid not in {"earthquake", "rockslide"}) or mid == "feint"
                eff_mult = 1.0 if bypass else (1.0 - foe_prot[t])
                if eff_mult <= 0.01:
                    continue
                dmg = self._sim_damage(mon, dfn, mv, nxt, spread_alive=max(1, alive_tgts)) * eff_mult
                dfn.hp = max(0.0, dfn.hp - dmg)
                if dfn.hp <= 0.0:
                    dfn.fainted = True
                    if side == "my":
                        nxt.opp_fainted_total += 1
                    else:
                        nxt.my_fainted_total += 1
                elif mid == "fakeout" and mon.first_turn and dmg > 0 and dfn.item != "covertcloak" and dfn.ability not in {"innerfocus", "shielddust"}:
                    foe_flinch[t] = True
                elif mid in {"icywind", "electroweb"} and dmg > 0 and dfn.item != "clearamulet":
                    dfn.boosts["spe"] = max(-6, dfn.boosts.get("spe", 0) - 1)
                elif mid == "snarl" and dmg > 0 and dfn.item != "clearamulet":
                    dfn.boosts["spa"] = max(-6, dfn.boosts.get("spa", 0) - 1)

            if mid in {"dracometeor", "overheat", "leafstorm"}:
                mon.boosts["spa"] = max(-6, mon.boosts.get("spa", 0) - 2)
            elif mid == "closecombat":
                mon.boosts["def"] = max(-6, mon.boosts.get("def", 0) - 1)
                mon.boosts["spd"] = max(-6, mon.boosts.get("spd", 0) - 1)

        # End-of-turn: first_turn cleared, Grassy Terrain heal, timers tick down, fainted slots replaced from bench
        for m in nxt.my_active + nxt.opp_active:
            if m is not None and not m.fainted:
                m.first_turn = False
                if nxt.terrain == "grassy" and PokemonType.FLYING not in m.defensive_types() and m.ability != "levitate":
                    m.hp = min(1.0, m.hp + 0.0625)

        for idx in range(2):
            if nxt.my_active[idx] is not None and nxt.my_active[idx].fainted:
                nxt.my_active[idx] = nxt.my_bench.pop(0) if nxt.my_bench else None
                if nxt.my_active[idx] is not None:
                    nxt.my_active[idx].first_turn = True
            if nxt.opp_active[idx] is not None and nxt.opp_active[idx].fainted:
                nxt.opp_active[idx] = nxt.opp_bench.pop(0) if nxt.opp_bench else None
                if nxt.opp_active[idx] is not None:
                    nxt.opp_active[idx].first_turn = True

        nxt.weather_turns = max(0, nxt.weather_turns - 1)
        if nxt.weather_turns == 0:
            nxt.weather = None
        nxt.terrain_turns = max(0, nxt.terrain_turns - 1)
        if nxt.terrain_turns == 0:
            nxt.terrain = None
        nxt.trick_room_turns = max(0, nxt.trick_room_turns - 1)
        nxt.my_tailwind_turns = max(0, nxt.my_tailwind_turns - 1)
        nxt.opp_tailwind_turns = max(0, nxt.opp_tailwind_turns - 1)
        nxt.my_reflect_turns = max(0, nxt.my_reflect_turns - 1)
        nxt.my_lightscreen_turns = max(0, nxt.my_lightscreen_turns - 1)
        nxt.opp_reflect_turns = max(0, nxt.opp_reflect_turns - 1)
        nxt.opp_lightscreen_turns = max(0, nxt.opp_lightscreen_turns - 1)
        return nxt

    def _generate_branch_actions(self, st: _SimState, *, is_own: bool, max_joint: int = 3) -> list[tuple[_SimSlotAction, _SimSlotAction]]:
        """Generate top tactical joint actions at depth >= 2 for fast simultaneous Minimax branching."""
        actives = st.my_active if is_own else st.opp_active
        foes = st.opp_active if is_own else st.my_active
        bench = st.my_bench if is_own else st.opp_bench
        side_tw = st.my_tailwind_turns if is_own else st.opp_tailwind_turns

        per_slot: list[list[tuple[float, _SimSlotAction]]] = []
        for idx in range(2):
            mon = actives[idx]
            if mon is None or mon.fainted or mon.hp <= 0.0:
                per_slot.append([(0.0, _SimSlotAction(kind="pass", label_zh="跳过", label_en="Pass"))])
                continue
            opts: list[tuple[float, _SimSlotAction]] = []
            sp_zh = tr_species(mon.species, "zh")
            sp_en = tr_species(mon.species, "en")
            for mv in mon.moves[:4]:
                mid = mv.id
                mv_zh = tr_move(mid, "zh")
                mv_en = tr_move(mid, "en")
                if mv.category == MoveCategory.STATUS:
                    if mid in PROTECT_MOVES:
                        sc = (0.75 if mon.hp < 0.6 else 0.35) * get_protect_success_prob(mon.protect_counter)
                        opts.append((sc, _SimSlotAction("move", move=mv, label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                    elif mid == "tailwind" and side_tw == 0:
                        opts.append((1.35, _SimSlotAction("move", move=mv, label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                    elif mid == "trickroom" and st.trick_room_turns == 0:
                        opts.append((1.30, _SimSlotAction("move", move=mv, label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                    elif mid in REDIRECTION_MOVES:
                        opts.append((0.85, _SimSlotAction("move", move=mv, label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                    elif mid == "spore":
                        for t_i, f in enumerate(foes):
                            if f is not None and not f.fainted and f.status is None:
                                opts.append((1.20, _SimSlotAction("move", move=mv, target_slot=t_i, label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                else:
                    if mv.target in SPREAD_TARGETS:
                        alive_f = sum(1 for f in foes if f is not None and not f.fainted)
                        tot = sum(self._sim_damage(mon, f, mv, st, spread_alive=max(1, alive_f)) for f in foes if f is not None and not f.fainted)
                        opts.append((0.25 + 1.5 * tot, _SimSlotAction("move", move=mv, target_slot=-1, label_zh=f"{sp_zh}:{mv_zh}(范围)", label_en=f"{sp_en}:{mv_en}(Spread)")))
                    else:
                        for t_i, f in enumerate(foes):
                            if f is None or f.fainted:
                                continue
                            dmg = self._sim_damage(mon, f, mv, st, spread_alive=1)
                            bonus = 0.45 if (mid == "fakeout" and mon.first_turn and dmg > 0) else 0.0
                            t_zh = tr_species(f.species, "zh")
                            t_en = tr_species(f.species, "en")
                            opts.append((0.25 + 1.55 * dmg + bonus, _SimSlotAction("move", move=mv, target_slot=t_i, label_zh=f"{sp_zh}:{mv_zh}->{t_zh}", label_en=f"{sp_en}:{mv_en}->{t_en}")))
            if bench and mon.hp < 0.40:
                b_zh = tr_species(bench[0].species, "zh")
                b_en = tr_species(bench[0].species, "en")
                opts.append((0.45, _SimSlotAction("switch", switch_bench_idx=0, label_zh=f"换入{b_zh}", label_en=f"Switch {b_en}")))
            if not opts:
                opts.append((0.0, _SimSlotAction("pass", label_zh="跳过", label_en="Pass")))
            opts.sort(key=lambda x: x[0], reverse=True)
            per_slot.append(opts[:2])

        joint: list[tuple[float, tuple[_SimSlotAction, _SimSlotAction]]] = []
        for s0, a0 in per_slot[0]:
            for s1, a1 in per_slot[1]:
                if a0.kind == "switch" and a1.kind == "switch" and a0.switch_bench_idx == a1.switch_bench_idx:
                    continue
                sc = s0 + s1
                if a0.move and a1.move and a0.move.id in PROTECT_MOVES and a1.move.id in PROTECT_MOVES:
                    sc -= 0.7
                joint.append((sc, (a0, a1)))
        joint.sort(key=lambda x: x[0], reverse=True)
        return [pair for _, pair in joint[:max_joint]] or [(_SimSlotAction("pass"), _SimSlotAction("pass"))]

    def _search_recursive(
        self,
        st: _SimState,
        root_state: _SimState,
        depth_remaining: int,
        *,
        discount: float = 0.92,
    ) -> tuple[float, list[str], list[str]]:
        """Recursive simultaneous-move Zero-Sum Nash Minimax backup."""
        if (
            depth_remaining <= 0
            or st.my_fainted_total >= st.brought_size
            or st.opp_fainted_total >= st.brought_size
        ):
            return self._evaluate_state(st, root_state), [], []

        my_acts = self._generate_branch_actions(st, is_own=True, max_joint=3)
        opp_acts = self._generate_branch_actions(st, is_own=False, max_joint=3)

        mat = np.zeros((len(my_acts), len(opp_acts)), dtype=np.float64)
        child_pvs: dict[tuple[int, int], tuple[list[str], list[str]]] = {}

        for i, ma in enumerate(my_acts):
            for j, oa in enumerate(opp_acts):
                nxt = self._step_state(st, ma, oa)
                val, pv_zh, pv_en = self._search_recursive(nxt, root_state, depth_remaining - 1, discount=discount)
                mat[i, j] = discount * val
                child_pvs[(i, j)] = (pv_zh, pv_en)

        v_star, p_star, q_star = solve_zero_sum_nash(mat)
        bi = int(np.argmax(p_star))
        bj = int(np.argmax(q_star))
        sub_zh, sub_en = child_pvs[(bi, bj)]
        step_zh = f"己方[{my_acts[bi][0].label_zh} + {my_acts[bi][1].label_zh}] vs 对手[{opp_acts[bj][0].label_zh} + {opp_acts[bj][1].label_zh}]"
        step_en = f"P1[{my_acts[bi][0].label_en} + {my_acts[bi][1].label_en}] vs P2[{opp_acts[bj][0].label_en} + {opp_acts[bj][1].label_en}]"
        return float(v_star), [step_zh] + sub_zh, [step_en] + sub_en

    def evaluate_root_matrix_multistep(
        self,
        battle: DoubleBattle,
        my_root_plans: list[tuple[_SimSlotAction, _SimSlotAction]],
        opp_root_plans: list[tuple[_SimSlotAction, _SimSlotAction]],
        *,
        one_step_matrix: np.ndarray,
        depth: int = 2,
    ) -> tuple[np.ndarray, list[MultiStepPVLine]]:
        """Upgrade a 1-step root payoff matrix with multi-step Minimax-Nash continuation values.

        For ``depth == 1``, returns ``one_step_matrix`` directly.
        For ``depth >= 2``, simulates each (my_root, opp_root) cell into turn T+1 and backs up
        ``depth - 1`` additional simultaneous Nash-Minimax turns, blending 1-step Monte Carlo
        accuracy/RNG precision with multi-step tempo/setup/endgame foresight!
        """
        depth = max(1, min(3, int(depth)))
        M1 = np.asarray(one_step_matrix, dtype=np.float64)
        if depth <= 1 or battle.teampreview or M1.size == 0:
            return M1, []

        root_st = build_sim_state_from_battle(battle)
        m, n = M1.shape
        M_multi = np.zeros((m, n), dtype=np.float64)
        pv_store: dict[tuple[int, int], tuple[list[str], list[str]]] = {}

        for i in range(m):
            for j in range(n):
                nxt = self._step_state(root_st, my_root_plans[i], opp_root_plans[j])
                future_val, pv_zh, pv_en = self._search_recursive(nxt, root_st, depth - 1, discount=0.92)
                # Blend 1-step Monte Carlo RNG value (exact 16-roll/miss/crit) with multi-step Nash continuation
                M_multi[i, j] = 0.45 * M1[i, j] + 0.55 * future_val
                pv_store[(i, j)] = (pv_zh, pv_en)

        analysis = analyze_payoff_matrix(M_multi)
        q_star = np.asarray(analysis.col_nash_probs, dtype=np.float64)
        best_opp_j = int(np.argmax(q_star)) if len(q_star) else 0

        # Extract top 3 Principal Variation (PV) multi-step trajectories for UI explainability
        ranked_rows = sorted(
            analysis.surviving_rows or list(range(m)),
            key=lambda r: (analysis.row_nash_probs[r], analysis.row_nash_evs[r]),
            reverse=True,
        )[:3]
        pv_lines: list[MultiStepPVLine] = []
        for r in ranked_rows:
            sub_zh, sub_en = pv_store.get((r, best_opp_j), ([], []))
            t1_zh = f"T+1: 己方[{my_root_plans[r][0].label_zh} + {my_root_plans[r][1].label_zh}] vs 均衡应对[{opp_root_plans[best_opp_j][0].label_zh} + {opp_root_plans[best_opp_j][1].label_zh}]"
            t1_en = f"T+1: P1[{my_root_plans[r][0].label_en} + {my_root_plans[r][1].label_en}] vs Nash[{opp_root_plans[best_opp_j][0].label_en} + {opp_root_plans[best_opp_j][1].label_en}]"
            steps_zh = [t1_zh] + [f"T+{k+2}: {s}" for k, s in enumerate(sub_zh)]
            steps_en = [t1_en] + [f"T+{k+2}: {s}" for k, s in enumerate(sub_en)]
            pv_lines.append(
                MultiStepPVLine(
                    root_candidate_idx=r,
                    depth=depth,
                    nash_value=analysis.row_nash_evs[r],
                    maxmin_value=analysis.row_maxmin_values[r],
                    steps_zh=steps_zh,
                    steps_en=steps_en,
                )
            )
        return M_multi, pv_lines
