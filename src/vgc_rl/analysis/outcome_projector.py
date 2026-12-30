"""Stochastic Gen 9 VGC counterfactual outcome projector with Monte Carlo RNG & risk-aware audit.

Models the major sources of randomness & hidden information in Gen 9 VGC turns:
1. Official 16-roll damage variance (85%..100%).
2. Move accuracy / miss bimodal risk.
3. Critical hits (1/24 base, 1/8 high-crit, 1.0 guaranteed) ignoring screens / unfavorable boosts.
4. Consecutive Protect/Detect decay (1 / 3^k).
5. Secondary Flinch (Fake Out, Rock Slide, Icicle Crash, etc.) and 25% full Paralysis.
6. Hidden opponent Speed EV uncertainty [min_spe, max_spe] + Speed-tie coin flips.
7. Win-probability-adaptive risk scoring (CVaR_20 risk-aversion when ahead; P90 upside when behind).
"""

from __future__ import annotations

import itertools
import zlib
from dataclasses import dataclass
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
from poke_env.data import GenData

from vgc_rl.agents.game_theory import (
    MatrixGameAnalysis,
    MultiStepMinimaxPlanner,
    MultiStepPVLine,
    _SimSlotAction,
    analyze_payoff_matrix,
)
from vgc_rl.analysis.schema import (
    CandidateDecision,
    DecisionAudit,
    OpponentResponseCandidate,
    OutcomeBranch,
)
from vgc_rl.env.action_space import is_mega_action, is_switch_action, is_tera_action
from vgc_rl.i18n import tr_move, tr_species
from vgc_rl.vgc_mechanics import (
    DAMAGE_ROLLS_16,
    FLINCH_SECONDARY_PROBS,
    GUARANTEED_CRIT_MOVES,
    MULTI_HIT_MOVES,
    PROTECT_MOVES,
    REDIRECTION_MOVES,
    SPEED_CONTROL_MOVES,
    SPREAD_TARGETS,
    compute_champions_sp_stat,
    compute_type_multiplier,
    estimate_lv50_stat,
    estimate_vgc_damage_fraction,
    get_format_brought_size,
    get_mega_forme_info,
    get_merged_opponent_roster,
    get_move_crit_prob,
    get_move_effective_priority,
    get_protect_success_prob,
    get_revealed_opponent_mons,
    get_speed_ev_bounds,
    has_team_mega_evolved,
    is_champions_format,
    is_mega_species,
    is_mega_stone,
    is_protect_bypassed,
    is_spore_blocked,
    normalize_accuracy,
)


def compute_adaptive_risk_score(
    ev: float,
    cvar_20: float,
    upside_p90: float,
    win_prob: float,
) -> tuple[float, str]:
    """Compute win-probability-adaptive risk-sensitive decision score.

    - Ahead (win_prob >= 0.62): risk-averse ('Protect Lead') -> penalize downside tail (CVaR_20).
    - Behind (win_prob <= 0.38): risk-seeking ('Comeback') -> value high-roll upside (P90).
    - Even (0.38 < win_prob < 0.62): balanced ('Balanced') -> mild downside protection.
    """
    if win_prob >= 0.62:
        return float(ev + 0.35 * (cvar_20 - ev)), "Protect Lead"
    if win_prob <= 0.38:
        return float(ev + 0.30 * (upside_p90 - ev)), "Comeback"
    return float(ev + 0.15 * (cvar_20 - ev)), "Balanced"


@dataclass
class _SlotOrderPlan:
    kind: str  # "pass" | "switch" | "move"
    move: Optional[Move] = None
    target_slot: Optional[int] = None  # 0/1 on target side, or -1 for spread
    target_is_ally: bool = False
    tera: bool = False
    mega: bool = False
    switch_mon: Optional[Pokemon] = None
    label: str = "Pass"
    label_zh: str = "跳过"
    label_en: str = "Pass"


@dataclass
class _OppJointPlan:
    slot0: _SlotOrderPlan
    slot1: _SlotOrderPlan
    score: float
    description: str
    short_label: str
    description_zh: str = ""
    description_en: str = ""
    short_label_zh: str = ""
    short_label_en: str = ""


class VGCOutcomeProjector:
    """Projects stochastic 1-turn VGC outcomes across (Our Candidate x Opponent Response x RNG)."""

    def __init__(self, gen: int = 9, n_rollouts: int = 32) -> None:
        self.gen = gen
        self.n_rollouts = max(8, int(n_rollouts))
        self.type_chart = GenData.from_gen(gen).type_chart
        self.minimax_planner = MultiStepMinimaxPlanner(gen=gen)
        self.last_game_theory: Optional[dict[str, object]] = None

    def _type_mult(
        self,
        move_type: Optional[PokemonType],
        defender: Optional[Pokemon],
        defender_tera: bool = False,
        battle: Optional[DoubleBattle] = None,
    ) -> float:
        return compute_type_multiplier(
            move_type,
            defender,
            self.type_chart,
            battle=battle,
            defender_assume_tera=defender_tera,
        )

    def _estimate_damage_fraction(
        self,
        attacker: Pokemon,
        defender: Pokemon,
        move: Move,
        battle: DoubleBattle,
        *,
        attacker_tera: bool = False,
        defender_tera: bool = False,
        spread_targets_alive: int = 1,
        attacker_is_own: bool = True,
    ) -> float:
        return estimate_vgc_damage_fraction(
            attacker,
            defender,
            move,
            battle,
            self.type_chart,
            attacker_tera=attacker_tera,
            defender_tera=defender_tera,
            spread_targets_alive=spread_targets_alive,
            attacker_is_own=attacker_is_own,
        )

    def _decode_own_slot_plan(
        self, battle: DoubleBattle, action: int, pos: int
    ) -> _SlotOrderPlan:
        if action == 0:
            return _SlotOrderPlan(kind="pass", label="Pass")
        team_list = list(battle.team.values())
        if is_switch_action(action):
            mon = team_list[action - 1] if (action - 1) < len(team_list) else None
            return _SlotOrderPlan(
                kind="switch",
                switch_mon=mon,
                label=f"换{mon.species}" if mon else f"换#{action}",
            )

        active = battle.active_pokemon[pos]
        if active is None:
            return _SlotOrderPlan(kind="pass", label="Pass")

        move_idx = (action - 7) % 20 // 5
        target_code = (action - 7) % 5 - 2
        tera = is_tera_action(action)
        mega = is_mega_action(action)
        avail_ids = [m.id for m in battle.available_moves[pos]]
        known_moves = list(active.moves.values())[:4]
        known_ids = [m.id for m in known_moves]
        mvs = (
            battle.available_moves[pos]
            if len(avail_ids) == 1 and avail_ids[0] not in known_ids
            else known_moves
        )
        if move_idx >= len(mvs):
            return _SlotOrderPlan(kind="pass", label="Pass")
        mv = mvs[move_idx]

        tgt_slot: Optional[int] = None
        tgt_ally = False
        if target_code in (1, 2):
            tgt_slot = target_code - 1
        elif target_code in (-1, -2):
            tgt_slot = abs(target_code) - 1
            tgt_ally = True
        elif mv.target in SPREAD_TARGETS:
            tgt_slot = -1

        suffix = "[太晶]" if tera else ("[超级进化]" if mega else "")
        return _SlotOrderPlan(
            kind="move",
            move=mv,
            target_slot=tgt_slot,
            target_is_ally=tgt_ally,
            tera=tera,
            mega=mega,
            label=f"{mv.id}{suffix}",
        )

    def _generate_opponent_slot_plans(
        self, battle: DoubleBattle, opp_pos: int
    ) -> list[tuple[float, _SlotOrderPlan]]:
        opp = battle.opponent_active_pokemon[opp_pos]
        if opp is None or opp.fainted:
            return [(0.0, _SlotOrderPlan(kind="pass", label="Pass"))]

        my_active = battle.active_pokemon
        plans: list[tuple[float, _SlotOrderPlan]] = []

        known_moves = list(opp.moves.values())[:4]
        if not known_moves:
            sp_zh = tr_species(opp.species, "zh")
            sp_en = tr_species(opp.species, "en")
            plans.append(
                (
                    0.8,
                    _SlotOrderPlan(
                        kind="pass",
                        label=f"{sp_zh}:未知强攻",
                        label_zh=f"{sp_zh}:未知强攻",
                        label_en=f"{sp_en}:Attack",
                    ),
                )
            )
            return plans

        sp_zh = tr_species(opp.species, "zh")
        sp_en = tr_species(opp.species, "en")
        for mv in known_moves:
            mid = mv.id
            mv_zh = tr_move(mid, "zh")
            mv_en = tr_move(mid, "en")
            if mv.category == MoveCategory.STATUS:
                if mid in PROTECT_MOVES:
                    p_suc = get_protect_success_prob(opp.protect_counter)
                    sc = (1.05 if opp.current_hp_fraction < 0.65 else 0.55) * p_suc
                    plans.append((sc, _SlotOrderPlan(kind="move", move=mv, label=f"{sp_zh}:{mv_zh}", label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                elif mid == "tailwind":
                    sc = 1.65 if SideCondition.TAILWIND not in battle.opponent_side_conditions else -0.5
                    plans.append((sc, _SlotOrderPlan(kind="move", move=mv, label=f"{sp_zh}:{mv_zh}", label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                elif mid == "trickroom":
                    sc = 1.55 if Field.TRICK_ROOM not in battle.fields else -0.5
                    plans.append((sc, _SlotOrderPlan(kind="move", move=mv, label=f"{sp_zh}:{mv_zh}", label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                elif mid in REDIRECTION_MOVES:
                    plans.append((1.0, _SlotOrderPlan(kind="move", move=mv, label=f"{sp_zh}:{mv_zh}", label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
                elif mid == "spore":
                    for t_idx, my_mon in enumerate(my_active):
                        if my_mon is not None and not my_mon.fainted and not is_spore_blocked(my_mon, battle):
                            t_zh = tr_species(my_mon.species, "zh")
                            t_en = tr_species(my_mon.species, "en")
                            plans.append(
                                (
                                    1.45,
                                    _SlotOrderPlan(
                                        kind="move",
                                        move=mv,
                                        target_slot=t_idx,
                                        label=f"{sp_zh}:{mv_zh}->{t_zh}",
                                        label_zh=f"{sp_zh}:{mv_zh}->{t_zh}",
                                        label_en=f"{sp_en}:{mv_en}->{t_en}",
                                    ),
                                )
                            )
                else:
                    plans.append((0.6, _SlotOrderPlan(kind="move", move=mv, label=f"{sp_zh}:{mv_zh}", label_zh=f"{sp_zh}:{mv_zh}", label_en=f"{sp_en}:{mv_en}")))
            else:
                if mv.target in SPREAD_TARGETS:
                    alive_cnt = sum(1 for m in my_active if m is not None and not m.fainted)
                    dmg_sum = sum(
                        self._estimate_damage_fraction(
                            opp, m, mv, battle, spread_targets_alive=alive_cnt, attacker_is_own=False
                        )
                        for m in my_active
                        if m is not None and not m.fainted
                    )
                    plans.append(
                        (
                            0.4 + 1.5 * dmg_sum,
                            _SlotOrderPlan(
                                kind="move",
                                move=mv,
                                target_slot=-1,
                                label=f"{sp_zh}:{mv_zh}(范围)",
                                label_zh=f"{sp_zh}:{mv_zh}(范围)",
                                label_en=f"{sp_en}:{mv_en}(Spread)",
                            ),
                        )
                    )
                else:
                    for t_idx, my_mon in enumerate(my_active):
                        if my_mon is None or my_mon.fainted:
                            continue
                        dmg = self._estimate_damage_fraction(
                            opp, my_mon, mv, battle, attacker_is_own=False
                        )
                        bonus = 0.55 if (mid == "fakeout" and opp.first_turn and dmg > 0) else 0.0
                        t_zh = tr_species(my_mon.species, "zh")
                        t_en = tr_species(my_mon.species, "en")
                        plans.append(
                            (
                                0.35 + 1.6 * dmg + bonus,
                                _SlotOrderPlan(
                                    kind="move",
                                    move=mv,
                                    target_slot=t_idx,
                                    label=f"{sp_zh}:{mv_zh}->{t_zh}",
                                    label_zh=f"{sp_zh}:{mv_zh}->{t_zh}",
                                    label_en=f"{sp_en}:{mv_en}->{t_en}",
                                ),
                            )
                        )

        # Consider defensive switch / Intimidate pivot candidates from opponent's alive bench
        opp_active_bases = {
            (m.base_species or m.species).lower()
            for m in battle.opponent_active_pokemon
            if m is not None
        }
        opp_bench_cands: list[Pokemon] = []
        for m in get_revealed_opponent_mons(battle) + get_merged_opponent_roster(battle):
            k = (m.base_species or m.species).lower()
            if not m.fainted and k not in opp_active_bases and all((x.base_species or x.species).lower() != k for x in opp_bench_cands):
                opp_bench_cands.append(m)
        if opp_bench_cands:
            best_sw = max(
                opp_bench_cands,
                key=lambda bm: (1.0 if (bm.ability or "").lower() == "intimidate" else 0.0) + float(bm.current_hp_fraction or 1.0),
            )
            sw_zh = tr_species(best_sw.species, "zh")
            sw_en = tr_species(best_sw.species, "en")
            sw_score = 0.65 if (opp.current_hp_fraction < 0.45 or (best_sw.ability or "").lower() == "intimidate") else 0.35
            plans.append(
                (
                    sw_score,
                    _SlotOrderPlan(
                        kind="switch",
                        switch_mon=best_sw,
                        label=f"{sp_zh}:换入{sw_zh}",
                        label_zh=f"{sp_zh}:换入{sw_zh}",
                        label_en=f"{sp_en}:Switch->{sw_en}",
                    ),
                )
            )

        # If Champions format and opponent has not yet used Mega, annotate top attack with Mega option
        opp_can_mega = (
            is_champions_format(getattr(battle, "format", None))
            and not bool(getattr(battle, "opponent_used_mega_evolve", False))
            and not has_team_mega_evolved(battle.opponent_team.values())
            and not is_mega_species(opp.species)
            and is_mega_stone(opp.item)
        )
        if opp_can_mega and plans:
            top_sc, top_pl = max(plans, key=lambda x: x[0])
            if top_pl.kind == "move" and top_pl.move is not None:
                plans.append(
                    (
                        top_sc + 0.35,
                        _SlotOrderPlan(
                            kind="move",
                            move=top_pl.move,
                            target_slot=top_pl.target_slot,
                            target_is_ally=top_pl.target_is_ally,
                            mega=True,
                            label=f"{top_pl.label}[超级进化]",
                            label_zh=f"{top_pl.label_zh}[超级进化]",
                            label_en=f"{top_pl.label_en}[Mega]",
                        ),
                    )
                )

        plans.sort(key=lambda x: x[0], reverse=True)
        return plans[:4]

    def _predict_opponent_battle_plans(
        self, battle: DoubleBattle, top_m: int = 3
    ) -> list[tuple[float, _OppJointPlan]]:
        p0 = self._generate_opponent_slot_plans(battle, 0)
        p1 = self._generate_opponent_slot_plans(battle, 1)

        joint: list[_OppJointPlan] = []
        for s0, pl0 in p0:
            for s1, pl1 in p1:
                if pl0.mega and pl1.mega:
                    continue
                if pl0.kind == "switch" and pl1.kind == "switch" and pl0.switch_mon is not None and pl1.switch_mon is not None:
                    if (pl0.switch_mon.base_species or pl0.switch_mon.species).lower() == (pl1.switch_mon.base_species or pl1.switch_mon.species).lower():
                        continue
                sc = s0 + s1
                if (
                    pl0.move is not None
                    and pl1.move is not None
                    and pl0.move.id in PROTECT_MOVES
                    and pl1.move.id in PROTECT_MOVES
                ):
                    sc -= 0.7
                desc_zh = f"{pl0.label_zh} + {pl1.label_zh}"
                desc_en = f"{pl0.label_en} + {pl1.label_en}"
                short_zh = f"{pl0.label_zh.split(':')[-1][:12]} / {pl1.label_zh.split(':')[-1][:12]}"
                short_en = f"{pl0.label_en.split(':')[-1][:14]} / {pl1.label_en.split(':')[-1][:14]}"
                joint.append(
                    _OppJointPlan(
                        slot0=pl0,
                        slot1=pl1,
                        score=sc,
                        description=desc_zh,
                        short_label=short_zh,
                        description_zh=desc_zh,
                        description_en=desc_en,
                        short_label_zh=short_zh,
                        short_label_en=short_en,
                    )
                )

        joint.sort(key=lambda x: x.score, reverse=True)
        top = joint[:top_m]
        if not top:
            dummy = _OppJointPlan(
                slot0=_SlotOrderPlan("pass", label="Pass"),
                slot1=_SlotOrderPlan("pass", label="Pass"),
                score=0.0,
                description="对手未知应对",
                short_label="未知应对",
                description_zh="对手未知应对",
                description_en="Opponent Unknown Response",
                short_label_zh="未知应对",
                short_label_en="Unknown",
            )
            return [(1.0, dummy)]

        scores = np.array([j.score for j in top], dtype=np.float64)
        scores -= np.max(scores)
        probs = np.exp(scores * 1.4)
        probs /= np.sum(probs)
        return [(float(pr), plan) for pr, plan in zip(probs, top)]

    def _mega_virtual_mon(self, mon: Optional[Pokemon], battle: DoubleBattle, *, do_mega: bool) -> Optional[Pokemon]:
        """Return a lightweight Mega-Evolved Pokemon copy for accurate 1-ply damage/speed projection."""
        if mon is None or not do_mega or is_mega_species(mon.species):
            return mon
        m_info = get_mega_forme_info(mon.species, mon.item)
        if m_info is None:
            return mon
        virt = Pokemon(gen=self.gen, species=str(m_info["species"]))
        virt._current_hp = mon._current_hp
        virt._max_hp = mon._max_hp
        virt._status = mon._status
        virt._boosts = dict(mon.boosts or {})
        virt._item = mon.item
        virt._active_turns = getattr(mon, "_active_turns", 2)
        virt._protect_counter = getattr(mon, "_protect_counter", 0)
        virt._effects = dict(getattr(mon, "effects", None) or {})
        if m_info.get("ability"):
            virt._ability = str(m_info["ability"])
        # Recompute Lv.50 stats from Mega base stats preserving HP
        is_champ = is_champions_format(getattr(battle, "format", None))
        b_stats = dict(m_info.get("base_stats") or {})
        if mon.stats:
            new_stats = dict(mon.stats)
            for sk in ("atk", "def", "spa", "spd", "spe"):
                if sk in b_stats:
                    if is_champ:
                        sp = 24 if sk in {"atk", "spa", "spe"} else 16
                        new_stats[sk] = int(compute_champions_sp_stat(int(b_stats[sk]), sp, is_hp=False))
                    else:
                        ev = 180 if sk in {"atk", "spa", "spe"} else 120
                        new_stats[sk] = int(estimate_lv50_stat(int(b_stats[sk]), is_hp=False, ev_invest=ev))
            virt._stats = new_stats
        return virt

    def _simulate_battle_pair(
        self,
        battle: DoubleBattle,
        my_plans: tuple[_SlotOrderPlan, _SlotOrderPlan],
        opp_plan: _OppJointPlan,
        opp_idx: int,
        opp_prob: float,
    ) -> OutcomeBranch:
        """Run fast Monte Carlo stochastic rollouts over official Gen 9 VGC RNG & Speed-EV bounds."""
        my_eff_mons = [
            self._mega_virtual_mon(battle.active_pokemon[i], battle, do_mega=my_plans[i].mega)
            for i in range(2)
        ]
        opp_plans_pair = (opp_plan.slot0, opp_plan.slot1)
        opp_eff_mons = [
            self._mega_virtual_mon(battle.opponent_active_pokemon[i], battle, do_mega=opp_plans_pair[i].mega)
            for i in range(2)
        ]

        my_hp_base = [
            float(m.current_hp_fraction) if (m is not None and not m.fainted) else 0.0
            for m in my_eff_mons
        ]
        opp_hp_base = [
            float(m.current_hp_fraction) if (m is not None and not m.fainted) else 0.0
            for m in opp_eff_mons
        ]
        tr_active = Field.TRICK_ROOM in battle.fields

        # Precompute speed bounds & mean damage lookup table once before the Monte Carlo loop
        my_spe_bounds = [
            get_speed_ev_bounds(m, battle, is_own=True) if (m is not None and not m.fainted) else (0.0, 0.0, 0.0)
            for m in my_eff_mons
        ]
        opp_spe_bounds = [
            get_speed_ev_bounds(m, battle, is_own=False) if (m is not None and not m.fainted) else (0.0, 0.0, 0.0)
            for m in opp_eff_mons
        ]

        # Precompute nominal mean damage (at 0.925 roll) for every (side, actor_idx, target_idx, alive_cnt)
        dmg_cache: dict[tuple[str, int, int, int], float] = {}
        for side, plans_pair, atk_mons, def_mons, is_own in (
            ("my", my_plans, my_eff_mons, opp_eff_mons, True),
            ("opp", opp_plans_pair, opp_eff_mons, my_eff_mons, False),
        ):
            for idx, pl in enumerate(plans_pair):
                if pl.kind != "move" or pl.move is None or pl.move.category == MoveCategory.STATUS:
                    continue
                atk_m = atk_mons[idx]
                if atk_m is None or atk_m.fainted:
                    continue
                for t in range(2):
                    def_m = def_mons[t]
                    if def_m is None or def_m.fainted:
                        continue
                    for alive_cnt in (1, 2):
                        dmg_cache[(side, idx, t, alive_cnt)] = self._estimate_damage_fraction(
                            atk_m,
                            def_m,
                            pl.move,
                            battle,
                            attacker_tera=pl.tera if is_own else False,
                            spread_targets_alive=alive_cnt,
                            attacker_is_own=is_own,
                        )

        # Compute deterministic combined hit probability for our offensive moves
        hit_probs: list[float] = []
        for idx, pl in enumerate(my_plans):
            if pl.kind == "move" and pl.move is not None:
                if pl.move.id in PROTECT_MOVES:
                    m = battle.active_pokemon[idx]
                    hit_probs.append(get_protect_success_prob(m.protect_counter if m else 0))
                elif pl.move.category != MoveCategory.STATUS:
                    hit_probs.append(normalize_accuracy(pl.move.accuracy))
        combined_hit = float(np.prod(hit_probs)) if hit_probs else 1.0

        # Seeded RNG (Common Random Numbers) for stable, collision-free Monte Carlo EV/CVaR matrix comparison
        seed_key = f"{int(battle.turn)}|{opp_idx}|{my_plans[0].label}|{my_plans[1].label}|{opp_plan.slot0.label}|{opp_plan.slot1.label}".encode("utf-8")
        seed_val = zlib.crc32(seed_key) & 0xFFFFFFFF
        rng = np.random.default_rng(seed_val)

        n_sim = self.n_rollouts
        net_advs = np.zeros(n_sim, dtype=np.float64)
        my_hp_deltas = np.zeros(n_sim, dtype=np.float64)
        opp_hp_deltas = np.zeros(n_sim, dtype=np.float64)
        my_kos_arr = np.zeros(n_sim, dtype=np.float64)
        opp_kos_arr = np.zeros(n_sim, dtype=np.float64)
        miss_rolls = np.zeros(n_sim, dtype=np.float64)
        crit_rolls = np.zeros(n_sim, dtype=np.float64)
        flinch_para_rolls = np.zeros(n_sim, dtype=np.float64)
        notes_seen: list[str] = []

        my_redirect = next(
            (i for i, p in enumerate(my_plans) if p.move is not None and p.move.id in REDIRECTION_MOVES),
            None,
        )
        opp_redirect = next(
            (i for i, p in enumerate((opp_plan.slot0, opp_plan.slot1)) if p.move is not None and p.move.id in REDIRECTION_MOVES),
            None,
        )

        for sim_i in range(n_sim):
            my_hp = list(my_hp_base)
            opp_hp = list(opp_hp_base)
            my_hp_init = list(my_hp)
            opp_hp_init = list(opp_hp)

            # Consecutive Protect RNG (1 / 3^k)
            my_protected = [False, False]
            opp_protected = [False, False]
            for idx, pl in enumerate(my_plans):
                if pl.kind == "move" and pl.move is not None and pl.move.id in PROTECT_MOVES:
                    mon = battle.active_pokemon[idx]
                    p_suc = get_protect_success_prob(mon.protect_counter if mon else 0)
                    my_protected[idx] = bool(rng.random() < p_suc)
            for idx, pl in enumerate((opp_plan.slot0, opp_plan.slot1)):
                if pl.kind == "move" and pl.move is not None and pl.move.id in PROTECT_MOVES:
                    mon = battle.opponent_active_pokemon[idx]
                    p_suc = get_protect_success_prob(mon.protect_counter if mon else 0)
                    opp_protected[idx] = bool(rng.random() < p_suc)

            my_flinched = [False, False]
            opp_flinched = [False, False]
            tempo_bonus = 0.0

            # Sample turn order under hidden opponent Speed EV intervals + tiebreaker jitter
            actors: list[tuple[int, float, float, str, int, _SlotOrderPlan, Optional[Pokemon]]] = []
            for idx, pl in enumerate(my_plans):
                mon = battle.active_pokemon[idx]
                if pl.kind == "switch" and pl.switch_mon is not None:
                    my_hp[idx] = float(pl.switch_mon.current_hp_fraction)
                    my_hp_init[idx] = my_hp[idx]
                    actors.append((6, 999.0, float(rng.random()), "my", idx, pl, pl.switch_mon))
                elif pl.kind == "move" and pl.move is not None and mon is not None and not mon.fainted:
                    lo, _, hi = my_spe_bounds[idx]
                    spe = lo if hi <= lo + 1e-6 else float(rng.uniform(lo, hi))
                    prio = get_move_effective_priority(pl.move, mon, battle)
                    actors.append((prio, -spe if tr_active else spe, float(rng.random()), "my", idx, pl, mon))

            for idx, pl in enumerate((opp_plan.slot0, opp_plan.slot1)):
                mon = battle.opponent_active_pokemon[idx]
                if pl.kind == "move" and pl.move is not None and mon is not None and not mon.fainted:
                    lo, _, hi = opp_spe_bounds[idx]
                    spe = lo if hi <= lo + 1e-6 else float(rng.uniform(lo, hi))
                    prio = get_move_effective_priority(pl.move, mon, battle)
                    actors.append((prio, -spe if tr_active else spe, float(rng.random()), "opp", idx, pl, mon))

            actors.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)

            for _, _, _, side, idx, pl, mon in actors:
                if pl.kind != "move" or pl.move is None or mon is None:
                    continue
                if side == "my":
                    if my_hp[idx] <= 0.0 or my_flinched[idx]:
                        continue
                else:
                    if opp_hp[idx] <= 0.0 or opp_flinched[idx]:
                        continue

                # 25% full paralysis check
                if mon.status == Status.PAR and rng.random() < 0.25:
                    flinch_para_rolls[sim_i] = 1.0
                    continue

                mv = pl.move
                mid = mv.id
                acc = normalize_accuracy(mv.accuracy)

                if mv.category == MoveCategory.STATUS:
                    sign = 1.0 if side == "my" else -1.0
                    if mid == "tailwind":
                        tempo_bonus += sign * 0.28
                        if side == "my" and "开顺风" not in notes_seen:
                            notes_seen.append("开顺风")
                    elif mid == "trickroom":
                        tempo_bonus += sign * 0.30
                        if side == "my" and "开空间" not in notes_seen:
                            notes_seen.append("开空间")
                    elif mid in {"nastyplot", "calmmind", "swordsdance"}:
                        tempo_bonus += sign * 0.22
                    elif mid == "spore":
                        if rng.random() <= acc:
                            tgt = pl.target_slot if pl.target_slot in (0, 1) else 0
                            protected = opp_protected[tgt] if side == "my" else my_protected[tgt]
                            tgt_mon = battle.opponent_active_pokemon[tgt] if side == "my" else battle.active_pokemon[tgt]
                            if not protected and tgt_mon is not None and not is_spore_blocked(tgt_mon, battle):
                                tempo_bonus += sign * 0.32
                    continue

                # Damaging move with official 16-roll damage, accuracy, crit, & flinch RNG
                if side == "my":
                    if pl.target_is_ally:
                        continue
                    targets = [0, 1] if pl.target_slot == -1 else [
                        opp_redirect if opp_redirect is not None else (pl.target_slot if pl.target_slot in (0, 1) else 0)
                    ]
                    alive_targets = sum(1 for t in targets if opp_hp[t] > 0.0)
                    for t in targets:
                        def_mon = battle.opponent_active_pokemon[t]
                        if def_mon is None or opp_hp[t] <= 0.0:
                            continue
                        if opp_protected[t] and not is_protect_bypassed(mon, mv):
                            if "被守住" not in notes_seen:
                                notes_seen.append("被守住")
                            continue
                        if rng.random() > acc:
                            miss_rolls[sim_i] = 1.0
                            continue  # Miss!
                        mean_d = dmg_cache.get(("my", idx, t, max(1, alive_targets)), 0.0)
                        if mean_d <= 0.0:
                            continue
                        roll = float(DAMAGE_ROLLS_16[int(rng.integers(0, 16))])
                        dmg = mean_d * (roll / 0.925)
                        # Crit check (guaranteed crits already carry 1.5x in mean_d)
                        if mid not in GUARANTEED_CRIT_MOVES and rng.random() < get_move_crit_prob(mv):
                            dmg *= 1.5
                            crit_rolls[sim_i] = 1.0
                        if (def_mon.item or "").lower() == "focussash" and opp_hp[t] >= 0.999 and mid not in MULTI_HIT_MOVES:
                            dmg = min(dmg, 0.99)
                        opp_hp[t] = max(0.0, opp_hp[t] - dmg)
                        flinch_p = FLINCH_SECONDARY_PROBS.get(mid, 0.0)
                        if mid == "fakeout" and not mon.first_turn:
                            flinch_p = 0.0
                        if flinch_p > 0.0 and opp_hp[t] > 0.0 and rng.random() < flinch_p:
                            if (def_mon.item or "").lower() != "covertcloak" and (def_mon.ability or "").lower() not in {"innerfocus", "shielddust"}:
                                opp_flinched[t] = True
                                flinch_para_rolls[sim_i] = 1.0
                else:
                    targets = [0, 1] if pl.target_slot == -1 else [
                        my_redirect if my_redirect is not None else (pl.target_slot if pl.target_slot in (0, 1) else 0)
                    ]
                    alive_targets = sum(1 for t in targets if my_hp[t] > 0.0)
                    for t in targets:
                        def_mon = battle.active_pokemon[t]
                        if def_mon is None or my_hp[t] <= 0.0:
                            continue
                        if my_protected[t] and not is_protect_bypassed(mon, mv):
                            tempo_bonus += 0.12
                            continue
                        if rng.random() > acc:
                            miss_rolls[sim_i] = 1.0
                            continue
                        mean_d = dmg_cache.get(("opp", idx, t, max(1, alive_targets)), 0.0)
                        if mean_d <= 0.0:
                            continue
                        roll = float(DAMAGE_ROLLS_16[int(rng.integers(0, 16))])
                        dmg = mean_d * (roll / 0.925)
                        if mid not in GUARANTEED_CRIT_MOVES and rng.random() < get_move_crit_prob(mv):
                            dmg *= 1.5
                            crit_rolls[sim_i] = 1.0
                        if (def_mon.item or "").lower() == "focussash" and my_hp[t] >= 0.999 and mid not in MULTI_HIT_MOVES:
                            dmg = min(dmg, 0.99)
                        my_hp[t] = max(0.0, my_hp[t] - dmg)
                        flinch_p = FLINCH_SECONDARY_PROBS.get(mid, 0.0)
                        if mid == "fakeout" and not mon.first_turn:
                            flinch_p = 0.0
                        if flinch_p > 0.0 and my_hp[t] > 0.0 and rng.random() < flinch_p:
                            if (def_mon.item or "").lower() != "covertcloak" and (def_mon.ability or "").lower() not in {"innerfocus", "shielddust"}:
                                my_flinched[t] = True
                                flinch_para_rolls[sim_i] = 1.0

            my_d = sum(my_hp[i] - my_hp_init[i] for i in range(2))
            opp_d = sum(opp_hp[i] - opp_hp_init[i] for i in range(2))
            my_k = sum(1 for i in range(2) if my_hp_init[i] > 0.0 and my_hp[i] <= 0.0)
            opp_k = sum(1 for i in range(2) if opp_hp_init[i] > 0.0 and opp_hp[i] <= 0.0)

            my_hp_deltas[sim_i] = my_d
            opp_hp_deltas[sim_i] = opp_d
            my_kos_arr[sim_i] = my_k
            opp_kos_arr[sim_i] = opp_k
            net_advs[sim_i] = (-opp_d) + my_d + 0.45 * (opp_k - my_k) + tempo_bonus

        mean_adv = float(np.mean(net_advs))
        std_adv = float(np.std(net_advs))
        sorted_adv = np.sort(net_advs)
        tail_k = max(1, int(round(0.20 * n_sim)))
        cvar_20 = float(np.mean(sorted_adv[:tail_k]))
        roll_p10 = float(np.percentile(net_advs, 10))
        upside_p90 = float(np.percentile(net_advs, 90))
        ko_prob = float(np.mean(opp_kos_arr >= 1.0))
        miss_rate = float(np.mean(miss_rolls))
        crit_rate = float(np.mean(crit_rolls))
        flinch_para_rate = float(np.mean(flinch_para_rolls))

        rng_parts_zh: list[str] = [f"乱数区间[{roll_p10:+.2f},{upside_p90:+.2f}]"]
        rng_parts_en: list[str] = [f"P10..90[{roll_p10:+.2f},{upside_p90:+.2f}]"]
        if miss_rate > 0.01:
            rng_parts_zh.append(f"Miss率{int(round(miss_rate*100))}%")
            rng_parts_en.append(f"Miss {int(round(miss_rate*100))}%")
        if crit_rate > 0.01:
            rng_parts_zh.append(f"暴击{int(round(crit_rate*100))}%")
            rng_parts_en.append(f"Crit {int(round(crit_rate*100))}%")
        if flinch_para_rate > 0.01:
            rng_parts_zh.append(f"畏缩/麻痹{int(round(flinch_para_rate*100))}%")
            rng_parts_en.append(f"Flinch/Par {int(round(flinch_para_rate*100))}%")
        rng_note_zh = " · ".join(rng_parts_zh)
        rng_note_en = " | ".join(rng_parts_en)

        mean_my_d = float(np.mean(my_hp_deltas))
        mean_opp_d = float(np.mean(opp_hp_deltas))
        my_kos_int = int(round(float(np.mean(my_kos_arr))))
        opp_kos_int = int(round(float(np.mean(opp_kos_arr))))

        net_hp_pct = int(round(((-mean_opp_d) + mean_my_d) * 100))
        parts_zh = [f"{net_hp_pct:+d}%HP"]
        parts_en = [f"{net_hp_pct:+d}%HP"]
        if ko_prob >= 0.95:
            parts_zh.append(f"稳击倒{max(1, opp_kos_int)}")
            parts_en.append(f"{max(1, opp_kos_int)}KO")
        elif ko_prob >= 0.15:
            parts_zh.append(f"KO率{int(round(ko_prob*100))}%")
            parts_en.append(f"{int(round(ko_prob*100))}%KO")
        if my_kos_int > 0:
            parts_zh.append(f"己倒{my_kos_int}")
            parts_en.append(f"-{my_kos_int}Ally")
        if combined_hit < 0.99:
            parts_zh.append(f"命中{int(round(combined_hit*100))}%")
            parts_en.append(f"{int(round(combined_hit*100))}%Hit")
        elif notes_seen:
            parts_zh.append(notes_seen[0])
            en_note = {"开顺风": "TW", "开空间": "TR", "被守住": "Blocked"}.get(notes_seen[0], notes_seen[0])
            parts_en.append(en_note)

        sum_zh = " | ".join(parts_zh)
        sum_en = " | ".join(parts_en)

        return OutcomeBranch(
            opp_response_idx=opp_idx,
            opp_response_desc=opp_plan.description,
            opp_response_prob=opp_prob,
            branch_label=f"命中 {int(round(combined_hit*100))}% | σ={std_adv:.2f}",
            hit_prob=combined_hit,
            my_hp_delta=mean_my_d,
            opp_hp_delta=mean_opp_d,
            my_kos=my_kos_int,
            opp_kos=opp_kos_int,
            net_advantage=mean_adv,
            summary=sum_zh,
            summary_zh=sum_zh,
            summary_en=sum_en,
            cvar_20=cvar_20,
            std_advantage=std_adv,
            ko_prob=ko_prob,
            upside_p90=upside_p90,
            miss_rate=miss_rate,
            crit_rate=crit_rate,
            flinch_para_rate=flinch_para_rate,
            roll_p10=roll_p10,
            roll_p90=upside_p90,
            rng_note_zh=rng_note_zh,
            rng_note_en=rng_note_en,
        )

    def _project_teampreview(
        self,
        battle: DoubleBattle,
        candidates: list[CandidateDecision],
    ) -> list[OpponentResponseCandidate]:
        opp_team = get_merged_opponent_roster(battle)
        my_team = list(battle.team.values())

        if len(opp_team) >= 2:
            opp_pairs = list(itertools.combinations(range(len(opp_team)), 2))
            scored_opp = []
            for i, j in opp_pairs:
                bst_i = sum((opp_team[i].base_stats or {}).values())
                bst_j = sum((opp_team[j].base_stats or {}).values())
                m_i = {m.id for m in opp_team[i].moves.values()}
                m_j = {m.id for m in opp_team[j].moves.values()}
                syn = (bst_i + bst_j) / 600.0
                if (m_i | m_j) & SPEED_CONTROL_MOVES:
                    syn += 0.4
                if "fakeout" in (m_i | m_j):
                    syn += 0.3
                scored_opp.append((syn, i, j))
            scored_opp.sort(key=lambda x: x[0], reverse=True)
            top_opp = scored_opp[:3]
        else:
            top_opp = [(1.0, 0, 0)]

        scores = np.array([x[0] for x in top_opp], dtype=np.float64)
        probs = np.exp(scores - np.max(scores))
        probs /= np.sum(probs)

        opp_resp_list: list[OpponentResponseCandidate] = []
        for idx, ((_, oi, oj), pr) in enumerate(zip(top_opp, probs)):
            s_i_zh = tr_species(opp_team[oi].species, "zh") if oi < len(opp_team) else "?"
            s_j_zh = tr_species(opp_team[oj].species, "zh") if oj < len(opp_team) else "?"
            s_i_en = tr_species(opp_team[oi].species, "en") if oi < len(opp_team) else "?"
            s_j_en = tr_species(opp_team[oj].species, "en") if oj < len(opp_team) else "?"
            opp_resp_list.append(
                OpponentResponseCandidate(
                    rank=idx + 1,
                    description=f"对手首发: {s_i_zh} + {s_j_zh}",
                    short_label=f"{s_i_zh[:8]}+{s_j_zh[:8]}",
                    prob=float(pr),
                    description_zh=f"对手首发: {s_i_zh} + {s_j_zh}",
                    description_en=f"Opp Leads: {s_i_en} + {s_j_en}",
                    short_label_zh=f"{s_i_zh[:8]}+{s_j_zh[:8]}",
                    short_label_en=f"{s_i_en[:10]}+{s_j_en[:10]}",
                )
            )

        for cand in candidates:
            a0, a1 = cand.action
            m0 = my_team[a0 - 1] if 1 <= a0 <= len(my_team) else None
            m1 = my_team[a1 - 1] if 1 <= a1 <= len(my_team) else None
            pair_mons = [m for m in (m0, m1) if m is not None]

            branches: list[OutcomeBranch] = []
            for o_idx, ((_, oi, oj), pr) in enumerate(zip(top_opp, probs)):
                opp_pair = [opp_team[k] for k in (oi, oj) if k < len(opp_team)]
                off_adv = 0.0
                def_risk = 0.0
                for my_m in pair_mons:
                    for op_m in opp_pair:
                        best_eff = max(
                            [
                                self._type_mult(mv.type, op_m)
                                for mv in my_m.moves.values()
                                if mv.category != MoveCategory.STATUS and mv.base_power > 0
                            ]
                            or [1.0]
                        )
                        worst_def = max(
                            [
                                self._type_mult(t, my_m)
                                for t in (op_m.type_1, op_m.type_2)
                                if t is not None
                            ]
                            or [1.0]
                        )
                        off_adv += (best_eff - 1.0) * 0.35
                        def_risk += (worst_def - 1.0) * 0.30

                mids = set().union(*[{m.id for m in x.moves.values()} for x in pair_mons]) if pair_mons else set()
                syn_bonus = (0.20 if (mids & SPEED_CONTROL_MOVES) else 0.0) + (0.15 if "fakeout" in mids else 0.0)
                raw_net = (off_adv - def_risk) * 0.45 + syn_bonus - 0.35
                net = float(np.clip(raw_net, -1.0, 1.0))
                label = "优势对位" if net >= 0.25 else ("均势对位" if net >= -0.20 else "劣势对位")
                label_en = "Favorable" if net >= 0.25 else ("Even" if net >= -0.20 else "Unfavorable")
                branches.append(
                    OutcomeBranch(
                        opp_response_idx=o_idx,
                        opp_response_desc=opp_resp_list[o_idx].description,
                        opp_response_prob=float(pr),
                        branch_label="对位评估",
                        hit_prob=1.0,
                        my_hp_delta=0.0,
                        opp_hp_delta=0.0,
                        my_kos=0,
                        opp_kos=0,
                        net_advantage=net,
                        summary=label,
                        summary_zh=label,
                        summary_en=label_en,
                        cvar_20=net,
                        std_advantage=0.0,
                        ko_prob=0.0,
                        upside_p90=net,
                    )
                )

            cand.outcomes_vs_opp = branches
            evs = [b.net_advantage for b in branches]
            cand.expected_outcome_score = float(sum(b.opp_response_prob * b.net_advantage for b in branches))
            cand.worst_case_score = float(min(evs)) if evs else 0.0
            cand.best_case_score = float(max(evs)) if evs else 0.0
            cand.cvar_20_score = cand.worst_case_score
            cand.volatility = float(np.std(evs)) if len(evs) > 1 else 0.0
            cand.adaptive_risk_score = cand.expected_outcome_score
            cand.hit_reliability = 1.0

        return opp_resp_list

    def _resolve_bench_index(
        self, battle: DoubleBattle, target_mon: Pokemon, *, is_own: bool
    ) -> int:
        """Resolve exact index inside build_sim_state_from_battle's bench list (fixes hardcoded 0 bug)."""
        brought_size = get_format_brought_size(battle)
        target_key = (target_mon.base_species or target_mon.species).lower()
        if is_own:
            active_bases = {(m.base_species or m.species).lower() for m in battle.active_pokemon if m is not None}
            own_brought = [m for m in battle.team.values() if m.selected_in_teampreview]
            if len(own_brought) < brought_size:
                own_brought = list(battle.team.values())[:brought_size]
            bench_keys = [
                (m.base_species or m.species).lower()
                for m in own_brought[:brought_size]
                if not m.fainted and (m.base_species or m.species).lower() not in active_bases
            ]
        else:
            active_bases = {(m.base_species or m.species).lower() for m in battle.opponent_active_pokemon if m is not None}
            bench_keys = []
            seen: set[str] = set(active_bases)
            for m in get_revealed_opponent_mons(battle) + get_merged_opponent_roster(battle):
                k = (m.base_species or m.species).lower()
                if not m.fainted and k not in seen:
                    bench_keys.append(k)
                    seen.add(k)
        for i, k in enumerate(bench_keys):
            if k == target_key:
                return i
        return 0

    def _plan_to_sim_action(
        self, battle: DoubleBattle, pl: _SlotOrderPlan, *, is_own: bool
    ) -> _SimSlotAction:
        if pl.kind == "switch" and pl.switch_mon is not None:
            sp_zh = tr_species(pl.switch_mon.species, "zh")
            sp_en = tr_species(pl.switch_mon.species, "en")
            bench_idx = self._resolve_bench_index(battle, pl.switch_mon, is_own=is_own)
            return _SimSlotAction(
                kind="switch",
                switch_bench_idx=bench_idx,
                label_zh=f"换入{sp_zh}",
                label_en=f"Switch {sp_en}",
            )
        if pl.kind == "move" and pl.move is not None:
            mv_zh = tr_move(pl.move.id, "zh")
            mv_en = tr_move(pl.move.id, "en")
            g_zh = "[太晶]" if pl.tera else ("[超级进化]" if pl.mega else "")
            g_en = "[Tera]" if pl.tera else ("[Mega]" if pl.mega else "")
            return _SimSlotAction(
                kind="move",
                move=pl.move,
                target_slot=pl.target_slot,
                target_is_ally=pl.target_is_ally,
                tera=pl.tera,
                mega=pl.mega,
                label_zh=f"{mv_zh}{g_zh}",
                label_en=f"{mv_en}{g_en}",
            )
        return _SimSlotAction(kind="pass", label_zh="跳过", label_en="Pass")

    def project_and_audit(
        self,
        battle: DoubleBattle,
        candidates: list[CandidateDecision],
        *,
        joint_entropy: float,
        heuristic_best_action: Optional[tuple[int, int]] = None,
        win_prob: float = 0.5,
        value_std: float = 0.0,
        lookahead_depth: int = 1,
        risk_mode: str = "auto",
        top_m_opp: int = 5,
    ) -> tuple[list[OpponentResponseCandidate], DecisionAudit]:
        """Populate stochastic Monte Carlo outcomes + multi-step Minimax-Nash + IESDS audit."""
        eff_win_prob = {
            "protect_lead": 0.80,
            "balanced": 0.50,
            "comeback": 0.20,
        }.get(risk_mode, win_prob)

        pv_lines: list[MultiStepPVLine] = []
        gt_analysis: Optional[MatrixGameAnalysis] = None

        if battle.teampreview:
            opp_responses = self._project_teampreview(battle, candidates)
            risk_regime = "Balanced"
            if candidates and opp_responses:
                mat = np.array(
                    [[b.net_advantage for b in c.outcomes_vs_opp] for c in candidates],
                    dtype=np.float64,
                )
                gt_analysis = analyze_payoff_matrix(mat)
        else:
            opp_plans = self._predict_opponent_battle_plans(battle, top_m=max(3, top_m_opp))
            opp_responses = [
                OpponentResponseCandidate(
                    rank=i + 1,
                    description=plan.description,
                    short_label=plan.short_label,
                    prob=prob,
                    description_zh=plan.description_zh,
                    description_en=plan.description_en,
                    short_label_zh=plan.short_label_zh,
                    short_label_en=plan.short_label_en,
                )
                for i, (prob, plan) in enumerate(opp_plans)
            ]

            risk_regime = "Balanced"
            my_root_sim_plans: list[tuple[_SimSlotAction, _SimSlotAction]] = []
            opp_root_sim_plans: list[tuple[_SimSlotAction, _SimSlotAction]] = [
                (
                    self._plan_to_sim_action(battle, plan.slot0, is_own=False),
                    self._plan_to_sim_action(battle, plan.slot1, is_own=False),
                )
                for _, plan in opp_plans
            ]

            mat_1step = np.zeros((len(candidates), len(opp_plans)), dtype=np.float64)
            for r_i, cand in enumerate(candidates):
                p0 = self._decode_own_slot_plan(battle, cand.action[0], 0)
                p1 = self._decode_own_slot_plan(battle, cand.action[1], 1)
                my_root_sim_plans.append(
                    (
                        self._plan_to_sim_action(battle, p0, is_own=True),
                        self._plan_to_sim_action(battle, p1, is_own=True),
                    )
                )
                branches = [
                    self._simulate_battle_pair(battle, (p0, p1), plan, idx, prob)
                    for idx, (prob, plan) in enumerate(opp_plans)
                ]
                cand.outcomes_vs_opp = branches
                for c_i, br in enumerate(branches):
                    mat_1step[r_i, c_i] = br.net_advantage

            # Multi-step Minimax-Nash backup (depth 2 or 3)
            eff_depth = max(1, min(3, int(lookahead_depth)))
            if eff_depth >= 2 and len(candidates) > 0 and len(opp_plans) > 0:
                mat_eval, pv_lines = self.minimax_planner.evaluate_root_matrix_multistep(
                    battle,
                    my_root_sim_plans,
                    opp_root_sim_plans,
                    one_step_matrix=mat_1step,
                    depth=eff_depth,
                )
                # Update branch net_advantage with multi-step continuation while keeping 1-step HP/KO summaries
                for r_i, cand in enumerate(candidates):
                    for c_i, br in enumerate(cand.outcomes_vs_opp):
                        delta_future = float(mat_eval[r_i, c_i] - mat_1step[r_i, c_i])
                        br.net_advantage = float(mat_eval[r_i, c_i])
                        br.cvar_20 = float(br.cvar_20 + 0.55 * delta_future)
                        br.upside_p90 = float(br.upside_p90 + 0.55 * delta_future)
            else:
                mat_eval = mat_1step

            gt_analysis = analyze_payoff_matrix(mat_eval)
            col_nash = gt_analysis.col_nash_probs if gt_analysis.col_nash_probs else [o.prob for o in opp_responses]

            for r_i, cand in enumerate(candidates):
                branches = cand.outcomes_vs_opp
                # Blend opponent heuristic prior with rational Nash column strategy for robust EV
                ev_prior = float(sum(b.opp_response_prob * b.net_advantage for b in branches))
                ev_nash = float(sum(col_nash[c_i] * b.net_advantage for c_i, b in enumerate(branches)))
                ev = 0.50 * ev_prior + 0.50 * ev_nash
                cvar_20 = float(sum(b.opp_response_prob * b.cvar_20 for b in branches))
                upside_p90 = float(sum(b.opp_response_prob * b.upside_p90 for b in branches))
                within_var = sum(b.opp_response_prob * (b.std_advantage ** 2) for b in branches)
                between_var = sum(b.opp_response_prob * ((b.net_advantage - ev) ** 2) for b in branches)
                total_std = float(np.sqrt(max(0.0, within_var + between_var)))

                cand.expected_outcome_score = ev
                cand.cvar_20_score = cvar_20
                cand.volatility = total_std
                cand.worst_case_score = float(gt_analysis.row_maxmin_values[r_i]) if r_i < len(gt_analysis.row_maxmin_values) else (float(min(b.cvar_20 for b in branches)) if branches else 0.0)
                cand.best_case_score = float(max(b.upside_p90 for b in branches)) if branches else 0.0
                cand.hit_reliability = float(
                    sum(b.opp_response_prob * b.hit_prob for b in branches)
                ) if branches else 1.0
                adapt_sc, risk_regime = compute_adaptive_risk_score(ev, cvar_20, upside_p90, eff_win_prob)
                cand.adaptive_risk_score = adapt_sc

        self.last_game_theory = (
            {
                **gt_analysis.to_dict(),
                "lookahead_depth": max(1, min(3, int(lookahead_depth))),
                "risk_regime": risk_regime,
                "pv_lines": [pv.to_dict() for pv in pv_lines],
            }
            if gt_analysis is not None
            else None
        )

        # Persist Nash / Max-Min / IESDS fields directly onto CandidateDecision & OpponentResponseCandidate
        if gt_analysis is not None:
            elim_r_map = {e.index: e.dominated_by for e in gt_analysis.eliminated_rows}
            elim_c_map = {e.index: e.dominated_by for e in gt_analysis.eliminated_cols}
            for r_i, cand in enumerate(candidates):
                if r_i < len(gt_analysis.row_nash_probs):
                    cand.nash_prob = float(gt_analysis.row_nash_probs[r_i])
                if r_i < len(gt_analysis.row_maxmin_values):
                    cand.maxmin_value = float(gt_analysis.row_maxmin_values[r_i])
                if r_i < len(gt_analysis.row_nash_evs):
                    cand.nash_ev = float(gt_analysis.row_nash_evs[r_i])
                cand.is_dominated = r_i in elim_r_map
                cand.dominated_by = elim_r_map.get(r_i)
            for c_i, ores in enumerate(opp_responses):
                if c_i < len(gt_analysis.col_nash_probs):
                    ores.nash_prob = float(gt_analysis.col_nash_probs[c_i])
                ores.is_dominated = c_i in elim_c_map
                ores.dominated_by = elim_c_map.get(c_i)

        chosen = next((c for c in candidates if c.is_chosen), candidates[0])
        score_fn = (lambda c: c.expected_outcome_score) if battle.teampreview else (lambda c: c.adaptive_risk_score)
        best_ev_cand = max(candidates, key=score_fn)
        regret = max(0.0, score_fn(best_ev_cand) - score_fn(chosen))
        spread = chosen.best_case_score - chosen.worst_case_score
        agreement = heuristic_best_action is not None and chosen.action == heuristic_best_action

        if chosen.hit_reliability < 0.85 or chosen.volatility > 0.45 or spread > 0.95 or chosen.worst_case_score < -0.75:
            risk_level = "High"
        elif chosen.hit_reliability < 0.95 or chosen.volatility > 0.22 or spread > 0.50:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        notes: list[str] = []
        notes_en: list[str] = []
        best_zh = best_ev_cand.short_label_zh or best_ev_cand.short_label
        best_en = best_ev_cand.short_label_en or best_ev_cand.short_label
        if regret <= 0.12:
            if risk_level == "High":
                tag = "Risky"
                notes.append(
                    f"期望收益领先（遗憾值 {regret:.2f}），但随机波动较高（命中 {chosen.hit_reliability*100:.0f}%，CVaR20={chosen.cvar_20_score:+.2f}，σ={chosen.volatility:.2f}）。"
                )
                notes_en.append(
                    f"Strong EV (Regret {regret:.2f}), but high RNG variance (Hit {chosen.hit_reliability*100:.0f}%, CVaR20={chosen.cvar_20_score:+.2f}, σ={chosen.volatility:.2f})."
                )
            elif not agreement and chosen.expected_outcome_score >= best_ev_cand.expected_outcome_score - 0.05:
                tag = "Creative"
                notes.append(f"策略给出了不同于常规启发式的协同方案，蒙特卡洛推演期望收益极佳（EV={chosen.expected_outcome_score:+.2f}，CVaR={chosen.cvar_20_score:+.2f}）。")
                notes_en.append(f"Creative synergy line differing from heuristic baseline with strong Monte Carlo EV ({chosen.expected_outcome_score:+.2f}, CVaR={chosen.cvar_20_score:+.2f}).")
            else:
                tag = "Optimal"
                notes.append(f"模型决策与反事实最优方案一致（EV={chosen.expected_outcome_score:+.2f}，CVaR20={chosen.cvar_20_score:+.2f}，遗憾值 {regret:.2f}）。")
                notes_en.append(f"Matches counterfactual optimal line (EV={chosen.expected_outcome_score:+.2f}, CVaR20={chosen.cvar_20_score:+.2f}, Regret={regret:.2f}).")
        elif regret <= 0.35:
            tag = "Risky" if risk_level == "High" else "Good"
            notes.append(f"选择处于合理区间（遗憾值 {regret:.2f}）；风险自适应最优替代为“{best_zh}”（EV={best_ev_cand.expected_outcome_score:+.2f}）。")
            notes_en.append(f"Reasonable line (Regret {regret:.2f}); best risk-adjusted alternative: '{best_en}' (EV={best_ev_cand.expected_outcome_score:+.2f}).")
        elif regret <= 0.70:
            tag = "Suboptimal"
            notes.append(f"次优决策（遗憾值 {regret:.2f}）：更优候选“{best_zh}”期望收益高出 +{regret:.2f}。")
            notes_en.append(f"Suboptimal line (Regret {regret:.2f}): '{best_en}' yields +{regret:.2f} higher EV.")
        else:
            tag = "Blunder"
            notes.append(f"疑似失误（遗憾值 {regret:.2f}）：所选方案 EV={chosen.expected_outcome_score:+.2f}，显著低于“{best_zh}”（EV={best_ev_cand.expected_outcome_score:+.2f}）。")
            notes_en.append(f"Likely blunder (Regret {regret:.2f}): chosen EV={chosen.expected_outcome_score:+.2f} vs '{best_en}' EV={best_ev_cand.expected_outcome_score:+.2f}.")

        regime_zh = {"Protect Lead": "优势求稳 (CVaR)", "Comeback": "劣势搏杀 (P90)", "Balanced": "均势平衡"}.get(risk_regime, risk_regime)
        notes.append(f"当前风险偏好模式：{regime_zh}（价值分布标准差 σ_V={value_std:.2f}，联合熵 H={joint_entropy:.2f}）。")
        notes_en.append(f"Risk regime: {risk_regime} (Critic σ_V={value_std:.2f}, Joint Entropy H={joint_entropy:.2f}).")

        if agreement:
            notes.append("与 VGC 战术启发式首选动作一致。")
            notes_en.append("Agrees with tactical VGC heuristic top choice.")
        elif heuristic_best_action is not None:
            notes.append("与 VGC 战术启发式首选存在分歧，可结合随机收益矩阵评估其博弈意图。")
            notes_en.append("Diverges from heuristic top choice; inspect stochastic payoff matrix for trade-offs.")

        audit = DecisionAudit(
            tag=tag,
            regret_vs_best_ev=float(regret),
            risk_level=risk_level,
            agreement_with_heuristic=agreement,
            rationale_notes=notes,
            rationale_notes_en=notes_en,
        )
        return opp_responses, audit
