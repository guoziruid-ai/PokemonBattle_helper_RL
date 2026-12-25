"""Gen 9 VGC counterfactual outcome projector for candidate decisions vs plausible opponent lines."""

from __future__ import annotations

import itertools
import math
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
from poke_env.battle.target import Target
from poke_env.battle.weather import Weather
from poke_env.data import GenData

from vgc_rl.analysis.schema import (
    CandidateDecision,
    DecisionAudit,
    OpponentResponseCandidate,
    OutcomeBranch,
)
from vgc_rl.env.action_space import decode_move_from_action, is_switch_action, is_tera_action
from vgc_rl.i18n import tr_move, tr_species
from vgc_rl.vgc_mechanics import (
    PROTECT_MOVES,
    REDIRECTION_MOVES,
    SPEED_CONTROL_MOVES,
    SPREAD_TARGETS,
    compute_type_multiplier,
    estimate_vgc_damage_fraction,
    get_defensive_types,
    get_effective_speed,
    get_move_effective_priority,
    is_protect_bypassed,
    is_spore_blocked,
    normalize_accuracy,
)


@dataclass
class _SlotOrderPlan:
    kind: str  # "pass" | "switch" | "move"
    move: Optional[Move] = None
    target_slot: Optional[int] = None  # 0/1 on target side, or -1 for spread
    target_is_ally: bool = False
    tera: bool = False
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
    """Projects plausible 1-turn VGC outcomes across (Our Candidate x Opponent Response x RNG)."""

    def __init__(self, gen: int = 9) -> None:
        self.gen = gen
        self.type_chart = GenData.from_gen(gen).type_chart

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

        suffix = "[太晶]" if tera else ""
        return _SlotOrderPlan(
            kind="move",
            move=mv,
            target_slot=tgt_slot,
            target_is_ally=tgt_ally,
            tera=tera,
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

        # Collect known moves (full 4 moves in OTS; revealed moves in CTS)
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
                    sc = 1.05 if opp.protect_counter == 0 and opp.current_hp_fraction < 0.65 else 0.55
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
                # Penalize double protect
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

    def _simulate_battle_pair(
        self,
        battle: DoubleBattle,
        my_plans: tuple[_SlotOrderPlan, _SlotOrderPlan],
        opp_plan: _OppJointPlan,
        opp_idx: int,
        opp_prob: float,
    ) -> OutcomeBranch:
        my_hp = [
            float(m.current_hp_fraction) if (m is not None and not m.fainted) else 0.0
            for m in battle.active_pokemon
        ]
        opp_hp = [
            float(m.current_hp_fraction) if (m is not None and not m.fainted) else 0.0
            for m in battle.opponent_active_pokemon
        ]
        my_hp_init = list(my_hp)
        opp_hp_init = list(opp_hp)

        my_protected = [
            p.kind == "move" and p.move is not None and p.move.id in PROTECT_MOVES
            for p in my_plans
        ]
        opp_protected = [
            p.kind == "move" and p.move is not None and p.move.id in PROTECT_MOVES
            for p in (opp_plan.slot0, opp_plan.slot1)
        ]

        # Track Fake Out flinching & accuracy reliability
        my_flinched = [False, False]
        opp_flinched = [False, False]
        hit_probs: list[float] = []
        tempo_bonus = 0.0
        notes: list[str] = []

        # Collect all active actors to sort by exact Gen 9 VGC speed + effective priority
        tr_active = Field.TRICK_ROOM in battle.fields

        actors: list[tuple[int, float, str, int, _SlotOrderPlan, Optional[Pokemon]]] = []
        for idx, pl in enumerate(my_plans):
            mon = battle.active_pokemon[idx]
            if pl.kind == "switch" and pl.switch_mon is not None:
                my_hp[idx] = float(pl.switch_mon.current_hp_fraction)
                my_hp_init[idx] = my_hp[idx]
                actors.append((6, 999.0, "my", idx, pl, pl.switch_mon))
            elif pl.kind == "move" and pl.move is not None and mon is not None and not mon.fainted:
                spe = get_effective_speed(mon, battle, is_own=True)
                prio = get_move_effective_priority(pl.move, mon, battle)
                actors.append((prio, -spe if tr_active else spe, "my", idx, pl, mon))

        for idx, pl in enumerate((opp_plan.slot0, opp_plan.slot1)):
            mon = battle.opponent_active_pokemon[idx]
            if pl.kind == "move" and pl.move is not None and mon is not None and not mon.fainted:
                spe = get_effective_speed(mon, battle, is_own=False)
                prio = get_move_effective_priority(pl.move, mon, battle)
                actors.append((prio, -spe if tr_active else spe, "opp", idx, pl, mon))

        actors.sort(key=lambda x: (x[0], x[1]), reverse=True)

        # Redirection flags
        my_redirect = next(
            (i for i, p in enumerate(my_plans) if p.move is not None and p.move.id in REDIRECTION_MOVES),
            None,
        )
        opp_redirect = next(
            (i for i, p in enumerate((opp_plan.slot0, opp_plan.slot1)) if p.move is not None and p.move.id in REDIRECTION_MOVES),
            None,
        )

        for _, _, side, idx, pl, mon in actors:
            if pl.kind != "move" or pl.move is None or mon is None:
                continue
            if side == "my":
                if my_hp[idx] <= 0.0 or my_flinched[idx]:
                    continue
            else:
                if opp_hp[idx] <= 0.0 or opp_flinched[idx]:
                    continue

            mv = pl.move
            mid = mv.id
            if mv.accuracy is True or mv.accuracy is None:
                acc = 1.0
            else:
                acc_f = float(mv.accuracy)
                acc = float(np.clip(acc_f / 100.0 if acc_f > 1.0 else acc_f, 0.0, 1.0))
            if side == "my" and mv.category != MoveCategory.STATUS:
                hit_probs.append(acc)

            # Utility / Status resolution
            if mv.category == MoveCategory.STATUS:
                sign = 1.0 if side == "my" else -1.0
                if mid == "tailwind":
                    tempo_bonus += sign * 0.28
                    if side == "my":
                        notes.append("开顺风")
                elif mid == "trickroom":
                    tempo_bonus += sign * 0.30
                    if side == "my":
                        notes.append("开空间")
                elif mid in {"nastyplot", "calmmind", "swordsdance"}:
                    tempo_bonus += sign * 0.22
                elif mid == "spore":
                    tgt = pl.target_slot if pl.target_slot in (0, 1) else 0
                    protected = opp_protected[tgt] if side == "my" else my_protected[tgt]
                    tgt_mon = battle.opponent_active_pokemon[tgt] if side == "my" else battle.active_pokemon[tgt]
                    if not protected and tgt_mon is not None and not is_spore_blocked(tgt_mon, battle):
                        tempo_bonus += sign * 0.32
                elif mid in PROTECT_MOVES:
                    pass
                continue

            # Damaging move resolution
            if side == "my":
                if pl.target_is_ally:
                    continue
                if pl.target_slot == -1:
                    targets = [0, 1]
                else:
                    t = opp_redirect if opp_redirect is not None else (pl.target_slot if pl.target_slot in (0, 1) else 0)
                    targets = [t]
                alive_targets = sum(1 for t in targets if opp_hp[t] > 0.0)
                for t in targets:
                    def_mon = battle.opponent_active_pokemon[t]
                    if def_mon is None or opp_hp[t] <= 0.0:
                        continue
                    if opp_protected[t] and not is_protect_bypassed(mon, mv):
                        notes.append("被守住")
                        continue
                    dmg = self._estimate_damage_fraction(
                        mon,
                        def_mon,
                        mv,
                        battle,
                        attacker_tera=pl.tera,
                        spread_targets_alive=alive_targets,
                        attacker_is_own=True,
                    )
                    opp_hp[t] = max(0.0, opp_hp[t] - dmg * acc)
                    if mid == "fakeout" and mon.first_turn and dmg > 0:
                        if (def_mon.item or "").lower() != "covertcloak" and (def_mon.ability or "").lower() not in {"innerfocus", "shielddust"}:
                            opp_flinched[t] = True
            else:
                if pl.target_slot == -1:
                    targets = [0, 1]
                else:
                    t = my_redirect if my_redirect is not None else (pl.target_slot if pl.target_slot in (0, 1) else 0)
                    targets = [t]
                alive_targets = sum(1 for t in targets if my_hp[t] > 0.0)
                for t in targets:
                    def_mon = battle.active_pokemon[t]
                    if def_mon is None or my_hp[t] <= 0.0:
                        continue
                    if my_protected[t] and not is_protect_bypassed(mon, mv):
                        tempo_bonus += 0.12
                        continue
                    dmg = self._estimate_damage_fraction(
                        mon,
                        def_mon,
                        mv,
                        battle,
                        spread_targets_alive=alive_targets,
                        attacker_is_own=False,
                    )
                    my_hp[t] = max(0.0, my_hp[t] - dmg * acc)
                    if mid == "fakeout" and mon.first_turn and dmg > 0:
                        if (def_mon.item or "").lower() != "covertcloak" and (def_mon.ability or "").lower() not in {"innerfocus", "shielddust"}:
                            my_flinched[t] = True

        my_hp_delta = sum(my_hp[i] - my_hp_init[i] for i in range(2))
        opp_hp_delta = sum(opp_hp[i] - opp_hp_init[i] for i in range(2))
        my_kos = sum(1 for i in range(2) if my_hp_init[i] > 0.0 and my_hp[i] <= 0.0)
        opp_kos = sum(1 for i in range(2) if opp_hp_init[i] > 0.0 and opp_hp[i] <= 0.0)
        combined_hit = float(np.prod(hit_probs)) if hit_probs else 1.0

        # Net advantage score: positive favors P1
        net_adv = (
            (-opp_hp_delta)  # damage dealt to opponent
            + my_hp_delta    # negative damage taken by us
            + 0.45 * (opp_kos - my_kos)
            + tempo_bonus
        )

        net_hp_pct = int(round(((-opp_hp_delta) + my_hp_delta) * 100))
        parts_zh = [f"{net_hp_pct:+d}%HP"]
        parts_en = [f"{net_hp_pct:+d}%HP"]
        if opp_kos > 0:
            parts_zh.append(f"击倒{opp_kos}")
            parts_en.append(f"{opp_kos}KO")
        if my_kos > 0:
            parts_zh.append(f"己倒{my_kos}")
            parts_en.append(f"-{my_kos}Ally")
        if combined_hit < 0.99:
            parts_zh.append(f"命中{int(round(combined_hit*100))}%")
            parts_en.append(f"{int(round(combined_hit*100))}%Hit")
        elif notes:
            parts_zh.append(notes[0])
            en_note = {"开顺风": "TW", "开空间": "TR", "被守住": "Blocked"}.get(notes[0], notes[0])
            parts_en.append(en_note)

        sum_zh = " | ".join(parts_zh)
        sum_en = " | ".join(parts_en)

        return OutcomeBranch(
            opp_response_idx=opp_idx,
            opp_response_desc=opp_plan.description,
            opp_response_prob=opp_prob,
            branch_label=f"命中率 {int(round(combined_hit*100))}%",
            hit_prob=combined_hit,
            my_hp_delta=float(my_hp_delta),
            opp_hp_delta=float(opp_hp_delta),
            my_kos=my_kos,
            opp_kos=opp_kos,
            net_advantage=float(net_adv),
            summary=sum_zh,
            summary_zh=sum_zh,
            summary_en=sum_en,
        )

    def _project_teampreview(
        self,
        battle: DoubleBattle,
        candidates: list[CandidateDecision],
    ) -> list[OpponentResponseCandidate]:
        opp_team = list(battle.teampreview_opponent_team) or list(battle.opponent_team.values())
        my_team = list(battle.team.values())

        # Pick top 3 plausible opposing lead pairs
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
                # Normalize into clean [-1.0, +1.0] scale for clear matchup contrast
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
                    )
                )

            cand.outcomes_vs_opp = branches
            evs = [b.net_advantage for b in branches]
            cand.expected_outcome_score = float(sum(b.opp_response_prob * b.net_advantage for b in branches))
            cand.worst_case_score = float(min(evs)) if evs else 0.0
            cand.best_case_score = float(max(evs)) if evs else 0.0
            cand.hit_reliability = 1.0

        return opp_resp_list

    def project_and_audit(
        self,
        battle: DoubleBattle,
        candidates: list[CandidateDecision],
        *,
        joint_entropy: float,
        heuristic_best_action: Optional[tuple[int, int]] = None,
    ) -> tuple[list[OpponentResponseCandidate], DecisionAudit]:
        """Populate counterfactual outcomes for all candidates and emit a structured DecisionAudit."""
        if battle.teampreview:
            opp_responses = self._project_teampreview(battle, candidates)
        else:
            opp_plans = self._predict_opponent_battle_plans(battle, top_m=3)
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

            for cand in candidates:
                p0 = self._decode_own_slot_plan(battle, cand.action[0], 0)
                p1 = self._decode_own_slot_plan(battle, cand.action[1], 1)
                branches = [
                    self._simulate_battle_pair(battle, (p0, p1), plan, idx, prob)
                    for idx, (prob, plan) in enumerate(opp_plans)
                ]
                cand.outcomes_vs_opp = branches
                cand.expected_outcome_score = float(
                    sum(b.opp_response_prob * b.net_advantage for b in branches)
                )
                cand.worst_case_score = float(min(b.net_advantage for b in branches)) if branches else 0.0
                cand.best_case_score = float(max(b.net_advantage for b in branches)) if branches else 0.0
                cand.hit_reliability = float(
                    sum(b.opp_response_prob * b.hit_prob for b in branches)
                ) if branches else 1.0

        chosen = next((c for c in candidates if c.is_chosen), candidates[0])
        best_ev_cand = max(candidates, key=lambda c: c.expected_outcome_score)
        regret = max(0.0, best_ev_cand.expected_outcome_score - chosen.expected_outcome_score)
        spread = chosen.best_case_score - chosen.worst_case_score
        agreement = heuristic_best_action is not None and chosen.action == heuristic_best_action

        if chosen.hit_reliability < 0.85 or spread > 0.85 or chosen.worst_case_score < -0.75:
            risk_level = "High"
        elif chosen.hit_reliability < 0.95 or spread > 0.45:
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
                notes.append(f"期望收益领先（遗憾值 {regret:.2f}），但波动较高（命中率 {chosen.hit_reliability*100:.0f}%，最差分支 {chosen.worst_case_score:+.2f}）。")
                notes_en.append(f"Strong expected value (Regret {regret:.2f}), but high variance (Hit {chosen.hit_reliability*100:.0f}%, worst branch {chosen.worst_case_score:+.2f}).")
            elif not agreement and chosen.expected_outcome_score >= best_ev_cand.expected_outcome_score - 0.05:
                tag = "Creative"
                notes.append(f"策略给出了不同于常规启发式的协同方案，反事实推演期望收益极佳（EV={chosen.expected_outcome_score:+.2f}）。")
                notes_en.append(f"Creative synergy line differing from heuristic baseline with strong projected EV ({chosen.expected_outcome_score:+.2f}).")
            else:
                tag = "Optimal"
                notes.append(f"模型决策与反事实最优方案一致（EV={chosen.expected_outcome_score:+.2f}，遗憾值 {regret:.2f}）。")
                notes_en.append(f"Matches counterfactual optimal line (EV={chosen.expected_outcome_score:+.2f}, Regret={regret:.2f}).")
        elif regret <= 0.35:
            tag = "Risky" if risk_level == "High" else "Good"
            notes.append(f"选择处于合理区间（遗憾值 {regret:.2f}）；理论最优替代为“{best_zh}”（EV={best_ev_cand.expected_outcome_score:+.2f}）。")
            notes_en.append(f"Reasonable line (Regret {regret:.2f}); best projected alternative: '{best_en}' (EV={best_ev_cand.expected_outcome_score:+.2f}).")
        elif regret <= 0.70:
            tag = "Suboptimal"
            notes.append(f"次优决策（遗憾值 {regret:.2f}）：更优候选“{best_zh}”期望收益高出 +{regret:.2f}。")
            notes_en.append(f"Suboptimal line (Regret {regret:.2f}): '{best_en}' yields +{regret:.2f} higher EV.")
        else:
            tag = "Blunder"
            notes.append(f"疑似失误（遗憾值 {regret:.2f}）：所选方案 EV={chosen.expected_outcome_score:+.2f}，显著低于“{best_zh}”（EV={best_ev_cand.expected_outcome_score:+.2f}）。")
            notes_en.append(f"Likely blunder (Regret {regret:.2f}): chosen EV={chosen.expected_outcome_score:+.2f} vs '{best_en}' EV={best_ev_cand.expected_outcome_score:+.2f}.")

        if joint_entropy > 3.2:
            notes.append(f"策略不确定性较高（联合熵 H={joint_entropy:.2f}），说明模型尚未在该局面形成高置信策略。")
            notes_en.append(f"High policy uncertainty (Joint Entropy H={joint_entropy:.2f}); policy has not converged here.")
        elif joint_entropy < 1.2:
            notes.append(f"策略置信度高（联合熵 H={joint_entropy:.2f}，首选概率 {chosen.policy_prob*100:.1f}%）。")
            notes_en.append(f"High confidence policy (Entropy H={joint_entropy:.2f}, top prob {chosen.policy_prob*100:.1f}%).")

        if agreement:
            notes.append("与 VGC 战术启发式首选动作一致。")
            notes_en.append("Agrees with tactical VGC heuristic top choice.")
        elif heuristic_best_action is not None:
            notes.append("与 VGC 战术启发式首选存在分歧，可结合收益矩阵评估其协同意图。")
            notes_en.append("Diverges from heuristic top choice; inspect payoff matrix for synergy trade-offs.")

        audit = DecisionAudit(
            tag=tag,
            regret_vs_best_ev=float(regret),
            risk_level=risk_level,
            agreement_with_heuristic=agreement,
            rationale_notes=notes,
            rationale_notes_en=notes_en,
        )
        return opp_responses, audit
