"""Instrumented RL player that records full decision traces, counterfactuals, and actual events."""

from __future__ import annotations

import math
from collections import Counter
from datetime import datetime
from typing import Optional

import numpy as np
import torch

from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.pokemon import Pokemon
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.player.battle_order import BattleOrder

from vgc_rl.agents.heuristics import HeuristicVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy, _masked_logits
from vgc_rl.agents.rl_player import RLVGCPlayer
from vgc_rl.analysis.outcome_projector import VGCOutcomeProjector
from vgc_rl.analysis.schema import (
    ActualTurnOutcome,
    BattleAnalysisDocument,
    BattleResultSummary,
    BoardSnapshot,
    CandidateDecision,
    DecisionPhase,
    DecisionRecord,
    PlayerSummary,
    PokemonSnapshot,
    TurningPoint,
)
from vgc_rl.env.action_space import (
    JointMaskTable,
    compute_joint_mask_table,
    describe_action,
    describe_slot_action,
)
from vgc_rl.i18n import (
    get_ability_pair,
    get_item_pair,
    get_move_pair,
    get_species_pair,
    get_type_pair,
    tr_field,
    tr_side_condition,
    tr_species,
    tr_status,
    tr_weather,
)
from vgc_rl.vgc_mechanics import get_defensive_types, get_effective_tera_type


def _value_to_win_prob(value: float) -> float:
    # Smooth logistic calibration mapping PPO value (~[-2.5, +2.5]) into [0, 1]
    return float(1.0 / (1.0 + math.exp(-np.clip(value * 1.15, -15.0, 15.0))))


def _snapshot_pokemon(
    mon: Pokemon,
    active_pair: list[Optional[Pokemon]],
    battle: DoubleBattle,
) -> PokemonSnapshot:
    active_slot: Optional[int] = None
    for idx, act in enumerate(active_pair):
        if act is not None and act.base_species == mon.base_species:
            active_slot = idx
            break

    sp_zh, sp_en = get_species_pair(mon.species)
    dt1, dt2 = get_defensive_types(mon, battle=battle)
    raw_types = [t for t in (dt1, dt2) if t is not None]
    types_en = [get_type_pair(t.name)[1] for t in raw_types]
    types_zh = [get_type_pair(t.name)[0] for t in raw_types]

    tera_t = get_effective_tera_type(mon, battle)
    tera_en = get_type_pair(tera_t.name)[1] if tera_t is not None else None
    tera_zh = get_type_pair(tera_t.name)[0] if tera_t is not None else None

    boosts = {k: int(v) for k, v in (mon.boosts or {}).items() if v != 0}
    raw_item = None if (mon.item is None or mon.item == "unknown_item") else str(mon.item)
    item_zh, item_en = get_item_pair(raw_item) if raw_item else (None, None)
    ab_zh, ab_en = get_ability_pair(mon.ability) if mon.ability else (None, None)

    st_en = tr_status(mon.status.name, "en") if mon.status is not None else None
    st_zh = tr_status(mon.status.name, "zh") if mon.status is not None else None

    mvs_raw = [m.id for m in list(mon.moves.values())[:4]]
    moves_en = [get_move_pair(m)[1] for m in mvs_raw]
    moves_zh = [get_move_pair(m)[0] for m in mvs_raw]

    return PokemonSnapshot(
        species=sp_en,
        base_species=mon.base_species,
        species_zh=sp_zh,
        hp_fraction=0.0 if mon.fainted else float(np.clip(mon.current_hp_fraction, 0.0, 1.0)),
        fainted=bool(mon.fainted),
        active_slot=active_slot,
        selected_in_teampreview=bool(mon.selected_in_teampreview),
        status=st_en,
        status_zh=st_zh,
        boosts=boosts,
        types=types_en,
        types_zh=types_zh,
        tera_type=tera_en,
        tera_type_zh=tera_zh,
        is_terastallized=bool(mon.is_terastallized),
        item=item_en,
        item_zh=item_zh,
        ability=ab_en,
        ability_zh=ab_zh,
        moves=moves_en,
        moves_zh=moves_zh,
    )


def snapshot_battle(battle: DoubleBattle) -> BoardSnapshot:
    my_active_raw = list(battle.active_pokemon)
    opp_active_raw = list(battle.opponent_active_pokemon)

    my_team_snaps = [_snapshot_pokemon(m, my_active_raw, battle) for m in list(battle.team.values())[:6]]

    # Merge opponent teampreview roster with live opponent_team state
    opp_by_species: dict[str, Pokemon] = {}
    for m in battle.teampreview_opponent_team:
        opp_by_species[m.base_species] = m
    for m in battle.opponent_team.values():
        opp_by_species[m.base_species] = m
    opp_team_snaps = [_snapshot_pokemon(m, opp_active_raw, battle) for m in list(opp_by_species.values())[:6]]

    my_active_snaps = [_snapshot_pokemon(m, my_active_raw, battle) if m is not None else None for m in my_active_raw]
    opp_active_snaps = [_snapshot_pokemon(m, opp_active_raw, battle) if m is not None else None for m in opp_active_raw]

    if battle.teampreview:
        my_alive = 4
        opp_alive = 4
        my_hp = 4.0
        opp_hp = 4.0
    else:
        my_brought = [m for m in my_team_snaps if m.selected_in_teampreview]
        if len(my_brought) < 4:
            my_brought = my_team_snaps[:4]
        my_alive = sum(1 for m in my_brought if not m.fainted)
        opp_fainted = sum(1 for m in battle.opponent_team.values() if m.fainted)
        opp_alive = max(0, 4 - opp_fainted)

        my_hp = sum(m.hp_fraction for m in my_brought)
        opp_revealed_mons = list(battle.opponent_team.values())
        opp_unrevealed = max(0, 4 - len(opp_revealed_mons))
        opp_hp = sum(0.0 if m.fainted else float(m.current_hp_fraction) for m in opp_revealed_mons) + float(opp_unrevealed)

    return BoardSnapshot(
        turn=int(battle.turn),
        teampreview=bool(battle.teampreview),
        my_active=my_active_snaps,
        opp_active=opp_active_snaps,
        my_team=my_team_snaps,
        opp_team=opp_team_snaps,
        weather=[tr_weather(w.name, "en") for w in battle.weather.keys()],
        weather_zh=[tr_weather(w.name, "zh") for w in battle.weather.keys()],
        fields=[tr_field(f.name, "en") for f in battle.fields.keys()],
        fields_zh=[tr_field(f.name, "zh") for f in battle.fields.keys()],
        my_side_conditions=[tr_side_condition(s.name, "en") for s in battle.side_conditions.keys()],
        my_side_conditions_zh=[tr_side_condition(s.name, "zh") for s in battle.side_conditions.keys()],
        opp_side_conditions=[tr_side_condition(s.name, "en") for s in battle.opponent_side_conditions.keys()],
        opp_side_conditions_zh=[tr_side_condition(s.name, "zh") for s in battle.opponent_side_conditions.keys()],
        my_used_tera=bool(battle.used_tera),
        opp_used_tera=bool(battle.opponent_used_tera),
        my_alive_count=my_alive,
        opp_alive_estimate=opp_alive,
        my_total_hp=float(my_hp),
        opp_total_hp=float(opp_hp),
    )


def _short_action_label(battle: DoubleBattle, action: tuple[int, int], lang: str = "zh") -> str:
    a0, a1 = action
    if battle.teampreview:
        team_list = list(battle.team.values())
        n0 = tr_species(team_list[a0 - 1].species, lang) if 1 <= a0 <= len(team_list) else f"#{a0}"
        n1 = tr_species(team_list[a1 - 1].species, lang) if 1 <= a1 <= len(team_list) else f"#{a1}"
        return f"{n0} + {n1}"
    s0 = describe_slot_action(battle, a0, 0, lang=lang)
    s1 = describe_slot_action(battle, a1, 1, lang=lang)
    return f"{s0} | {s1}"


def _diff_board_events(before: BoardSnapshot, after: BoardSnapshot) -> tuple[list[str], list[str]]:
    """Generate clean, bilingual (zh, en) turn events by comparing before/after board snapshots."""
    ev_zh: list[str] = []
    ev_en: list[str] = []

    b_my = {m.base_species or m.species: m for m in before.my_team}
    a_my = {m.base_species or m.species: m for m in after.my_team}
    for sp_key, am in a_my.items():
        bm = b_my.get(sp_key)
        if bm is None:
            continue
        nm_zh = am.species_zh or am.species
        nm_en = am.species
        if not bm.is_terastallized and am.is_terastallized:
            ev_zh.append(f"己方 {nm_zh} 触发太晶化 ({am.tera_type_zh or am.tera_type or '太晶'})")
            ev_en.append(f"Ally {nm_en} Terastallized ({am.tera_type or 'Tera'})")
        if not bm.fainted and am.fainted:
            ev_zh.append(f"己方 {nm_zh} 濒死倒下")
            ev_en.append(f"Ally {nm_en} fainted")
        elif abs(am.hp_fraction - bm.hp_fraction) >= 0.03:
            delta_pct = int(round((am.hp_fraction - bm.hp_fraction) * 100))
            ev_zh.append(f"己方 {nm_zh} 血量 {int(bm.hp_fraction*100)}% → {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")
            ev_en.append(f"Ally {nm_en} HP {int(bm.hp_fraction*100)}% -> {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")

    b_opp = {m.base_species or m.species: m for m in before.opp_team}
    a_opp = {m.base_species or m.species: m for m in after.opp_team}
    for sp_key, am in a_opp.items():
        bm = b_opp.get(sp_key)
        if bm is None:
            continue
        nm_zh = am.species_zh or am.species
        nm_en = am.species
        if not bm.is_terastallized and am.is_terastallized:
            ev_zh.append(f"对手 {nm_zh} 触发太晶化 ({am.tera_type_zh or am.tera_type or '太晶'})")
            ev_en.append(f"Opp {nm_en} Terastallized ({am.tera_type or 'Tera'})")
        if not bm.fainted and am.fainted:
            ev_zh.append(f"对手 {nm_zh} 濒死倒下")
            ev_en.append(f"Opp {nm_en} fainted")
        elif bm.hp_fraction == 0.0 and not bm.fainted and am.hp_fraction > 0.0:
            ev_zh.append(f"对手派上 {nm_zh} (当前血量 {int(am.hp_fraction*100)}%)")
            ev_en.append(f"Opp sent out {nm_en} ({int(am.hp_fraction*100)}% HP)")
        elif abs(am.hp_fraction - bm.hp_fraction) >= 0.03:
            delta_pct = int(round((am.hp_fraction - bm.hp_fraction) * 100))
            ev_zh.append(f"对手 {nm_zh} 血量 {int(bm.hp_fraction*100)}% → {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")
            ev_en.append(f"Opp {nm_en} HP {int(bm.hp_fraction*100)}% -> {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")

    for sc_z, sc_e in zip(after.my_side_conditions_zh or after.my_side_conditions, after.my_side_conditions):
        if sc_e not in before.my_side_conditions:
            ev_zh.append(f"己方场地新增 {sc_z}")
            ev_en.append(f"Ally side gained {sc_e}")
    for sc_z, sc_e in zip(after.opp_side_conditions_zh or after.opp_side_conditions, after.opp_side_conditions):
        if sc_e not in before.opp_side_conditions:
            ev_zh.append(f"对手场地新增 {sc_z}")
            ev_en.append(f"Opp side gained {sc_e}")
    for f_z, f_e in zip(after.fields_zh or after.fields, after.fields):
        if f_e not in before.fields:
            ev_zh.append(f"全场环境切换为 {f_z}")
            ev_en.append(f"Field changed to {f_e}")
    for w_z, w_e in zip(after.weather_zh or after.weather, after.weather):
        if w_e not in before.weather:
            ev_zh.append(f"天气切换为 {w_z}")
            ev_en.append(f"Weather changed to {w_e}")

    if not ev_zh:
        ev_zh.append("本回合无显著血量或场地变化（守住/换人/试探回合）")
        ev_en.append("No major HP or field changes (Protect / Switch / Positioning turn)")
    return ev_zh, ev_en


class AnalyzingRLVGCPlayer(RLVGCPlayer):
    """RLVGCPlayer instrumented to capture full battle decision traces and rationality audits."""

    def __init__(
        self,
        policy: VGCAutoregressivePolicy,
        *,
        device: torch.device,
        top_k: int = 5,
        deterministic: bool = True,
        checkpoint_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            policy=policy,
            device=device,
            deterministic=deterministic,
            record_teampreviews=True,
            **kwargs,
        )
        self.top_k = top_k
        self.checkpoint_path = checkpoint_path
        self.projector = VGCOutcomeProjector(gen=9)
        self._heuristic_ref = HeuristicVGCPlayer(
            battle_format=kwargs.get("battle_format", "gen9vgc2025regi"),
            server_configuration=kwargs.get("server_configuration"),
            start_listening=False,
            noise_std=0.0,
        )
        self.records: list[DecisionRecord] = []
        self._last_battle: Optional[DoubleBattle] = None
        self._chosen_teampreview_species: list[str] = []

    @torch.no_grad()
    def _evaluate_policy_distribution(
        self, obs: np.ndarray, mask_table: JointMaskTable
    ) -> tuple[float, np.ndarray, dict[int, np.ndarray], float, float]:
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        ctx = self.policy.encode_context(obs_t)
        value = float(self.policy.value_head(ctx).squeeze(-1).item())

        m0_t = torch.as_tensor(mask_table.slot0_mask, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits0 = _masked_logits(self.policy.slot0_head(ctx), m0_t)
        probs0 = torch.softmax(logits0, dim=-1).squeeze(0).cpu().numpy()
        p0_nz = probs0[probs0 > 1e-12]
        ent0 = float(-np.sum(p0_nz * np.log(p0_nz)))

        valid_a0s = [int(i) for i in np.flatnonzero(mask_table.slot0_mask > 0.5)]
        a0_batch = torch.tensor(valid_a0s, dtype=torch.long, device=self.device)
        ctx_rep = ctx.expand(len(valid_a0s), -1)
        logits1_b = self.policy.slot1_head(torch.cat([ctx_rep, self.policy.action0_embed(a0_batch)], dim=-1))
        m1_mat = np.stack([mask_table.get_slot1_mask(a0) for a0 in valid_a0s], axis=0)
        m1_t = torch.as_tensor(m1_mat, dtype=torch.float32, device=self.device)
        probs1_b = torch.softmax(_masked_logits(logits1_b, m1_t), dim=-1).cpu().numpy()

        probs1_map: dict[int, np.ndarray] = {}
        cond_ent1 = 0.0
        for idx, a0 in enumerate(valid_a0s):
            p1 = probs1_b[idx]
            probs1_map[a0] = p1
            p1_nz = p1[p1 > 1e-12]
            cond_ent1 += float(probs0[a0]) * float(-np.sum(p1_nz * np.log(p1_nz)))

        return value, probs0, probs1_map, ent0, cond_ent1

    def _close_previous_record(self, battle: DoubleBattle) -> None:
        if not self.records or self.records[-1].actual_outcome is not None:
            return
        prev = self.records[-1]
        snap_after = snapshot_battle(battle)
        obs_after = self.encoder.encode(battle)
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_after, dtype=torch.float32, device=self.device).unsqueeze(0)
            val_after = float(self.policy.value_head(self.policy.encode_context(obs_t)).squeeze(-1).item())

        if battle.finished:
            win_prob_after = 1.0 if battle.won else 0.0
            val_after = 3.0 if battle.won else -3.0
        else:
            win_prob_after = _value_to_win_prob(val_after)

        ev_zh, ev_en = _diff_board_events(prev.board_before, snap_after)
        prev.actual_outcome = ActualTurnOutcome(
            board_after=snap_after,
            value_after=val_after,
            win_prob_after=win_prob_after,
            value_delta=val_after - prev.value_before,
            my_hp_delta_actual=snap_after.my_total_hp - prev.board_before.my_total_hp,
            opp_hp_delta_actual=snap_after.opp_total_hp - prev.board_before.opp_total_hp,
            events=ev_zh,
            events_en=ev_en,
        )

    def _record_step(
        self,
        battle: DoubleBattle,
        phase: DecisionPhase,
    ) -> tuple[int, int]:
        self._last_battle = battle
        self._close_previous_record(battle)

        obs = self.encoder.encode(battle)
        mask_table = compute_joint_mask_table(battle)
        value, probs0, probs1_map, ent0, ent1 = self._evaluate_policy_distribution(obs, mask_table)
        joint_ent = ent0 + ent1

        # Select actual action via policy
        a0, a1, _, _, _, _ = self.policy.act(
            obs, mask_table, device=self.device, deterministic=self.deterministic
        )
        chosen_pair = (a0, a1)

        # Compute heuristic reference action
        heur_arr = self._heuristic_ref.select_action(battle)
        heur_pair = (int(heur_arr[0]), int(heur_arr[1]))

        # Build joint ranked candidate list
        scored_pairs: list[tuple[float, tuple[int, int], float, float]] = []
        for ca0, ca1 in mask_table.valid_pairs:
            p0 = float(probs0[ca0])
            p1 = float(probs1_map[ca0][ca1]) if ca0 in probs1_map else 0.0
            scored_pairs.append((p0 * p1, (ca0, ca1), p0, p1))
        scored_pairs.sort(key=lambda x: x[0], reverse=True)

        selected_entries = scored_pairs[: self.top_k]
        selected_set = {e[1] for e in selected_entries}
        # Guarantee chosen action & heuristic action appear in candidate comparison table
        for must_pair in (chosen_pair, heur_pair):
            if must_pair not in selected_set:
                found = next((e for e in scored_pairs if e[1] == must_pair), None)
                if found is not None:
                    selected_entries.append(found)
                    selected_set.add(must_pair)

        candidates: list[CandidateDecision] = []
        for rank, (jprob, pair, p0, p1) in enumerate(selected_entries, start=1):
            if battle.teampreview:
                h_score = 1.0 if pair == heur_pair else 0.0
            else:
                h_score = float(
                    self._heuristic_ref._score_single_slot_action(battle, pair[0], 0)
                    + self._heuristic_ref._score_single_slot_action(battle, pair[1], 1)
                )
            desc_zh = describe_action(battle, pair, lang="zh")
            desc_en = describe_action(battle, pair, lang="en")
            desc_bi = describe_action(battle, pair, lang="bilingual")
            short_zh = _short_action_label(battle, pair, lang="zh")
            short_en = _short_action_label(battle, pair, lang="en")
            candidates.append(
                CandidateDecision(
                    rank=rank,
                    action=pair,
                    description=desc_bi,
                    description_zh=desc_zh,
                    description_en=desc_en,
                    short_label=short_zh,
                    short_label_zh=short_zh,
                    short_label_en=short_en,
                    is_chosen=(pair == chosen_pair),
                    policy_prob=float(jprob),
                    slot0_prob=float(p0),
                    slot1_cond_prob=float(p1),
                    heuristic_score=h_score,
                    expected_outcome_score=0.0,
                    worst_case_score=0.0,
                    best_case_score=0.0,
                    hit_reliability=1.0,
                )
            )

        opp_resps, audit = self.projector.project_and_audit(
            battle,
            candidates,
            joint_entropy=joint_ent,
            heuristic_best_action=heur_pair,
        )

        chosen_prob = next((c.policy_prob for c in candidates if c.is_chosen), 0.0)
        record = DecisionRecord(
            step_index=len(self.records),
            turn=int(battle.turn),
            phase=phase,
            board_before=snapshot_battle(battle),
            value_before=value,
            win_prob_before=_value_to_win_prob(value),
            slot0_entropy=ent0,
            slot1_entropy=ent1,
            joint_entropy=joint_ent,
            chosen_action=chosen_pair,
            chosen_description=describe_action(battle, chosen_pair, lang="bilingual"),
            chosen_description_zh=describe_action(battle, chosen_pair, lang="zh"),
            chosen_description_en=describe_action(battle, chosen_pair, lang="en"),
            chosen_prob=float(chosen_prob),
            opp_responses_considered=opp_resps,
            candidates=candidates,
            actual_outcome=None,
            audit=audit,
        )
        self.records.append(record)
        return chosen_pair

    def teampreview(self, battle: AbstractBattle) -> str:
        assert isinstance(battle, DoubleBattle)
        team_list = list(battle.team.values())
        for mon in team_list:
            mon._selected_in_teampreview = False

        a0, a1 = self._record_step(battle, "teampreview_leads")
        team_list[a0 - 1]._selected_in_teampreview = True
        team_list[a1 - 1]._selected_in_teampreview = True

        a2, a3 = self._record_step(battle, "teampreview_back")
        team_list[a2 - 1]._selected_in_teampreview = True
        team_list[a3 - 1]._selected_in_teampreview = True

        picks = [a0, a1, a2, a3]
        cmd = "/team " + "".join(str(i) for i in picks)
        self._chosen_teampreview_species = [team_list[i - 1].species for i in picks]
        names = ",".join(self._chosen_teampreview_species)
        self.teampreview_history.append((cmd, names))
        return cmd

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        assert isinstance(battle, DoubleBattle)
        phase: DecisionPhase = "force_switch" if any(battle.force_switch) else "battle"
        a0, a1 = self._record_step(battle, phase)
        return DoublesEnv.action_to_order(np.array([a0, a1], dtype=np.int64), battle, fake=False, strict=False)

    def finalize_document(
        self,
        *,
        p1_team_id: str,
        p1_team_name: str,
        p2_team_id: str,
        p2_team_name: str,
        p2_agent_type: str = "HeuristicVGCPlayer",
    ) -> BattleAnalysisDocument:
        battle = self._last_battle or (list(self.battles.values())[-1] if self.battles else None)
        assert isinstance(battle, DoubleBattle), "No completed battle recorded."
        self._close_previous_record(battle)

        audits = [r.audit for r in self.records if r.audit is not None]
        regrets = [a.regret_vs_best_ev for a in audits]
        entropies = [r.joint_entropy for r in self.records]
        tag_counts = dict(Counter(a.tag for a in audits))
        agree_rate = sum(1 for a in audits if a.agreement_with_heuristic) / max(1, len(audits))
        avg_regret = float(np.mean(regrets)) if regrets else 0.0
        avg_entropy = float(np.mean(entropies)) if entropies else 0.0

        # Rationality score in [0, 100]: rewards low regret and few blunders/suboptimal turns
        blunder_pen = 12.0 * tag_counts.get("Blunder", 0) + 5.0 * tag_counts.get("Suboptimal", 0)
        rationality = float(np.clip(100.0 - avg_regret * 55.0 - blunder_pen / max(1, len(audits)) * 3.0, 0.0, 100.0))

        # Identify top turning points by |delta win_prob|
        tps: list[TurningPoint] = []
        for r in self.records:
            if r.actual_outcome is None or r.phase.startswith("teampreview"):
                continue
            d_wp = r.actual_outcome.win_prob_after - r.win_prob_before
            if abs(d_wp) >= 0.12 or (r.audit and r.audit.tag in {"Blunder", "Risky"}):
                reason = (
                    f"胜率剧烈波动 {d_wp*100:+.1f}%"
                    if abs(d_wp) >= 0.12
                    else f"高关注决策 ({r.audit.tag if r.audit else ''})"
                )
                tps.append(
                    TurningPoint(
                        step_index=r.step_index,
                        turn=r.turn,
                        phase=r.phase,
                        win_prob_before=r.win_prob_before,
                        win_prob_after=r.actual_outcome.win_prob_after,
                        delta_win_prob=float(d_wp),
                        chosen_description=r.chosen_description,
                        tag=r.audit.tag if r.audit else "Good",
                        reason=reason,
                    )
                )
        tps.sort(key=lambda x: abs(x.delta_win_prob), reverse=True)

        final_snap = snapshot_battle(battle)
        p1_brought_raw = list(self._chosen_teampreview_species) or [
            m.species for m in battle.team.values() if m.selected_in_teampreview
        ]
        p2_revealed_raw = [m.species for m in battle.opponent_team.values()]

        p1_roster_raw = [m.species for m in battle.team.values()]
        p2_roster_raw = [m.species for m in battle.teampreview_opponent_team] or p2_revealed_raw

        p1_en_team = p1_team_name.split("(")[0].strip() if "(" in p1_team_name else p1_team_name
        p1_zh_team = p1_team_name.split("(")[1].rstrip(")").strip() if "(" in p1_team_name else p1_team_name
        p2_en_team = p2_team_name.split("(")[0].strip() if "(" in p2_team_name else p2_team_name
        p2_zh_team = p2_team_name.split("(")[1].rstrip(")").strip() if "(" in p2_team_name else p2_team_name

        winner = "P1" if battle.won else ("P2" if battle.lost else "Tie")
        return BattleAnalysisDocument(
            schema_version="1.1",
            battle_id=battle.battle_tag,
            battle_format=battle.format or self.format,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            p1_meta=PlayerSummary(
                name=self.username,
                agent_type="RLVGCPlayer (Autoregressive Entity-Transformer)",
                checkpoint=self.checkpoint_path,
                team_id=p1_team_id,
                team_name=p1_team_name,
                team_name_zh=p1_zh_team,
                team_name_en=p1_en_team,
                roster=[tr_species(s, "en") for s in p1_roster_raw],
                roster_zh=[tr_species(s, "zh") for s in p1_roster_raw],
            ),
            p2_meta=PlayerSummary(
                name=battle.opponent_username or "Opponent",
                agent_type=p2_agent_type,
                checkpoint=None,
                team_id=p2_team_id,
                team_name=p2_team_name,
                team_name_zh=p2_zh_team,
                team_name_en=p2_en_team,
                roster=[tr_species(s, "en") for s in p2_roster_raw],
                roster_zh=[tr_species(s, "zh") for s in p2_roster_raw],
            ),
            result=BattleResultSummary(
                winner=winner,
                total_turns=int(battle.turn),
                final_alive_p1=final_snap.my_alive_count,
                final_alive_p2=final_snap.opp_alive_estimate,
                p1_brought=[tr_species(s, "en") for s in p1_brought_raw],
                p1_brought_zh=[tr_species(s, "zh") for s in p1_brought_raw],
                p2_revealed=[tr_species(s, "en") for s in p2_revealed_raw],
                p2_revealed_zh=[tr_species(s, "zh") for s in p2_revealed_raw],
                rationality_score=rationality,
                avg_regret=avg_regret,
                avg_entropy=avg_entropy,
                heuristic_agreement_rate=float(agree_rate),
                tag_counts=tag_counts,
                turning_points=tps[:5],
            ),
            decisions=self.records,
        )
