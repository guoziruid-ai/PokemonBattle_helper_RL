"""Real-time interactive Human-vs-AI VGC simulated battle manager with split P1/P2 strategy feed."""

from __future__ import annotations

import threading
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from poke_env.battle.double_battle import DoubleBattle
from poke_env.ps_client import ServerConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.analysis.protocol_trace import extract_turn_execution_and_rng
from vgc_rl.analysis.recorder import _diff_board_events, _short_action_label, _value_to_win_prob, snapshot_battle
from vgc_rl.analysis.schema import (
    ActualTurnOutcome,
    BattleAnalysisDocument,
    BattleResultSummary,
    BoardSnapshot,
    CandidateDecision,
    DecisionPhase,
    DecisionRecord,
    OutcomeBranch,
    PlayerSummary,
    TurningPoint,
)
from vgc_rl.analysis.visualizer import export_battle_report
from vgc_rl.config import PROJECT_ROOT
from vgc_rl.env.action_space import (
    compute_joint_mask_table,
    decode_move_from_action,
    describe_action,
    describe_slot_action,
    is_mega_action,
    is_switch_action,
    is_tera_action,
)
from vgc_rl.i18n import LangMode, tr_species
from vgc_rl.live.advisor import LiveBattleAdvisor
from vgc_rl.live.sim_bridge import ShowdownSimBridge
from vgc_rl.teams import TeamEntry
from vgc_rl.vgc_mechanics import (
    PROTECT_MOVES,
    REDIRECTION_MOVES,
    SPEED_CONTROL_MOVES,
    VGC_BROUGHT_TEAM_SIZE,
    get_format_brought_size,
    get_merged_opponent_roster,
    get_revealed_opponent_mons,
)


def _split_board_events(before: BoardSnapshot, after: BoardSnapshot) -> dict[str, list[str]]:
    """Split turn board changes cleanly into P1 events, P2 events, and shared field/weather events."""
    my_zh: list[str] = []
    my_en: list[str] = []
    opp_zh: list[str] = []
    opp_en: list[str] = []
    fld_zh: list[str] = []
    fld_en: list[str] = []

    b_my = {m.base_species or m.species: m for m in before.my_team}
    a_my = {m.base_species or m.species: m for m in after.my_team}
    for sp_key, am in a_my.items():
        bm = b_my.get(sp_key)
        if bm is None:
            continue
        nm_zh = am.species_zh or am.species
        nm_en = am.species
        if not bm.is_mega and am.is_mega:
            my_zh.append(f"{nm_zh} 触发超级进化")
            my_en.append(f"{nm_en} Mega Evolved")
        if not bm.is_terastallized and am.is_terastallized:
            my_zh.append(f"{nm_zh} 触发太晶化 ({am.tera_type_zh or am.tera_type or '太晶'})")
            my_en.append(f"{nm_en} Terastallized ({am.tera_type or 'Tera'})")
        if not bm.fainted and am.fainted:
            my_zh.append(f"{nm_zh} 濒死倒下")
            my_en.append(f"{nm_en} fainted")
        elif abs(am.hp_fraction - bm.hp_fraction) >= 0.03:
            delta_pct = int(round((am.hp_fraction - bm.hp_fraction) * 100))
            my_zh.append(f"{nm_zh} HP {int(bm.hp_fraction*100)}% → {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")
            my_en.append(f"{nm_en} HP {int(bm.hp_fraction*100)}% -> {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")

    b_opp = {m.base_species or m.species: m for m in before.opp_team}
    a_opp = {m.base_species or m.species: m for m in after.opp_team}
    for sp_key, am in a_opp.items():
        bm = b_opp.get(sp_key)
        if bm is None:
            continue
        nm_zh = am.species_zh or am.species
        nm_en = am.species
        if not bm.revealed and am.revealed:
            opp_zh.append(f"派出 {nm_zh} ({int(am.hp_fraction*100)}% HP)")
            opp_en.append(f"Sent out {nm_en} ({int(am.hp_fraction*100)}% HP)")
        if not bm.is_mega and am.is_mega:
            opp_zh.append(f"{nm_zh} 触发超级进化")
            opp_en.append(f"{nm_en} Mega Evolved")
        if not bm.is_terastallized and am.is_terastallized:
            opp_zh.append(f"{nm_zh} 触发太晶化 ({am.tera_type_zh or am.tera_type or '太晶'})")
            opp_en.append(f"{nm_en} Terastallized ({am.tera_type or 'Tera'})")
        if not bm.fainted and am.fainted:
            opp_zh.append(f"{nm_zh} 濒死倒下")
            opp_en.append(f"{nm_en} fainted")
        elif bm.revealed and am.revealed and abs(am.hp_fraction - bm.hp_fraction) >= 0.03:
            delta_pct = int(round((am.hp_fraction - bm.hp_fraction) * 100))
            opp_zh.append(f"{nm_zh} HP {int(bm.hp_fraction*100)}% → {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")
            opp_en.append(f"{nm_en} HP {int(bm.hp_fraction*100)}% -> {int(am.hp_fraction*100)}% ({delta_pct:+d}%)")

    for sc_z, sc_e in zip(after.my_side_conditions_zh or after.my_side_conditions, after.my_side_conditions):
        if sc_e not in before.my_side_conditions:
            my_zh.append(f"己侧开启 {sc_z}")
            my_en.append(f"Ally side gained {sc_e}")
    for sc_z, sc_e in zip(after.opp_side_conditions_zh or after.opp_side_conditions, after.opp_side_conditions):
        if sc_e not in before.opp_side_conditions:
            opp_zh.append(f"敌侧开启 {sc_z}")
            opp_en.append(f"Opp side gained {sc_e}")
    for f_z, f_e in zip(after.fields_zh or after.fields, after.fields):
        if f_e not in before.fields:
            fld_zh.append(f"场地切换为 {f_z}")
            fld_en.append(f"Field -> {f_e}")
    for w_z, w_e in zip(after.weather_zh or after.weather, after.weather):
        if w_e not in before.weather:
            fld_zh.append(f"天气切换为 {w_z}")
            fld_en.append(f"Weather -> {w_e}")

    return {
        "my_events_zh": my_zh,
        "my_events_en": my_en,
        "opp_events_zh": opp_zh,
        "opp_events_en": opp_en,
        "field_events_zh": fld_zh,
        "field_events_en": fld_en,
    }


def _classify_joint_strategy(battle: DoubleBattle, pair: tuple[int, int]) -> tuple[str, str]:
    """Infer a concise human-readable tactical intent tag for a joint doubles action."""
    if battle.teampreview:
        return "6选4阵容锁定", "Team Preview Lock"
    a0, a1 = pair
    tags_zh: list[str] = []
    tags_en: list[str] = []
    move_ids: list[str] = []
    has_mega = is_mega_action(a0) or is_mega_action(a1)
    has_tera = is_tera_action(a0) or is_tera_action(a1)
    sw_cnt = int(is_switch_action(a0)) + int(is_switch_action(a1))

    for pos, act in ((0, a0), (1, a1)):
        dec = decode_move_from_action(battle, act, pos)
        mv = dec[0] if isinstance(dec, tuple) else dec
        if mv is not None:
            move_ids.append(mv.id)

    mset = set(move_ids)
    if has_mega:
        tags_zh.append("超级进化爆发")
        tags_en.append("Mega Burst")
    if has_tera:
        tags_zh.append("太晶爆发")
        tags_en.append("Tera Burst")
    if mset & SPEED_CONTROL_MOVES:
        tags_zh.append("控速展开")
        tags_en.append("Speed Control")
    if "fakeout" in mset:
        tags_zh.append("击掌压制")
        tags_en.append("Fake Out Tempo")
    if mset & REDIRECTION_MOVES or "spore" in mset:
        tags_zh.append("掩护控场")
        tags_en.append("Redirection / Control")
    if mset & PROTECT_MOVES:
        tags_zh.append("守住博弈")
        tags_en.append("Protect Mindgame")
    if sw_cnt >= 1:
        tags_zh.append("轮转换防")
        tags_en.append("Defensive Pivot")

    if not tags_zh:
        if len(move_ids) >= 2:
            return "双攻压制", "Double Offense"
        if len(move_ids) == 1:
            return "单点进攻", "Focused Attack"
        return "待机调整", "Positioning"

    return " · ".join(tags_zh[:2]), " / ".join(tags_en[:2])


class InteractiveBattleSession:
    """One live interactive Gen 9 VGC battle where a human plays P1 against an AI P2 with live Copilot."""

    def __init__(
        self,
        *,
        session_id: str,
        server_configuration: ServerConfiguration,
        advisor: LiveBattleAdvisor,
        p1_team: TeamEntry,
        p2_team: TeamEntry,
        battle_format: str = "gen9vgc2025regi",
        p2_agent_kind: str = "heuristic",
        p2_checkpoint: Optional[str] = None,
        ots_mode: bool = True,
        lookahead_depth: int = 2,
        risk_mode: str = "auto",
    ) -> None:
        self.session_id = session_id
        self.advisor = advisor
        self.p1_team = p1_team
        self.p2_team = p2_team
        self.battle_format = battle_format
        self.p2_agent_kind = p2_agent_kind
        self.ots_mode = bool(ots_mode)
        self.lookahead_depth = max(1, min(3, int(lookahead_depth)))
        self.risk_mode = risk_mode
        self.lock = threading.Lock()
        self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.bridge = ShowdownSimBridge(
            battle_format=battle_format,
            p1_team=p1_team,
            p2_team=p2_team,
            ots_mode=self.ots_mode,
        )

        self._p2_policy: Optional[VGCAutoregressivePolicy] = None
        if p2_agent_kind in {"rl", "rl_minimax"}:
            if p2_checkpoint and Path(p2_checkpoint).exists():
                self._p2_policy, _ = VGCAutoregressivePolicy.load_checkpoint(
                    p2_checkpoint, device=advisor.device
                )
            else:
                self._p2_policy = advisor.policy
        self._p2_heuristic = HeuristicVGCPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            start_listening=False,
            noise_std=0.05,
        )
        self._p2_random = RandomVGCPlayer(
            battle_format=battle_format,
            server_configuration=server_configuration,
            start_listening=False,
        )

        self.records: list[DecisionRecord] = []
        self.turn_feed: list[dict[str, Any]] = []
        self._step_snapshots: dict[int, dict[str, Any]] = {}
        self.branch_count: int = 1
        self.last_rewind: Optional[dict[str, Any]] = None
        self._p1_brought_species: list[str] = []
        self._p2_leads_order: list[str] = []
        self._p2_seen_order: list[str] = []
        self._pending_p2_meta: Optional[dict[str, str]] = None
        self._replay_cursor: int = 0
        self._current_analysis: Optional[dict[str, Any]] = None
        self._closed = False

        self._advance_until_p1_or_done()

    def _save_step_checkpoint(self, step_index: int) -> None:
        cid = f"step_{step_index}"
        self.bridge.save_checkpoint(cid)
        self._step_snapshots[step_index] = {
            "checkpoint_id": cid,
            "records_len": len(self.records),
            "turn_feed_len": len(self.turn_feed),
            "p1_brought": list(self._p1_brought_species),
            "p2_leads": list(self._p2_leads_order),
            "p2_seen": list(self._p2_seen_order),
            "replay_cursor": int(self._replay_cursor),
            "turn": int(self.bridge.battle1.turn),
        }

    def _track_p2_appearances(self, battle1: DoubleBattle) -> None:
        if battle1.teampreview:
            return
        brought_size = get_format_brought_size(battle1)
        for act in battle1.opponent_active_pokemon:
            if act is None:
                continue
            k = (act.base_species or act.species).lower()
            if k and k not in self._p2_seen_order and len(self._p2_seen_order) < brought_size:
                self._p2_seen_order.append(k)
            if battle1.turn == 1 and k and k not in self._p2_leads_order and len(self._p2_leads_order) < 2:
                self._p2_leads_order.append(k)
        for m in get_revealed_opponent_mons(battle1):
            k = (m.base_species or m.species).lower()
            if k and k not in self._p2_seen_order and len(self._p2_seen_order) < brought_size:
                self._p2_seen_order.append(k)

    def _analyze_p1(self, battle1: DoubleBattle) -> dict[str, Any]:
        return self.advisor.analyze_battle(
            battle1,
            lookahead_depth=self.lookahead_depth,
            risk_mode=self.risk_mode,
            ots_mode=self.ots_mode,
        )

    def update_settings(
        self,
        *,
        lookahead_depth: Optional[int] = None,
        risk_mode: Optional[str] = None,
        ots_mode: Optional[bool] = None,
    ) -> dict[str, Any]:
        with self.lock:
            if lookahead_depth is not None:
                self.lookahead_depth = max(1, min(3, int(lookahead_depth)))
            if risk_mode is not None:
                self.risk_mode = str(risk_mode)
            ots_changed = False
            if ots_mode is not None:
                new_ots = bool(ots_mode)
                if new_ots != self.ots_mode:
                    self.ots_mode = new_ots
                    ots_changed = True
            if ots_changed:
                self.bridge.set_ots_mode(self.ots_mode)
                self._replay_cursor = len(getattr(self.bridge.battle1, "_replay_data", []) or [])
            b1 = self.bridge.battle1
            self._current_analysis = self._analyze_p1(b1)
            return self.get_state()

    def _choose_p2_action(self, battle2: DoubleBattle) -> np.ndarray:
        if self.p2_agent_kind == "random":
            return self._p2_random.select_action(battle2)
        if self.p2_agent_kind == "rl_minimax" and self._p2_policy is not None and not battle2.teampreview:
            # Opponent uses Nash Max-Min multi-step lookahead!
            an2 = self.advisor.analyze_battle(battle2, lookahead_depth=min(2, self.lookahead_depth), ots_mode=self.ots_mode)
            act = an2.get("recommended_nash_action") or an2.get("recommended_best_ev_action")
            if act and len(act) == 2:
                return np.array([int(act[0]), int(act[1])], dtype=np.int64)
        if self.p2_agent_kind in {"rl", "rl_minimax"} and self._p2_policy is not None:
            obs2 = self.advisor.encoder.encode(battle2)
            mask2 = compute_joint_mask_table(battle2)
            b0, b1, _, _, _, _ = self._p2_policy.act(
                obs2, mask2, device=self.advisor.device, deterministic=False
            )
            return np.array([b0, b1], dtype=np.int64)
        return self._p2_heuristic.select_action(battle2)

    def _describe_p2_move(self, battle2: DoubleBattle, p2_act: np.ndarray) -> dict[str, str]:
        pair = (int(p2_act[0]), int(p2_act[1]))
        if battle2.teampreview:
            return {
                "opp_slot0_zh": "选出阵容已锁定（防剧透，登场后揭晓）",
                "opp_slot1_zh": "",
                "opp_slot0_en": "Team preview locked (hidden until sent out)",
                "opp_slot1_en": "",
                "opp_action_zh": "对手已锁定 6 选 4 阵容",
                "opp_action_en": "Opponent locked 6-pick-4 lineup",
                "opp_strategy_zh": "阵容选出",
                "opp_strategy_en": "Team Preview",
            }
        s0_zh = describe_slot_action(battle2, pair[0], 0, lang="zh")
        s1_zh = describe_slot_action(battle2, pair[1], 1, lang="zh")
        s0_en = describe_slot_action(battle2, pair[0], 0, lang="en")
        s1_en = describe_slot_action(battle2, pair[1], 1, lang="en")
        m0 = battle2.active_pokemon[0]
        m1 = battle2.active_pokemon[1]
        n0_zh = tr_species(m0.species, "zh") if m0 else "空位"
        n1_zh = tr_species(m1.species, "zh") if m1 else "空位"
        n0_en = tr_species(m0.species, "en") if m0 else "Empty"
        n1_en = tr_species(m1.species, "en") if m1 else "Empty"
        strat_zh, strat_en = _classify_joint_strategy(battle2, pair)
        return {
            "opp_slot0_zh": f"左位({n0_zh}): {s0_zh}",
            "opp_slot1_zh": f"右位({n1_zh}): {s1_zh}",
            "opp_slot0_en": f"Left({n0_en}): {s0_en}",
            "opp_slot1_en": f"Right({n1_en}): {s1_en}",
            "opp_action_zh": describe_action(battle2, pair, lang="zh"),
            "opp_action_en": describe_action(battle2, pair, lang="en"),
            "opp_strategy_zh": strat_zh,
            "opp_strategy_en": strat_en,
        }

    def _close_last_record(self, battle1: DoubleBattle) -> None:
        self._track_p2_appearances(battle1)
        if not self.records or self.records[-1].actual_outcome is not None:
            return
        prev = self.records[-1]
        snap_after = snapshot_battle(battle1, ots_mode=self.ots_mode)
        obs_after = self.advisor.encoder.encode(battle1, mask_unrevealed_opp=(not self.ots_mode))
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_after, dtype=torch.float32, device=self.advisor.device).unsqueeze(0)
            val_after = float(self.advisor.policy.value_head(self.advisor.policy.encode_context(obs_t)).squeeze(-1).item())

        if battle1.finished:
            win_prob_after = 1.0 if battle1.won else 0.0
            val_after = 3.0 if battle1.won else -3.0
        else:
            win_prob_after = _value_to_win_prob(val_after)

        ev_zh, ev_en = _diff_board_events(prev.board_before, snap_after)
        split_ev = _split_board_events(prev.board_before, snap_after)
        engine_rng = self.bridge.pop_rng_events()
        raw_replay = list(getattr(battle1, "_replay_data", []) or [])
        turn_slice = raw_replay[max(0, self._replay_cursor) :]
        # Automatically tighten hidden opponent Speed EV/SP belief bounds from observed turn move order
        try:
            self.advisor.encoder.belief_tracker.observe_turn_protocol(battle1, turn_slice)
        except Exception:
            pass
        proto_trace = extract_turn_execution_and_rng(
            battle1, self._replay_cursor, engine_rng_events=engine_rng
        )
        self._replay_cursor = len(raw_replay)

        # Split own action into Slot 0 / Slot 1 cleanly
        act_zh_full = prev.chosen_description_zh or prev.chosen_description
        act_en_full = prev.chosen_description_en or prev.chosen_description
        p1_parts_zh = [p.strip() for p in act_zh_full.split("|")]
        p1_parts_en = [p.strip() for p in act_en_full.split("|")]

        p2_meta = self._pending_p2_meta or {
            "opp_slot0_zh": proto_trace["opp_slot0_zh"] or "无动作 / 待机",
            "opp_slot1_zh": proto_trace["opp_slot1_zh"],
            "opp_slot0_en": proto_trace["opp_slot0_en"] or "No action / Wait",
            "opp_slot1_en": proto_trace["opp_slot1_en"],
            "opp_action_zh": proto_trace["opp_action_zh"] or "无动作",
            "opp_action_en": proto_trace["opp_action_en"] or "No action",
            "opp_strategy_zh": proto_trace["opp_strategy_zh"] or "待机",
            "opp_strategy_en": proto_trace["opp_strategy_en"] or "Wait",
        }
        self._pending_p2_meta = None

        my_strat_zh = getattr(prev, "_my_strategy_zh", proto_trace["my_strategy_zh"] or "战术执行")
        my_strat_en = getattr(prev, "_my_strategy_en", proto_trace["my_strategy_en"] or "Tactical Line")

        prev.actual_outcome = ActualTurnOutcome(
            board_after=snap_after,
            value_after=val_after,
            win_prob_after=win_prob_after,
            value_delta=val_after - prev.value_before,
            my_hp_delta_actual=snap_after.my_total_hp - prev.board_before.my_total_hp,
            opp_hp_delta_actual=snap_after.opp_total_hp - prev.board_before.opp_total_hp,
            events=ev_zh,
            events_en=ev_en,
            opp_action_zh=p2_meta["opp_action_zh"],
            opp_action_en=p2_meta["opp_action_en"],
            opp_strategy_zh=p2_meta["opp_strategy_zh"],
            opp_strategy_en=p2_meta["opp_strategy_en"],
            my_strategy_zh=my_strat_zh,
            my_strategy_en=my_strat_en,
            action_order_zh=proto_trace["action_order_zh"],
            action_order_en=proto_trace["action_order_en"],
            rng_events_zh=proto_trace["rng_events_zh"],
            rng_events_en=proto_trace["rng_events_en"],
            rng_summary_zh=proto_trace["rng_summary_zh"],
            rng_summary_en=proto_trace["rng_summary_en"],
            my_events_zh=split_ev["my_events_zh"],
            my_events_en=split_ev["my_events_en"],
            opp_events_zh=split_ev["opp_events_zh"],
            opp_events_en=split_ev["opp_events_en"],
            field_events_zh=split_ev["field_events_zh"],
            field_events_en=split_ev["field_events_en"],
        )

        self.turn_feed.append(
            {
                "step": prev.step_index + 1,
                "step_index": prev.step_index,
                "can_rewind": prev.step_index in self._step_snapshots,
                "turn": prev.turn,
                "phase": prev.phase,
                "action_zh": act_zh_full,
                "action_en": act_en_full,
                "my_slot0_zh": p1_parts_zh[0] if p1_parts_zh else act_zh_full,
                "my_slot1_zh": p1_parts_zh[1] if len(p1_parts_zh) > 1 else "",
                "my_slot0_en": p1_parts_en[0] if p1_parts_en else act_en_full,
                "my_slot1_en": p1_parts_en[1] if len(p1_parts_en) > 1 else "",
                "my_strategy_zh": my_strat_zh,
                "my_strategy_en": my_strat_en,
                **p2_meta,
                "tag": prev.audit.tag if prev.audit else "Good",
                "regret": prev.audit.regret_vs_best_ev if prev.audit else 0.0,
                "events_zh": ev_zh,
                "events_en": ev_en,
                **split_ev,
                "action_order_zh": proto_trace["action_order_zh"],
                "action_order_en": proto_trace["action_order_en"],
                "rng_events_zh": proto_trace["rng_events_zh"],
                "rng_events_en": proto_trace["rng_events_en"],
                "rng_details": proto_trace.get("rng_details", []),
                "rng_summary_zh": proto_trace["rng_summary_zh"],
                "rng_summary_en": proto_trace["rng_summary_en"],
                "rng_counts": proto_trace["rng_counts"],
                "win_prob_before": prev.win_prob_before,
                "win_prob_after": win_prob_after,
            }
        )

    def _advance_until_p1_or_done(self) -> dict[str, Any]:
        guard = 0
        while guard < 64:
            guard += 1
            b1 = self.bridge.battle1
            if b1.finished or self.bridge._ended:
                self._close_last_record(b1)
                self._current_analysis = self._analyze_p1(b1)
                return self.get_state()

            if self.bridge.is_p1_to_move():
                self._close_last_record(b1)
                self._current_analysis = self._analyze_p1(b1)
                return self.get_state()

            b2 = self.bridge.battle2
            if not self.bridge.is_p2_to_move():
                break
            p2_act = self._choose_p2_action(b2)
            self.bridge.step(None, p2_act)

        b1 = self.bridge.battle1
        self._close_last_record(b1)
        self._current_analysis = self._analyze_p1(b1)
        return self.get_state()

    def rewind_to_step(self, step_index: int, *, reseed_rng: bool = True) -> dict[str, Any]:
        """Rewind the live L2 Showdown battle back to the exact state before ``step_index`` (0-indexed)."""
        with self.lock:
            idx = int(step_index)
            snap = self._step_snapshots.get(idx)
            if snap is None:
                raise ValueError(f"No rewind checkpoint found for step #{idx + 1}.")

            self.bridge.restore_checkpoint(snap["checkpoint_id"], reseed_rng=bool(reseed_rng))
            self.records = self.records[: snap["records_len"]]
            self.turn_feed = self.turn_feed[: snap["turn_feed_len"]]
            self._p1_brought_species = list(snap["p1_brought"])
            self._p2_leads_order = list(snap["p2_leads"])
            self._p2_seen_order = list(snap["p2_seen"])
            self._replay_cursor = int(snap["replay_cursor"])
            self._pending_p2_meta = None

            # Drop checkpoints strictly after idx so future timeline stays consistent
            stale_keys = [k for k in self._step_snapshots if k > idx]
            for k in stale_keys:
                self._step_snapshots.pop(k, None)
            self.bridge.prune_checkpoints([v["checkpoint_id"] for v in self._step_snapshots.values()])

            self.branch_count += 1
            self.last_rewind = {
                "to_step": idx + 1,
                "to_turn": int(self.bridge.battle1.turn),
                "branch": self.branch_count,
                "reseed_rng": bool(reseed_rng),
            }
            self._current_analysis = self._analyze_p1(self.bridge.battle1)
            return self.get_state()

    def step_human_action(self, a0: int, a1: int) -> dict[str, Any]:
        with self.lock:
            b1 = self.bridge.battle1
            if b1.finished:
                return self.get_state()

            mask_tbl = compute_joint_mask_table(b1)
            pair = (int(a0), int(a1))
            if pair not in mask_tbl.valid_pairs:
                raise ValueError(f"Illegal VGC action pair {pair} for current state.")

            # Save exact pre-decision Showdown checkpoint so user can rewind to this step at any time!
            self._save_step_checkpoint(len(self.records))

            if b1.teampreview:
                team_list = list(b1.team.values())
                for idx in pair:
                    if 1 <= idx <= len(team_list):
                        sp = team_list[idx - 1].species
                        if sp not in self._p1_brought_species:
                            self._p1_brought_species.append(sp)

            cur = self._current_analysis or self._analyze_p1(b1)
            cands: list[CandidateDecision] = []
            for raw_c in cur["recommendations"]:
                branches = [OutcomeBranch(**b) for b in raw_c.get("outcomes_vs_opp", [])]
                act_t = (int(raw_c["action"][0]), int(raw_c["action"][1]))
                cands.append(
                    CandidateDecision(
                        rank=int(raw_c["rank"]),
                        action=act_t,
                        description=raw_c["description"],
                        description_zh=raw_c.get("description_zh", ""),
                        description_en=raw_c.get("description_en", ""),
                        short_label=raw_c["short_label"],
                        short_label_zh=raw_c.get("short_label_zh", ""),
                        short_label_en=raw_c.get("short_label_en", ""),
                        is_chosen=(act_t == pair),
                        policy_prob=float(raw_c["policy_prob"]),
                        slot0_prob=float(raw_c["slot0_prob"]),
                        slot1_cond_prob=float(raw_c["slot1_cond_prob"]),
                        heuristic_score=float(raw_c["heuristic_score"]),
                        expected_outcome_score=float(raw_c["expected_outcome_score"]),
                        worst_case_score=float(raw_c["worst_case_score"]),
                        best_case_score=float(raw_c["best_case_score"]),
                        hit_reliability=float(raw_c["hit_reliability"]),
                        outcomes_vs_opp=branches,
                    )
                )

            if not any(c.is_chosen for c in cands):
                cands.append(
                    CandidateDecision(
                        rank=len(cands) + 1,
                        action=pair,
                        description=describe_action(b1, pair, lang="bilingual"),
                        description_zh=describe_action(b1, pair, lang="zh"),
                        description_en=describe_action(b1, pair, lang="en"),
                        short_label=_short_action_label(b1, pair, lang="zh"),
                        short_label_zh=_short_action_label(b1, pair, lang="zh"),
                        short_label_en=_short_action_label(b1, pair, lang="en"),
                        is_chosen=True,
                        policy_prob=0.01,
                        slot0_prob=0.1,
                        slot1_cond_prob=0.1,
                        heuristic_score=0.0,
                        expected_outcome_score=0.0,
                        worst_case_score=0.0,
                        best_case_score=0.0,
                        hit_reliability=1.0,
                    )
                )

            heur_act = tuple(cur.get("recommended_heuristic_action", pair))
            opp_resps, audit = self.advisor.projector.project_and_audit(
                b1,
                cands,
                joint_entropy=float(cur["joint_entropy"]),
                heuristic_best_action=(int(heur_act[0]), int(heur_act[1])),
                win_prob=float(cur["win_prob"]),
                value_std=float(cur.get("value_std", 0.0)),
                lookahead_depth=self.lookahead_depth,
                risk_mode=self.risk_mode,
            )
            chosen_prob = next((c.policy_prob for c in cands if c.is_chosen), 0.0)
            phase: DecisionPhase = cur["phase"]
            reas = cur.get("reasoning") or {}
            opp_belief_map = {
                b["species"]: float(b["brought_prob"])
                for b in (cur.get("opp_brought_belief") or [])
            }
            rec = DecisionRecord(
                step_index=len(self.records),
                turn=int(b1.turn),
                phase=phase,
                board_before=snapshot_battle(b1, ots_mode=self.ots_mode),
                value_before=float(cur["value_estimate"]),
                win_prob_before=float(cur["win_prob"]),
                slot0_entropy=float(cur["joint_entropy"]) * 0.5,
                slot1_entropy=float(cur["joint_entropy"]) * 0.5,
                joint_entropy=float(cur["joint_entropy"]),
                chosen_action=pair,
                chosen_description=describe_action(b1, pair, lang="bilingual"),
                chosen_description_zh=describe_action(b1, pair, lang="zh"),
                chosen_description_en=describe_action(b1, pair, lang="en"),
                chosen_prob=chosen_prob,
                opp_responses_considered=opp_resps,
                candidates=cands,
                actual_outcome=None,
                audit=audit,
                value_std=float(cur.get("value_std", 0.0)),
                value_cvar_20=float(cur.get("value_cvar_20", 0.0)),
                risk_regime=str(cur.get("risk_regime", "Balanced")),
                opp_brought_belief=opp_belief_map,
                game_theory=self.advisor.projector.last_game_theory,
                reasoning_steps_zh=list(reas.get("reasoning_steps_zh", [])),
                reasoning_steps_en=list(reas.get("reasoning_steps_en", [])),
                speed_analysis_zh=list(reas.get("speed_analysis_zh", [])),
                speed_analysis_en=list(reas.get("speed_analysis_en", [])),
                rng_forecast_zh=list(reas.get("rng_forecast_zh", [])),
                rng_forecast_en=list(reas.get("rng_forecast_en", [])),
            )
            my_strat_zh, my_strat_en = _classify_joint_strategy(b1, pair)
            setattr(rec, "_my_strategy_zh", my_strat_zh)
            setattr(rec, "_my_strategy_en", my_strat_en)
            self.records.append(rec)
            self._replay_cursor = len(getattr(b1, "_replay_data", []) or [])

            # Capture opponent's actual action & tactical strategy before stepping
            b2 = self.bridge.battle2
            if self.bridge.is_p2_to_move():
                p2_act = self._choose_p2_action(b2)
                self._pending_p2_meta = self._describe_p2_move(b2, p2_act)
            else:
                p2_act = None
                self._pending_p2_meta = None

            self.bridge.step(np.array([pair[0], pair[1]], dtype=np.int64), p2_act)
            return self._advance_until_p1_or_done()

    def get_state(self) -> dict[str, Any]:
        b1 = self.bridge.battle1
        cur = self._current_analysis or self._analyze_p1(b1)
        win_curve = [
            {
                "step": r.step_index + 1,
                "turn": r.turn,
                "phase": r.phase,
                "win_prob": round(r.win_prob_before * 100.0, 1),
                "tag": r.audit.tag if r.audit else "Good",
            }
            for r in self.records
        ]
        win_curve.append(
            {
                "step": len(self.records) + 1,
                "turn": int(b1.turn),
                "phase": "finished" if b1.finished else cur["phase"],
                "win_prob": round(float(cur["win_prob"]) * 100.0, 1),
                "tag": "End" if b1.finished else "Now",
            }
        )
        return {
            "session_id": self.session_id,
            "battle_format": self.battle_format,
            "branch_count": self.branch_count,
            "last_rewind": self.last_rewind,
            "can_undo_last": len(self.records) > 0 and (len(self.records) - 1) in self._step_snapshots,
            "settings": {
                "ots_mode": self.ots_mode,
                "lookahead_depth": self.lookahead_depth,
                "risk_mode": self.risk_mode,
                "p2_agent_kind": self.p2_agent_kind,
            },
            "p1_team": {
                "team_id": self.p1_team.team_id,
                "name_zh": self.p1_team.get_name("zh"),
                "name_en": self.p1_team.get_name("en"),
            },
            "p2_team": {
                "team_id": self.p2_team.team_id,
                "name_zh": self.p2_team.get_name("zh"),
                "name_en": self.p2_team.get_name("en"),
                "agent_kind": self.p2_agent_kind,
            },
            "analysis": cur,
            "win_curve": win_curve,
            # Return the COMPLETE turn audit stream without 10-turn or 60-step truncation
            "turn_feed": list(self.turn_feed),
            "turn_feed_total_steps": len(self.turn_feed),
            "turn_feed_max_turn": max((int(f.get("turn", 0)) for f in self.turn_feed), default=0),
            "decisions_recorded": len(self.records),
        }

    def build_analysis_document(self) -> BattleAnalysisDocument:
        b1 = self.bridge.battle1
        self._close_last_record(b1)
        audits = [r.audit for r in self.records if r.audit is not None]
        regrets = [a.regret_vs_best_ev for a in audits]
        entropies = [r.joint_entropy for r in self.records]
        tag_counts = dict(Counter(a.tag for a in audits))
        agree_rate = sum(1 for a in audits if a.agreement_with_heuristic) / max(1, len(audits))
        avg_regret = float(np.mean(regrets)) if regrets else 0.0
        avg_entropy = float(np.mean(entropies)) if entropies else 0.0
        blunder_pen = 12.0 * tag_counts.get("Blunder", 0) + 5.0 * tag_counts.get("Suboptimal", 0)
        rationality = float(np.clip(100.0 - avg_regret * 55.0 - blunder_pen / max(1, len(audits)) * 3.0, 0.0, 100.0))

        tps: list[TurningPoint] = []
        for r in self.records:
            if r.actual_outcome is None or r.phase.startswith("teampreview"):
                continue
            d_wp = r.actual_outcome.win_prob_after - r.win_prob_before
            if abs(d_wp) >= 0.12 or (r.audit and r.audit.tag in {"Blunder", "Risky"}):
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
                        reason=f"胜率变化 {d_wp*100:+.1f}%",
                        reason_en=f"Win prob shift {d_wp*100:+.1f}%",
                    )
                )
        tps.sort(key=lambda x: abs(x.delta_win_prob), reverse=True)

        final_snap = snapshot_battle(b1, ots_mode=self.ots_mode)
        p1_roster_raw = [m.species for m in b1.team.values()]
        p2_roster_mons = get_merged_opponent_roster(b1)
        p2_by_base = {(m.base_species or m.species).lower(): m.species for m in p2_roster_mons}
        for m in get_revealed_opponent_mons(b1):
            k = (m.base_species or m.species).lower()
            p2_by_base[k] = m.species
            if k not in self._p2_seen_order and len(self._p2_seen_order) < VGC_BROUGHT_TEAM_SIZE:
                self._p2_seen_order.append(k)

        p1_brought_raw = list(self._p1_brought_species) or [m.species for m in b1.team.values() if m.selected_in_teampreview]
        p2_leads_raw = [p2_by_base[k] for k in self._p2_leads_order[:2] if k in p2_by_base]
        ordered_seen = list(dict.fromkeys(self._p2_leads_order[:2] + self._p2_seen_order))[:VGC_BROUGHT_TEAM_SIZE]
        p2_rev_raw = [p2_by_base[k] for k in ordered_seen if k in p2_by_base]
        p2_roster_raw = [m.species for m in p2_roster_mons] or p2_rev_raw
        winner = "P1" if b1.won else ("P2" if b1.lost else "Tie")

        return BattleAnalysisDocument(
            schema_version="1.3",
            battle_id=b1.battle_tag or self.session_id,
            battle_format=b1.format or self.battle_format,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            p1_meta=PlayerSummary(
                name="Human + AI Copilot",
                agent_type="Interactive Workbench (Human + Live RL Minimax Copilot)",
                checkpoint=self.advisor.checkpoint_path,
                team_id=self.p1_team.team_id,
                team_name=self.p1_team.display_name,
                team_name_zh=self.p1_team.get_name("zh"),
                team_name_en=self.p1_team.get_name("en"),
                roster=[tr_species(s, "en") for s in p1_roster_raw],
                roster_zh=[tr_species(s, "zh") for s in p1_roster_raw],
            ),
            p2_meta=PlayerSummary(
                name=f"AI ({self.p2_agent_kind})",
                agent_type=self.p2_agent_kind,
                checkpoint=None,
                team_id=self.p2_team.team_id,
                team_name=self.p2_team.display_name,
                team_name_zh=self.p2_team.get_name("zh"),
                team_name_en=self.p2_team.get_name("en"),
                roster=[tr_species(s, "en") for s in p2_roster_raw],
                roster_zh=[tr_species(s, "zh") for s in p2_roster_raw],
            ),
            result=BattleResultSummary(
                winner=winner,
                total_turns=int(b1.turn),
                final_alive_p1=final_snap.my_alive_count,
                final_alive_p2=final_snap.opp_alive_estimate,
                p1_brought=[tr_species(s, "en") for s in p1_brought_raw],
                p1_brought_zh=[tr_species(s, "zh") for s in p1_brought_raw],
                p2_revealed=[tr_species(s, "en") for s in p2_rev_raw],
                p2_revealed_zh=[tr_species(s, "zh") for s in p2_rev_raw],
                p2_leads=[tr_species(s, "en") for s in p2_leads_raw],
                p2_leads_zh=[tr_species(s, "zh") for s in p2_leads_raw],
                rationality_score=rationality,
                avg_regret=avg_regret,
                avg_entropy=avg_entropy,
                heuristic_agreement_rate=float(agree_rate),
                tag_counts=tag_counts,
                turning_points=tps[:5],
            ),
            decisions=self.records,
        )

    def export_report(self, lang: LangMode = "bilingual") -> dict[str, Any]:
        doc = self.build_analysis_document()
        out_dir = PROJECT_ROOT / "outputs" / "reports" / f"sim_{self.session_id}"
        json_path = doc.save_json(out_dir / "battle_trace.json")
        artifacts = export_battle_report(doc, out_dir, lang=lang, export_pdf=True, export_pngs=True)
        artifacts["json_path"] = str(json_path)
        artifacts["report_id"] = f"sim_{self.session_id}"
        return artifacts

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                self.bridge.close()
            except Exception:
                pass


class InteractiveBattleManager:
    """Manages active interactive VGC simulation sessions."""

    def __init__(self, server_configuration: ServerConfiguration, advisor: LiveBattleAdvisor) -> None:
        self.server_configuration = server_configuration
        self.advisor = advisor
        self.sessions: dict[str, InteractiveBattleSession] = {}

    def create_session(
        self,
        *,
        p1_team: TeamEntry,
        p2_team: TeamEntry,
        battle_format: str = "gen9vgc2025regi",
        p2_agent_kind: str = "heuristic",
        p2_checkpoint: Optional[str] = None,
        ots_mode: bool = True,
        lookahead_depth: int = 2,
        risk_mode: str = "auto",
    ) -> InteractiveBattleSession:
        sid = uuid.uuid4().hex[:8]
        if len(self.sessions) >= 4:
            oldest = next(iter(self.sessions))
            self.close_session(oldest)
        sess = InteractiveBattleSession(
            session_id=sid,
            server_configuration=self.server_configuration,
            advisor=self.advisor,
            p1_team=p1_team,
            p2_team=p2_team,
            battle_format=battle_format,
            p2_agent_kind=p2_agent_kind,
            p2_checkpoint=p2_checkpoint,
            ots_mode=ots_mode,
            lookahead_depth=lookahead_depth,
            risk_mode=risk_mode,
        )
        self.sessions[sid] = sess
        return sess

    def get_session(self, session_id: str) -> Optional[InteractiveBattleSession]:
        return self.sessions.get(session_id)

    def close_session(self, session_id: str) -> bool:
        sess = self.sessions.pop(session_id, None)
        if sess is not None:
            sess.close()
            return True
        return False

    def close_all(self) -> None:
        for sid in list(self.sessions.keys()):
            self.close_session(sid)
