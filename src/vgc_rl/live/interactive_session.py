"""Real-time interactive Human-vs-AI VGC simulated battle manager powered by local Showdown."""

from __future__ import annotations

import threading
import uuid
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from poke_env.battle.double_battle import DoubleBattle
from poke_env.ps_client import ServerConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.analysis.recorder import _diff_board_events, _short_action_label, _value_to_win_prob, snapshot_battle
from vgc_rl.analysis.schema import (
    ActualTurnOutcome,
    BattleAnalysisDocument,
    BattleResultSummary,
    CandidateDecision,
    DecisionAudit,
    DecisionPhase,
    DecisionRecord,
    OpponentResponseCandidate,
    OutcomeBranch,
    PlayerSummary,
    TurningPoint,
)
from vgc_rl.analysis.visualizer import export_battle_report
from vgc_rl.config import PROJECT_ROOT, EnvConfig
from vgc_rl.env.action_space import compute_joint_mask_table, describe_action
from vgc_rl.env.vgc_env import VGCDoublesEnv
from vgc_rl.i18n import LangMode, tr_species
from vgc_rl.live.advisor import LiveBattleAdvisor
from vgc_rl.teams import FixedTeamBuilder, TeamEntry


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
    ) -> None:
        self.session_id = session_id
        self.advisor = advisor
        self.p1_team = p1_team
        self.p2_team = p2_team
        self.battle_format = battle_format
        self.p2_agent_kind = p2_agent_kind
        self.lock = threading.Lock()
        self.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.env = VGCDoublesEnv(
            env_config=EnvConfig(battle_format=battle_format, strict_actions=True),
            server_configuration=server_configuration,
            team1=FixedTeamBuilder(p1_team),
            team2=FixedTeamBuilder(p2_team),
            log_level=40,
        )
        self.a1_name, self.a2_name = self.env.possible_agents

        # Opponent agent helper
        self._p2_policy: Optional[VGCAutoregressivePolicy] = None
        if p2_agent_kind == "rl":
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
        self._p1_brought_species: list[str] = []
        self._current_analysis: Optional[dict[str, Any]] = None
        self._closed = False

        # Start battle right away
        self.env.reset()
        self._advance_until_p1_or_done()

    def _choose_p2_action(self, battle2: DoubleBattle) -> np.ndarray:
        if self.p2_agent_kind == "random":
            return self._p2_random.select_action(battle2)
        if self.p2_agent_kind == "rl" and self._p2_policy is not None:
            obs2 = self.advisor.encoder.encode(battle2)
            mask2 = compute_joint_mask_table(battle2)
            b0, b1, _, _, _, _ = self._p2_policy.act(
                obs2, mask2, device=self.advisor.device, deterministic=False
            )
            return np.array([b0, b1], dtype=np.int64)
        return self._p2_heuristic.select_action(battle2)

    def _close_last_record(self, battle1: DoubleBattle) -> None:
        if not self.records or self.records[-1].actual_outcome is not None:
            return
        prev = self.records[-1]
        snap_after = snapshot_battle(battle1)
        obs_after = self.advisor.encoder.encode(battle1)
        with torch.no_grad():
            obs_t = torch.as_tensor(obs_after, dtype=torch.float32, device=self.advisor.device).unsqueeze(0)
            val_after = float(self.advisor.policy.value_head(self.advisor.policy.encode_context(obs_t)).squeeze(-1).item())

        if battle1.finished:
            win_prob_after = 1.0 if battle1.won else 0.0
            val_after = 3.0 if battle1.won else -3.0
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
        self.turn_feed.append(
            {
                "step": prev.step_index + 1,
                "turn": prev.turn,
                "phase": prev.phase,
                "action_zh": prev.chosen_description_zh or prev.chosen_description,
                "action_en": prev.chosen_description_en or prev.chosen_description,
                "tag": prev.audit.tag if prev.audit else "Good",
                "regret": prev.audit.regret_vs_best_ev if prev.audit else 0.0,
                "events_zh": ev_zh,
                "events_en": ev_en,
                "win_prob_before": prev.win_prob_before,
                "win_prob_after": win_prob_after,
            }
        )

    def _advance_until_p1_or_done(self) -> dict[str, Any]:
        """Auto-step opponent-only forced switches until P1 needs to act or battle ends."""
        guard = 0
        while guard < 12:
            guard += 1
            b1 = self.env.get_battle(self.a1_name)
            if b1.finished:
                self._close_last_record(b1)
                self._current_analysis = self.advisor.analyze_battle(b1)
                return self.get_state()

            if self.env.is_agent_to_move(self.a1_name):
                self._close_last_record(b1)
                self._current_analysis = self.advisor.analyze_battle(b1)
                return self.get_state()

            # Only P2 needs to act (e.g., P2 fainted and must force-switch)
            b2 = self.env.get_battle(self.a2_name)
            p2_act = self._choose_p2_action(b2) if self.env.is_agent_to_move(self.a2_name) else np.array([0, 0], dtype=np.int64)
            self.env.step({self.a1_name: np.array([0, 0], dtype=np.int64), self.a2_name: p2_act})

        b1 = self.env.get_battle(self.a1_name)
        self._current_analysis = self.advisor.analyze_battle(b1)
        return self.get_state()

    def step_human_action(self, a0: int, a1: int) -> dict[str, Any]:
        """Execute P1's chosen joint action (a0, a1), audit it, step Showdown, and return new live state."""
        with self.lock:
            b1 = self.env.get_battle(self.a1_name)
            if b1.finished:
                return self.get_state()

            mask_tbl = compute_joint_mask_table(b1)
            pair = (int(a0), int(a1))
            if pair not in mask_tbl.valid_pairs:
                raise ValueError(f"Illegal VGC action pair {pair} for current state.")

            # Track exact ordered Team Preview picks
            if b1.teampreview:
                team_list = list(b1.team.values())
                for idx in pair:
                    if 1 <= idx <= len(team_list):
                        sp = team_list[idx - 1].species
                        if sp not in self._p1_brought_species:
                            self._p1_brought_species.append(sp)

            # Build full DecisionRecord auditing the human's actual choice against AI & counterfactuals
            cur = self._current_analysis or self.advisor.analyze_battle(b1)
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
            )
            chosen_prob = next((c.policy_prob for c in cands if c.is_chosen), 0.0)
            phase: DecisionPhase = cur["phase"]
            rec = DecisionRecord(
                step_index=len(self.records),
                turn=int(b1.turn),
                phase=phase,
                board_before=snapshot_battle(b1),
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
            )
            self.records.append(rec)

            # Execute step on local Showdown
            b2 = self.env.get_battle(self.a2_name)
            p2_act = self._choose_p2_action(b2) if self.env.is_agent_to_move(self.a2_name) else np.array([0, 0], dtype=np.int64)
            self.env.step({self.a1_name: np.array([pair[0], pair[1]], dtype=np.int64), self.a2_name: p2_act})
            return self._advance_until_p1_or_done()

    def get_state(self) -> dict[str, Any]:
        b1 = self.env.get_battle(self.a1_name)
        cur = self._current_analysis or self.advisor.analyze_battle(b1)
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
            "turn_feed": self.turn_feed[-20:],
            "decisions_recorded": len(self.records),
        }

    def build_analysis_document(self) -> BattleAnalysisDocument:
        b1 = self.env.get_battle(self.a1_name)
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

        final_snap = snapshot_battle(b1)
        p1_roster_raw = [m.species for m in b1.team.values()]
        p2_roster_raw = [m.species for m in b1.teampreview_opponent_team] or [m.species for m in b1.opponent_team.values()]
        p1_brought_raw = list(self._p1_brought_species) or [m.species for m in b1.team.values() if m.selected_in_teampreview]
        p2_rev_raw = [m.species for m in b1.opponent_team.values()]
        winner = "P1" if b1.won else ("P2" if b1.lost else "Tie")

        return BattleAnalysisDocument(
            schema_version="1.1",
            battle_id=b1.battle_tag or self.session_id,
            battle_format=b1.format or self.battle_format,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            p1_meta=PlayerSummary(
                name="Human + AI Copilot",
                agent_type="Interactive Workbench (Human + Live RL Copilot)",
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
                self.env.close()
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
    ) -> InteractiveBattleSession:
        sid = uuid.uuid4().hex[:8]
        # Keep memory tidy: close oldest if > 4 active sessions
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
