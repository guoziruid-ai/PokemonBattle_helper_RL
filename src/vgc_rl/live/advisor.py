"""Real-time Gen 9 VGC battle analyzer & live PlayShowdown protocol stream tracker."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from poke_env.battle.double_battle import DoubleBattle
from poke_env.teambuilder import Teambuilder

from vgc_rl.agents.heuristics import HeuristicVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy, _masked_logits
from vgc_rl.analysis.outcome_projector import VGCOutcomeProjector, compute_adaptive_risk_score
from vgc_rl.analysis.protocol_trace import build_reasoning_trace
from vgc_rl.analysis.recorder import _short_action_label, _value_to_win_prob, snapshot_battle
from vgc_rl.analysis.schema import CandidateDecision, DecisionPhase
from vgc_rl.config import ModelConfig, resolve_device
from vgc_rl.env.action_space import (
    compute_joint_mask_table,
    describe_action,
    describe_slot_action,
    is_mega_action,
    is_switch_action,
    is_tera_action,
)
from vgc_rl.env.observation import VGCStateEncoder
from vgc_rl.i18n import tr_species

logger = logging.getLogger("vgc_rl.live")


class LiveBattleAdvisor:
    """Computes real-time Top-K VGC recommendations, win-prob, legal UI options, and payoff heatmap."""

    def __init__(
        self,
        *,
        checkpoint_path: Optional[str | Path] = None,
        device: str = "auto",
        battle_format: str = "gen9vgc2025regi",
        top_k: int = 5,
    ) -> None:
        self.device = resolve_device(device)
        self.battle_format = battle_format
        self.top_k = top_k
        self.checkpoint_path: Optional[str] = None
        self.encoder = VGCStateEncoder(gen=9)
        self.projector = VGCOutcomeProjector(gen=9)
        self._heuristic = HeuristicVGCPlayer(
            battle_format=battle_format,
            start_listening=False,
            noise_std=0.0,
        )
        self.policy = self._load_or_init_policy(checkpoint_path)
        self._battle_hidden: dict[str, tuple[int, torch.Tensor]] = {}

    def _get_or_update_hidden(
        self, battle: DoubleBattle, obs_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tag = getattr(battle, "battle_tag", None) or f"live_{id(battle)}"
        turn_key = -1 if battle.teampreview else int(battle.turn)
        cached = self._battle_hidden.get(tag)
        if cached is None or turn_key < cached[0]:
            h_in = self.policy.init_hidden(1, device=self.device)
        else:
            h_in = cached[1]
        ctx, h_next, opp_logits = self.policy.encode_with_belief(obs_t, hidden=h_in)
        if cached is None or turn_key != cached[0]:
            if len(self._battle_hidden) >= 64:
                self._battle_hidden.pop(next(iter(self._battle_hidden)), None)
            self._battle_hidden[tag] = (turn_key, h_next.detach())
        return ctx, h_next, opp_logits

    def _load_or_init_policy(self, checkpoint_path: Optional[str | Path]) -> VGCAutoregressivePolicy:
        if checkpoint_path and Path(checkpoint_path).exists():
            model, _ = VGCAutoregressivePolicy.load_checkpoint(checkpoint_path, device=self.device)
            self.checkpoint_path = str(Path(checkpoint_path).resolve())
            model.eval()
            return model
        model = VGCAutoregressivePolicy(ModelConfig()).to(self.device)
        model.eval()
        self.checkpoint_path = None
        return model

    def reload_checkpoint(self, checkpoint_path: Optional[str | Path]) -> dict[str, Any]:
        self.policy = self._load_or_init_policy(checkpoint_path)
        self._battle_hidden = {}
        return {"checkpoint": self.checkpoint_path, "device": str(self.device)}

    @torch.no_grad()
    def analyze_battle(
        self,
        battle: DoubleBattle,
        *,
        top_k: Optional[int] = None,
        lookahead_depth: int = 2,
        risk_mode: str = "auto",
        ots_mode: bool = True,
    ) -> dict[str, Any]:
        """Analyze a live DoubleBattle state and return a JSON-serializable bilingual analysis packet."""
        k = max(top_k or self.top_k, 6)
        snap = snapshot_battle(battle, ots_mode=ots_mode)

        if battle.finished:
            return {
                "battle_tag": battle.battle_tag,
                "turn": int(battle.turn),
                "phase": "finished",
                "finished": True,
                "won": battle.won,
                "is_ots_mode": bool(ots_mode),
                "board": asdict(snap),
                "value_estimate": 3.0 if battle.won else (-3.0 if battle.lost else 0.0),
                "win_prob": 1.0 if battle.won else (0.0 if battle.lost else 0.5),
                "joint_entropy": 0.0,
                "opp_responses": [],
                "recommendations": [],
                "game_theory": None,
                "legal_actions": {"slot0": [], "slot1_given_0": {}},
                "audit": None,
                "timestamp": datetime.now().strftime("%H:%M:%S"),
            }

        selected_count = sum(1 for p in battle.team.values() if p.selected_in_teampreview)
        if battle.teampreview:
            phase: DecisionPhase = "teampreview_leads" if selected_count < 2 else "teampreview_back"
        elif any(battle.force_switch):
            phase = "force_switch"
        else:
            phase = "battle"

        obs, belief = self.encoder.encode_with_belief(
            battle,
            mask_unrevealed_opp=(not ots_mode),
            ots_mode=ots_mode,
        )
        mask_table = compute_joint_mask_table(battle)

        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        ctx, _, opp_brought_logits = self._get_or_update_hidden(battle, obs_t)
        v_dist = self.policy.predict_value_distribution(ctx)
        value = v_dist.mean
        win_prob = _value_to_win_prob(value)
        nn_opp_probs = torch.sigmoid(opp_brought_logits).squeeze(0).cpu().numpy()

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
        ent1 = 0.0
        for idx, a0 in enumerate(valid_a0s):
            p1 = probs1_b[idx]
            probs1_map[a0] = p1
            p1_nz = p1[p1 > 1e-12]
            ent1 += float(probs0[a0]) * float(-np.sum(p1_nz * np.log(p1_nz)))
        joint_ent = ent0 + ent1

        # Heuristic reference action
        try:
            h_arr = self._heuristic.select_action(battle)
            heur_pair = (int(h_arr[0]), int(h_arr[1]))
        except Exception:
            heur_pair = mask_table.valid_pairs[0]

        scored_pairs: list[tuple[float, tuple[int, int], float, float]] = []
        for ca0, ca1 in mask_table.valid_pairs:
            p0 = float(probs0[ca0])
            p1 = float(probs1_map[ca0][ca1]) if ca0 in probs1_map else 0.0
            scored_pairs.append((p0 * p1, (ca0, ca1), p0, p1))
        scored_pairs.sort(key=lambda x: x[0], reverse=True)

        # Build a strategically complete candidate pool: RL Top-4 + Top-3 tactical heuristic lines
        selected_entries = scored_pairs[: max(4, k - 2)]
        selected_set = {e[1] for e in selected_entries}
        if not battle.teampreview and not any(battle.force_switch):
            heur_ranked: list[tuple[float, tuple[int, int]]] = []
            for ca0, ca1 in mask_table.valid_pairs:
                hs = float(
                    self._heuristic._score_single_slot_action(battle, ca0, 0)
                    + self._heuristic._score_single_slot_action(battle, ca1, 1)
                )
                heur_ranked.append((hs, (ca0, ca1)))
            heur_ranked.sort(key=lambda x: x[0], reverse=True)
            for _, h_pair in heur_ranked[:3]:
                if h_pair not in selected_set and len(selected_entries) < k + 1:
                    found = next((e for e in scored_pairs if e[1] == h_pair), None)
                    if found is not None:
                        selected_entries.append(found)
                        selected_set.add(h_pair)
        if heur_pair not in selected_set:
            found = next((e for e in scored_pairs if e[1] == heur_pair), None)
            if found is not None:
                selected_entries.append(found)
                selected_set.add(heur_pair)

        top_policy_pair = selected_entries[0][1] if selected_entries else mask_table.valid_pairs[0]
        candidates: list[CandidateDecision] = []
        for rank, (jprob, pair, p0, p1) in enumerate(selected_entries, start=1):
            if battle.teampreview:
                h_score = 1.0 if pair == heur_pair else 0.0
            else:
                h_score = float(
                    self._heuristic._score_single_slot_action(battle, pair[0], 0)
                    + self._heuristic._score_single_slot_action(battle, pair[1], 1)
                )
            candidates.append(
                CandidateDecision(
                    rank=rank,
                    action=pair,
                    description=describe_action(battle, pair, lang="bilingual"),
                    description_zh=describe_action(battle, pair, lang="zh"),
                    description_en=describe_action(battle, pair, lang="en"),
                    short_label=_short_action_label(battle, pair, lang="zh"),
                    short_label_zh=_short_action_label(battle, pair, lang="zh"),
                    short_label_en=_short_action_label(battle, pair, lang="en"),
                    is_chosen=(pair == top_policy_pair),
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
            win_prob=win_prob,
            value_std=v_dist.std,
            lookahead_depth=lookahead_depth,
            risk_mode=risk_mode,
            top_m_opp=5,
        )
        gt = self.projector.last_game_theory

        # Highlight best risk-adjusted EV and best Zero-Sum Nash Max-Min action
        best_ev_pair = (
            max(candidates, key=lambda c: c.adaptive_risk_score if not battle.teampreview else c.expected_outcome_score).action
            if candidates
            else top_policy_pair
        )
        if gt and gt.get("row_nash_probs") and len(gt["row_nash_probs"]) == len(candidates):
            best_nash_idx = int(np.argmax(gt["row_nash_probs"]))
            best_nash_pair = candidates[best_nash_idx].action
        else:
            best_nash_pair = best_ev_pair
        eff_wp = {"protect_lead": 0.80, "balanced": 0.50, "comeback": 0.20}.get(risk_mode, win_prob)
        _, risk_regime = compute_adaptive_risk_score(0.0, 0.0, 0.0, eff_wp)

        opp_belief_payload = []
        for idx, opp_mon in enumerate(belief.opp_roster[:6]):
            key = (opp_mon.base_species or opp_mon.species).lower()
            ob = belief.opp_beliefs.get(key)
            if ob is None:
                continue
            nn_p = float(nn_opp_probs[idx]) if idx < len(nn_opp_probs) else ob.brought_prob
            blended_p = 1.0 if ob.revealed else (0.0 if ob.eliminated else float(np.clip(0.65 * ob.brought_prob + 0.35 * nn_p, 0.0, 1.0)))
            opp_belief_payload.append(
                {
                    "species": tr_species(opp_mon.species, "en"),
                    "species_zh": tr_species(opp_mon.species, "zh"),
                    "revealed": ob.revealed,
                    "eliminated": ob.eliminated,
                    "brought_prob": blended_p,
                    "info_completeness": ob.info_completeness,
                    "speed_range": [round(ob.min_eff_speed, 1), round(ob.max_eff_speed, 1)],
                }
            )

        # Build structured legal actions for interactive controls
        slot0_options = []
        slot1_given_0: dict[str, list[dict[str, Any]]] = {}
        for a0 in valid_a0s:
            slot0_options.append(
                {
                    "action": a0,
                    "label_zh": describe_slot_action(battle, a0, 0, lang="zh"),
                    "label_en": describe_slot_action(battle, a0, 0, lang="en"),
                    "is_switch": is_switch_action(a0),
                    "is_mega": is_mega_action(a0),
                    "is_tera": is_tera_action(a0),
                    "prob": float(probs0[a0]),
                }
            )
            m1 = mask_table.get_slot1_mask(a0)
            valid_a1s = [int(i) for i in np.flatnonzero(m1 > 0.5)]
            slot1_given_0[str(a0)] = [
                {
                    "action": a1,
                    "label_zh": describe_slot_action(battle, a1, 1, lang="zh"),
                    "label_en": describe_slot_action(battle, a1, 1, lang="en"),
                    "is_switch": is_switch_action(a1),
                    "is_mega": is_mega_action(a1),
                    "is_tera": is_tera_action(a1),
                    "prob": float(probs1_map[a0][a1]) if a0 in probs1_map else 0.0,
                }
                for a1 in valid_a1s
            ]

        recs_payload = []
        elim_row_map = {e["index"]: e for e in (gt.get("eliminated_rows", []) if gt else [])}
        for idx, c in enumerate(candidates):
            d = asdict(c)
            d["is_heuristic_best"] = (c.action == heur_pair)
            d["is_best_ev"] = (c.action == best_ev_pair)
            d["is_nash_best"] = (c.action == best_nash_pair)
            d["nash_prob"] = float(gt["row_nash_probs"][idx]) if (gt and idx < len(gt.get("row_nash_probs", []))) else 0.0
            d["maxmin_value"] = float(gt["row_maxmin_values"][idx]) if (gt and idx < len(gt.get("row_maxmin_values", []))) else c.worst_case_score
            d["nash_ev"] = float(gt["row_nash_evs"][idx]) if (gt and idx < len(gt.get("row_nash_evs", []))) else c.expected_outcome_score
            d["is_dominated"] = idx in elim_row_map
            d["dominated_by"] = elim_row_map[idx]["dominated_by"] if idx in elim_row_map else None
            recs_payload.append(d)

        reasoning = build_reasoning_trace(
            battle,
            belief=belief,
            value_mean=value,
            value_std=v_dist.std,
            value_cvar=v_dist.cvar_20,
            win_prob=win_prob,
            risk_regime=risk_regime,
            joint_entropy=joint_ent,
            candidates=candidates,
            opp_responses=opp_resps,
            game_theory=gt,
            audit=audit,
        )

        return {
            "battle_tag": battle.battle_tag,
            "turn": int(battle.turn),
            "phase": phase,
            "finished": False,
            "won": battle.won,
            "board": asdict(snap),
            "value_estimate": value,
            "value_std": v_dist.std,
            "value_cvar_20": v_dist.cvar_20,
            "value_top_20": v_dist.top_20,
            "win_prob": win_prob,
            "risk_regime": risk_regime,
            "risk_mode": risk_mode,
            "lookahead_depth": lookahead_depth,
            "is_ots_mode": belief.is_ots_mode,
            "opp_info_completeness": belief.avg_opp_info_completeness,
            "opp_brought_belief": opp_belief_payload,
            "joint_entropy": joint_ent,
            "opp_responses": [asdict(r) for r in opp_resps],
            "recommendations": recs_payload,
            "game_theory": gt,
            "reasoning": reasoning,
            "recommended_best_ev_action": list(best_ev_pair),
            "recommended_nash_action": list(best_nash_pair),
            "recommended_policy_action": list(top_policy_pair),
            "recommended_heuristic_action": list(heur_pair),
            "legal_actions": {
                "slot0": slot0_options,
                "slot1_given_0": slot1_given_0,
            },
            "audit": asdict(audit),
            "timestamp": datetime.now().strftime("%H:%M:%S"),
        }


class LiveProtocolRoomTracker:
    """Ingests live PlayShowdown room protocol lines (from browser userscript or pasted log)
    into real poke-env DoubleBattle instances and returns real-time AI analysis."""

    def __init__(self, advisor: LiveBattleAdvisor) -> None:
        self.advisor = advisor
        self.rooms: dict[str, DoubleBattle] = {}
        self.latest_analysis: dict[str, dict[str, Any]] = {}
        self.event_logs: dict[str, list[str]] = {}
        self._logger = logging.getLogger("vgc_rl.live.protocol")
        self._logger.setLevel(logging.WARNING)

    def reset_room(self, room_id: str) -> None:
        self.rooms.pop(room_id, None)
        self.latest_analysis.pop(room_id, None)
        self.event_logs.pop(room_id, None)

    def list_rooms(self) -> list[dict[str, Any]]:
        out = []
        for rid, battle in self.rooms.items():
            last = self.latest_analysis.get(rid)
            out.append(
                {
                    "room_id": rid,
                    "turn": int(battle.turn),
                    "finished": bool(battle.finished),
                    "teampreview": bool(battle.teampreview),
                    "win_prob": last["win_prob"] if last else 0.5,
                    "timestamp": last["timestamp"] if last else "",
                }
            )
        return out

    def _get_or_create_room(self, room_id: str, username: str) -> DoubleBattle:
        if room_id not in self.rooms:
            battle = DoubleBattle(
                battle_tag=room_id,
                username=username or "Player",
                logger=self._logger,
                gen=9,
            )
            self.rooms[room_id] = battle
            self.event_logs[room_id] = []
        return self.rooms[room_id]

    def ingest_protocol(
        self,
        room_id: str,
        raw_chunk: str,
        *,
        username: str = "Player",
        reset: bool = False,
    ) -> dict[str, Any]:
        """Feed raw Showdown protocol lines into DoubleBattle and compute updated live analysis."""
        if reset:
            self.reset_room(room_id)
        battle = self._get_or_create_room(room_id, username)

        # Split raw chunk into protocol lines
        lines = [ln.strip() for ln in raw_chunk.replace("\r\n", "\n").split("\n") if ln.strip()]
        parsed_count = 0
        for line in lines:
            if line.startswith(">"):
                continue
            if not line.startswith("|"):
                continue
            parts = line.split("|")
            if len(parts) < 2:
                continue
            msg_type = parts[1]

            try:
                if msg_type == "init":
                    continue
                elif msg_type == "request":
                    payload_str = "|".join(parts[2:]).strip()
                    if payload_str:
                        req_json = json.loads(payload_str)
                        # Sync username/role from request if available
                        side_name = req_json.get("side", {}).get("name")
                        if side_name:
                            battle._player_username = side_name
                        side_id = req_json.get("side", {}).get("id")
                        if side_id in ("p1", "p2"):
                            battle._player_role = side_id
                        battle.parse_request(req_json, strict_battle_tracking=False)
                        parsed_count += 1
                elif msg_type == "showteam":
                    role = parts[2]
                    packed = "|".join(parts[3:])
                    tb_team = Teambuilder.parse_packed_team(packed)
                    preview_list = (
                        battle.teampreview_team
                        if role == battle.player_role
                        else battle.teampreview_opponent_team
                    )
                    for tb_mon in tb_team:
                        ident_name = tb_mon.nickname or tb_mon.species or ""
                        if not ident_name:
                            continue
                        matched_details = None
                        for pm in preview_list:
                            if pm.identifies_as(ident_name):
                                matched_details = pm._last_details
                                break
                        mon = battle.get_pokemon(
                            f"{role}: {ident_name}",
                            details=matched_details or f"{tb_mon.species or ident_name}, L50",
                        )
                        mon._update_from_teambuilder(tb_mon)
                    parsed_count += 1
                elif msg_type == "win":
                    winner = parts[2] if len(parts) > 2 else ""
                    battle.won_by(winner)
                    parsed_count += 1
                elif msg_type == "tie":
                    battle.tied()
                    parsed_count += 1
                else:
                    battle.parse_message(parts)
                    parsed_count += 1
            except Exception as exc:
                logger.debug("Skipped live protocol line '%s': %s", line[:80], exc)

            self.event_logs[room_id].append(line[:180])
            if len(self.event_logs[room_id]) > 200:
                self.event_logs[room_id] = self.event_logs[room_id][-200:]

        # Ensure battle_role defaults safely if player hasn't received request yet
        if battle.player_role is None:
            battle._player_role = "p1"

        analysis = self.advisor.analyze_battle(battle)
        analysis["room_id"] = room_id
        analysis["parsed_lines"] = parsed_count
        self.latest_analysis[room_id] = analysis
        return analysis
