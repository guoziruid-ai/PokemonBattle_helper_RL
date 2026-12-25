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
from vgc_rl.analysis.outcome_projector import VGCOutcomeProjector
from vgc_rl.analysis.recorder import _short_action_label, _value_to_win_prob, snapshot_battle
from vgc_rl.analysis.schema import CandidateDecision, DecisionPhase
from vgc_rl.config import ModelConfig, resolve_device
from vgc_rl.env.action_space import (
    compute_joint_mask_table,
    describe_action,
    describe_slot_action,
    is_switch_action,
    is_tera_action,
)
from vgc_rl.env.observation import VGCStateEncoder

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
        return {"checkpoint": self.checkpoint_path, "device": str(self.device)}

    @torch.no_grad()
    def analyze_battle(
        self,
        battle: DoubleBattle,
        *,
        top_k: Optional[int] = None,
    ) -> dict[str, Any]:
        """Analyze a live DoubleBattle state and return a JSON-serializable bilingual analysis packet."""
        k = top_k or self.top_k
        snap = snapshot_battle(battle)

        if battle.finished:
            return {
                "battle_tag": battle.battle_tag,
                "turn": int(battle.turn),
                "phase": "finished",
                "finished": True,
                "won": battle.won,
                "board": asdict(snap),
                "value_estimate": 3.0 if battle.won else (-3.0 if battle.lost else 0.0),
                "win_prob": 1.0 if battle.won else (0.0 if battle.lost else 0.5),
                "joint_entropy": 0.0,
                "opp_responses": [],
                "recommendations": [],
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

        obs = self.encoder.encode(battle)
        mask_table = compute_joint_mask_table(battle)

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

        selected_entries = scored_pairs[:k]
        if heur_pair not in {e[1] for e in selected_entries}:
            found = next((e for e in scored_pairs if e[1] == heur_pair), None)
            if found is not None:
                selected_entries.append(found)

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
        )

        # Also sort a recommendation view highlighting best counterfactual EV
        best_ev_pair = max(candidates, key=lambda c: c.expected_outcome_score).action if candidates else top_policy_pair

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
                    "is_tera": is_tera_action(a1),
                    "prob": float(probs1_map[a0][a1]) if a0 in probs1_map else 0.0,
                }
                for a1 in valid_a1s
            ]

        recs_payload = []
        for c in candidates:
            d = asdict(c)
            d["is_heuristic_best"] = (c.action == heur_pair)
            d["is_best_ev"] = (c.action == best_ev_pair)
            recs_payload.append(d)

        return {
            "battle_tag": battle.battle_tag,
            "turn": int(battle.turn),
            "phase": phase,
            "finished": False,
            "won": battle.won,
            "board": asdict(snap),
            "value_estimate": value,
            "win_prob": _value_to_win_prob(value),
            "joint_entropy": joint_ent,
            "opp_responses": [asdict(r) for r in opp_resps],
            "recommendations": recs_payload,
            "recommended_best_ev_action": list(best_ev_pair),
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
