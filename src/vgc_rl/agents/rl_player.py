"""Standalone poke-env Player wrapper for a Recurrent Distributional VGCAutoregressivePolicy."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.battle.double_battle import DoubleBattle
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.player.battle_order import BattleOrder
from poke_env.player.player import Player

from vgc_rl.agents.network import ActionRecommendation, VGCAutoregressivePolicy
from vgc_rl.env.action_space import compute_joint_mask_table, describe_action
from vgc_rl.env.observation import VGCStateEncoder
from vgc_rl.i18n import LangMode, tr_species


def _val_to_win_prob(val: float) -> float:
    return float(1.0 / (1.0 + math.exp(-np.clip(val * 1.15, -15.0, 15.0))))


class RLVGCPlayer(Player):
    """Runs a VGCAutoregressivePolicy with per-battle recurrent belief memory & optional risk reranking."""

    def __init__(
        self,
        policy: VGCAutoregressivePolicy,
        *,
        device: torch.device,
        deterministic: bool = True,
        record_teampreviews: bool = True,
        risk_aware_rerank: bool = False,
        search_depth: int = 1,
        use_nash_minimax: bool = False,
        rerank_top_k: int = 5,
        rerank_weight: float = 0.45,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.policy = policy.to(device)
        self.policy.eval()
        self.device = device
        self.deterministic = deterministic
        self.risk_aware_rerank = risk_aware_rerank or use_nash_minimax or (search_depth >= 2)
        self.search_depth = max(1, min(3, int(search_depth)))
        self.use_nash_minimax = use_nash_minimax
        self.rerank_top_k = rerank_top_k
        self.rerank_weight = rerank_weight
        self.encoder = VGCStateEncoder(gen=9)
        if self.risk_aware_rerank:
            from vgc_rl.analysis.outcome_projector import VGCOutcomeProjector

            self._rerank_projector = VGCOutcomeProjector(gen=9, n_rollouts=20)
        else:
            self._rerank_projector = None
        self.record_teampreviews = record_teampreviews
        self.teampreview_history: list[tuple[str, str]] = []
        self._battle_hidden: dict[str, torch.Tensor] = {}

    def _get_hidden(self, battle: DoubleBattle, *, reset: bool = False) -> torch.Tensor:
        tag = getattr(battle, "battle_tag", None) or f"battle_{id(battle)}"
        if reset or tag not in self._battle_hidden:
            if len(self._battle_hidden) >= 128:
                self._battle_hidden.pop(next(iter(self._battle_hidden)), None)
            self._battle_hidden[tag] = self.policy.init_hidden(1, device=self.device)
        return self._battle_hidden[tag]

    def _set_hidden(self, battle: DoubleBattle, hidden: torch.Tensor) -> None:
        tag = getattr(battle, "battle_tag", None) or f"battle_{id(battle)}"
        self._battle_hidden[tag] = hidden.detach()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: torch.device,
        deterministic: bool = True,
        risk_aware_rerank: bool = False,
        **kwargs,
    ) -> "RLVGCPlayer":
        policy, _ = VGCAutoregressivePolicy.load_checkpoint(checkpoint_path, device=device)
        return cls(
            policy=policy,
            device=device,
            deterministic=deterministic,
            risk_aware_rerank=risk_aware_rerank,
            **kwargs,
        )

    def _run_two_step_teampreview(self, battle: DoubleBattle) -> tuple[list[int], list[ActionRecommendation]]:
        """Execute the unified 2-step autoregressive Team Preview (Leads -> Back)."""
        team_list = list(battle.team.values())
        for mon in team_list:
            mon._selected_in_teampreview = False

        # Step 1: reset recurrent belief state and pick 2 leads
        h = self._get_hidden(battle, reset=True)
        obs1 = self.encoder.encode(battle)
        mask1 = compute_joint_mask_table(battle)
        lead_recs = self.policy.recommend_top_k(obs1, mask1, device=self.device, top_k=5, hidden=h)
        res1 = self.policy.act_with_belief(
            obs1, mask1, device=self.device, hidden=h, deterministic=self.deterministic
        )
        a0, a1 = int(res1["a0"]), int(res1["a1"])
        h = res1["next_hidden"]
        team_list[a0 - 1]._selected_in_teampreview = True
        team_list[a1 - 1]._selected_in_teampreview = True

        # Step 2: pick 2 back Pokemon conditioned on updated belief hidden state
        obs2 = self.encoder.encode(battle)
        mask2 = compute_joint_mask_table(battle)
        res2 = self.policy.act_with_belief(
            obs2, mask2, device=self.device, hidden=h, deterministic=self.deterministic
        )
        a2, a3 = int(res2["a0"]), int(res2["a1"])
        self._set_hidden(battle, res2["next_hidden"])
        team_list[a2 - 1]._selected_in_teampreview = True
        team_list[a3 - 1]._selected_in_teampreview = True
        return [a0, a1, a2, a3], lead_recs

    def teampreview(self, battle: AbstractBattle) -> str:
        assert isinstance(battle, DoubleBattle)
        picks, _ = self._run_two_step_teampreview(battle)
        cmd = "/team " + "".join(str(i) for i in picks)
        if self.record_teampreviews:
            team_list = list(battle.team.values())
            names = ", ".join(tr_species(team_list[i - 1].species, "bilingual") for i in picks)
            self.teampreview_history.append((cmd, names))
        return cmd

    def select_action(self, battle: DoubleBattle) -> np.ndarray:
        obs = self.encoder.encode(battle)
        mask_table = compute_joint_mask_table(battle)
        h = self._get_hidden(battle, reset=False)
        res = self.policy.act_with_belief(
            obs, mask_table, device=self.device, hidden=h, deterministic=self.deterministic
        )
        self._set_hidden(battle, res["next_hidden"])

        if (
            self.risk_aware_rerank
            and self._rerank_projector is not None
            and not battle.teampreview
            and not any(battle.force_switch)
        ):
            recs = self.policy.recommend_top_k(
                obs, mask_table, device=self.device, top_k=self.rerank_top_k, hidden=h
            )
            if len(recs) >= 2:
                from vgc_rl.analysis.schema import CandidateDecision

                win_p = _val_to_win_prob(float(res["value"]))
                cands = [
                    CandidateDecision(
                        rank=i + 1,
                        action=(r.a0, r.a1),
                        description="",
                        short_label="",
                        is_chosen=(i == 0),
                        policy_prob=r.prob,
                        slot0_prob=r.prob,
                        slot1_cond_prob=1.0,
                        heuristic_score=0.0,
                        expected_outcome_score=0.0,
                        worst_case_score=0.0,
                        best_case_score=0.0,
                        hit_reliability=1.0,
                    )
                    for i, r in enumerate(recs)
                ]
                self._rerank_projector.project_and_audit(
                    battle,
                    cands,
                    joint_entropy=1.0,
                    win_prob=win_p,
                    lookahead_depth=self.search_depth,
                    top_m_opp=4,
                )
                gt = self._rerank_projector.last_game_theory
                if self.use_nash_minimax and gt and gt.get("row_nash_probs"):
                    probs = np.asarray(gt["row_nash_probs"], dtype=np.float64)
                    if probs.sum() > 0:
                        probs = probs / probs.sum()
                        chosen_idx = int(np.argmax(probs)) if self.deterministic else int(np.random.choice(len(cands), p=probs))
                        best_c = cands[chosen_idx]
                        return np.array([best_c.action[0], best_c.action[1]], dtype=np.int64)
                best_c = max(
                    cands,
                    key=lambda c: (1.0 - self.rerank_weight) * math.log(max(c.policy_prob, 1e-4))
                    + self.rerank_weight * c.adaptive_risk_score,
                )
                return np.array([best_c.action[0], best_c.action[1]], dtype=np.int64)

        return np.array([int(res["a0"]), int(res["a1"])], dtype=np.int64)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        assert isinstance(battle, DoubleBattle)
        action = self.select_action(battle)
        return DoublesEnv.action_to_order(action, battle, fake=False, strict=False)

    def recommend_decisions(
        self,
        battle: DoubleBattle,
        top_k: int = 5,
        lang: LangMode = "bilingual",
    ) -> list[dict[str, object]]:
        """Return Top-K human-readable recommendations with probability, value mean/std/CVaR."""
        obs = self.encoder.encode(battle)
        mask_table = compute_joint_mask_table(battle)
        h = self._get_hidden(battle, reset=False)
        recs = self.policy.recommend_top_k(obs, mask_table, device=self.device, top_k=top_k, hidden=h)
        return [
            {
                "action": (r.a0, r.a1),
                "description": describe_action(battle, (r.a0, r.a1), lang=lang),
                "description_zh": describe_action(battle, (r.a0, r.a1), lang="zh"),
                "description_en": describe_action(battle, (r.a0, r.a1), lang="en"),
                "probability": r.prob,
                "value_estimate": r.value,
                "value_std": r.value_std,
                "value_cvar": r.value_cvar,
            }
            for r in recs
        ]
