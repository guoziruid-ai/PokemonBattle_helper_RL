"""Standalone poke-env Player wrapper for a trained VGCAutoregressivePolicy."""

from __future__ import annotations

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


class RLVGCPlayer(Player):
    """Runs a VGCAutoregressivePolicy as a full Gen 9 VGC automated battle bot."""

    def __init__(
        self,
        policy: VGCAutoregressivePolicy,
        *,
        device: torch.device,
        deterministic: bool = True,
        record_teampreviews: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.policy = policy.to(device)
        self.policy.eval()
        self.device = device
        self.deterministic = deterministic
        self.encoder = VGCStateEncoder(gen=9)
        self.record_teampreviews = record_teampreviews
        self.teampreview_history: list[tuple[str, str]] = []

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: torch.device,
        deterministic: bool = True,
        **kwargs,
    ) -> "RLVGCPlayer":
        policy, _ = VGCAutoregressivePolicy.load_checkpoint(checkpoint_path, device=device)
        return cls(policy=policy, device=device, deterministic=deterministic, **kwargs)

    def _run_two_step_teampreview(self, battle: DoubleBattle) -> tuple[list[int], list[ActionRecommendation]]:
        """Execute the unified 2-step autoregressive Team Preview (Leads -> Back)."""
        team_list = list(battle.team.values())
        for mon in team_list:
            mon._selected_in_teampreview = False

        # Step 1: pick 2 leads
        obs1 = self.encoder.encode(battle)
        mask1 = compute_joint_mask_table(battle)
        lead_recs = self.policy.recommend_top_k(obs1, mask1, device=self.device, top_k=5)
        a0, a1, _, _, _, _ = self.policy.act(
            obs1, mask1, device=self.device, deterministic=self.deterministic
        )
        team_list[a0 - 1]._selected_in_teampreview = True
        team_list[a1 - 1]._selected_in_teampreview = True

        # Step 2: pick 2 back Pokemon
        obs2 = self.encoder.encode(battle)
        mask2 = compute_joint_mask_table(battle)
        a2, a3, _, _, _, _ = self.policy.act(
            obs2, mask2, device=self.device, deterministic=self.deterministic
        )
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
        a0, a1, _, _, _, _ = self.policy.act(
            obs, mask_table, device=self.device, deterministic=self.deterministic
        )
        return np.array([a0, a1], dtype=np.int64)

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
        """Return Top-K human-readable recommendations with probability and state value."""
        obs = self.encoder.encode(battle)
        mask_table = compute_joint_mask_table(battle)
        recs = self.policy.recommend_top_k(obs, mask_table, device=self.device, top_k=top_k)
        return [
            {
                "action": (r.a0, r.a1),
                "description": describe_action(battle, (r.a0, r.a1), lang=lang),
                "description_zh": describe_action(battle, (r.a0, r.a1), lang="zh"),
                "description_en": describe_action(battle, (r.a0, r.a1), lang="en"),
                "probability": r.prob,
                "value_estimate": r.value,
            }
            for r in recs
        ]
