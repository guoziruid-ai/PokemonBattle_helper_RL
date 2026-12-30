"""Gen 9 VGC Doubles RL environment built on poke-env DoublesEnv."""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
from gymnasium.spaces import Box

from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.battle.double_battle import DoubleBattle
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.ps_client import AccountConfiguration, ServerConfiguration
from poke_env.teambuilder import Teambuilder

from vgc_rl.config import EnvConfig
from vgc_rl.env.action_space import JointMaskTable, compute_joint_mask_table
from vgc_rl.env.observation import OBS_DIM, VGCStateEncoder
from vgc_rl.vgc_mechanics import get_format_brought_size, get_revealed_opponent_mons


class VGCDoublesEnv(DoublesEnv):
    """Two-player PettingZoo-compatible Gen 9 VGC Doubles environment.

    Features:
    - Unified 6-pick-4 Team Preview + 2v2 battle turns via poke-env DoublesEnv.
    - Rich entity-centric float32 observations (1016 dims).
    - Exact joint action mask table for Autoregressive Maskable PPO.
    - Independent per-side Teambuilder assignment for diverse matchup training.
    """

    def __init__(
        self,
        *,
        env_config: Optional[EnvConfig] = None,
        server_configuration: ServerConfiguration,
        team1: Optional[Union[str, Teambuilder]] = None,
        team2: Optional[Union[str, Teambuilder]] = None,
        account_configuration1: Optional[AccountConfiguration] = None,
        account_configuration2: Optional[AccountConfiguration] = None,
        save_replays: Union[bool, str] = False,
        log_level: int = 40,
    ) -> None:
        self.env_config = env_config or EnvConfig()
        self.encoder = VGCStateEncoder(gen=9)

        super().__init__(
            account_configuration1=account_configuration1,
            account_configuration2=account_configuration2,
            battle_format=self.env_config.battle_format,
            server_configuration=server_configuration,
            accept_open_team_sheet=self.env_config.accept_open_team_sheet,
            choose_on_teampreview=self.env_config.choose_on_teampreview,
            team=team1,
            strict=self.env_config.strict_actions,
            save_replays=save_replays,
            log_level=log_level,
        )

        # Allow agent2 to sample from an independent team/teambuilder
        if team2 is not None:
            if isinstance(team2, str):
                from poke_env.teambuilder import ConstantTeambuilder

                self.agent2._team = ConstantTeambuilder(team2)
            else:
                self.agent2._team = team2

        obs_box = Box(low=-2.0, high=2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.observation_spaces = {agent: obs_box for agent in self.possible_agents}

    @staticmethod
    def action_to_order(
        action: np.ndarray,
        battle: DoubleBattle,
        fake: bool = False,
        strict: bool = True,
    ):
        if battle.teampreview:
            a0, a1 = int(action[0]), int(action[1])
            team_list = list(battle.team.values())
            if not (
                1 <= a0 <= len(team_list)
                and 1 <= a1 <= len(team_list)
                and a0 != a1
                and not team_list[a0 - 1].selected_in_teampreview
                and not team_list[a1 - 1].selected_in_teampreview
            ):
                if strict:
                    raise ValueError(f"Illegal VGC teampreview action ({a0}, {a1})")
            # poke-env 0.17.0's battle.valid_orders excludes team slots 0 & 1 during teampreview
            # because Showdown marks them active in the preview request; bypass that check safely.
            return DoublesEnv.action_to_order(action, battle, fake=True, strict=strict)
        return DoublesEnv.action_to_order(action, battle, fake=fake, strict=strict)

    def embed_battle(self, battle: AbstractBattle) -> np.ndarray:
        assert isinstance(battle, DoubleBattle)
        return self.encoder.encode(battle)

    def calc_reward(self, battle: AbstractBattle) -> float:
        """Format-accurate dense potential-based + terminal reward shaping.

        Tracks strictly the brought Pokemon per side (4 in VGC, 6 in Doubles OU) and separates
        potential-based intermediate shaping ``gamma * Phi(s') - Phi(s)`` (policy-invariant under
        Ng et al., 1999) from the terminal win/loss reward so intermediate shaping cannot induce
        stalling bias or override terminal victory incentives.
        """
        if battle not in self._reward_buffer:
            self._reward_buffer[battle] = 0.0

        # During Team Preview, no HP/faint deltas occur yet
        if battle.teampreview:
            return 0.0

        brought_size = get_format_brought_size(battle if isinstance(battle, DoubleBattle) else None)
        brought_own = [m for m in battle.team.values() if m.selected_in_teampreview]
        if len(brought_own) < brought_size:
            brought_own = list(battle.team.values())[:brought_size]

        hp_w = self.env_config.hp_reward_weight
        faint_w = self.env_config.faint_reward_weight
        win_w = self.env_config.win_reward

        phi = 0.0
        for mon in brought_own[:brought_size]:
            phi += (0.0 if mon.fainted else float(mon.current_hp_fraction)) * hp_w
            if mon.fainted:
                phi -= faint_w

        opp_revealed = get_revealed_opponent_mons(battle) if isinstance(battle, DoubleBattle) else list(battle.opponent_team.values())
        for mon in opp_revealed[:brought_size]:
            phi -= (0.0 if mon.fainted else float(mon.current_hp_fraction)) * hp_w
            if mon.fainted:
                phi += faint_w
        # Unrevealed brought opposing mons are at full HP (1.0)
        unrevealed_opp = max(0, brought_size - len(opp_revealed))
        phi -= unrevealed_opp * hp_w

        prev_phi = self._reward_buffer[battle]
        gamma = 0.99
        if battle.finished:
            # Strict Ng et al. (1999) potential-based shaping: Phi(s_T) = 0 at terminal states so
            # discounted return telescopes purely to terminal win/loss reward - Phi(s_0).
            terminal_r = win_w if battle.won else (-win_w if battle.lost else 0.0)
            reward = terminal_r - prev_phi
            self._reward_buffer[battle] = 0.0
            return float(reward)

        shaping = gamma * phi - prev_phi
        self._reward_buffer[battle] = phi
        return float(shaping)

    @staticmethod
    def calc_term_trunc(battle: AbstractBattle) -> tuple[bool, bool]:
        """Format-accurate termination: brought_size faints on either side is natural termination."""
        if not battle.finished:
            return False, False
        brought_size = get_format_brought_size(battle if isinstance(battle, DoubleBattle) else None)
        own_fainted = sum(1 for m in battle.team.values() if m.fainted)
        opp_fainted = sum(1 for m in battle.opponent_team.values() if m.fainted)
        if (own_fainted >= brought_size) != (opp_fainted >= brought_size):
            return True, False
        if battle.won is not None:
            return True, False
        return False, True

    def get_battle(self, agent_name: str) -> DoubleBattle:
        if agent_name == self.possible_agents[0]:
            assert isinstance(self.battle1, DoubleBattle)
            return self.battle1
        assert isinstance(self.battle2, DoubleBattle)
        return self.battle2

    def is_agent_to_move(self, agent_name: str) -> bool:
        if agent_name == self.possible_agents[0]:
            return bool(self.agent1_to_move)
        return bool(self.agent2_to_move)

    def get_joint_mask_table(self, agent_name: str) -> JointMaskTable:
        return compute_joint_mask_table(self.get_battle(agent_name))

    def close(self, force: bool = True, wait: bool = True) -> None:
        super().close(force=force, wait=wait)
        import asyncio

        for agent in (self.agent1, self.agent2):
            if agent is not None and self._loop is not None and self._loop.is_running():
                try:
                    fut = asyncio.run_coroutine_threadsafe(
                        agent.ps_client.stop_listening(), self._loop
                    )
                    fut.result(timeout=3.0)
                except Exception:
                    pass

    def get_additional_info(self) -> dict[str, dict[str, Any]]:
        info: dict[str, dict[str, Any]] = {}
        for idx, agent in enumerate(self.possible_agents):
            battle = self.battle1 if idx == 0 else self.battle2
            info[agent] = {
                "turn": battle.turn if battle is not None else 0,
                "teampreview": bool(battle.teampreview) if battle is not None else False,
                "won": battle.won if battle is not None else None,
                "to_move": self.agent1_to_move if idx == 0 else self.agent2_to_move,
            }
        return info
