"""Maskable Autoregressive PPO trainer supporting Heuristic, Random, and Self-Play FSP."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from poke_env.ps_client import ServerConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.config import EnvConfig, ModelConfig, PPOConfig, resolve_device
from vgc_rl.env.action_space import ACTION_DIM
from vgc_rl.env.vgc_env import VGCDoublesEnv
from vgc_rl.teams import PoolTeamBuilder, TeamPool


@dataclass
class EpisodeMetrics:
    episode: int
    turns: int
    steps: int
    total_reward: float
    won: bool
    opponent_kind: str


@dataclass
class UpdateMetrics:
    update_step: int
    episodes_done: int
    policy_loss: float
    value_loss: float
    entropy: float
    recent_win_rate: float
    mean_episode_reward: float
    batch_transitions: int


class _TrajectoryBuffer:
    """Stores completed trajectories with GAE returns and advantages."""

    def __init__(self) -> None:
        self.obs: list[np.ndarray] = []
        self.a0: list[int] = []
        self.a1: list[int] = []
        self.logp: list[float] = []
        self.values: list[float] = []
        self.mask0: list[np.ndarray] = []
        self.mask1: list[np.ndarray] = []
        self.returns: list[float] = []
        self.advantages: list[float] = []

    def __len__(self) -> int:
        return len(self.obs)

    def clear(self) -> None:
        self.obs.clear()
        self.a0.clear()
        self.a1.clear()
        self.logp.clear()
        self.values.clear()
        self.mask0.clear()
        self.mask1.clear()
        self.returns.clear()
        self.advantages.clear()

    def add_episode(
        self,
        ep_steps: list[dict],
        gamma: float,
        gae_lambda: float,
    ) -> None:
        if not ep_steps:
            return
        n = len(ep_steps)
        adv = np.zeros(n, dtype=np.float32)
        last_gae = 0.0
        for t in reversed(range(n)):
            next_val = 0.0 if t == n - 1 else float(ep_steps[t + 1]["value"])
            delta = float(ep_steps[t]["reward"]) + gamma * next_val - float(ep_steps[t]["value"])
            last_gae = delta + gamma * gae_lambda * last_gae
            adv[t] = last_gae

        for t, step in enumerate(ep_steps):
            self.obs.append(step["obs"])
            self.a0.append(step["a0"])
            self.a1.append(step["a1"])
            self.logp.append(step["logp"])
            self.values.append(step["value"])
            self.mask0.append(step["mask0"])
            self.mask1.append(step["mask1"])
            self.advantages.append(float(adv[t]))
            self.returns.append(float(adv[t] + step["value"]))


class AutoregressivePPOTrainer:
    """End-to-end Maskable Autoregressive PPO trainer for Gen 9 VGC Doubles."""

    def __init__(
        self,
        *,
        server_configuration: ServerConfiguration,
        team_pool: TeamPool,
        env_config: Optional[EnvConfig] = None,
        model_config: Optional[ModelConfig] = None,
        ppo_config: Optional[PPOConfig] = None,
        resume_checkpoint: Optional[str | Path] = None,
    ) -> None:
        self.env_config = env_config or EnvConfig()
        self.model_config = model_config or ModelConfig()
        self.ppo_config = ppo_config or PPOConfig()
        self.server_configuration = server_configuration
        self.team_pool = team_pool
        self.device = resolve_device(self.ppo_config.device)

        random.seed(self.ppo_config.seed)
        np.random.seed(self.ppo_config.seed)
        torch.manual_seed(self.ppo_config.seed)

        if resume_checkpoint is not None:
            self.policy, _ = VGCAutoregressivePolicy.load_checkpoint(resume_checkpoint, device=self.device)
            self.policy.train()
        else:
            self.policy = VGCAutoregressivePolicy(
                model_config=self.model_config,
                action_dim=ACTION_DIM,
            ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.policy.parameters(),
            lr=self.ppo_config.learning_rate,
            eps=1e-5,
        )

        self._rng = random.Random(self.ppo_config.seed)
        self._snapshots: list[VGCAutoregressivePolicy] = []

        # Lightweight offline opponent decision helpers (do not connect separately to Showdown)
        self._heuristic_helper = HeuristicVGCPlayer(
            battle_format=self.env_config.battle_format,
            server_configuration=server_configuration,
            start_listening=False,
            seed=self.ppo_config.seed + 101,
        )
        self._random_helper = RandomVGCPlayer(
            battle_format=self.env_config.battle_format,
            server_configuration=server_configuration,
            start_listening=False,
            seed=self.ppo_config.seed + 202,
        )

        self.env = VGCDoublesEnv(
            env_config=self.env_config,
            server_configuration=server_configuration,
            team1=PoolTeamBuilder(team_pool, seed=self.ppo_config.seed + 1),
            team2=PoolTeamBuilder(team_pool, seed=self.ppo_config.seed + 2),
        )
        self.buffer = _TrajectoryBuffer()
        self.episode_history: list[EpisodeMetrics] = []
        self.update_history: list[UpdateMetrics] = []
        self._update_count = 0

    def close(self) -> None:
        self.env.close()

    def _add_snapshot(self) -> None:
        snap = copy.deepcopy(self.policy).to(self.device)
        snap.eval()
        self._snapshots.append(snap)
        if len(self._snapshots) > self.ppo_config.max_snapshots:
            self._snapshots.pop(0)

    def _choose_opponent_for_episode(self) -> tuple[str, Optional[VGCAutoregressivePolicy]]:
        mode = self.ppo_config.mode
        if mode == "heuristic":
            return "heuristic", None
        if mode == "random":
            return "random", None
        # Self-play / FSP league mix
        r = self._rng.random()
        if r < self.ppo_config.heuristic_mix_prob:
            return "heuristic", None
        if self._snapshots and r < self.ppo_config.heuristic_mix_prob + 0.45:
            return "snapshot", self._rng.choice(self._snapshots)
        return "self", self.policy

    def collect_episode(self, episode_idx: int) -> EpisodeMetrics:
        opp_kind, opp_policy = self._choose_opponent_for_episode()
        obs_dict, _ = self.env.reset()
        a1_name, a2_name = self.env.possible_agents

        ep_steps_1: list[dict] = []
        ep_steps_2: list[dict] = []
        learn_both_sides = opp_kind == "self"

        self.policy.eval()
        done = False
        total_r1 = 0.0

        while not done:
            actions: dict[str, np.ndarray] = {}

            # Agent 1 (learner)
            if self.env.is_agent_to_move(a1_name):
                obs1 = obs_dict[a1_name]["observation"]
                mask_tbl1 = self.env.get_joint_mask_table(a1_name)
                act0, act1, logp, val, m0, m1 = self.policy.act(
                    obs1, mask_tbl1, device=self.device, deterministic=False
                )
                actions[a1_name] = np.array([act0, act1], dtype=np.int64)
                ep_steps_1.append(
                    {
                        "obs": obs1.copy(),
                        "a0": act0,
                        "a1": act1,
                        "logp": logp,
                        "value": val,
                        "mask0": m0,
                        "mask1": m1,
                        "reward": 0.0,
                    }
                )
            else:
                actions[a1_name] = np.array([0, 0], dtype=np.int64)

            # Agent 2 (opponent or mirror self-play)
            if self.env.is_agent_to_move(a2_name):
                battle2 = self.env.get_battle(a2_name)
                if opp_kind == "heuristic":
                    actions[a2_name] = self._heuristic_helper.select_action(battle2)
                elif opp_kind == "random":
                    actions[a2_name] = self._random_helper.select_action(battle2)
                else:
                    assert opp_policy is not None
                    obs2 = obs_dict[a2_name]["observation"]
                    mask_tbl2 = self.env.get_joint_mask_table(a2_name)
                    b0, b1, logp2, val2, m0_2, m1_2 = opp_policy.act(
                        obs2, mask_tbl2, device=self.device, deterministic=False
                    )
                    actions[a2_name] = np.array([b0, b1], dtype=np.int64)
                    if learn_both_sides:
                        ep_steps_2.append(
                            {
                                "obs": obs2.copy(),
                                "a0": b0,
                                "a1": b1,
                                "logp": logp2,
                                "value": val2,
                                "mask0": m0_2,
                                "mask1": m1_2,
                                "reward": 0.0,
                            }
                        )
            else:
                actions[a2_name] = np.array([0, 0], dtype=np.int64)

            next_obs, rewards, terminated, truncated, infos = self.env.step(actions)
            r1 = float(rewards[a1_name])
            r2 = float(rewards[a2_name])
            total_r1 += r1
            if ep_steps_1:
                ep_steps_1[-1]["reward"] += r1
            if learn_both_sides and ep_steps_2:
                ep_steps_2[-1]["reward"] += r2

            obs_dict = next_obs
            done = bool(
                terminated[a1_name]
                or truncated[a1_name]
                or terminated[a2_name]
                or truncated[a2_name]
            )

        self.buffer.add_episode(ep_steps_1, self.ppo_config.gamma, self.ppo_config.gae_lambda)
        if learn_both_sides:
            self.buffer.add_episode(ep_steps_2, self.ppo_config.gamma, self.ppo_config.gae_lambda)

        b1 = self.env.get_battle(a1_name)
        metrics = EpisodeMetrics(
            episode=episode_idx,
            turns=b1.turn,
            steps=len(ep_steps_1),
            total_reward=total_r1,
            won=bool(b1.won),
            opponent_kind=opp_kind,
        )
        self.episode_history.append(metrics)
        return metrics

    def ppo_update(self, episodes_done: int) -> Optional[UpdateMetrics]:
        n = len(self.buffer)
        if n == 0:
            return None

        obs_t = torch.as_tensor(np.asarray(self.buffer.obs, dtype=np.float32), device=self.device)
        a0_t = torch.as_tensor(np.asarray(self.buffer.a0, dtype=np.int64), device=self.device)
        a1_t = torch.as_tensor(np.asarray(self.buffer.a1, dtype=np.int64), device=self.device)
        old_logp_t = torch.as_tensor(np.asarray(self.buffer.logp, dtype=np.float32), device=self.device)
        mask0_t = torch.as_tensor(np.asarray(self.buffer.mask0, dtype=np.float32), device=self.device)
        mask1_t = torch.as_tensor(np.asarray(self.buffer.mask1, dtype=np.float32), device=self.device)
        returns_t = torch.as_tensor(np.asarray(self.buffer.returns, dtype=np.float32), device=self.device)
        adv_t = torch.as_tensor(np.asarray(self.buffer.advantages, dtype=np.float32), device=self.device)

        if n > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        self.policy.train()
        bsz = min(self.ppo_config.minibatch_size, n)
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []

        for _ in range(self.ppo_config.ppo_epochs):
            perm = torch.randperm(n, device=self.device)
            for start in range(0, n, bsz):
                idx = perm[start : start + bsz]
                new_logp, entropy, values = self.policy.evaluate_actions(
                    obs_t[idx], a0_t[idx], a1_t[idx], mask0_t[idx], mask1_t[idx]
                )
                ratio = torch.exp(torch.clamp(new_logp - old_logp_t[idx], -20.0, 20.0))
                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(
                    ratio, 1.0 - self.ppo_config.clip_eps, 1.0 + self.ppo_config.clip_eps
                ) * adv_t[idx]

                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * (returns_t[idx] - values).pow(2).mean()
                ent_mean = entropy.mean()

                loss = (
                    policy_loss
                    + self.ppo_config.value_coef * value_loss
                    - self.ppo_config.entropy_coef * ent_mean
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.ppo_config.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(ent_mean.item()))

        self.buffer.clear()
        self._update_count += 1

        recent = self.episode_history[-max(10, self.ppo_config.update_every_episodes) :]
        recent_wr = sum(1 for e in recent if e.won) / max(1, len(recent))
        mean_rew = sum(e.total_reward for e in recent) / max(1, len(recent))

        um = UpdateMetrics(
            update_step=self._update_count,
            episodes_done=episodes_done,
            policy_loss=float(np.mean(policy_losses)),
            value_loss=float(np.mean(value_losses)),
            entropy=float(np.mean(entropies)),
            recent_win_rate=recent_wr,
            mean_episode_reward=mean_rew,
            batch_transitions=n,
        )
        self.update_history.append(um)
        return um

    def train(self, verbose: bool = True) -> list[UpdateMetrics]:
        ckpt_dir = Path(self.ppo_config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_wr = -1.0

        for ep in range(1, self.ppo_config.episodes + 1):
            ep_metrics = self.collect_episode(ep)
            if verbose:
                status = "WIN " if ep_metrics.won else "LOSS"
                print(
                    f"[Ep {ep:4d}/{self.ppo_config.episodes}] {status} | "
                    f"vs={ep_metrics.opponent_kind:<9s} | turns={ep_metrics.turns:2d} | "
                    f"steps={ep_metrics.steps:2d} | reward={ep_metrics.total_reward:+.3f}"
                )

            if ep % self.ppo_config.update_every_episodes == 0 or ep == self.ppo_config.episodes:
                um = self.ppo_update(ep)
                if um is not None:
                    self.policy.save_checkpoint(
                        ckpt_dir / "ppo_latest.pt",
                        extra={"episodes": ep, "recent_win_rate": um.recent_win_rate},
                    )
                    if um.recent_win_rate >= best_wr:
                        best_wr = um.recent_win_rate
                        self.policy.save_checkpoint(
                            ckpt_dir / "ppo_best.pt",
                            extra={"episodes": ep, "recent_win_rate": um.recent_win_rate},
                        )
                    if verbose:
                        print(
                            f"  -> [PPO Update #{um.update_step}] trans={um.batch_transitions} | "
                            f"pi_loss={um.policy_loss:.4f} | v_loss={um.value_loss:.4f} | "
                            f"ent={um.entropy:.3f} | recent_wr={um.recent_win_rate*100:.1f}%"
                        )

            if self.ppo_config.mode == "selfplay" and ep % self.ppo_config.snapshot_interval == 0:
                self._add_snapshot()

        return self.update_history
