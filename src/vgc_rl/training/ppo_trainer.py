"""Recurrent Belief, Distributional Quantile, CTDE Maskable Autoregressive PPO Trainer.

Specifically engineered for Gen 9 VGC Doubles stochasticity and partial observability:
1. Recurrent Belief State (GRU) carried across battle turns within each episode.
2. Distributional Quantile Critic trained with QR-DQN Quantile Huber Loss (+ mean stabilizer)
   to model high-variance Pokémon RNG outcomes (damage rolls, misses, crits, flinches).
3. Centralized Training, Decentralized Execution (CTDE): uses privileged opponent ground-truth
   4-of-6 team selections from `battle2` to supervise the Auxiliary Opponent-Brought Belief Head
   via BCE loss, while executing purely from partial observations at inference.
4. CTS Observability Domain Randomization (`cts_dropout_prob`): randomly masks unrevealed
   opponent moves/items/abilities/Tera during episodes so the policy generalizes to both
   Open Team Sheet (OTS) and Closed Team Sheet (CTS) battles.
5. Self-Play FSP Snapshot League + Tactical Heuristic Mix to prevent exploitability in
   simultaneous-move VGC mind-games.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from poke_env.battle.double_battle import DoubleBattle
from poke_env.ps_client import ServerConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy, quantile_huber_loss
from vgc_rl.config import EnvConfig, ModelConfig, PPOConfig, resolve_device
from vgc_rl.env.action_space import ACTION_DIM
from vgc_rl.env.observation import NUM_SLOTS_PER_SIDE
from vgc_rl.env.vgc_env import VGCDoublesEnv
from vgc_rl.teams import PoolTeamBuilder, TeamPool
from vgc_rl.vgc_mechanics import get_format_brought_size, get_merged_opponent_roster


@dataclass
class EpisodeMetrics:
    episode: int
    turns: int
    steps: int
    total_reward: float
    won: bool
    opponent_kind: str
    cts_masked: bool = False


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
    belief_loss: float = 0.0
    mean_value_std: float = 0.0
    approx_kl: float = 0.0
    clip_fraction: float = 0.0


def _extract_privileged_opp_brought_target(
    own_battle: DoubleBattle,
    opp_battle: DoubleBattle,
) -> tuple[np.ndarray, float]:
    """CTDE privileged label: which brought roster slots did `opp_battle` actually bring?"""
    target = np.zeros(NUM_SLOTS_PER_SIDE, dtype=np.float32)
    if own_battle.teampreview or opp_battle.teampreview:
        return target, 0.0

    brought_size = get_format_brought_size(own_battle)
    opp_brought_bases = {
        (m.base_species or m.species).lower()
        for m in opp_battle.team.values()
        if m.selected_in_teampreview
    }
    if len(opp_brought_bases) < min(4, brought_size):
        return target, 0.0

    opp_roster = get_merged_opponent_roster(own_battle)
    for idx, mon in enumerate(opp_roster[:NUM_SLOTS_PER_SIDE]):
        key = (mon.base_species or mon.species).lower()
        if key in opp_brought_bases:
            target[idx] = 1.0
    return target, 1.0


class _TrajectoryBuffer:
    """Stores completed recurrent trajectories with GAE returns, hidden states, and CTDE labels."""

    def __init__(self) -> None:
        self.obs: list[np.ndarray] = []
        self.hidden: list[np.ndarray] = []
        self.a0: list[int] = []
        self.a1: list[int] = []
        self.logp: list[float] = []
        self.values: list[float] = []
        self.mask0: list[np.ndarray] = []
        self.mask1: list[np.ndarray] = []
        self.returns: list[float] = []
        self.advantages: list[float] = []
        self.opp_brought_target: list[np.ndarray] = []
        self.opp_brought_valid: list[float] = []
        self.episode_slices: list[tuple[int, int]] = []

    def __len__(self) -> int:
        return len(self.obs)

    def clear(self) -> None:
        self.obs.clear()
        self.hidden.clear()
        self.a0.clear()
        self.a1.clear()
        self.logp.clear()
        self.values.clear()
        self.mask0.clear()
        self.mask1.clear()
        self.returns.clear()
        self.advantages.clear()
        self.opp_brought_target.clear()
        self.opp_brought_valid.clear()
        self.episode_slices.clear()

    def add_episode(
        self,
        ep_steps: list[dict],
        gamma: float,
        gae_lambda: float,
    ) -> None:
        if not ep_steps:
            return
        start_idx = len(self.obs)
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
            self.hidden.append(step["hidden"])
            self.a0.append(step["a0"])
            self.a1.append(step["a1"])
            self.logp.append(step["logp"])
            self.values.append(step["value"])
            self.mask0.append(step["mask0"])
            self.mask1.append(step["mask1"])
            self.advantages.append(float(adv[t]))
            self.returns.append(float(adv[t] + step["value"]))
            self.opp_brought_target.append(step["opp_brought_target"])
            self.opp_brought_valid.append(float(step["opp_brought_valid"]))
        self.episode_slices.append((start_idx, len(self.obs)))


class AutoregressivePPOTrainer:
    """End-to-end Recurrent Distributional CTDE Autoregressive PPO trainer for Gen 9 VGC Doubles."""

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
        r = self._rng.random()
        if r < self.ppo_config.heuristic_mix_prob:
            return "heuristic", None
        if self._snapshots and r < self.ppo_config.heuristic_mix_prob + 0.45:
            return "snapshot", self._rng.choice(self._snapshots)
        return "self", self.policy

    def collect_episode(self, episode_idx: int) -> EpisodeMetrics:
        opp_kind, opp_policy = self._choose_opponent_for_episode()
        cts_masked = self._rng.random() < self.ppo_config.cts_dropout_prob
        obs_dict, _ = self.env.reset()
        a1_name, a2_name = self.env.possible_agents

        ep_steps_1: list[dict] = []
        ep_steps_2: list[dict] = []
        learn_both_sides = opp_kind == "self"

        h1 = self.policy.init_hidden(1, device=self.device)
        h2 = (opp_policy or self.policy).init_hidden(1, device=self.device)

        self.policy.eval()
        done = False
        total_r1 = 0.0

        while not done:
            actions: dict[str, np.ndarray] = {}
            battle1 = self.env.get_battle(a1_name)
            battle2 = self.env.get_battle(a2_name)

            # Agent 1 (learner)
            if self.env.is_agent_to_move(a1_name):
                obs1 = (
                    self.env.encoder.encode(battle1, mask_unrevealed_opp=True)
                    if cts_masked
                    else obs_dict[a1_name]["observation"]
                )
                mask_tbl1 = self.env.get_joint_mask_table(a1_name)
                h1_in = h1.squeeze(0).detach().cpu().numpy().copy()
                act_res1 = self.policy.act_with_belief(
                    obs1, mask_tbl1, device=self.device, hidden=h1, deterministic=False
                )
                h1 = act_res1["next_hidden"]
                act0, act1 = int(act_res1["a0"]), int(act_res1["a1"])
                actions[a1_name] = np.array([act0, act1], dtype=np.int64)
                opp_tgt1, opp_val1 = _extract_privileged_opp_brought_target(battle1, battle2)
                ep_steps_1.append(
                    {
                        "obs": obs1.copy(),
                        "hidden": h1_in,
                        "a0": act0,
                        "a1": act1,
                        "logp": float(act_res1["logp"]),
                        "value": float(act_res1["value"]),
                        "mask0": act_res1["mask0"],
                        "mask1": act_res1["mask1"],
                        "reward": 0.0,
                        "opp_brought_target": opp_tgt1,
                        "opp_brought_valid": opp_val1,
                    }
                )
            else:
                actions[a1_name] = np.array([0, 0], dtype=np.int64)

            # Agent 2 (opponent or mirror self-play)
            if self.env.is_agent_to_move(a2_name):
                if opp_kind == "heuristic":
                    actions[a2_name] = self._heuristic_helper.select_action(battle2)
                elif opp_kind == "random":
                    actions[a2_name] = self._random_helper.select_action(battle2)
                else:
                    assert opp_policy is not None
                    obs2 = (
                        self.env.encoder.encode(battle2, mask_unrevealed_opp=True)
                        if cts_masked
                        else obs_dict[a2_name]["observation"]
                    )
                    mask_tbl2 = self.env.get_joint_mask_table(a2_name)
                    h2_in = h2.squeeze(0).detach().cpu().numpy().copy()
                    act_res2 = opp_policy.act_with_belief(
                        obs2, mask_tbl2, device=self.device, hidden=h2, deterministic=False
                    )
                    h2 = act_res2["next_hidden"]
                    b0, b1 = int(act_res2["a0"]), int(act_res2["a1"])
                    actions[a2_name] = np.array([b0, b1], dtype=np.int64)
                    if learn_both_sides:
                        opp_tgt2, opp_val2 = _extract_privileged_opp_brought_target(battle2, battle1)
                        ep_steps_2.append(
                            {
                                "obs": obs2.copy(),
                                "hidden": h2_in,
                                "a0": b0,
                                "a1": b1,
                                "logp": float(act_res2["logp"]),
                                "value": float(act_res2["value"]),
                                "mask0": act_res2["mask0"],
                                "mask1": act_res2["mask1"],
                                "reward": 0.0,
                                "opp_brought_target": opp_tgt2,
                                "opp_brought_valid": opp_val2,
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
            cts_masked=cts_masked,
        )
        self.episode_history.append(metrics)
        return metrics

    def ppo_update(self, episodes_done: int) -> Optional[UpdateMetrics]:
        n = len(self.buffer)
        if n == 0:
            return None

        obs_t = torch.as_tensor(np.asarray(self.buffer.obs, dtype=np.float32), device=self.device)
        hidden_t = torch.as_tensor(np.asarray(self.buffer.hidden, dtype=np.float32), device=self.device)
        a0_t = torch.as_tensor(np.asarray(self.buffer.a0, dtype=np.int64), device=self.device)
        a1_t = torch.as_tensor(np.asarray(self.buffer.a1, dtype=np.int64), device=self.device)
        old_logp_t = torch.as_tensor(np.asarray(self.buffer.logp, dtype=np.float32), device=self.device)
        mask0_t = torch.as_tensor(np.asarray(self.buffer.mask0, dtype=np.float32), device=self.device)
        mask1_t = torch.as_tensor(np.asarray(self.buffer.mask1, dtype=np.float32), device=self.device)
        returns_t = torch.as_tensor(np.asarray(self.buffer.returns, dtype=np.float32), device=self.device)
        adv_t = torch.as_tensor(np.asarray(self.buffer.advantages, dtype=np.float32), device=self.device)
        opp_tgt_t = torch.as_tensor(np.asarray(self.buffer.opp_brought_target, dtype=np.float32), device=self.device)
        opp_val_t = torch.as_tensor(np.asarray(self.buffer.opp_brought_valid, dtype=np.float32), device=self.device)

        if n > 1:
            adv_t = (adv_t - adv_t.mean()) / (adv_t.std(unbiased=False) + 1e-8)

        self.policy.train()
        bsz = min(self.ppo_config.minibatch_size, n)
        ep_slices = list(self.buffer.episode_slices) or [(0, n)]
        policy_losses: list[float] = []
        value_losses: list[float] = []
        belief_losses: list[float] = []
        entropies: list[float] = []
        value_stds: list[float] = []
        approx_kls: list[float] = []
        clip_fracs: list[float] = []
        target_kl = 0.03

        for _ in range(self.ppo_config.ppo_epochs):
            # Shuffle whole episodes & group into minibatches for exact sequential Recurrent BPTT
            # (eliminates stale rollout hidden states and propagates gradients across battle turns!)
            ep_order = list(range(len(ep_slices)))
            self._rng.shuffle(ep_order)
            mb_groups: list[list[tuple[int, int]]] = []
            cur_group: list[tuple[int, int]] = []
            cur_cnt = 0
            for ei in ep_order:
                sl = ep_slices[ei]
                cur_group.append(sl)
                cur_cnt += (sl[1] - sl[0])
                if cur_cnt >= bsz:
                    mb_groups.append(cur_group)
                    cur_group = []
                    cur_cnt = 0
            if cur_group:
                mb_groups.append(cur_group)

            epoch_kl_exceeded = False
            for group in mb_groups:
                logp_parts: list[torch.Tensor] = []
                ent_parts: list[torch.Tensor] = []
                q_parts: list[torch.Tensor] = []
                val_parts: list[torch.Tensor] = []
                opp_parts: list[torch.Tensor] = []
                idx_list: list[int] = []
                for s_i, e_i in group:
                    lp_s, en_s, q_s, v_s, opp_s = self.policy.evaluate_episode_sequence(
                        obs_t[s_i:e_i],
                        a0_t[s_i:e_i],
                        a1_t[s_i:e_i],
                        mask0_t[s_i:e_i],
                        mask1_t[s_i:e_i],
                        init_hidden=None,
                    )
                    logp_parts.append(lp_s)
                    ent_parts.append(en_s)
                    q_parts.append(q_s)
                    val_parts.append(v_s)
                    opp_parts.append(opp_s)
                    idx_list.extend(range(s_i, e_i))

                idx = torch.tensor(idx_list, dtype=torch.long, device=self.device)
                new_logp = torch.cat(logp_parts, dim=0)
                entropy = torch.cat(ent_parts, dim=0)
                quantiles = torch.cat(q_parts, dim=0)
                values = torch.cat(val_parts, dim=0)
                opp_logits = torch.cat(opp_parts, dim=0)

                log_ratio = torch.clamp(new_logp - old_logp_t[idx], -20.0, 20.0)
                ratio = torch.exp(log_ratio)
                with torch.no_grad():
                    kl_val = float(((ratio - 1.0) - log_ratio).mean().item())
                    cf_val = float((torch.abs(ratio - 1.0) > self.ppo_config.clip_eps).float().mean().item())
                approx_kls.append(kl_val)
                clip_fracs.append(cf_val)

                surr1 = ratio * adv_t[idx]
                surr2 = torch.clamp(
                    ratio, 1.0 - self.ppo_config.clip_eps, 1.0 + self.ppo_config.clip_eps
                ) * adv_t[idx]

                policy_loss = -torch.min(surr1, surr2).mean()

                # Distributional Quantile Huber Loss + mean MSE stabilizer
                q_loss = quantile_huber_loss(quantiles, returns_t[idx], self.policy.taus, kappa=1.0)
                mse_loss = 0.5 * (returns_t[idx] - values).pow(2).mean()
                value_loss = self.ppo_config.quantile_loss_coef * q_loss + 0.5 * mse_loss

                # CTDE Auxiliary Opponent-Brought Belief BCE Loss (only on post-teampreview steps)
                b_mask = opp_val_t[idx] > 0.5
                if b_mask.any():
                    belief_loss = F.binary_cross_entropy_with_logits(
                        opp_logits[b_mask], opp_tgt_t[idx][b_mask]
                    )
                else:
                    belief_loss = torch.zeros((), device=self.device)

                ent_mean = entropy.mean()
                loss = (
                    policy_loss
                    + self.ppo_config.value_coef * value_loss
                    + self.ppo_config.belief_loss_coef * belief_loss
                    - self.ppo_config.entropy_coef * ent_mean
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.ppo_config.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                belief_losses.append(float(belief_loss.item()))
                entropies.append(float(ent_mean.item()))
                value_stds.append(float(quantiles.detach().std(dim=-1).mean().item()))

                if kl_val > 1.5 * target_kl:
                    epoch_kl_exceeded = True
                    break
            if epoch_kl_exceeded:
                break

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
            belief_loss=float(np.mean(belief_losses)),
            mean_value_std=float(np.mean(value_stds)),
            approx_kl=float(np.mean(approx_kls)) if approx_kls else 0.0,
            clip_fraction=float(np.mean(clip_fracs)) if clip_fracs else 0.0,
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
                obs_tag = "CTS" if ep_metrics.cts_masked else "OTS"
                print(
                    f"[Ep {ep:4d}/{self.ppo_config.episodes}] {status} | {obs_tag} | "
                    f"vs={ep_metrics.opponent_kind:<9s} | turns={ep_metrics.turns:2d} | "
                    f"steps={ep_metrics.steps:2d} | reward={ep_metrics.total_reward:+.3f}"
                )

            if ep % self.ppo_config.update_every_episodes == 0 or ep == self.ppo_config.episodes:
                um = self.ppo_update(ep)
                if um is not None:
                    self.policy.save_checkpoint(
                        ckpt_dir / "ppo_latest.pt",
                        extra={
                            "episodes": ep,
                            "recent_win_rate": um.recent_win_rate,
                            "belief_loss": um.belief_loss,
                            "mean_value_std": um.mean_value_std,
                        },
                    )
                    if um.recent_win_rate >= best_wr:
                        best_wr = um.recent_win_rate
                        self.policy.save_checkpoint(
                            ckpt_dir / "ppo_best.pt",
                            extra={
                                "episodes": ep,
                                "recent_win_rate": um.recent_win_rate,
                                "belief_loss": um.belief_loss,
                                "mean_value_std": um.mean_value_std,
                            },
                        )
                    if verbose:
                        print(
                            f"  -> [PPO Update #{um.update_step}] trans={um.batch_transitions} | "
                            f"pi={um.policy_loss:.4f} | q_val={um.value_loss:.4f} | "
                            f"belief={um.belief_loss:.4f} | v_std={um.mean_value_std:.3f} | "
                            f"ent={um.entropy:.3f} | wr={um.recent_win_rate*100:.1f}%"
                        )

            if self.ppo_config.mode == "selfplay" and ep % self.ppo_config.snapshot_interval == 0:
                self._add_snapshot()

        return self.update_history
