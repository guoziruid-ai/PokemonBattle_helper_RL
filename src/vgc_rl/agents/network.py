"""Recurrent Belief Entity-Transformer + Distributional Quantile Autoregressive Actor-Critic.

Designed specifically for Gen 9 VGC Doubles as a Stochastic Imperfect-Information Game:
1. Entity-Transformer encodes [Global + 6 Own + 6 Opponent] tokens with Bayesian belief &
   RNG volatility features.
2. Recurrent Belief GRU (`h_t = GRU(ctx_t, h_{t-1})`) maintains cross-turn memory over tempo,
   observed speed order, and opponent behavioral tendencies.
3. Auxiliary Opponent-Brought Belief Head (`CTDE`: trained with privileged ground-truth 4-of-6
   selections during training, executed purely from partial observations at inference) feeds
   inferred backline beliefs directly back into the decision representation.
4. Distributional Quantile Value Critic outputs N return quantiles Z(h_t), giving expected
   value E[Z], RNG/outcome volatility std(Z), downside tail risk CVaR_20(Z), and upside Top_20(Z).
5. Autoregressive Doubles Actor factorizes the 107 x 107 joint action space into:
       pi(a0, a1 | h_t) = pi_0(a0 | h_t) * pi_1(a1 | h_t, a0)
   under exact Gen 9 hierarchical legal action masks.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from vgc_rl.config import ModelConfig
from vgc_rl.env.action_space import ACTION_DIM, JointMaskTable
from vgc_rl.env.observation import GLOBAL_DIM, MON_DIM, NUM_SLOTS_PER_SIDE, OBS_DIM

logger = logging.getLogger("vgc_rl.network")


@dataclass(frozen=True)
class ActionRecommendation:
    a0: int
    a1: int
    prob: float
    value: float
    value_std: float = 0.0
    value_cvar: float = 0.0


@dataclass(frozen=True)
class ValueDistribution:
    mean: float
    std: float
    cvar_20: float
    top_20: float
    quantiles: np.ndarray


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply binary mask (1=valid, 0=invalid) safely without producing NaNs."""
    valid = mask > 0.5
    any_valid = valid.any(dim=-1, keepdim=True)
    safe_valid = torch.where(
        any_valid,
        valid,
        torch.zeros_like(valid).index_fill(-1, torch.tensor(0, device=logits.device), True),
    )
    return logits.masked_fill(~safe_valid, -1e9)


def quantile_huber_loss(
    pred_quantiles: torch.Tensor,
    targets: torch.Tensor,
    taus: torch.Tensor,
    kappa: float = 1.0,
) -> torch.Tensor:
    """QR-DQN / IQN Quantile Huber loss for distributional return estimation.

    Args:
        pred_quantiles: (B, N) predicted quantile values.
        targets: (B,) scalar Monte Carlo / GAE return targets.
        taus: (N,) quantile midpoints in (0, 1).
        kappa: Huber threshold.
    """
    td_error = targets.unsqueeze(-1) - pred_quantiles  # (B, N)
    abs_err = td_error.abs()
    huber = torch.where(
        abs_err <= kappa,
        0.5 * td_error.pow(2),
        kappa * (abs_err - 0.5 * kappa),
    )
    weight = torch.abs(taus.unsqueeze(0) - (td_error.detach() < 0.0).float())
    return (weight * huber).mean()


class VGCAutoregressivePolicy(nn.Module):
    """Recurrent Belief Entity-Transformer + Distributional Quantile Autoregressive Policy."""

    SCHEMA_VERSION = 2

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        action_dim: int = ACTION_DIM,
        *,
        global_dim: int = GLOBAL_DIM,
        mon_dim: int = MON_DIM,
    ) -> None:
        super().__init__()
        self.config = model_config or ModelConfig()
        self.action_dim = action_dim
        self.global_dim = global_dim
        self.mon_dim = mon_dim
        self.obs_dim = global_dim + 2 * NUM_SLOTS_PER_SIDE * mon_dim
        d = self.config.d_model
        n_q = max(1, int(self.config.num_quantiles))
        self.num_quantiles = n_q

        self.global_proj = nn.Sequential(
            nn.Linear(global_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.mon_proj = nn.Sequential(
            nn.Linear(mon_dim, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # 13 tokens: [Global, My0..My5, Opp0..Opp5]
        self.num_tokens = 1 + 2 * NUM_SLOTS_PER_SIDE
        self.token_pos_emb = nn.Parameter(torch.zeros(1, self.num_tokens, d))
        nn.init.normal_(self.token_pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.config.n_heads,
            dim_feedforward=self.config.ff_dim,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.config.n_layers,
            enable_nested_tensor=False,
        )

        # Fuse global token + mean-pooled own team + mean-pooled opponent team -> 3*d -> d
        self.context_proj = nn.Sequential(
            nn.Linear(3 * d, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )

        # Recurrent Belief Memory (cross-turn POMDP belief state h_t)
        self.belief_gru = nn.GRUCell(d, d)
        self.belief_norm = nn.LayerNorm(d)

        # CTDE Auxiliary Opponent-Brought Belief Head (predicts 6-slot opponent brought probs)
        # Feeds back into the latent decision context so actor & critic condition on inferred backline!
        self.opp_brought_head = nn.Sequential(
            nn.Linear(d, max(32, d // 2)),
            nn.GELU(),
            nn.Linear(max(32, d // 2), NUM_SLOTS_PER_SIDE),
        )
        self.belief_feedback = nn.Linear(NUM_SLOTS_PER_SIDE, d)

        # Autoregressive Joint Doubles Actor
        self.slot0_head = nn.Linear(d, action_dim)
        self.action0_embed = nn.Embedding(action_dim, self.config.action_embed_dim)
        self.slot1_head = nn.Sequential(
            nn.Linear(d + self.config.action_embed_dim, d),
            nn.GELU(),
            nn.Linear(d, action_dim),
        )

        # Distributional Quantile Critic (N quantiles -> mean E[Z], std(Z), CVaR_20, Top_20)
        self.quantile_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, n_q),
        )
        taus = (torch.arange(n_q, dtype=torch.float32) + 0.5) / float(n_q)
        self.register_buffer("taus", taus)

    def init_hidden(
        self,
        batch_size: int = 1,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        dev = device if device is not None else next(self.parameters()).device
        return torch.zeros(batch_size, self.config.d_model, dtype=torch.float32, device=dev)

    def encode_with_belief(
        self,
        obs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode observation + recurrent belief state into (decision_ctx, next_hidden, opp_brought_logits)."""
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        bsz = obs.shape[0]
        assert obs.shape[-1] == self.obs_dim, f"Expected obs dim {self.obs_dim}, got {obs.shape[-1]}"

        global_vec = obs[:, : self.global_dim]
        mons_flat = obs[:, self.global_dim :].reshape(bsz, 2 * NUM_SLOTS_PER_SIDE, self.mon_dim)

        g_tok = self.global_proj(global_vec).unsqueeze(1)  # (B, 1, d)
        m_toks = self.mon_proj(mons_flat)  # (B, 12, d)
        tokens = torch.cat([g_tok, m_toks], dim=1) + self.token_pos_emb  # (B, 13, d)
        encoded = self.transformer(tokens)

        g_out = encoded[:, 0, :]
        my_out = encoded[:, 1 : 1 + NUM_SLOTS_PER_SIDE, :].mean(dim=1)
        opp_out = encoded[:, 1 + NUM_SLOTS_PER_SIDE :, :].mean(dim=1)
        frame_ctx = self.context_proj(torch.cat([g_out, my_out, opp_out], dim=-1))

        if hidden is None:
            h_prev = torch.zeros_like(frame_ctx)
        else:
            h_prev = hidden.to(frame_ctx.device, dtype=frame_ctx.dtype)
            if h_prev.dim() == 1:
                h_prev = h_prev.unsqueeze(0)
            if h_prev.shape[0] != bsz:
                h_prev = h_prev.expand(bsz, -1)

        if self.config.use_recurrent_belief:
            h_next = self.belief_norm(self.belief_gru(frame_ctx, h_prev) + 0.5 * frame_ctx)
        else:
            h_next = frame_ctx

        opp_brought_logits = self.opp_brought_head(h_next)
        if self.config.use_aux_belief_head:
            decision_ctx = h_next + 0.15 * torch.tanh(self.belief_feedback(torch.sigmoid(opp_brought_logits)))
        else:
            decision_ctx = h_next

        return decision_ctx, h_next, opp_brought_logits

    def encode_context(
        self,
        obs: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode flat observation (B, OBS_DIM) into contextual belief embedding (B, d_model)."""
        ctx, _, _ = self.encode_with_belief(obs, hidden=hidden)
        return ctx

    def value_head(self, ctx: torch.Tensor) -> torch.Tensor:
        """Backward-compatible scalar expected value E[Z(h)] with shape (B, 1)."""
        return self.quantile_head(ctx).mean(dim=-1, keepdim=True)

    def predict_value_distribution(self, ctx: torch.Tensor) -> ValueDistribution:
        """Compute distributional return statistics (mean, std, CVaR_20, Top_20) for a single state."""
        q_t = self.quantile_head(ctx)
        if q_t.dim() == 2:
            q_t = q_t[0]
        q_np = np.sort(q_t.detach().cpu().numpy().astype(np.float64))
        tail_k = max(1, len(q_np) // 5)
        return ValueDistribution(
            mean=float(np.mean(q_np)),
            std=float(np.std(q_np)),
            cvar_20=float(np.mean(q_np[:tail_k])),
            top_20=float(np.mean(q_np[-tail_k:])),
            quantiles=q_np,
        )

    def forward_logits(
        self,
        obs: torch.Tensor,
        a0: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        ctx = self.encode_context(obs, hidden=hidden)
        logits0 = self.slot0_head(ctx)
        value = self.quantile_head(ctx).mean(dim=-1)
        if a0 is None:
            return logits0, None, value
        a0_emb = self.action0_embed(a0.long())
        logits1 = self.slot1_head(torch.cat([ctx, a0_emb], dim=-1))
        return logits0, logits1, value

    @torch.no_grad()
    def act_with_belief(
        self,
        obs: np.ndarray,
        mask_table: JointMaskTable,
        *,
        device: torch.device,
        hidden: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        temperature: float = 1.0,
    ) -> dict[str, object]:
        """Select a joint action (a0, a1) while updating recurrent belief state & value distribution."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        ctx, next_hidden, opp_brought_logits = self.encode_with_belief(obs_t, hidden=hidden)
        v_dist = self.predict_value_distribution(ctx)
        opp_brought_probs = torch.sigmoid(opp_brought_logits).squeeze(0).cpu().numpy()

        temp = max(float(temperature), 1e-3)
        mask0_np = mask_table.slot0_mask
        mask0_t = torch.as_tensor(mask0_np, dtype=torch.float32, device=device).unsqueeze(0)
        logits0 = _masked_logits(self.slot0_head(ctx) / temp, mask0_t)
        dist0 = Categorical(logits=logits0)
        a0_t = torch.argmax(logits0, dim=-1) if deterministic else dist0.sample()
        a0 = int(a0_t.item())
        logp0 = float(dist0.log_prob(a0_t).item())

        mask1_np = mask_table.get_slot1_mask(a0)
        mask1_t = torch.as_tensor(mask1_np, dtype=torch.float32, device=device).unsqueeze(0)
        a0_emb = self.action0_embed(a0_t)
        logits1 = _masked_logits(self.slot1_head(torch.cat([ctx, a0_emb], dim=-1)) / temp, mask1_t)
        dist1 = Categorical(logits=logits1)
        a1_t = torch.argmax(logits1, dim=-1) if deterministic else dist1.sample()
        a1 = int(a1_t.item())
        logp1 = float(dist1.log_prob(a1_t).item())

        return {
            "a0": a0,
            "a1": a1,
            "logp": logp0 + logp1,
            "value": v_dist.mean,
            "value_dist": v_dist,
            "mask0": mask0_np.copy(),
            "mask1": mask1_np.copy(),
            "next_hidden": next_hidden.detach(),
            "opp_brought_probs": opp_brought_probs,
        }

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        mask_table: JointMaskTable,
        *,
        device: torch.device,
        deterministic: bool = False,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[int, int, float, float, np.ndarray, np.ndarray]:
        """Backward-compatible action selector returning (a0, a1, logp, value, mask0, mask1)."""
        res = self.act_with_belief(
            obs,
            mask_table,
            device=device,
            hidden=hidden,
            deterministic=deterministic,
        )
        return (
            int(res["a0"]),
            int(res["a1"]),
            float(res["logp"]),
            float(res["value"]),
            res["mask0"],
            res["mask1"],
        )

    def evaluate_actions_full(
        self,
        obs: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        mask0: torch.Tensor,
        mask1: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched PPO + Distributional Critic + CTDE Belief evaluation.

        Returns:
            ``(joint_log_prob, joint_entropy, quantiles(B, N), value_mean(B,), opp_brought_logits(B, 6))``
        """
        ctx, _, opp_brought_logits = self.encode_with_belief(obs, hidden=hidden)
        logits0 = self.slot0_head(ctx)
        a0_emb = self.action0_embed(a0.long())
        logits1 = self.slot1_head(torch.cat([ctx, a0_emb], dim=-1))

        dist0 = Categorical(logits=_masked_logits(logits0, mask0))
        dist1 = Categorical(logits=_masked_logits(logits1, mask1))

        joint_log_prob = dist0.log_prob(a0) + dist1.log_prob(a1)
        joint_entropy = dist0.entropy() + dist1.entropy()
        quantiles = self.quantile_head(ctx)
        value_mean = quantiles.mean(dim=-1)
        return joint_log_prob, joint_entropy, quantiles, value_mean, opp_brought_logits

    def evaluate_episode_sequence(
        self,
        obs_seq: torch.Tensor,
        a0_seq: torch.Tensor,
        a1_seq: torch.Tensor,
        mask0_seq: torch.Tensor,
        mask1_seq: torch.Tensor,
        init_hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact sequential Truncated-BPTT evaluation over a single episode trajectory (T, ...).

        Eliminates stale rollout hidden states in Recurrent PPO by recomputing ``belief_gru``
        hidden states sequentially under current network weights while vectorizing the
        entity Transformer and output heads across all ``T`` timesteps.
        """
        t_len = obs_seq.shape[0]
        global_vec = obs_seq[:, : self.global_dim]
        mons_flat = obs_seq[:, self.global_dim :].reshape(t_len, 2 * NUM_SLOTS_PER_SIDE, self.mon_dim)
        g_tok = self.global_proj(global_vec).unsqueeze(1)
        m_toks = self.mon_proj(mons_flat)
        encoded = self.transformer(torch.cat([g_tok, m_toks], dim=1) + self.token_pos_emb)
        g_out = encoded[:, 0, :]
        my_out = encoded[:, 1 : 1 + NUM_SLOTS_PER_SIDE, :].mean(dim=1)
        opp_out = encoded[:, 1 + NUM_SLOTS_PER_SIDE :, :].mean(dim=1)
        frame_ctxs = self.context_proj(torch.cat([g_out, my_out, opp_out], dim=-1))  # (T, d)

        if self.config.use_recurrent_belief:
            h = (
                init_hidden.to(frame_ctxs.device, dtype=frame_ctxs.dtype).reshape(1, -1)
                if init_hidden is not None
                else self.init_hidden(1, device=frame_ctxs.device)
            )
            h_list = []
            for t in range(t_len):
                f_t = frame_ctxs[t : t + 1]
                h = self.belief_norm(self.belief_gru(f_t, h) + 0.5 * f_t)
                h_list.append(h)
            h_seq = torch.cat(h_list, dim=0)  # (T, d)
        else:
            h_seq = frame_ctxs

        opp_brought_logits = self.opp_brought_head(h_seq)
        if self.config.use_aux_belief_head:
            ctx_seq = h_seq + 0.15 * torch.tanh(self.belief_feedback(torch.sigmoid(opp_brought_logits)))
        else:
            ctx_seq = h_seq

        logits0 = self.slot0_head(ctx_seq)
        a0_emb = self.action0_embed(a0_seq.long())
        logits1 = self.slot1_head(torch.cat([ctx_seq, a0_emb], dim=-1))

        dist0 = Categorical(logits=_masked_logits(logits0, mask0_seq))
        dist1 = Categorical(logits=_masked_logits(logits1, mask1_seq))

        joint_log_prob = dist0.log_prob(a0_seq) + dist1.log_prob(a1_seq)
        joint_entropy = dist0.entropy() + dist1.entropy()
        quantiles = self.quantile_head(ctx_seq)
        value_mean = quantiles.mean(dim=-1)
        return joint_log_prob, joint_entropy, quantiles, value_mean, opp_brought_logits

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        mask0: torch.Tensor,
        mask1: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backward-compatible PPO evaluation returning (joint_log_prob, joint_entropy, value)."""
        logp, ent, _, val, _ = self.evaluate_actions_full(obs, a0, a1, mask0, mask1, hidden=hidden)
        return logp, ent, val

    @torch.no_grad()
    def recommend_top_k(
        self,
        obs: np.ndarray,
        mask_table: JointMaskTable,
        *,
        device: torch.device,
        top_k: int = 5,
        hidden: Optional[torch.Tensor] = None,
    ) -> list[ActionRecommendation]:
        """Compute exact Top-K joint (a0, a1) actions ranked by p(a0) * p(a1 | a0)."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        ctx, _, _ = self.encode_with_belief(obs_t, hidden=hidden)
        v_dist = self.predict_value_distribution(ctx)

        mask0_t = torch.as_tensor(mask_table.slot0_mask, dtype=torch.float32, device=device).unsqueeze(0)
        logits0 = _masked_logits(self.slot0_head(ctx), mask0_t)
        probs0 = torch.softmax(logits0, dim=-1).squeeze(0).cpu().numpy()

        valid_a0s = [int(i) for i in np.flatnonzero(mask_table.slot0_mask > 0.5)]
        if not valid_a0s:
            return []

        a0_batch = torch.tensor(valid_a0s, dtype=torch.long, device=device)
        ctx_rep = ctx.expand(len(valid_a0s), -1)
        a0_embs = self.action0_embed(a0_batch)
        logits1_batch = self.slot1_head(torch.cat([ctx_rep, a0_embs], dim=-1))

        mask1_mat = np.stack([mask_table.get_slot1_mask(a0) for a0 in valid_a0s], axis=0)
        mask1_t = torch.as_tensor(mask1_mat, dtype=torch.float32, device=device)
        probs1_batch = torch.softmax(_masked_logits(logits1_batch, mask1_t), dim=-1).cpu().numpy()

        recs: list[ActionRecommendation] = []
        for idx, a0 in enumerate(valid_a0s):
            p0 = float(probs0[a0])
            valid_a1s = np.flatnonzero(mask1_mat[idx] > 0.5)
            for a1 in valid_a1s:
                recs.append(
                    ActionRecommendation(
                        a0=a0,
                        a1=int(a1),
                        prob=p0 * float(probs1_batch[idx, int(a1)]),
                        value=v_dist.mean,
                        value_std=v_dist.std,
                        value_cvar=v_dist.cvar_20,
                    )
                )
        recs.sort(key=lambda r: r.prob, reverse=True)
        return recs[:top_k]

    def save_checkpoint(self, path: str | Path, extra: Optional[dict] = None) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "model_config": self.config.__dict__,
            "action_dim": self.action_dim,
            "global_dim": self.global_dim,
            "mon_dim": self.mon_dim,
            "obs_dim": self.obs_dim,
            "state_dict": self.state_dict(),
            "extra": extra or {},
        }
        torch.save(payload, out_path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: torch.device,
    ) -> tuple["VGCAutoregressivePolicy", dict]:
        payload = torch.load(Path(path), map_location=device, weights_only=False)
        raw_cfg = dict(payload.get("model_config", {}))
        valid_fields = set(ModelConfig.__dataclass_fields__.keys())
        cfg = ModelConfig(**{k: v for k, v in raw_cfg.items() if k in valid_fields})
        action_dim = int(payload.get("action_dim", ACTION_DIM))
        ckpt_global = int(payload.get("global_dim", GLOBAL_DIM))
        ckpt_mon = int(payload.get("mon_dim", MON_DIM))
        state = payload["state_dict"]

        model = cls(model_config=cfg, action_dim=action_dim, global_dim=GLOBAL_DIM, mon_dim=MON_DIM)
        if ckpt_global == GLOBAL_DIM and ckpt_mon == MON_DIM and int(payload.get("schema_version", 1)) >= 2:
            model.load_state_dict(state, strict=True)
        else:
            # Graceful migration from legacy v1 (1016-dim) checkpoints: transfer every shape-matching weight
            cur_sd = model.state_dict()
            transferred = 0
            for k, v in state.items():
                if k in cur_sd and cur_sd[k].shape == v.shape:
                    cur_sd[k] = v
                    transferred += 1
            model.load_state_dict(cur_sd, strict=False)
            logger.warning(
                "Migrated legacy checkpoint %s (obs_dim=%s -> %s): transferred %d compatible tensors.",
                path,
                payload.get("obs_dim", 1016),
                OBS_DIM,
                transferred,
            )
        model.to(device)
        model.eval()
        return model, payload.get("extra", {})
