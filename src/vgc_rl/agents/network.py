"""Lightweight Entity-Attention Autoregressive Actor-Critic for Gen 9 VGC Doubles.

Factorizes the 107 x 107 joint doubles action space into:
    pi(a0, a1 | s) = pi_0(a0 | s) * pi_1(a1 | s, a0)

This keeps VRAM usage tiny (< 150 MB on RTX 3050 Ti) while allowing Slot 1 to coordinate
directly with Slot 0's choice (e.g., Protect + Spread, Fake Out + Setup, Tera exclusion).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from vgc_rl.config import ModelConfig
from vgc_rl.env.action_space import ACTION_DIM, JointMaskTable
from vgc_rl.env.observation import GLOBAL_DIM, MON_DIM, NUM_SLOTS_PER_SIDE, OBS_DIM


@dataclass(frozen=True)
class ActionRecommendation:
    a0: int
    a1: int
    prob: float
    value: float


def _masked_logits(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Apply binary mask (1=valid, 0=invalid) safely without producing NaNs."""
    valid = mask > 0.5
    # Guarantee at least slot 0 (Pass) is valid if a degenerate all-zero mask ever arrives
    any_valid = valid.any(dim=-1, keepdim=True)
    safe_valid = torch.where(any_valid, valid, torch.zeros_like(valid).index_fill(-1, torch.tensor(0, device=logits.device), True))
    return logits.masked_fill(~safe_valid, -1e9)


class VGCAutoregressivePolicy(nn.Module):
    """Entity-Transformer encoder + Autoregressive Doubles Actor + Value Critic."""

    def __init__(
        self,
        model_config: Optional[ModelConfig] = None,
        action_dim: int = ACTION_DIM,
    ) -> None:
        super().__init__()
        self.config = model_config or ModelConfig()
        self.action_dim = action_dim
        d = self.config.d_model

        self.global_proj = nn.Sequential(
            nn.Linear(GLOBAL_DIM, d),
            nn.LayerNorm(d),
            nn.GELU(),
        )
        self.mon_proj = nn.Sequential(
            nn.Linear(MON_DIM, d),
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

        self.slot0_head = nn.Linear(d, action_dim)
        self.action0_embed = nn.Embedding(action_dim, self.config.action_embed_dim)
        self.slot1_head = nn.Sequential(
            nn.Linear(d + self.config.action_embed_dim, d),
            nn.GELU(),
            nn.Linear(d, action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, 1),
        )

    def encode_context(self, obs: torch.Tensor) -> torch.Tensor:
        """Encode flat observation (B, OBS_DIM) into contextual state embedding (B, d_model)."""
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        bsz = obs.shape[0]
        assert obs.shape[-1] == OBS_DIM, f"Expected obs dim {OBS_DIM}, got {obs.shape[-1]}"

        global_vec = obs[:, :GLOBAL_DIM]
        mons_flat = obs[:, GLOBAL_DIM:].reshape(bsz, 2 * NUM_SLOTS_PER_SIDE, MON_DIM)

        g_tok = self.global_proj(global_vec).unsqueeze(1)  # (B, 1, d)
        m_toks = self.mon_proj(mons_flat)  # (B, 12, d)
        tokens = torch.cat([g_tok, m_toks], dim=1) + self.token_pos_emb  # (B, 13, d)
        encoded = self.transformer(tokens)

        g_out = encoded[:, 0, :]
        my_out = encoded[:, 1 : 1 + NUM_SLOTS_PER_SIDE, :].mean(dim=1)
        opp_out = encoded[:, 1 + NUM_SLOTS_PER_SIDE :, :].mean(dim=1)
        return self.context_proj(torch.cat([g_out, my_out, opp_out], dim=-1))

    def forward_logits(
        self,
        obs: torch.Tensor,
        a0: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        ctx = self.encode_context(obs)
        logits0 = self.slot0_head(ctx)
        value = self.value_head(ctx).squeeze(-1)
        if a0 is None:
            return logits0, None, value
        a0_emb = self.action0_embed(a0.long())
        logits1 = self.slot1_head(torch.cat([ctx, a0_emb], dim=-1))
        return logits0, logits1, value

    @torch.no_grad()
    def act(
        self,
        obs: np.ndarray,
        mask_table: JointMaskTable,
        *,
        device: torch.device,
        deterministic: bool = False,
    ) -> tuple[int, int, float, float, np.ndarray, np.ndarray]:
        """Select a joint action (a0, a1) respecting exact hierarchical masks.

        Returns:
            ``(a0, a1, joint_log_prob, value, mask0, mask1)``
        """
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        ctx = self.encode_context(obs_t)
        value = float(self.value_head(ctx).squeeze(-1).item())

        mask0_np = mask_table.slot0_mask
        mask0_t = torch.as_tensor(mask0_np, dtype=torch.float32, device=device).unsqueeze(0)
        logits0 = _masked_logits(self.slot0_head(ctx), mask0_t)
        dist0 = Categorical(logits=logits0)
        if deterministic:
            a0_t = torch.argmax(logits0, dim=-1)
        else:
            a0_t = dist0.sample()
        a0 = int(a0_t.item())
        logp0 = float(dist0.log_prob(a0_t).item())

        mask1_np = mask_table.get_slot1_mask(a0)
        mask1_t = torch.as_tensor(mask1_np, dtype=torch.float32, device=device).unsqueeze(0)
        a0_emb = self.action0_embed(a0_t)
        logits1 = _masked_logits(self.slot1_head(torch.cat([ctx, a0_emb], dim=-1)), mask1_t)
        dist1 = Categorical(logits=logits1)
        if deterministic:
            a1_t = torch.argmax(logits1, dim=-1)
        else:
            a1_t = dist1.sample()
        a1 = int(a1_t.item())
        logp1 = float(dist1.log_prob(a1_t).item())

        return a0, a1, logp0 + logp1, value, mask0_np.copy(), mask1_np.copy()

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        a0: torch.Tensor,
        a1: torch.Tensor,
        mask0: torch.Tensor,
        mask1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Batched PPO evaluation returning (joint_log_prob, joint_entropy, value)."""
        logits0, logits1, value = self.forward_logits(obs, a0=a0)
        assert logits1 is not None

        dist0 = Categorical(logits=_masked_logits(logits0, mask0))
        dist1 = Categorical(logits=_masked_logits(logits1, mask1))

        joint_log_prob = dist0.log_prob(a0) + dist1.log_prob(a1)
        joint_entropy = dist0.entropy() + dist1.entropy()
        return joint_log_prob, joint_entropy, value

    @torch.no_grad()
    def recommend_top_k(
        self,
        obs: np.ndarray,
        mask_table: JointMaskTable,
        *,
        device: torch.device,
        top_k: int = 5,
    ) -> list[ActionRecommendation]:
        """Compute exact Top-K joint (a0, a1) actions ranked by p(a0) * p(a1 | a0)."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
        ctx = self.encode_context(obs_t)
        value = float(self.value_head(ctx).squeeze(-1).item())

        mask0_t = torch.as_tensor(mask_table.slot0_mask, dtype=torch.float32, device=device).unsqueeze(0)
        logits0 = _masked_logits(self.slot0_head(ctx), mask0_t)
        probs0 = torch.softmax(logits0, dim=-1).squeeze(0).cpu().numpy()

        valid_a0s = [int(i) for i in np.flatnonzero(mask_table.slot0_mask > 0.5)]
        if not valid_a0s:
            return []

        # Batch evaluate slot1 distributions for all legal a0 candidates at once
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
                        value=value,
                    )
                )
        recs.sort(key=lambda r: r.prob, reverse=True)
        return recs[:top_k]

    def save_checkpoint(self, path: str | Path, extra: Optional[dict] = None) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_config": self.config.__dict__,
            "action_dim": self.action_dim,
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
        cfg = ModelConfig(**payload["model_config"])
        model = cls(model_config=cfg, action_dim=int(payload.get("action_dim", ACTION_DIM)))
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model, payload.get("extra", {})
