"""Core unit tests for VGC RL teams, joint action masks, autoregressive policy, and EGTA Nash solver."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.config import DEFAULT_SHOWDOWN_DIR, ModelConfig
from vgc_rl.env.action_space import ACTION_DIM, JointMaskTable, _fast_pair_compatible
from vgc_rl.env.observation import OBS_DIM
from vgc_rl.meta.nash import (
    analyze_meta_matrix,
    evaluate_candidate_against_meta,
    replicator_dynamics,
    solve_symmetric_nash,
)
from vgc_rl.teams import TeamPool, validate_team_with_showdown


def test_default_team_pool_valid_in_showdown():
    pool = TeamPool.load_default()
    assert len(pool) == 6
    if not (DEFAULT_SHOWDOWN_DIR / "pokemon-showdown").exists():
        pytest.skip("Local pokemon-showdown not cloned")

    for fmt in ("gen9vgc2025regi", "gen9vgc2024regg"):
        for team in pool.teams:
            ok, msg = validate_team_with_showdown(team, battle_format=fmt)
            assert ok, f"Team '{team.team_id}' failed {fmt} validation:\n{msg}"


def test_joint_action_compatibility_rules():
    # Teampreview: must be distinct picks in 1..6
    assert _fast_pair_compatible(1, 2, is_teampreview=True, single_forced_switch=False)
    assert not _fast_pair_compatible(3, 3, is_teampreview=True, single_forced_switch=False)
    assert not _fast_pair_compatible(0, 2, is_teampreview=True, single_forced_switch=False)

    # Normal battle: no duplicate switch
    assert not _fast_pair_compatible(2, 2, is_teampreview=False, single_forced_switch=False)
    assert _fast_pair_compatible(2, 3, is_teampreview=False, single_forced_switch=False)

    # Normal battle: no double Terastallization (87..106)
    assert not _fast_pair_compatible(87, 92, is_teampreview=False, single_forced_switch=False)
    assert _fast_pair_compatible(87, 10, is_teampreview=False, single_forced_switch=False)

    # Single remaining bench during double force_switch: exactly one switches, one passes
    assert _fast_pair_compatible(3, 0, is_teampreview=False, single_forced_switch=True)
    assert _fast_pair_compatible(0, 3, is_teampreview=False, single_forced_switch=True)
    assert not _fast_pair_compatible(0, 0, is_teampreview=False, single_forced_switch=True)
    assert not _fast_pair_compatible(3, 4, is_teampreview=False, single_forced_switch=True)


def test_autoregressive_policy_masking_and_ppo_backward(tmp_path: Path):
    device = torch.device("cpu")
    policy = VGCAutoregressivePolicy(ModelConfig(d_model=64, n_heads=4, n_layers=1, ff_dim=128)).to(device)

    # Construct synthetic joint mask table: slot0 can pick {1, 87}, slot1 depends on slot0
    m0 = np.zeros(ACTION_DIM, dtype=np.float32)
    m0[1] = 1.0
    m0[87] = 1.0

    m1_given_1 = np.zeros(ACTION_DIM, dtype=np.float32)
    m1_given_1[2] = 1.0
    m1_given_1[10] = 1.0

    m1_given_87 = np.zeros(ACTION_DIM, dtype=np.float32)
    m1_given_87[10] = 1.0  # Tera (87..106) masked out!

    table = JointMaskTable(
        slot0_mask=m0,
        slot1_given_0={1: m1_given_1, 87: m1_given_87},
        valid_pairs=[(1, 2), (1, 10), (87, 10)],
    )

    obs = np.random.randn(OBS_DIM).astype(np.float32)
    for _ in range(20):
        a0, a1, logp, val, used_m0, used_m1 = policy.act(obs, table, device=device, deterministic=False)
        assert (a0, a1) in table.valid_pairs
        assert np.isfinite(logp) and np.isfinite(val)

    recs = policy.recommend_top_k(obs, table, device=device, top_k=5)
    assert len(recs) == 3
    assert pytest.approx(sum(r.prob for r in recs), abs=1e-5) == 1.0
    assert all((r.a0, r.a1) in table.valid_pairs for r in recs)

    # Batched evaluate_actions + gradient step
    obs_b = torch.randn(4, OBS_DIM)
    a0_b = torch.tensor([1, 1, 87, 87], dtype=torch.long)
    a1_b = torch.tensor([2, 10, 10, 10], dtype=torch.long)
    mask0_b = torch.as_tensor(np.stack([m0] * 4))
    mask1_b = torch.as_tensor(np.stack([m1_given_1, m1_given_1, m1_given_87, m1_given_87]))

    logp_b, ent_b, val_b = policy.evaluate_actions(obs_b, a0_b, a1_b, mask0_b, mask1_b)
    loss = -logp_b.mean() + 0.5 * val_b.pow(2).mean() - 0.01 * ent_b.mean()
    loss.backward()
    assert all(p.grad is not None for p in policy.parameters() if p.requires_grad)

    # Checkpoint round-trip
    ckpt = tmp_path / "test_policy.pt"
    policy.save_checkpoint(ckpt, extra={"step": 7})
    reloaded, extra = VGCAutoregressivePolicy.load_checkpoint(ckpt, device=device)
    assert extra["step"] == 7
    with torch.no_grad():
        l0_a, _, v_a = policy.forward_logits(obs_b)
        l0_b, _, v_b = reloaded.forward_logits(obs_b)
    assert torch.allclose(l0_a, l0_b, atol=1e-6)
    assert torch.allclose(v_a, v_b, atol=1e-6)


def test_nash_solver_rock_paper_scissors_and_meta_breaker():
    # Classic symmetric RPS winrate matrix -> exact Nash = [1/3, 1/3, 1/3]
    rps = np.array(
        [
            [0.5, 0.8, 0.2],
            [0.2, 0.5, 0.8],
            [0.8, 0.2, 0.5],
        ],
        dtype=np.float64,
    )
    p = solve_symmetric_nash(rps)
    assert np.allclose(p, [1 / 3, 1 / 3, 1 / 3], atol=1e-5)

    res = analyze_meta_matrix(["sun", "rain", "trickroom"], rps)
    assert res.exploitability < 1e-6
    assert np.allclose(res.expected_vs_nash, [0.5, 0.5, 0.5], atol=1e-5)

    rep = replicator_dynamics(rps, steps=600)
    assert np.allclose(rep, [1 / 3, 1 / 3, 1 / 3], atol=0.05)

    # Evaluate a candidate team that beats all three archetypes
    cand = evaluate_candidate_against_meta("miraidon_breaker", np.array([0.65, 0.60, 0.55]), res)
    assert cand.is_meta_breaker
    assert cand.expected_winrate_vs_nash == pytest.approx(0.60, abs=1e-5)

    # Strictly dominant team should receive 100% Nash weight
    dom = np.array(
        [
            [0.5, 0.7, 0.8],
            [0.3, 0.5, 0.6],
            [0.2, 0.4, 0.5],
        ],
        dtype=np.float64,
    )
    res_dom = analyze_meta_matrix(["dominant", "mid", "weak"], dom)
    assert res_dom.nash_weights[0] == pytest.approx(1.0, abs=1e-5)
    assert res_dom.elo[0] > res_dom.elo[1] > res_dom.elo[2]
    md = res_dom.format_markdown_report()
    assert "dominant" in md
