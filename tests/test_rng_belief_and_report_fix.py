"""Regression tests for 6-pick-4 OTS reveal fix, Bayesian belief, stochastic RNG, and CTDE policy."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from poke_env.battle.field import Field
from poke_env.battle.move import Move
from poke_env.battle.pokemon import MoveSet, Pokemon
from poke_env.data import GenData

from vgc_rl.agents.network import VGCAutoregressivePolicy, quantile_huber_loss
from vgc_rl.analysis.outcome_projector import compute_adaptive_risk_score
from vgc_rl.analysis.recorder import snapshot_battle
from vgc_rl.analysis.schema import (
    ActualTurnOutcome,
    BattleAnalysisDocument,
    BattleResultSummary,
    BoardSnapshot,
    DecisionRecord,
    PlayerSummary,
    PokemonSnapshot,
)
from vgc_rl.analysis.visualizer import _resolve_teampreview_panel_data
from vgc_rl.config import ModelConfig
from vgc_rl.env.action_space import ACTION_DIM, JointMaskTable
from vgc_rl.env.belief import VGCBeliefTracker
from vgc_rl.env.observation import GLOBAL_DIM, MON_DIM, OBS_DIM, VGCStateEncoder
from vgc_rl.vgc_mechanics import (
    compute_outspeed_probability,
    estimate_vgc_damage_distribution,
    get_merged_opponent_roster,
    get_protect_success_prob,
    get_revealed_opponent_mons,
    get_speed_ev_bounds,
)


def _make_ots_mock_battle(*, revealed_count: int = 2) -> SimpleNamespace:
    """Create a realistic OTS battle where opponent_team contains all 6 mons but only K are revealed."""
    own_species = ["miraidon", "whimsicott", "ironhands", "farigiraf", "chiyu", "urshifurapidstrike"]
    opp_preview_species = ["calyrexshadow", "incineroar", "rillaboom", "urshifu", "tornadus", "ragingbolt"]
    opp_ots_species = ["calyrexshadow", "incineroar", "rillaboom", "urshifurapidstrike", "tornadus", "ragingbolt"]

    my_team = {}
    for idx, sp in enumerate(own_species):
        m = Pokemon(gen=9, species=sp)
        m._current_hp = 180
        m._max_hp = 180
        m._stats = {"hp": 180, "atk": 120, "def": 110, "spa": 160, "spd": 110, "spe": 150}
        m._selected_in_teampreview = idx < 4
        m._moves = MoveSet({"protect": Move("protect", gen=9), "dazzlinggleam": Move("dazzlinggleam", gen=9)})
        my_team[f"p1: {sp}"] = m

    preview_opp = [Pokemon(gen=9, species=sp) for sp in opp_preview_species]
    opp_team = {}
    opp_list = []
    for idx, sp in enumerate(opp_ots_species):
        m = Pokemon(gen=9, species=sp)
        m._moves = MoveSet({"protect": Move("protect", gen=9), "fakeout": Move("fakeout", gen=9)})
        m._item = "focussash" if idx == 0 else "safetygoggles"
        m._ability = "intimidate" if sp == "incineroar" else "unseenfist"
        if idx < revealed_count:
            m._revealed = True
            m._current_hp = 100
            m._max_hp = 100
        else:
            # Exact poke-env OTS unrevealed behavior: revealed=False, current_hp=0, max_hp=0!
            m._revealed = False
            m._current_hp = 0
            m._max_hp = 0
        opp_team[f"p2: {sp}"] = m
        opp_list.append(m)

    my_list = list(my_team.values())
    opp_list[0]._active = True
    opp_list[1]._active = True
    my_list[0]._active = True
    my_list[1]._active = True

    return SimpleNamespace(
        battle_tag="battle-gen9vgc2025regi-ots-test",
        turn=2,
        teampreview=False,
        finished=False,
        won=None,
        lost=None,
        team=my_team,
        opponent_team=opp_team,
        teampreview_team=my_list,
        teampreview_opponent_team=preview_opp,
        active_pokemon=[my_list[0], my_list[1]],
        opponent_active_pokemon=[opp_list[0], opp_list[1]],
        weather={},
        fields={},
        side_conditions={},
        opponent_side_conditions={},
        force_switch=[False, False],
        trapped=[False, False],
        can_tera=[True, True],
        used_tera=False,
        opponent_used_tera=False,
        _last_request={},
    )


def test_ots_opponent_reveal_and_hp_fix():
    battle = _make_ots_mock_battle(revealed_count=2)
    # All 6 exist in opponent_team due to OTS |showteam|, but ONLY 2 actually entered the field!
    assert len(battle.opponent_team) == 6
    revealed = get_revealed_opponent_mons(battle)
    assert len(revealed) == 2

    # Merged roster resolves masked 'Urshifu' -> 'Urshifu-Rapid-Strike' in place
    merged = get_merged_opponent_roster(battle)
    assert len(merged) == 6
    assert any(m.species == "urshifurapidstrike" for m in merged)

    # Board snapshot MUST count 4.00 HP (2 full active + 2 unrevealed back), NOT 2.00 or 6.00!
    snap = snapshot_battle(battle)
    assert snap.opp_total_hp == pytest.approx(4.0, abs=1e-5)
    assert snap.opp_alive_estimate == 4
    unrev_snaps = [m for m in snap.opp_team if not m.revealed]
    assert len(unrev_snaps) == 4
    assert all(m.hp_fraction == pytest.approx(1.0) for m in unrev_snaps)


def test_legacy_json_6pick4_self_healing_in_visualizer():
    # Simulate the exact broken v1.1 JSON bug from the user screenshot:
    # p2_meta.roster had masked 'Urshifu', p2_revealed leaked all 6 OTS mons, and only 4 actually appeared!
    def _ms(sp: str, fainted: bool = False, active_slot=None):
        return PokemonSnapshot(
            species=sp, hp_fraction=0.0 if fainted else 1.0, fainted=fainted,
            active_slot=active_slot, selected_in_teampreview=False, status=None,
            boosts={}, types=["NORMAL"], tera_type=None, is_terastallized=False,
            item=None, ability=None, moves=[],
        )

    b1 = BoardSnapshot(
        turn=1, teampreview=False,
        my_active=[_ms("Farigiraf", active_slot=0), _ms("Urshifu-Rapid-Strike", active_slot=1)],
        opp_active=[_ms("Tornadus", active_slot=0), _ms("Incineroar", active_slot=1)],
        my_team=[_ms("Farigiraf"), _ms("Urshifu-Rapid-Strike")],
        opp_team=[_ms("Calyrex-Shadow"), _ms("Incineroar"), _ms("Rillaboom"), _ms("Urshifu-Rapid-Strike"), _ms("Tornadus"), _ms("Raging Bolt")],
        weather=[], fields=[], my_side_conditions=[], opp_side_conditions=[],
        my_used_tera=False, opp_used_tera=False, my_alive_count=4, opp_alive_estimate=4,
        my_total_hp=4.0, opp_total_hp=4.0,
    )
    b4 = BoardSnapshot(
        turn=4, teampreview=False,
        my_active=[_ms("Iron Hands", active_slot=0), _ms("Miraidon", active_slot=1)],
        opp_active=[_ms("Calyrex-Shadow", active_slot=0), _ms("Rillaboom", active_slot=1)],
        my_team=[_ms("Iron Hands"), _ms("Miraidon")],
        opp_team=[_ms("Calyrex-Shadow"), _ms("Incineroar", fainted=True), _ms("Rillaboom"), _ms("Urshifu-Rapid-Strike"), _ms("Tornadus", fainted=True), _ms("Raging Bolt")],
        weather=[], fields=[], my_side_conditions=[], opp_side_conditions=[],
        my_used_tera=False, opp_used_tera=False, my_alive_count=2, opp_alive_estimate=2,
        my_total_hp=2.0, opp_total_hp=2.0,
    )
    dec = DecisionRecord(
        step_index=0, turn=1, phase="battle", board_before=b1,
        value_before=0.0, win_prob_before=0.5, slot0_entropy=1.0, slot1_entropy=1.0,
        joint_entropy=2.0, chosen_action=(0, 0), chosen_description="test", chosen_prob=0.5,
        actual_outcome=ActualTurnOutcome(b4, 0.0, 0.5, 0.0, -1.0, -1.0),
    )
    broken_doc = BattleAnalysisDocument(
        schema_version="1.1", battle_id="legacy-bug", battle_format="gen9vgc2025regi", timestamp="2026-12-26",
        p1_meta=PlayerSummary("P1", "RL", None, "t1", "T1", ["Miraidon", "Whimsicott", "Iron Hands", "Farigiraf", "Chi-Yu", "Urshifu-Rapid-Strike"]),
        p2_meta=PlayerSummary("P2", "Heur", None, "t2", "T2", ["Calyrex-Shadow", "Incineroar", "Rillaboom", "Urshifu", "Tornadus", "Raging Bolt"]),
        result=BattleResultSummary(
            winner="P2", total_turns=4, final_alive_p1=0, final_alive_p2=2,
            p1_brought=["Farigiraf", "Urshifu-Rapid-Strike", "Iron Hands", "Miraidon"],
            p2_revealed=["Calyrex-Shadow", "Incineroar", "Rillaboom", "Urshifu-Rapid-Strike", "Tornadus", "Raging Bolt"],
            rationality_score=70.0, avg_regret=0.3, avg_entropy=2.0, heuristic_agreement_rate=0.5,
        ),
        decisions=[dec],
    )
    p1_rows, p2_rows, p2_seen_cnt = _resolve_teampreview_panel_data(broken_doc)
    # P1 sorted: 2 leads -> 2 back -> 2 out
    assert [r[0] for r in p1_rows] == ["lead", "lead", "back", "back", "out", "out"]
    # P2 healed strictly to 4 seen (2 leads + 2 back) + 2 unseen, AND Urshifu upgraded to Urshifu-Rapid-Strike!
    assert p2_seen_cnt == 4
    assert [r[0] for r in p2_rows] == ["lead", "lead", "back", "back", "out", "out"]
    assert {r[1] for r in p2_rows[:2]} == {"Tornadus", "Incineroar"}
    assert {r[1] for r in p2_rows[2:4]} == {"Calyrex-Shadow", "Rillaboom"}
    assert {r[1] for r in p2_rows[4:]} == {"Urshifu-Rapid-Strike", "Raging Bolt"}


def test_bayesian_belief_tracker_and_cts_dropout():
    tracker = VGCBeliefTracker()
    b2 = _make_ots_mock_battle(revealed_count=2)
    bel2 = tracker.infer(b2)
    assert bel2.opp_revealed_count == 2
    assert bel2.opp_hidden_back_count == 2
    assert bel2.is_ots_mode is True
    # Total expected brought across all 6 opponent Pokemon MUST sum to 4.0!
    assert sum(ob.brought_prob for ob in bel2.opp_beliefs.values()) == pytest.approx(4.0, abs=1e-4)

    # When 4 opponent mons are revealed, the remaining 2 MUST be eliminated (prob=0.0)!
    b4 = _make_ots_mock_battle(revealed_count=4)
    b4.battle_tag = "battle-4-rev"
    bel4 = tracker.infer(b4)
    assert bel4.opp_revealed_count == 4
    assert bel4.opp_hidden_back_count == 0
    eliminated = [ob for ob in bel4.opp_beliefs.values() if ob.eliminated]
    assert len(eliminated) == 2
    assert all(ob.brought_prob == 0.0 for ob in eliminated)

    # CTS dropout mode masks unrevealed opponent moves/items and reports is_ots_mode=False
    enc = VGCStateEncoder(gen=9)
    obs_ots, b_ots = enc.encode_with_belief(b2, mask_unrevealed_opp=False)
    obs_cts, b_cts = enc.encode_with_belief(b2, mask_unrevealed_opp=True)
    assert obs_ots.shape == (OBS_DIM,)
    assert obs_cts.shape == (OBS_DIM,)
    assert b_ots.is_ots_mode is True
    assert b_cts.is_ots_mode is False
    assert b_cts.avg_opp_info_completeness < b_ots.avg_opp_info_completeness

    # Unrevealed opponent HP in observation MUST be 1.0 (not poke-env's 0.0!)
    unrev_opp_start = GLOBAL_DIM + (6 + 3) * MON_DIM  # opp slot 3 (unrevealed)
    assert obs_ots[unrev_opp_start + 6] == pytest.approx(1.0)
    assert obs_ots[unrev_opp_start + 7] == pytest.approx(0.0)  # revealed flag = 0


def test_stochastic_rng_mechanics_and_adaptive_risk_scoring():
    # Consecutive Protect decay: 1, 1/3, 1/9
    assert get_protect_success_prob(0) == pytest.approx(1.0)
    assert get_protect_success_prob(1) == pytest.approx(1.0 / 3.0)
    assert get_protect_success_prob(2) == pytest.approx(1.0 / 9.0)

    # Speed EV uncertainty & Trick Room flip
    battle = _make_ots_mock_battle(revealed_count=2)
    opp_mon = battle.opponent_active_pokemon[1]  # Incineroar (Base 60 Spe)
    lo, est, hi = get_speed_ev_bounds(opp_mon, battle, is_own=False)
    assert lo < est < hi
    p_mid_normal = compute_outspeed_probability(est, lo, hi, trick_room=False)
    p_mid_tr = compute_outspeed_probability(est, lo, hi, trick_room=True)
    assert 0.0 < p_mid_normal < 1.0
    assert p_mid_normal + p_mid_tr == pytest.approx(1.0, abs=1e-5)

    # 16-roll damage distribution & KO probability
    tc = GenData.from_gen(9).type_chart
    atk = battle.active_pokemon[0]  # Miraidon
    dfn = battle.opponent_active_pokemon[1]  # Incineroar
    mv = Move("electrodrift", gen=9)
    dist = estimate_vgc_damage_distribution(atk, dfn, mv, battle, tc, attacker_is_own=True)
    assert dist["min_roll"] < dist["mean"] < dist["max_roll"]
    assert 0.0 <= dist["ko_prob"] <= 1.0

    # Adaptive risk scoring: safe vs risky line with identical EV=0.50
    safe_ahead, reg_a = compute_adaptive_risk_score(0.50, cvar_20=0.45, upside_p90=0.55, win_prob=0.80)
    risky_ahead, _ = compute_adaptive_risk_score(0.50, cvar_20=-0.30, upside_p90=1.20, win_prob=0.80)
    assert reg_a == "Protect Lead"
    assert safe_ahead > risky_ahead

    safe_behind, reg_b = compute_adaptive_risk_score(0.50, cvar_20=0.45, upside_p90=0.55, win_prob=0.20)
    risky_behind, _ = compute_adaptive_risk_score(0.50, cvar_20=-0.30, upside_p90=1.20, win_prob=0.20)
    assert reg_b == "Comeback"
    assert risky_behind > safe_behind


def test_recurrent_distributional_ctde_policy_and_legacy_migration(tmp_path: Path):
    device = torch.device("cpu")
    cfg = ModelConfig(d_model=64, n_heads=4, n_layers=1, ff_dim=128, num_quantiles=11)
    policy = VGCAutoregressivePolicy(cfg).to(device)

    m0 = np.zeros(ACTION_DIM, dtype=np.float32)
    m0[1] = 1.0
    m0[10] = 1.0
    m1 = np.zeros(ACTION_DIM, dtype=np.float32)
    m1[2] = 1.0
    m1[11] = 1.0
    table = JointMaskTable(slot0_mask=m0, slot1_given_0={1: m1, 10: m1}, valid_pairs=[(1, 2), (1, 11), (10, 2), (10, 11)])

    obs1 = np.random.randn(OBS_DIM).astype(np.float32)
    obs2 = np.random.randn(OBS_DIM).astype(np.float32)
    h0 = policy.init_hidden(1, device=device)
    res1 = policy.act_with_belief(obs1, table, device=device, hidden=h0)
    res2 = policy.act_with_belief(obs2, table, device=device, hidden=res1["next_hidden"])
    assert res1["next_hidden"].shape == (1, 64)
    assert not torch.allclose(res1["next_hidden"], res2["next_hidden"])
    assert res1["opp_brought_probs"].shape == (6,)
    assert np.all((res1["opp_brought_probs"] >= 0.0) & (res1["opp_brought_probs"] <= 1.0))
    assert res1["value_dist"].quantiles.shape == (11,)

    # Full batched training loss (PPO + Quantile Huber + CTDE Belief BCE)
    obs_b = torch.randn(4, OBS_DIM)
    h_b = torch.randn(4, 64)
    a0_b = torch.tensor([1, 10, 1, 10], dtype=torch.long)
    a1_b = torch.tensor([2, 11, 11, 2], dtype=torch.long)
    mask0_b = torch.as_tensor(np.stack([m0] * 4))
    mask1_b = torch.as_tensor(np.stack([m1] * 4))
    returns_b = torch.tensor([1.0, -0.5, 0.2, 1.5], dtype=torch.float32)
    opp_tgt_b = torch.tensor([[1, 1, 1, 1, 0, 0]] * 4, dtype=torch.float32)

    logp, ent, quantiles, vals, opp_logits = policy.evaluate_actions_full(obs_b, a0_b, a1_b, mask0_b, mask1_b, hidden=h_b)
    q_loss = quantile_huber_loss(quantiles, returns_b, policy.taus)
    b_loss = torch.nn.functional.binary_cross_entropy_with_logits(opp_logits, opp_tgt_b)
    loss = -logp.mean() + 0.5 * q_loss + 0.2 * b_loss - 0.01 * ent.mean()
    loss.backward()
    assert all(p.grad is not None for p in policy.parameters() if p.requires_grad)

    # Graceful legacy v1 (1016-dim) checkpoint migration should not crash
    legacy_ckpt = tmp_path / "legacy_v1.pt"
    torch.save(
        {
            "model_config": {"d_model": 64, "n_heads": 4, "n_layers": 1, "ff_dim": 128, "dropout": 0.0, "action_embed_dim": 32},
            "action_dim": ACTION_DIM,
            "state_dict": {k: v for k, v in policy.state_dict().items() if "transformer" in k},
            "extra": {"legacy": True},
        },
        legacy_ckpt,
    )
    migrated, extra = VGCAutoregressivePolicy.load_checkpoint(legacy_ckpt, device=device)
    assert extra["legacy"] is True
    assert migrated.obs_dim == OBS_DIM
