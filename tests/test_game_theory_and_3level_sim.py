"""Tests for IESDS dominance pruning, Zero-Sum Nash Max-Min multi-step lookahead, split feed, and 3-level simulator."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from vgc_rl.agents.game_theory import (
    analyze_payoff_matrix,
    iesds_prune_matrix,
    solve_zero_sum_nash,
)
from vgc_rl.config import DEFAULT_SHOWDOWN_DIR
from vgc_rl.live.advisor import LiveBattleAdvisor
from vgc_rl.live.scenario import build_battle_from_scenario, list_scenario_presets
from vgc_rl.web.app import create_app


def test_iesds_eliminates_strictly_dominated_rows_and_cols():
    # Matches the exact structure from the user's screenshot:
    # Row 1 (+0.24, +0.51, +1.08) strictly dominates Row 2, Row 3, Row 4;
    # Col 0 strictly dominates Col 2 (for minimizing opponent) across surviving rows!
    M = np.array(
        [
            [0.12, 0.12, 0.12],
            [0.24, 0.51, 1.08],
            [0.10, 0.42, 0.91],
            [-1.21, -0.11, 0.42],
            [-1.45, -0.65, -0.21],
        ],
        dtype=np.float64,
    )
    surv_r, surv_c, elim_r, elim_c = iesds_prune_matrix(M)
    # Row 1 dominates every other row strictly across all surviving columns -> only Row 1 survives!
    assert surv_r == [1]
    assert surv_c == [0]
    assert len(elim_r) == 4
    assert len(elim_c) == 2

    res = analyze_payoff_matrix(M)
    assert res.game_value == pytest.approx(0.24, abs=1e-4)
    assert res.row_nash_probs[1] == pytest.approx(1.0, abs=1e-4)
    assert res.col_nash_probs[0] == pytest.approx(1.0, abs=1e-4)


def test_zero_sum_nash_mixed_equilibrium_matching_pennies_and_protect_mindgame():
    # Classic Matching Pennies: unique mixed Nash p* = [0.5, 0.5], q* = [0.5, 0.5], v* = 0
    mp = np.array([[1.0, -1.0], [-1.0, 1.0]], dtype=np.float64)
    v, p, q = solve_zero_sum_nash(mp)
    assert v == pytest.approx(0.0, abs=1e-5)
    assert np.allclose(p, [0.5, 0.5], atol=1e-4)
    assert np.allclose(q, [0.5, 0.5], atol=1e-4)

    # VGC Protect / Focus mindgame with a strictly dominated 3rd row
    vgc_m = np.array(
        [
            [0.8, -0.4],   # Attack Slot A
            [-0.2, 0.6],   # Attack Slot B
            [-0.9, -0.8],  # Strictly dominated blunder
        ],
        dtype=np.float64,
    )
    res = analyze_payoff_matrix(vgc_m)
    assert res.surviving_rows == [0, 1]
    assert [e.index for e in res.eliminated_rows] == [2]
    assert res.row_nash_probs[2] == pytest.approx(0.0, abs=1e-5)
    assert res.row_nash_probs[0] + res.row_nash_probs[1] == pytest.approx(1.0, abs=1e-4)
    assert res.row_nash_probs[0] > 0.1 and res.row_nash_probs[1] > 0.1
    assert res.game_value == pytest.approx(0.2, abs=1e-3)


def test_level1_scenario_sandbox_multistep_minimax_and_cts():
    presets = list_scenario_presets()
    assert len(presets) >= 4

    advisor = LiveBattleAdvisor(device="cpu", top_k=6)
    # Test OTS preset with 2-step Minimax-Nash lookahead
    b_ots = build_battle_from_scenario(presets[0])
    an_ots = advisor.analyze_battle(b_ots, lookahead_depth=2, risk_mode="protect_lead", ots_mode=True)
    assert an_ots["phase"] == "battle"
    assert an_ots["risk_regime"] == "Protect Lead"
    gt = an_ots["game_theory"]
    assert gt is not None
    assert gt["lookahead_depth"] == 2
    assert pytest.approx(sum(gt["row_nash_probs"]), abs=1e-3) == 1.0
    assert pytest.approx(sum(gt["col_nash_probs"]), abs=1e-3) == 1.0
    assert len(gt["pv_lines"]) >= 1
    assert any("T+2:" in step for step in gt["pv_lines"][0]["steps_zh"])

    # Test CTS preset (hidden opponent items/tera/unrevealed back)
    b_cts = build_battle_from_scenario(presets[3])
    an_cts = advisor.analyze_battle(b_cts, lookahead_depth=2, ots_mode=False)
    assert an_cts["is_ots_mode"] is False
    assert an_cts["game_theory"] is not None


def test_api_level1_scenario_level2_split_feed_and_level3_meta():
    if not (DEFAULT_SHOWDOWN_DIR / "pokemon-showdown").exists():
        pytest.skip("Local pokemon-showdown not installed")

    app = create_app(showdown_port=8019, auto_start_showdown=True, device="cpu")
    with TestClient(app) as client:
        # Level 1: Scenario Presets + Instant Multi-Step Analysis
        p_res = client.get("/api/scenario/presets")
        assert p_res.status_code == 200
        preset0 = p_res.json()["presets"][0]
        sc_res = client.post(
            "/api/scenario/analyze",
            json={**preset0, "lookahead_depth": 2, "risk_mode": "auto"},
        )
        assert sc_res.status_code == 200
        sc_an = sc_res.json()["analysis"]
        assert sc_an["game_theory"]["lookahead_depth"] == 2
        assert len(sc_an["game_theory"]["pv_lines"]) >= 1

        # Level 2: Interactive Battle with OTS/Depth/Risk settings + Split P1/P2 Turn Feed
        st_res = client.post(
            "/api/sim/start",
            json={
                "p1_team_id": "miraidon_offense",
                "p2_team_id": "calyrex_shadow_balance",
                "battle_format": "gen9vgc2025regi",
                "p2_agent_kind": "heuristic",
                "ots_mode": True,
                "lookahead_depth": 2,
                "risk_mode": "auto",
            },
        )
        assert st_res.status_code == 200
        sid = st_res.json()["session_id"]

        # Step through teampreview leads, back, and Turn 1 using Nash Max-Min recommendation
        state = st_res.json()
        for _ in range(3):
            if state["analysis"]["finished"]:
                break
            act_res = client.post(f"/api/sim/{sid}/act", json={"use_recommended": "nash_minimax"})
            assert act_res.status_code == 200
            state = act_res.json()

        feed = state["turn_feed"]
        assert len(feed) >= 3
        battle_turn_entry = next((f for f in feed if f["phase"] == "battle"), feed[-1])
        assert "my_slot0_zh" in battle_turn_entry
        assert "opp_slot0_zh" in battle_turn_entry
        assert "opp_strategy_zh" in battle_turn_entry
        assert "my_events_zh" in battle_turn_entry
        assert "opp_events_zh" in battle_turn_entry

        # Live settings update mid-battle
        upd_res = client.post(
            f"/api/sim/{sid}/settings",
            json={"lookahead_depth": 3, "risk_mode": "comeback"},
        )
        assert upd_res.status_code == 200
        assert upd_res.json()["settings"]["lookahead_depth"] == 3
        client.delete(f"/api/sim/{sid}")

        # Level 3: Format / Rule Environment Meta Explorer
        meta_res = client.post(
            "/api/meta/explore",
            json={
                "battle_format": "gen9vgc2025regi",
                "team_ids": ["miraidon_offense", "calyrex_shadow_balance"],
                "games_per_pair": 1,
                "agent_kind": "heuristic",
                "ots_mode": True,
                "candidate_team_id": "miraidon_offense",
            },
        )
        assert meta_res.status_code == 200
        mdata = meta_res.json()
        assert len(mdata["winrate_matrix"]) == 2
        assert pytest.approx(sum(mdata["nash_weights"]), abs=1e-3) == 1.0
        assert mdata["candidate_eval"]["team_id"] == "miraidon_offense"
