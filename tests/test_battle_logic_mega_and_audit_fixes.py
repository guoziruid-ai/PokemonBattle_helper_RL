"""Comprehensive regression tests for battle logic fixes:
1. Strict single-Mega-per-side enforcement (scenarios, presets, action masks, game theory, Showdown sim)
2. Exact Mega-X/Y/Z forme, type, ability & stat sync on both P1 and P2 (fixing poke-env corruption)
3. Clean battle termination & final turn capture in ShowdownSimBridge / InteractiveBattleSession
4. Long-battle (>12 turns) full turn_feed retention, rewind, and unbounded turn navigator UI
5. Champions SP speed bounds, accurate crit boost/screen bypass, P1/P2 belief isolation,
   auto speed-order narrowing, exact switch bench indexing, sequential BPTT PPO, and holdout Meta eval.
"""

from __future__ import annotations

import copy
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from poke_env.battle.move import Move
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.side_condition import SideCondition
from poke_env.data import GenData

from vgc_rl.agents.game_theory import (
    MultiStepMinimaxPlanner,
    _SimSlotAction,
    build_sim_state_from_battle,
)
from vgc_rl.agents.heuristics import HeuristicVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.analysis.outcome_projector import VGCOutcomeProjector
from vgc_rl.analysis.recorder import snapshot_battle
from vgc_rl.config import ModelConfig, PROJECT_ROOT
from vgc_rl.env.action_space import (
    ACTION_DIM,
    compute_joint_mask_table,
    is_mega_action,
    is_switch_action,
    is_tera_action,
)
from vgc_rl.env.belief import VGCBeliefTracker
from vgc_rl.env.observation import OBS_DIM, VGCStateEncoder
from vgc_rl.live.advisor import LiveBattleAdvisor
from vgc_rl.live.interactive_session import InteractiveBattleSession
from vgc_rl.live.scenario import build_battle_from_scenario, list_scenario_presets
from vgc_rl.live.sim_bridge import ShowdownSimBridge
from vgc_rl.live.team_builder import TeamBuilderService
from vgc_rl.meta.nash import evaluate_candidate_holdout, wilson_interval
from vgc_rl.server import make_server_configuration
from vgc_rl.vgc_mechanics import (
    estimate_vgc_damage_distribution,
    get_speed_ev_bounds,
    has_team_mega_evolved,
    is_mega_species,
)
from vgc_rl.web.app import create_app

STATIC_DIR = PROJECT_ROOT / "src" / "vgc_rl" / "web" / "static"


def test_single_mega_enforced_across_presets_scenarios_and_action_masks():
    # 1. Every built-in scenario preset must obey <= 1 Mega per side and build cleanly
    presets = list_scenario_presets()
    for p in presets:
        p1_megas = [m["species"] for m in p["my_team"] if is_mega_species(m.get("species"))]
        p2_megas = [m["species"] for m in p["opp_team"] if is_mega_species(m.get("species"))]
        assert len(p1_megas) <= 1, f"Preset {p['preset_id']} violates P1 single-Mega: {p1_megas}"
        assert len(p2_megas) <= 1, f"Preset {p['preset_id']} violates P2 single-Mega: {p2_megas}"
        battle = build_battle_from_scenario(p)
        if p1_megas:
            assert battle.used_mega_evolve is True
            mt = compute_joint_mask_table(battle)
            assert not any(is_mega_action(a0) or is_mega_action(a1) for a0, a1 in mt.valid_pairs)
        if p2_megas:
            assert battle.opponent_used_mega_evolve is True

    # 2. Reject scenario with 2 Mega-Evolved Pokemon on P1 or 2 on P2
    champ_preset = next(p for p in presets if p["preset_id"] == "champions_md_mega_dragon_clash")
    bad_p1 = copy.deepcopy(champ_preset)
    bad_p1["my_team"][1]["species"] = "Raichu-Mega-X"
    with pytest.raises(ValueError, match="Mega|超级进化"):
        build_battle_from_scenario(bad_p1)

    bad_p2 = copy.deepcopy(champ_preset)
    bad_p2["opp_team"][2]["species"] = "Baxcalibur-Mega"
    with pytest.raises(ValueError, match="Mega|超级进化"):
        build_battle_from_scenario(bad_p2)

    # 3. Even if can_mega_evolve is forcibly polluted on a battle where Mega was used,
    #    compute_joint_mask_table MUST mask out all Mega actions (27..46) and all Tera actions in Champions!
    battle = build_battle_from_scenario(champ_preset)
    battle._can_mega_evolve = [True, True]
    battle._can_tera = [True, True]
    mt = compute_joint_mask_table(battle)
    assert all(not is_mega_action(a0) and not is_mega_action(a1) for a0, a1 in mt.valid_pairs)
    assert all(not is_tera_action(a0) and not is_tera_action(a1) for a0, a1 in mt.valid_pairs)

    # 4. API endpoint rejects multi-Mega scenario cleanly with HTTP 400
    app = create_app(auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        res = client.post("/api/scenario/analyze", json=bad_p1)
        assert res.status_code == 400

    # 5. BoardSnapshot exposes Champions Mega gimmick status cleanly
    snap = snapshot_battle(battle, ots_mode=True)
    assert snap.gimmick_mode == "mega"
    assert snap.my_used_mega is True
    assert snap.opp_used_mega is True
    assert snap.my_active[0] is not None and snap.my_active[0].is_mega is True
    assert snap.my_active[1] is not None and snap.my_active[1].is_mega is False


def test_sim_bridge_exact_mega_z_sync_single_mega_and_clean_termination():
    svc = TeamBuilderService()
    t1 = svc.get_team_entry("champions_md_dragonite_garchompz")
    t2 = svc.get_team_entry("champions_md_baxcalibur_heatran")
    h1 = HeuristicVGCPlayer(seed=11, start_listening=False)
    h2 = HeuristicVGCPlayer(seed=29, start_listening=False)

    br = ShowdownSimBridge(
        battle_format="gen9championsvgc2026regmd",
        p1_team=t1,
        p2_team=t2,
        ots_mode=True,
    )
    try:
        # Lead Garchomp (slot 2) + Dragonite (slot 1) vs Baxcalibur (slot 1) + Ninetales-A (slot 2)
        br.step(np.array([2, 1]), np.array([1, 2]))
        br.step(np.array([3, 4]), np.array([3, 4]))

        # Trigger Garchomp-Mega-Z on P1 and Baxcalibur-Mega on P2 on Turn 1
        mt1 = compute_joint_mask_table(br.battle1)
        mt2 = compute_joint_mask_table(br.battle2)
        a1 = next(p for p in mt1.valid_pairs if is_mega_action(p[0]))
        a2 = next(p for p in mt2.valid_pairs if is_mega_action(p[0]))
        br.step(np.array(a1), np.array(a2))

        g1 = br.battle1.team["p1: Garchomp"]
        g2 = br.battle2.opponent_team["p1: Garchomp"]
        bx1 = br.battle1.opponent_team["p2: Baxcalibur"]

        # Exact Mega-Z forme preserved on BOTH sides (no poke-env corruption into Garchomp-Mega!)
        assert g1.species == "garchompmegaz"
        assert g2.species == "garchompmegaz"
        assert g2.ability == "levitate"
        assert g2.base_stats["spe"] == 151
        assert bx1.species == "baxcaliburmega"
        assert bx1.base_stats["atk"] == 175
        assert br.battle1.used_mega_evolve is True
        assert br.battle1.opponent_used_mega_evolve is True

        # Play to completion and verify single-Mega invariant + clean termination
        for _ in range(50):
            if br._ended:
                break
            p1_a = h1.select_action(br.battle1) if br.is_p1_to_move() else None
            p2_a = h2.select_action(br.battle2) if br.is_p2_to_move() else None
            if p1_a is not None:
                # Must NEVER offer a 2nd Mega option once used!
                mt_now = compute_joint_mask_table(br.battle1)
                assert all(not is_mega_action(x) and not is_mega_action(y) for x, y in mt_now.valid_pairs)
            br.step(p1_a, p2_a)

        assert br._ended is True
        assert br.battle1.finished is True
        assert br.battle2.finished is True
        assert br.battle1.won is not None
        assert br.battle2.won is not None
        assert br.battle1.won != br.battle2.won

        p1_megas = [r for r in br.battle1._replay_data if len(r) >= 3 and r[1] == "-mega" and r[2].startswith("p1")]
        p2_megas = [r for r in br.battle1._replay_data if len(r) >= 3 and r[1] == "-mega" and r[2].startswith("p2")]
        assert len(p1_megas) == 1
        assert len(p2_megas) == 1
    finally:
        br.close()


def test_long_battle_beyond_10_turns_no_truncation_and_clean_finish():
    """Verify battles exceeding 10 turns (e.g. 6v6 Doubles / long VGC) retain ALL steps in turn_feed & finish cleanly."""
    svc = TeamBuilderService()
    t1 = svc.get_team_entry("champions_md_dragonite_garchompz")
    t2 = svc.get_team_entry("champions_md_baxcalibur_heatran")
    advisor = LiveBattleAdvisor(checkpoint_path=None, device="cpu")
    sess = InteractiveBattleSession(
        session_id="test_long_15t",
        server_configuration=make_server_configuration(port=8000),
        advisor=advisor,
        p1_team=t1,
        p2_team=t2,
        battle_format="gen9championsdoublesou",
        p2_agent_kind="random",
        ots_mode=True,
        lookahead_depth=1,
    )
    try:
        # Complete Team Preview (2 steps -> 6v6 Doubles OU brings all 6 mons!)
        for _ in range(2):
            st = sess.get_state()
            legal = st["analysis"]["legal_actions"]
            a0 = legal["slot0"][0]["action"]
            a1 = legal["slot1_given_0"][str(a0)][0]["action"]
            sess.step_human_action(a0, a1)

        # Play switches/protects for early turns to guarantee >12 turns/steps, then finish with heuristic
        heur = HeuristicVGCPlayer(seed=5, start_listening=False)
        for step_i in range(60):
            st = sess.get_state()
            if st["analysis"]["finished"]:
                break
            b1 = sess.bridge.battle1
            mt = compute_joint_mask_table(b1)
            if step_i < 10 and not any(b1.force_switch):
                # Pick double-switch or switch+protect (never self-attack!) to stretch battle >12 steps
                sw_pair = next((p for p in mt.valid_pairs if is_switch_action(p[0]) and is_switch_action(p[1])), None)
                if sw_pair is None:
                    sw_pair = next((p for p in mt.valid_pairs if is_switch_action(p[0]) or is_switch_action(p[1])), mt.valid_pairs[0])
                chosen = sw_pair
            else:
                h_act = heur.select_action(b1)
                chosen = (int(h_act[0]), int(h_act[1]))
            sess.step_human_action(chosen[0], chosen[1])

        final_st = sess.get_state()
        feed = final_st["turn_feed"]
        assert len(feed) >= 14, f"Expected >= 14 steps in long 6v6 battle, got {len(feed)}"
        assert final_st["turn_feed_max_turn"] >= 11, f"Expected max turn >= 11, got {final_st['turn_feed_max_turn']}"
        assert final_st["turn_feed_total_steps"] == len(feed)
        assert final_st["decisions_recorded"] == len(feed)
        assert final_st["analysis"]["finished"] is True
        assert final_st["analysis"]["won"] is not None

        # Verify step numbering is contiguous from Step #1 to Step #N with zero truncation
        assert [f["step"] for f in feed] == list(range(1, len(feed) + 1))

        # Rewind to step 12 (beyond turn 10!) cleanly
        rw_st = sess.rewind_to_step(11, reseed_rng=True)
        assert len(rw_st["turn_feed"]) == 11
        assert rw_st["analysis"]["finished"] is False
    finally:
        sess.close()

    # Verify long-battle UI controls, CSS, and JS syntax
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    for elem_id in ("sim-turn-nav", "sim-feed-count-badge", "btn-feed-order", "btn-feed-unbounded", "sim-feed-filter", "sc-my-mega-used", "sc-opp-mega-used"):
        assert f'id="{elem_id}"' in html
    assert ".turn-feed-scroll.unbounded" in css
    assert ".turn-nav-pill" in css
    for js_file in ("app.js", "i18n_ui.js"):
        proc = subprocess.run(["node", "--check", str(STATIC_DIR / js_file)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Syntax error in {js_file}: {proc.stderr}"


def test_champions_sp_speed_bounds_crit_bypass_belief_isolation_and_switch_index():
    presets_list = list_scenario_presets()
    presets = {p["preset_id"]: p for p in presets_list}
    b_champ = build_battle_from_scenario(presets["champions_md_mega_dragon_clash"])
    main_preset = next(p for p in presets_list if "champions" not in str(p.get("battle_format", "")).lower())
    b_main = build_battle_from_scenario(main_preset)

    # 1. Champions SP speed bounds vs Mainline EV speed bounds on Base 100 Spe
    base100 = Pokemon(gen=9, species="charizard")
    c_min, _, c_max = get_speed_ev_bounds(base100, b_champ, is_own=False)
    m_min, _, m_max = get_speed_ev_bounds(base100, b_main, is_own=False)
    assert int(round(c_min)) == 108  # floor((100 + 0 + 20) * 0.9)
    assert int(round(c_max)) == 167  # floor((100 + 32 + 20) * 1.1)
    assert int(round(m_min)) == 94   # floor((105) * 0.9)
    assert int(round(m_max)) == 167

    # 2. Critical hit accurately ignores Reflect & attacker -1 Atk
    tc = GenData.from_gen(9).type_chart
    atk = b_main.active_pokemon[0]
    dfn = b_main.opponent_active_pokemon[0]
    assert atk is not None and dfn is not None
    atk._boosts["atk"] = -2
    b_main._opponent_side_conditions[SideCondition.REFLECT] = 1
    dist = estimate_vgc_damage_distribution(atk, dfn, Move("ironhead", gen=9), b_main, tc, attacker_is_own=True)
    # Because crit ignores -2 Atk (2x higher) AND Reflect (1.5x higher) AND adds 1.5x crit => crit_mean >> 1.5 * mean
    assert dist["crit_mean"] > dist["mean"] * 2.2

    # 3. Belief tracker isolates P1 & P2 sharing same battle_tag, honors _scenario_timers, and narrows speed
    tracker = VGCBeliefTracker()
    b_copy = copy.deepcopy(b_champ)
    b_copy._player_role = "p2"
    snap_p1 = tracker.infer(b_champ, ots_mode=True)
    snap_p2 = tracker.infer(b_copy, ots_mode=True)
    assert snap_p1.field_timers["terrain_rem"] == pytest.approx(0.8, abs=1e-4)  # 4/5 from preset
    assert f"{b_champ.battle_tag}::p1" in tracker._states
    assert f"{b_copy.battle_tag}::p2" in tracker._states

    # Auto speed-order inference from protocol: opponent Garchomp-Mega-Z moved BEFORE P1 Dragonite-Mega
    g_key = "garchomp"
    lo_before = snap_p1.opp_beliefs[g_key].min_eff_speed
    tracker.observe_turn_protocol(
        b_champ,
        [
            ["", "move", "p2a: Garchomp-Mega-Z", "Draco Meteor", "p1a: Dragonite-Mega"],
            ["", "move", "p1a: Dragonite-Mega", "Draco Meteor", "p2a: Garchomp-Mega-Z"],
        ],
    )
    snap_after = tracker.infer(b_champ, ots_mode=True)
    assert snap_after.opp_beliefs[g_key].min_eff_speed >= lo_before

    # 4. Observation encoder encodes Champions Mega state while keeping OBS_DIM == 1224
    enc = VGCStateEncoder(gen=9)
    obs, _ = enc.encode_with_belief(b_champ, ots_mode=True)
    assert obs.shape == (OBS_DIM,)
    assert obs[9] == 1.0  # my_used_mega
    assert obs[10] == 1.0  # opp_used_mega

    # 5. Outcome projector resolves exact 2nd bench switch index (not hardcoded 0!)
    proj = VGCOutcomeProjector(gen=9)
    bench_mons = list(b_champ.team.values())[2:4]
    idx0 = proj._resolve_bench_index(b_champ, bench_mons[0], is_own=True)
    idx1 = proj._resolve_bench_index(b_champ, bench_mons[1], is_own=True)
    assert idx0 == 0 and idx1 == 1

    # 6. MultiStepMinimaxPlanner enforces single Mega Evolution per side across plies
    b_unmega = copy.deepcopy(presets["champions_md_mega_dragon_clash"])
    b_unmega["my_used_mega"] = False
    b_unmega["my_team"][0]["species"] = "Dragonite"
    b_unmega["my_team"][0]["item"] = "Dragoninite"
    b_u = build_battle_from_scenario(b_unmega)
    st0 = build_sim_state_from_battle(b_u)
    assert st0.my_used_mega is False
    planner = MultiStepMinimaxPlanner(gen=9)
    nxt = planner._step_state(
        st0,
        (
            _SimSlotAction(kind="move", move=Move("dracometeor", gen=9), target_slot=0, mega=True),
            _SimSlotAction(kind="move", move=Move("protect", gen=9), mega=True),
        ),
        (_SimSlotAction(kind="pass"), _SimSlotAction(kind="pass")),
    )
    assert nxt.my_used_mega is True
    assert nxt.my_active[0] is not None and nxt.my_active[0].species == "dragonitemega"
    assert nxt.my_active[1] is not None and nxt.my_active[1].is_mega is False


def test_recurrent_ppo_sequential_bptt_and_meta_holdout_wilson():
    # 1. Sequential Truncated-BPTT episode evaluation propagates gradients cleanly through belief_gru
    policy = VGCAutoregressivePolicy(ModelConfig(d_model=64, n_heads=4, n_layers=1, ff_dim=128))
    t_len = 6
    obs_seq = torch.randn(t_len, OBS_DIM)
    a0_seq = torch.tensor([1, 3, 7, 12, 7, 8], dtype=torch.long)
    a1_seq = torch.tensor([2, 4, 10, 15, 9, 11], dtype=torch.long)
    mask0 = torch.ones(t_len, ACTION_DIM)
    mask1 = torch.ones(t_len, ACTION_DIM)

    logp, ent, quant, val, opp_logits = policy.evaluate_episode_sequence(obs_seq, a0_seq, a1_seq, mask0, mask1)
    assert logp.shape == (t_len,)
    assert quant.shape == (t_len, policy.config.num_quantiles)
    assert opp_logits.shape == (t_len, 6)
    loss = -logp.mean() + 0.5 * val.pow(2).mean() + 0.1 * opp_logits.pow(2).mean() - 0.01 * ent.mean()
    loss.backward()
    assert policy.belief_gru.weight_hh.grad is not None
    assert torch.isfinite(policy.belief_gru.weight_hh.grad).all()
    assert float(policy.belief_gru.weight_hh.grad.abs().sum().item()) > 0.0

    # 2. Wilson 95% confidence interval sanity checks
    lo, hi = wilson_interval(5, 10)
    assert 0.20 < lo < 0.50 < hi < 0.80
    lo0, hi0 = wilson_interval(0, 0)
    assert lo0 == 0.0 and hi0 == 1.0

    # 3. Holdout candidate evaluation is non-circular:
    #    Team A, B, C form RPS (1/3 each), Team D beats all three with 70% winrate.
    #    Including D inside Nash gives D weight 1.0 -> D vs Nash = 0.50 (circular!).
    #    Holdout evaluation evaluates D against Nash(A, B, C) -> exact 0.70 (meta-breaker!).
    mat = np.array(
        [
            [0.5, 0.8, 0.2, 0.3],
            [0.2, 0.5, 0.8, 0.3],
            [0.8, 0.2, 0.5, 0.3],
            [0.7, 0.7, 0.7, 0.5],
        ],
        dtype=np.float64,
    )
    ce = evaluate_candidate_holdout(3, ["A", "B", "C", "D"], mat)
    assert ce.expected_winrate_vs_nash == pytest.approx(0.70, abs=1e-4)
    assert ce.is_meta_breaker is True
