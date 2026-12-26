"""Verification tests for Exact Showdown RNG Roll Capture, L2 Turn Rollback, and Turn Feed UI."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from vgc_rl.agents.heuristics import HeuristicVGCPlayer
from vgc_rl.config import PROJECT_ROOT
from vgc_rl.env.action_space import compute_joint_mask_table
from vgc_rl.live.sim_bridge import ShowdownSimBridge
from vgc_rl.teams import TeamPool
from vgc_rl.web.app import create_app

STATIC_DIR = PROJECT_ROOT / "src" / "vgc_rl" / "web" / "static"


def test_sim_bridge_exact_rng_rolls_and_post_rewind_instrumentation():
    """Verify exact 85%-100% damage roll / accuracy / crit capture BEFORE and AFTER rewind."""
    pool = TeamPool.load_default()
    p1 = pool.teams[0]
    p2 = pool.teams[1]
    heur = HeuristicVGCPlayer(seed=42)
    bridge = ShowdownSimBridge(
        p1_team=p1,
        p2_team=p2,
        battle_format="gen9vgc2025regi",
        ots_mode=True,
    )
    try:
        # 2-stage VGC 6-pick-4 Team Preview
        for _ in range(2):
            assert bridge.battle1.teampreview
            a1 = heur.select_action(bridge.battle1)
            a2 = heur.select_action(bridge.battle2) if bridge.is_p2_to_move() else None
            bridge.step(a1, a2)

        assert not bridge.battle1.teampreview
        assert bridge.battle1.turn == 1

        # Save Turn 1 checkpoint before playing Turn 1
        bridge.save_checkpoint("turn1_pre")
        t1_my_hp_before = sum(m.current_hp_fraction for m in bridge.battle1.team.values())
        t1_opp_hp_before = sum(m.current_hp_fraction for m in bridge.battle1.opponent_team.values())

        # Play up to 3 turns until we observe at least one exact damage_roll
        collected_before: list[dict] = []
        for _ in range(3):
            if bridge.battle1.finished:
                break
            a1 = heur.select_action(bridge.battle1) if bridge.is_p1_to_move() else None
            a2 = heur.select_action(bridge.battle2) if bridge.is_p2_to_move() else None
            bridge.step(a1, a2)
            collected_before.extend(bridge.pop_rng_events())
            if any(e.get("kind") == "damage_roll" for e in collected_before):
                break

        dmg_rolls_before = [e for e in collected_before if e.get("kind") == "damage_roll"]
        assert len(dmg_rolls_before) >= 1, f"Expected >=1 exact damage_roll, got {collected_before}"
        for dr in dmg_rolls_before:
            assert 85 <= int(dr["roll_pct"]) <= 100
            assert 1 <= int(dr["roll_slot"]) <= 16
            assert int(dr["roll_slot"]) == int(dr["roll_pct"]) - 84
            assert float(dr["min_pct"]) <= float(dr["damage_pct"]) + 0.5
            assert float(dr["damage_pct"]) <= float(dr["max_pct"]) + 0.5

        # Now REWIND back to Turn 1 pre-decision with fresh PRNG seed
        bridge.restore_checkpoint("turn1_pre", reseed_rng=True)
        assert bridge.battle1.turn == 1
        assert not bridge.battle1.teampreview
        restored_my_hp = sum(m.current_hp_fraction for m in bridge.battle1.team.values())
        restored_opp_hp = sum(m.current_hp_fraction for m in bridge.battle1.opponent_team.values())
        assert abs(restored_my_hp - t1_my_hp_before) < 1e-4
        assert abs(restored_opp_hp - t1_opp_hp_before) < 1e-4

        # Execute Turn 1 again after restore and verify PRNG instrumentation STILL captures exact rolls!
        collected_after: list[dict] = []
        for _ in range(3):
            if bridge.battle1.finished:
                break
            a1 = heur.select_action(bridge.battle1) if bridge.is_p1_to_move() else None
            a2 = heur.select_action(bridge.battle2) if bridge.is_p2_to_move() else None
            bridge.step(a1, a2)
            collected_after.extend(bridge.pop_rng_events())
            if any(e.get("kind") == "damage_roll" for e in collected_after):
                break

        dmg_rolls_after = [e for e in collected_after if e.get("kind") == "damage_roll"]
        assert len(dmg_rolls_after) >= 1, (
            f"PRNG instrumentation must stay active after Battle.fromJSON restore; got {collected_after}"
        )
        for dr in dmg_rolls_after:
            assert 85 <= int(dr["roll_pct"]) <= 100
            assert 1 <= int(dr["roll_slot"]) <= 16
    finally:
        bridge.close()


def test_api_l2_turn_feed_rng_rewind_and_pdf_export():
    """End-to-end L2 interactive battle via FastAPI: RNG details -> rewind -> alternate line -> PDF/PNG."""
    app = create_app(showdown_port=8021, auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        pool = TeamPool.load_default()
        start_res = client.post(
            "/api/sim/start",
            json={
                "p1_team_id": pool.teams[0].team_id,
                "p2_team_id": pool.teams[1].team_id,
                "battle_format": "gen9vgc2025regi",
                "p2_agent_kind": "heuristic",
                "ots_mode": True,
                "lookahead_depth": 1,
                "risk_mode": "auto",
            },
        )
        assert start_res.status_code == 200, start_res.text
        st = start_res.json()
        sid = st["session_id"]
        assert st["branch_count"] == 1
        assert st["can_undo_last"] is False

        # Step 0 & Step 1: Team Preview (6-pick-4)
        for _ in range(2):
            assert st["analysis"]["phase"] in ("teampreview_leads", "teampreview_back")
            act_res = client.post(f"/api/sim/{sid}/act", json={"use_recommended": "heuristic"})
            assert act_res.status_code == 200, act_res.text
            st = act_res.json()

        assert st["analysis"]["turn"] == 1
        assert st["can_undo_last"] is True
        tp_feed_len = len(st["turn_feed"])
        assert tp_feed_len == 2
        t1_step_index = tp_feed_len  # 0-indexed step_index for Turn 1 decision (== 2)
        t1_hp_snapshot = [m["hp_fraction"] for m in st["analysis"]["board"]["my_active"]]

        # Play Turn 1 and Turn 2
        for _ in range(2):
            if st["analysis"]["finished"]:
                break
            act_res = client.post(f"/api/sim/{sid}/act", json={"use_recommended": "best_ev"})
            assert act_res.status_code == 200, act_res.text
            st = act_res.json()

        assert len(st["turn_feed"]) > tp_feed_len
        battle_turns = [f for f in st["turn_feed"] if f["turn"] >= 1]
        assert len(battle_turns) >= 1
        assert all(f["can_rewind"] is True for f in st["turn_feed"])
        assert any(len(f.get("rng_details") or []) > 0 for f in battle_turns), (
            f"Expected detailed rng_details on battle turns: {battle_turns}"
        )

        # Rewind back to before Turn 1 decision (step_index == t1_step_index)
        rw_res = client.post(
            f"/api/sim/{sid}/rewind",
            json={"step_index": t1_step_index, "reseed_rng": True},
        )
        assert rw_res.status_code == 200, rw_res.text
        st_rw = rw_res.json()
        assert st_rw["branch_count"] == 2
        assert st_rw["last_rewind"]["to_step"] == t1_step_index + 1
        assert st_rw["last_rewind"]["to_turn"] == 1
        assert st_rw["analysis"]["turn"] == 1
        assert len(st_rw["turn_feed"]) == tp_feed_len
        rw_hp_snapshot = [m["hp_fraction"] for m in st_rw["analysis"]["board"]["my_active"]]
        assert rw_hp_snapshot == t1_hp_snapshot

        # Choose a DIFFERENT legal Turn 1 action on Branch #2
        legal = st_rw["analysis"]["legal_actions"]
        s0_opts = legal["slot0"]
        alt_a0 = s0_opts[-1]["action"]
        s1_opts = legal["slot1_given_0"][str(alt_a0)]
        alt_a1 = s1_opts[-1]["action"]
        act2_res = client.post(f"/api/sim/{sid}/act", json={"a0": alt_a0, "a1": alt_a1})
        assert act2_res.status_code == 200, act2_res.text
        st2 = act2_res.json()
        assert len(st2["turn_feed"]) == tp_feed_len + 1
        latest_turn = st2["turn_feed"][-1]
        assert latest_turn["step_index"] == t1_step_index
        assert latest_turn["turn"] == 1
        assert latest_turn["can_rewind"] is True
        assert latest_turn["rng_summary_zh"]
        assert latest_turn["rng_summary_en"]

        # Export PDF/PNG report on the rewound branch and verify downloadable files exist
        exp_res = client.post(f"/api/sim/{sid}/export-report", json={"lang": "zh"})
        assert exp_res.status_code == 200, exp_res.text
        exp = exp_res.json()
        assert exp["num_pages"] >= 1
        pdf_dl = client.get(exp["pdf_url"])
        assert pdf_dl.status_code == 200 and len(pdf_dl.content) > 1000
        png_dl = client.get(exp["overview_png_url"])
        assert png_dl.status_code == 200 and len(png_dl.content) > 1000


def test_turn_feed_layout_css_html_and_i18n_parity():
    """Guard against turn-card overlap CSS regressions, missing rewind/collapse controls, and i18n drift."""
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    i18n_js = (STATIC_DIR / "i18n_ui.js").read_text(encoding="utf-8")

    # 1. CSS non-overlap, grid-2 anti-stretch & collapse/RNG meter rules
    assert re.search(r"\.grid-2\s*\{[^}]*minmax\(0,\s*1\.18fr\)\s+minmax\(0,\s*1fr\)", css, re.S)
    assert re.search(r"\.grid-2\s*>\s*\*\s*\{[^}]*min-width:\s*0", css, re.S)
    assert re.search(r"\.turn-feed-scroll\s*\{[^}]*display:\s*block", css, re.S)
    assert re.search(r"\.turn-card\s*\{[^}]*flex:\s*0\s+0\s+auto", css, re.S)
    assert re.search(r"\.turn-card\s*\{[^}]*overflow:\s*visible", css, re.S)
    assert ".turn-card.collapsed .turn-card-body" in css
    assert ".turn-collapsed-preview" in css
    assert ".turn-toggle-btn" in css
    assert ".turn-rewind-btn" in css
    assert ".rng-roll-track" in css
    assert ".rng-roll-marker" in css

    # 1b. L1 scenario editor puts Opponent (Far/Top) above Own (Near/Bottom), unified with L2
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    sc_idx = app_js.index("function renderScenarioMonsEditor()")
    sc_body = app_js[sc_idx : sc_idx + 9500]
    assert sc_body.index("oppTeam.slice(0, 2)") < sc_body.index("myTeam.slice(0, 2)")
    assert sc_body.index("oppTeam.slice(2, 4)") < sc_body.index("myTeam.slice(2, 4)")

    # 2. HTML controls
    for elem_id in ("sim-branch-badge", "btn-sim-undo-last", "btn-feed-expand-all", "btn-feed-collapse-all"):
        assert f'id="{elem_id}"' in html

    # 3. Full zh <-> en i18n key parity + every HTML data-i18n key exists
    node_code = (
        "const fs = require('fs');"
        "global.window = {};"
        f"eval(fs.readFileSync({json.dumps(str(STATIC_DIR / 'i18n_ui.js'))}, 'utf8'));"
        "const s = global.window.VGCI18n.UI_STRINGS;"
        "console.log(JSON.stringify({zh: Object.keys(s.zh).sort(), en: Object.keys(s.en).sort()}));"
    )
    proc = subprocess.run(["node", "-e", node_code], capture_output=True, text=True, check=True)
    keys = json.loads(proc.stdout)
    zh_set, en_set = set(keys["zh"]), set(keys["en"])
    assert zh_set == en_set, f"Mismatch zh-en={zh_set - en_set}, en-zh={en_set - zh_set}"

    html_keys = set(re.findall(r'data-i18n(?:-placeholder)?="([^"]+)"', html))
    missing = html_keys - zh_set
    assert not missing, f"HTML data-i18n keys missing from i18n_ui.js: {missing}"


def test_no_duplicate_action_order_and_champions_ots_cts_consistency():
    """Verify action_order has zero duplicate lines and OTS/CTS is 100% consistent in Champions & Reg I."""
    app = create_app(showdown_port=8022, auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        # Start Pokémon Champions Reg M-D with OTS explicitly enabled
        start_res = client.post(
            "/api/sim/start",
            json={
                "p1_team_id": "champions_md_dragonite_garchompz",
                "p2_team_id": "champions_md_baxcalibur_heatran",
                "battle_format": "gen9championsvgc2026regmd",
                "p2_agent_kind": "heuristic",
                "ots_mode": True,
                "lookahead_depth": 1,
                "risk_mode": "auto",
            },
        )
        assert start_res.status_code == 200, start_res.text
        st = start_res.json()
        sid = st["session_id"]

        # Complete 2-stage Team Preview
        for _ in range(2):
            act_res = client.post(f"/api/sim/{sid}/act", json={"use_recommended": "heuristic"})
            assert act_res.status_code == 200, act_res.text
            st = act_res.json()

        # 1. Zero duplicate lines in chronological action order!
        tp_entry = st["turn_feed"][-1]
        order_zh = tp_entry.get("action_order_zh") or []
        assert len(order_zh) >= 4, f"Expected lead switches in action_order_zh, got {order_zh}"
        stripped = [re.sub(r"^\d+\.\s*", "", ln) for ln in order_zh]
        for a, b in zip(stripped, stripped[1:]):
            assert a != b, f"Duplicate consecutive action_order entry detected: {order_zh}"

        # 2. OTS mode must be consistently OTS in toolbar settings, board badge, belief, AND reasoning!
        an_ots = st["analysis"]
        assert st["settings"]["ots_mode"] is True
        assert an_ots["is_ots_mode"] is True
        assert an_ots["opp_info_completeness"] >= 0.70
        opp_team_ots = an_ots["board"]["opp_team"]
        assert any(len(m.get("moves") or []) >= 2 for m in opp_team_ots), f"Expected OTS opp moves: {opp_team_ots}"
        step1_zh = (an_ots.get("reasoning") or {}).get("reasoning_steps_zh", [""])[0]
        assert "OTS" in step1_zh and "CTS" not in step1_zh

        # 3. Dynamically toggle to CTS mid-battle -> unrevealed backline MUST be masked & badge MUST flip to CTS!
        cts_res = client.post(f"/api/sim/{sid}/settings", json={"ots_mode": False})
        assert cts_res.status_code == 200, cts_res.text
        st_cts = cts_res.json()
        an_cts = st_cts["analysis"]
        assert st_cts["settings"]["ots_mode"] is False
        assert an_cts["is_ots_mode"] is False
        unrev_opp = [m for m in an_cts["board"]["opp_team"] if not m.get("revealed")]
        assert len(unrev_opp) >= 1
        for m in unrev_opp:
            assert not m.get("moves"), f"Unrevealed CTS mon leaked moves: {m}"
            assert not m.get("item"), f"Unrevealed CTS mon leaked item: {m}"
            assert not m.get("ability"), f"Unrevealed CTS mon leaked ability: {m}"
        step1_cts_zh = (an_cts.get("reasoning") or {}).get("reasoning_steps_zh", [""])[0]
        assert "CTS" in step1_cts_zh

        # 4. Toggle back to OTS mid-battle -> OTS info seamlessly restored!
        ots2_res = client.post(f"/api/sim/{sid}/settings", json={"ots_mode": True})
        assert ots2_res.status_code == 200, ots2_res.text
        st_ots2 = ots2_res.json()
        assert st_ots2["analysis"]["is_ots_mode"] is True
        assert any(len(m.get("moves") or []) >= 2 for m in st_ots2["analysis"]["board"]["opp_team"])


def test_showdown_prng_true_cryptographic_randomness():
    """Verify Showdown battles use fresh 128-bit Sodium ChaCha20 seeds and non-deterministic RNG rolls."""
    pool = TeamPool.load_default()
    heur = HeuristicVGCPlayer()
    bridge = ShowdownSimBridge(
        p1_team=pool.teams[0],
        p2_team=pool.teams[1],
        battle_format="gen9vgc2025regi",
        ots_mode=True,
    )
    try:
        assert bridge.prng_seed.startswith("sodium,")
        for _ in range(2):
            bridge.step(heur.select_action(bridge.battle1), heur.select_action(bridge.battle2))
        bridge.save_checkpoint("rng_audit_t1")

        seeds: set[str] = set()
        rolls: list[int] = []
        for _ in range(16):
            bridge.restore_checkpoint("rng_audit_t1", reseed_rng=True)
            assert bridge.prng_seed.startswith("sodium,")
            seeds.add(bridge.prng_seed)
            for _t in range(2):
                if bridge.battle1.finished:
                    break
                a1 = heur.select_action(bridge.battle1) if bridge.is_p1_to_move() else None
                a2 = heur.select_action(bridge.battle2) if bridge.is_p2_to_move() else None
                bridge.step(a1, a2)
            for ev in bridge.pop_rng_events():
                if ev.get("kind") == "damage_roll":
                    rolls.append(int(ev["roll_pct"]))

        assert len(seeds) == 16, f"Expected 16 unique cryptographic PRNG seeds, got {len(seeds)}"
        assert len(rolls) >= 16, f"Expected >=16 damage rolls across 16 rewinds, got {len(rolls)}"
        assert len(set(rolls)) >= 6, f"Damage rolls look stuck/non-random: {rolls}"
        assert all(85 <= r <= 100 for r in rolls)
    finally:
        bridge.close()
