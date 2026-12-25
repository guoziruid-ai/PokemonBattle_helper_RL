"""End-to-end integration tests for the VGC Live Analyzer, Custom Team Builder, and Interactive Simulator."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fastapi.testclient import TestClient

from vgc_rl.config import DEFAULT_SHOWDOWN_DIR, PROJECT_ROOT
from vgc_rl.teams import TeamPool
from vgc_rl.web.app import create_app


def test_workbench_catalog_team_builder_and_live_protocol_ingest():
    app = create_app(showdown_port=8019, auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        # 1. Static UI & Userscript served cleanly
        assert client.get("/").status_code == 200
        js_resp = client.get("/tools/showdown_live_advisor.user.js")
        assert js_resp.status_code == 200 and "window.app.receive" in js_resp.text

        # 2. Bilingual catalog search (Chinese & English)
        sp_res = client.get("/api/catalog/species?q=密勒顿").json()
        assert any(it["en"] == "Miraidon" for it in sp_res["items"])
        mv_res = client.get("/api/catalog/moves?q=闪电猛冲").json()
        assert any(it["en"] == "Electro Drift" for it in mv_res["items"])

        # 3. Species details & exact Lv.50 stats calculation (Timid 252 Spe Miraidon == 205)
        det = client.get("/api/species/密勒顿").json()
        assert det["found"] is True and det["en"] == "Miraidon"
        stats_res = client.post(
            "/api/stats/lv50",
            json={
                "species": "密勒顿",
                "evs": {"hp": 4, "spa": 252, "spe": 252},
                "ivs": {"hp": 31, "atk": 0, "def": 31, "spa": 31, "spd": 31, "spe": 31},
                "nature": "Timid",
                "level": 50,
            },
        ).json()
        assert stats_res["stats"]["spe"] == 205
        assert stats_res["stats"]["spa"] == 187

        # 4. Team parse -> export -> official Showdown validate -> save -> delete
        sample_paste = TeamPool.load_default()["miraidon_offense"].paste
        parsed = client.post("/api/teams/parse", json={"paste": sample_paste}).json()
        assert len(parsed["slots"]) == 6
        assert parsed["slots"][0]["species_zh"] == "密勒顿"

        exported = client.post("/api/teams/export", json={"slots": parsed["slots"]}).json()
        assert "Miraidon @ Choice Specs" in exported["paste"]

        if (DEFAULT_SHOWDOWN_DIR / "pokemon-showdown").exists():
            val = client.post(
                "/api/teams/validate",
                json={"slots": parsed["slots"], "battle_format": "gen9vgc2025regi"},
            ).json()
            assert val["valid"] is True, f"Validation failed: {val['errors']}"

        saved = client.post(
            "/api/teams/save",
            json={"name_zh": "测试自定义密勒顿", "name_en": "Test Custom Miraidon", "slots": parsed["slots"]},
        ).json()["team"]
        tid = saved["team_id"]
        try:
            all_teams = client.get("/api/teams").json()["teams"]
            assert any(t["team_id"] == tid for t in all_teams)
        finally:
            del_r = client.delete(f"/api/teams/{tid}").json()
            assert del_r["deleted"] is True

        # 5. Live PlayShowdown protocol stream ingestion & real-time analysis
        live_req = {
            "active": [
                {
                    "moves": [
                        {"move": "Electro Drift", "id": "electrodrift", "pp": 8, "maxpp": 8, "target": "normal", "disabled": False},
                        {"move": "Dazzling Gleam", "id": "dazzlinggleam", "pp": 16, "maxpp": 16, "target": "allAdjacentFoes", "disabled": False},
                    ],
                    "canTerastallize": "Fairy",
                },
                {
                    "moves": [
                        {"move": "Tailwind", "id": "tailwind", "pp": 24, "maxpp": 24, "target": "allySide", "disabled": False},
                        {"move": "Moonblast", "id": "moonblast", "pp": 24, "maxpp": 24, "target": "normal", "disabled": False},
                    ],
                    "canTerastallize": "Dark",
                },
            ],
            "side": {
                "name": "Player",
                "id": "p1",
                "pokemon": [
                    {"ident": "p1: Miraidon", "details": "Miraidon, L50", "condition": "176/176", "active": True, "stats": {"atk": 94, "def": 120, "spa": 187, "spd": 135, "spe": 205}, "moves": ["electrodrift", "dazzlinggleam"], "baseAbility": "hadronengine", "item": "choicespecs", "teraType": "Fairy"},
                    {"ident": "p1: Whimsicott", "details": "Whimsicott, L50, M", "condition": "167/167", "active": True, "stats": {"atk": 64, "def": 106, "spa": 97, "spd": 95, "spe": 184}, "moves": ["tailwind", "moonblast"], "baseAbility": "prankster", "item": "covertcloak", "teraType": "Dark"},
                ],
            },
        }
        chunk = "\n".join(
            [
                "|player|p1|Player|1|",
                "|player|p2|Opponent|2|",
                "|gametype|doubles",
                "|gen|9",
                "|tier|[Gen 9] VGC 2025 Reg I",
                "|poke|p1|Miraidon, L50|",
                "|poke|p1|Whimsicott, L50, M|",
                "|poke|p2|Tornadus, L50, M|",
                "|poke|p2|Incineroar, L50, M|",
                "|showteam|p2|Tornadus||CovertCloak|Prankster|BleakwindStorm,Tailwind,RainDance,Protect|||M|||50|,,,,,Dark]Incineroar||SafetyGoggles|Intimidate|FakeOut,FlareBlitz,KnockOff,PartingShot|||M|||50|,,,,,Ghost",
                "|start",
                "|switch|p1a: Miraidon|Miraidon, L50|176/176",
                "|switch|p1b: Whimsicott|Whimsicott, L50, M|167/167",
                "|switch|p2a: Tornadus|Tornadus, L50, M|100/100",
                "|switch|p2b: Incineroar|Incineroar, L50, M|100/100",
                "|-fieldstart|move: Electric Terrain|[from] ability: Hadron Engine|[of] p1a: Miraidon",
                "|turn|1",
                f"|request|{json.dumps(live_req)}",
            ]
        )
        live_res = client.post(
            "/api/live/ingest",
            json={"room_id": "battle-gen9vgc2025regi-testlive", "username": "Player", "raw_chunk": chunk, "reset": True},
        )
        assert live_res.status_code == 200
        an = live_res.json()
        assert an["turn"] == 1 and an["phase"] == "battle"
        assert an["board"]["my_active"][0]["species_zh"] == "密勒顿"
        assert an["board"]["my_active"][0]["tera_type_zh"] == "妖精"
        assert len(an["recommendations"]) >= 2
        assert len(an["opp_responses"]) >= 1
        assert len(an["legal_actions"]["slot0"]) >= 2


def test_interactive_simulated_battle_and_report_export():
    if not (DEFAULT_SHOWDOWN_DIR / "pokemon-showdown").exists():
        return

    app = create_app(showdown_port=8011, auto_start_showdown=True, device="cpu")
    exported_report_dir: Path | None = None
    with TestClient(app) as client:
        st = client.get("/api/status").json()
        assert st["showdown_online"] is True

        # Start an interactive simulation with custom paste as P1 vs built-in P2
        p1_paste = TeamPool.load_default()["miraidon_offense"].paste
        start_r = client.post(
            "/api/sim/start",
            json={
                "p1_paste": p1_paste,
                "p1_name": "手动测试密勒顿",
                "p2_team_id": "calyrex_shadow_balance",
                "battle_format": "gen9vgc2025regi",
                "p2_agent_kind": "heuristic",
            },
        )
        assert start_r.status_code == 200, start_r.text
        sim = start_r.json()
        sid = sim["session_id"]
        assert sim["analysis"]["phase"] == "teampreview_leads"

        # Step 1: Teampreview Leads via explicit manual selection
        slot0_opts = sim["analysis"]["legal_actions"]["slot0"]
        a0 = slot0_opts[0]["action"]
        a1 = sim["analysis"]["legal_actions"]["slot1_given_0"][str(a0)][0]["action"]
        sim2 = client.post(f"/api/sim/{sid}/act", json={"a0": a0, "a1": a1}).json()
        assert sim2["analysis"]["phase"] == "teampreview_back"

        # Step 2: Teampreview Back via AI Best-EV Copilot button
        sim3 = client.post(f"/api/sim/{sid}/act", json={"use_recommended": "best_ev"}).json()
        assert sim3["analysis"]["phase"] == "battle" and sim3["analysis"]["turn"] == 1

        # Step 3: Turn 1 battle move via AI Copilot
        sim4 = client.post(f"/api/sim/{sid}/act", json={"use_recommended": "best_ev"}).json()
        assert sim4["decisions_recorded"] == 3

        # Step 4: Export PDF + PNG + JSON report directly from interactive session
        rep = client.post(f"/api/sim/{sid}/export-report", json={"lang": "bilingual"}).json()
        exported_report_dir = PROJECT_ROOT / "outputs" / "reports" / rep["report_id"]
        assert client.get(rep["pdf_url"]).status_code == 200
        assert client.get(rep["overview_png_url"]).status_code == 200
        assert client.get(rep["json_url"]).status_code == 200

        # Cleanup session and temp test report
        assert client.delete(f"/api/sim/{sid}").json()["closed"] is True

    if exported_report_dir and exported_report_dir.exists():
        shutil.rmtree(exported_report_dir, ignore_errors=True)
