"""End-to-end verification tests for:
1. Showdown-only Pokédex sprites (pixel_sprites.js deleted, no offline pixel art).
2. Team Builder Pokémon swapping & fuzzy bilingual species/learnset resolution.
3. Deep L1 Scenario Sandbox (active + bench HP/fainted/status/boosts/FakeOut/Protect/timers + PDF export).
4. Detailed 4-stage reasoning, real Showdown protocol execution order, RNG event extraction & v1.3 PDF/PNG reports.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi.testclient import TestClient
from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.status import Status

from vgc_rl.analysis.protocol_trace import extract_turn_execution_and_rng
from vgc_rl.analysis.schema import ActualTurnOutcome, BattleAnalysisDocument
from vgc_rl.analysis.visualizer import export_battle_report
from vgc_rl.config import PROJECT_ROOT
from vgc_rl.live.scenario import build_battle_from_scenario
from vgc_rl.live.team_builder import TeamBuilderService
from vgc_rl.web.app import create_app


def test_showdown_only_sprites_and_no_offline_pixel_art():
    static_dir = PROJECT_ROOT / "src" / "vgc_rl" / "web" / "static"
    assert not (static_dir / "pixel_sprites.js").exists(), "Offline pixel_sprites.js must be deleted"
    sd_js = static_dir / "showdown_sprites.js"
    assert sd_js.exists()
    content = sd_js.read_text(encoding="utf-8")
    assert "play.pokemonshowdown.com/sprites/dex/" in content
    assert "ICONIC_SPRITES" not in content
    assert "renderPixelSvg" not in content
    assert "buildProceduralGrid" not in content

    app = create_app(showdown_port=8028, auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        html = client.get("/").text
        assert "showdown_sprites.js" in html
        assert "pixel_sprites.js" not in html
        assert "global-sprite-mode" not in html
        assert "species-picker-modal" in html


def test_team_builder_species_replacement_and_learnset_autofill():
    svc = TeamBuilderService()

    # Exact English, exact Chinese, and bilingual fuzzy lookup
    det_en = svc.get_species_details("Incineroar")
    assert det_en["found"] is True
    assert det_en["en"] == "Incineroar"
    assert det_en["sprite_id"] == "incineroar"
    assert len(det_en["abilities"]) >= 1
    assert len(det_en["learnset"]) >= 10
    assert len(det_en["recommended_moves"]) == 4

    det_zh = svc.get_species_details("炽焰咆哮虎")
    assert det_zh["found"] is True and det_zh["en"] == "Incineroar"

    det_fuzzy = svc.get_species_details("骑黑马")
    assert det_fuzzy["found"] is True and det_fuzzy["en"] == "Calyrex-Shadow"

    # Replace slot #1 in a real team and verify paste export succeeds cleanly
    teams = svc.list_all_teams()
    slots = teams[0]["slots"]
    slots[0]["species_en"] = det_en["en"]
    slots[0]["species_zh"] = det_en["zh"]
    slots[0]["ability_en"] = det_en["abilities"][0]["en"]
    slots[0]["moves"] = det_en["recommended_moves"]
    paste = svc.slots_to_paste(slots)
    assert "Incineroar" in paste
    reparsed = svc.paste_to_slots(paste)
    assert reparsed[0]["species_en"] == "Incineroar"
    assert len(reparsed[0]["ability_options"]) >= 1


def test_deep_l1_scenario_active_and_bench_states_and_pdf_export(tmp_path: Path):
    spec = {
        "battle_format": "gen9vgc2025regi",
        "ots_mode": True,
        "turn": 4,
        "weather": "rain",
        "weather_turns": 2,
        "terrain": "electric",
        "terrain_turns": 3,
        "trick_room": True,
        "trick_room_turns": 2,
        "my_tailwind": True,
        "my_tailwind_turns": 2,
        "opp_tailwind": False,
        "my_used_tera": False,
        "opp_used_tera": False,
        "my_team": [
            {
                "species": "Kyogre", "hp_pct": 62, "fainted": False, "status": "par",
                "item": "Mystic Water", "ability": "Drizzle", "tera_type": "Grass", "is_tera": False,
                "first_turn": False, "protect_counter": 1, "ev_preset": "modest_spa",
                "boosts": {"atk": 0, "def": 0, "spa": 1, "spd": 0, "spe": -1},
                "moves": ["Water Spout", "Origin Pulse", "Ice Beam", "Protect"],
            },
            {
                "species": "Incineroar", "hp_pct": 80, "fainted": False, "status": "",
                "item": "Safety Goggles", "ability": "Intimidate", "tera_type": "Ghost", "is_tera": False,
                "first_turn": True, "protect_counter": 0, "ev_preset": "bulky_support",
                "boosts": {"atk": -1, "def": 0, "spa": 0, "spd": 0, "spe": 0},
                "moves": ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
            },
            {
                "species": "Iron Hands", "hp_pct": 48, "fainted": False, "status": "brn",
                "item": "Assault Vest", "ability": "Quark Drive", "tera_type": "Bug", "is_tera": False,
                "moves": ["Fake Out", "Drain Punch", "Wild Charge", "Heavy Slam"],
            },
            {
                "species": "Whimsicott", "hp_pct": 0, "fainted": True, "status": "",
                "item": "Covert Cloak", "ability": "Prankster", "tera_type": "Dark", "is_tera": False,
                "moves": ["Tailwind", "Moonblast", "Encore", "Light Screen"],
            },
        ],
        "opp_team": [
            {
                "species": "Miraidon", "hp_pct": 55, "fainted": False, "status": "",
                "item": "Choice Specs", "ability": "Hadron Engine", "tera_type": "Fairy", "is_tera": True,
                "first_turn": False, "protect_counter": 0,
                "boosts": {"atk": 0, "def": 0, "spa": -2, "spd": 0, "spe": 0},
                "moves": ["Electro Drift", "Draco Meteor", "Dazzling Gleam", "Volt Switch"],
                "revealed": True,
            },
            {
                "species": "Rillaboom", "hp_pct": 70, "fainted": False, "status": "slp",
                "item": "Assault Vest", "ability": "Grassy Surge", "tera_type": "Fire", "is_tera": False,
                "first_turn": False, "protect_counter": 0,
                "moves": ["Fake Out", "Grassy Glide", "Wood Hammer", "U-turn"],
                "revealed": True,
            },
            {
                "species": "Tornadus", "hp_pct": 40, "fainted": False, "status": "tox",
                "item": "Covert Cloak", "ability": "Prankster", "tera_type": "Dark", "is_tera": False,
                "moves": ["Bleakwind Storm", "Tailwind", "Rain Dance", "Protect"],
                "revealed": True,
            },
            {
                "species": "Urshifu-Rapid-Strike", "hp_pct": 0, "fainted": True, "status": "",
                "item": "Focus Sash", "ability": "Unseen Fist", "tera_type": "Water", "is_tera": False,
                "moves": ["Surging Strikes", "Close Combat", "Aqua Jet", "Detect"],
                "revealed": True,
            },
        ],
    }

    battle = build_battle_from_scenario(spec)
    my_mons = list(battle.team.values())
    assert my_mons[0].status == Status.PAR
    assert my_mons[0].protect_counter == 1
    assert my_mons[0].boosts["spa"] == 1 and my_mons[0].boosts["spe"] == -1
    assert my_mons[1].first_turn is True
    assert my_mons[1].boosts["atk"] == -1
    # Bench deep states
    assert my_mons[2].status == Status.BRN and 0.45 <= my_mons[2].current_hp_fraction <= 0.52
    assert my_mons[3].fainted is True

    opp_by_sp = {m.species.lower(): m for m in battle.opponent_team.values()}
    assert opp_by_sp["miraidon"].is_terastallized is True
    assert opp_by_sp["miraidon"].boosts["spa"] == -2
    assert opp_by_sp["rillaboom"].status == Status.SLP
    assert opp_by_sp["tornadus"].status == Status.TOX
    assert opp_by_sp["tornadus"].current_hp == 40
    assert opp_by_sp["urshifurapidstrike"].fainted is True
    assert battle._scenario_timers["trick_room_turns"] == 2

    # Full API inference + PDF/PNG export
    app = create_app(showdown_port=8028, auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        r_an = client.post("/api/scenario/analyze", json={**spec, "lookahead_depth": 2})
        assert r_an.status_code == 200
        an = r_an.json()["analysis"]
        assert an["board"]["my_alive_count"] == 3
        assert an["board"]["opp_alive_estimate"] == 3
        assert len(an["reasoning"]["reasoning_steps_zh"]) >= 4
        assert len(an["reasoning"]["speed_analysis_zh"]) >= 2
        assert len(an["reasoning"]["rng_forecast_zh"]) >= 2
        assert an["game_theory"] is not None
        assert an["recommendations"][0]["outcomes_vs_opp"][0]["rng_note_zh"]

        r_exp = client.post("/api/scenario/export-report", json={**spec, "lookahead_depth": 2, "lang": "bilingual"})
        assert r_exp.status_code == 200
        exp = r_exp.json()
        assert exp["num_pages"] == 2
        assert exp["pdf_url"].endswith(".pdf")


def test_real_showdown_protocol_rng_extraction_and_v13_pdf(tmp_path: Path):
    logger = logging.getLogger("test_rng")
    logger.setLevel(logging.WARNING)
    b = DoubleBattle("test-rng-1", "Player", logger, gen=9)
    b._player_role = "p1"
    b.parse_message(["", "player", "p1", "Player", "1", ""])
    b.parse_message(["", "player", "p2", "Opp", "2", ""])
    b.parse_message(["", "switch", "p1a: Kyogre", "Kyogre, L50", "100/100"])
    b.parse_message(["", "switch", "p1b: Tornadus", "Tornadus, L50", "100/100"])
    b.parse_message(["", "switch", "p2a: Miraidon", "Miraidon, L50", "100/100"])
    b.parse_message(["", "switch", "p2b: Incineroar", "Incineroar, L50", "100/100"])
    start_idx = len(b._replay_data)

    # Simulate a turn packed with authentic Showdown RNG events
    turn_msgs = [
        ["", "move", "p1b: Tornadus", "Bleakwind Storm", "p2a: Miraidon", "[spread] p2a,p2b"],
        ["", "-miss", "p1b: Tornadus", "p2a: Miraidon"],
        ["", "-damage", "p2b: Incineroar", "62/100"],
        ["", "-unboost", "p2b: Incineroar", "spe", "1"],
        ["", "-terastallize", "p2a: Miraidon", "Fairy"],
        ["", "move", "p2a: Miraidon", "Electro Drift", "p1a: Kyogre"],
        ["", "-supereffective", "p1a: Kyogre"],
        ["", "-crit", "p1a: Kyogre"],
        ["", "-damage", "p1a: Kyogre", "1/100"],
        ["", "-enditem", "p1a: Kyogre", "Focus Sash"],
        ["", "move", "p1a: Kyogre", "Origin Pulse", "p2b: Incineroar", "[spread] p2a,p2b"],
        ["", "-damage", "p2a: Miraidon", "38/100"],
        ["", "-damage", "p2b: Incineroar", "0 fnt"],
        ["", "faint", "p2b: Incineroar"],
        ["", "cant", "p2b: Incineroar", "flinch"],
    ]
    for m in turn_msgs:
        b.parse_message(m)

    trace = extract_turn_execution_and_rng(b, start_idx)
    assert trace["rng_counts"]["miss"] == 1
    assert trace["rng_counts"]["crit"] == 1
    assert trace["rng_counts"]["acc_pass"] >= 1
    assert trace["rng_counts"]["secondary"] >= 1
    assert trace["rng_counts"]["cant"] == 1
    assert any("随机暴击" in s for s in trace["rng_events_zh"])
    assert any("未命中" in s for s in trace["rng_events_zh"])
    assert any("畏缩" in s for s in trace["rng_events_zh"])
    assert "暴击" in trace["rng_summary_zh"]
    assert len(trace["action_order_zh"]) >= 5
    assert "闪电猛冲" in trace["opp_action_zh"]

    # Round-trip existing JSON + attach v1.3 fields and verify PDF/PNG export
    sample_json = PROJECT_ROOT / "outputs" / "reports" / "latest" / "battle_trace.json"
    if sample_json.exists():
        doc = BattleAnalysisDocument.load_json(sample_json)
        if doc.decisions:
            d0 = doc.decisions[-1]
            d0.reasoning_steps_zh = [
                "① 局面估值与信息信念：分位数 Critic 估值 V=+0.45，启用【均势平衡】模式。",
                "② 速度线与蒙特卡洛随机剖析：密勒顿(205) vs 龙卷云(179) 先手率 100%。",
                "③ 博弈论 IESDS 剪枝与 2 步 Max-Min：剔除 2 行 / 1 列，Nash v*=+0.28。",
                "④ 综合决策结论：采用最优策略，遗憾值 0.00。",
            ]
            d0.game_theory = {
                "game_value": 0.28,
                "lookahead_depth": 2,
                "surviving_rows": [0, 1],
                "surviving_cols": [0, 1],
                "eliminated_rows": [{"index": 2, "dominated_by": 0, "round": 1}],
                "eliminated_cols": [{"index": 2, "dominated_by": 0, "round": 1}],
                "pv_lines": [
                    {
                        "root_candidate_idx": 0,
                        "depth": 2,
                        "nash_value": 0.28,
                        "maxmin_value": 0.12,
                        "steps_zh": ["T1: 闪电猛冲 + 顺风 vs 枯叶风暴 + 击掌", "T2: 残局压制收割"],
                        "steps_en": ["T1: Electro Drift + Tailwind vs Bleakwind + Fake Out", "T2: Sweep"],
                    }
                ],
            }
            if d0.actual_outcome is not None:
                d0.actual_outcome.opp_action_zh = trace["opp_action_zh"]
                d0.actual_outcome.opp_strategy_zh = trace["opp_strategy_zh"]
                d0.actual_outcome.action_order_zh = trace["action_order_zh"]
                d0.actual_outcome.rng_events_zh = trace["rng_events_zh"]
                d0.actual_outcome.rng_summary_zh = trace["rng_summary_zh"]
        saved = doc.save_json(tmp_path / "v13_trace.json")
        reloaded = BattleAnalysisDocument.load_json(saved)
        assert reloaded.decisions[-1].game_theory["game_value"] == 0.28
        arts = export_battle_report(reloaded, tmp_path / "pdf_out", lang="bilingual", export_pdf=True, export_pngs=True)
        assert Path(arts["pdf_path"]).exists()
        assert len(arts["png_paths"]) >= 2
