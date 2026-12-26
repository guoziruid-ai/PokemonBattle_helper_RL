"""End-to-end verification for Pokémon Champions (宝可梦冠军) rules, Pokédex, SP stats, Mega battles & APIs."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient
from poke_env.battle.move import Move
from poke_env.battle.pokemon import Pokemon
from poke_env.data import GenData
from poke_env.ps_client import AccountConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer
from vgc_rl.analysis.protocol_trace import extract_turn_execution_and_rng
from vgc_rl.database import VGCDatabase
from vgc_rl.live.advisor import LiveBattleAdvisor
from vgc_rl.live.scenario import build_battle_from_scenario, list_scenario_presets
from vgc_rl.live.team_builder import TeamBuilderService, compute_lv50_stats
from vgc_rl.server import LocalShowdownServer
from vgc_rl.teams import FixedTeamBuilder, validate_team_with_showdown
from vgc_rl.vgc_mechanics import (
    compute_champions_sp_stat,
    estimate_vgc_damage_fraction,
    is_champions_format,
    is_protect_bypassed,
)
from vgc_rl.web.app import create_app


def test_champions_database_v3_pokedex_megas_items_abilities_and_formats():
    db = VGCDatabase()
    summary = db.summary()
    counts = summary["counts"]
    assert summary["schema_version"] == "3.0"
    assert counts["pokemon_champions_md"] == 371
    assert counts["pokemon_champions_mb"] == 310
    assert counts["pokemon_champions_new_megas"] == 49
    assert counts["pokemon_megas"] >= 92
    assert counts["items_megastones"] >= 89
    assert counts["abilities_champions_new"] == 8
    assert counts["moves_champions_changed"] >= 65
    assert counts["formats_champions"] >= 9

    # Verify brand-new Champions Megas are searchable in both Chinese ("超级快龙") and English
    res_dnite = db.query_pokemon(q="超级快龙", limit=5)
    assert any(x["id"] == "dragonitemega" for x in res_dnite["items"])

    for sid, expected_zh in (
        ("dragonitemega", "快龙-超级"),
        ("garchompmegaz", "烈咬陆鲨-超级Z"),
        ("raichumegax", "雷丘-超级X"),
        ("baxcaliburmega", "戟脊龙-超级"),
        ("meganiummega", "大竺葵-超级"),
        ("heatranmega", "席多蓝恩-超级"),
    ):
        det = db.get_pokemon_detail(sid)
        assert det is not None
        assert det["name_zh"] == expected_zh
        assert det["is_mega"] is True
        assert det["is_champions_new_mega"] is True
        assert det["is_champions_legal"] is True
        assert det["gen"] == 9
        assert det["champions_speed_tiers"]["max_plus"] > 0
        assert len(det["champions_learnset"]) >= 10
        assert len(det["required_items"]) >= 1

    # Verify all 8 brand-new Champions abilities have accurate zh & en text
    ab_res = db.query_abilities(champions_new_only=True, limit=20)
    assert ab_res["total"] == 8
    ab_map = {a["id"]: a for a in ab_res["items"]}
    assert ab_map["auraguard"]["name_zh"] == "波导防护"
    assert ab_map["megasol"]["name_zh"] == "超级日光"
    assert ab_map["dragonize"]["name_zh"] == "龙皮肤"
    for ab in ab_res["items"]:
        assert ab["short_desc_zh"] and ab["short_desc_en"]

    # Verify Champions Reg M-D & M-B formats carry Mega + SP metadata
    fmts = {f["id"]: f for f in db.list_formats(champions_only=True)}
    assert "gen9championsvgc2026regmd" in fmts
    assert "gen9championsvgc2026regmb" in fmts
    assert fmts["gen9championsvgc2026regmd"]["gimmick"] == "mega"
    assert fmts["gen9championsvgc2026regmd"]["stat_system"] == "sp"
    assert fmts["gen9championsvgc2026regmd"]["legal_pokemon_count"] == 371
    assert fmts["gen9championsvgc2026regmd"]["legal_mega_count"] == 88


def test_champions_sp_stats_abilities_and_l1_scenario_presets():
    assert is_champions_format("gen9championsvgc2026regmd") is True
    assert is_champions_format("gen9vgc2025regi") is False

    # Dragonite base stats: HP 91, SpA 100, Spe 80 -> SP 2 HP / 32 SpA / 32 Spe Timid
    assert compute_champions_sp_stat(91, 2, is_hp=True) == 91 + 2 + 75  # 168
    assert compute_champions_sp_stat(80, 32, is_hp=False, nature_mult=1.1) == int((80 + 32 + 20) * 1.1)  # 145
    st = compute_lv50_stats(
        "Dragonite",
        {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32},
        {},
        nature="Timid",
        champions_sp=True,
    )
    assert st["hp"] == 168
    assert st["spa"] == 152
    assert st["spe"] == 145

    # Verify Champions new abilities in combat engine
    presets = {p["preset_id"]: p for p in list_scenario_presets()}
    assert "champions_md_mega_dragon_clash" in presets
    assert "champions_md_mega_sun_vs_snow" in presets

    battle = build_battle_from_scenario(presets["champions_md_mega_sun_vs_snow"])
    tc = GenData.from_gen(9).type_chart

    # Mega Sol treats attacker's Fire moves as if Sun is up (1.5x) even during Snow!
    meganium_mega = battle.active_pokemon[1]
    assert meganium_mega is not None and (meganium_mega.ability or "").lower() == "megasol"
    bax_mega = battle.opponent_active_pokemon[0]
    assert bax_mega is not None
    # Verify Piercing Drill bypasses Protect
    exca = Pokemon(gen=9, species="excadrillmega")
    exca._ability = "piercingdrill"
    assert is_protect_bypassed(exca, Move("ironhead", gen=9)) is True

    # Verify Dragonize turns Normal move into Dragon-type (hits Ghost, 1.2x power & STAB on Feraligatr-Mega vs base Feraligatr)
    feral_mega = Pokemon(gen=9, species="feraligatrmega")
    feral_base = Pokemon(gen=9, species="feraligatr")
    feral_base._ability = "torrent"
    dmg_dragonize = estimate_vgc_damage_fraction(
        feral_mega, bax_mega, Move("bodyslam", gen=9), battle, tc, attacker_is_own=True
    )
    dmg_normal = estimate_vgc_damage_fraction(
        feral_base, bax_mega, Move("bodyslam", gen=9), battle, tc, attacker_is_own=True
    )
    assert dmg_dragonize > dmg_normal * 2.0  # Dragon super-effective vs Dragon + STAB + 1.2x + Mega Atk

    # Verify Eelevate grants Ground immunity on Eelektross-Mega
    eele_mega = Pokemon(gen=9, species="eelektrossmega")
    dmg_eq = estimate_vgc_damage_fraction(
        bax_mega, eele_mega, Move("earthquake", gen=9), battle, tc, attacker_is_own=False
    )
    assert dmg_eq == 0.0

    # Verify Aura Guard halves physical contact damage on Lucario-Mega-Z
    luc_z = Pokemon(gen=9, species="lucariomegaz")
    luc_base = Pokemon(gen=9, species="lucario")
    dmg_luc_z = estimate_vgc_damage_fraction(
        feral_base, luc_z, Move("liquidation", gen=9), battle, tc, attacker_is_own=True
    )
    dmg_luc_base = estimate_vgc_damage_fraction(
        feral_base, luc_base, Move("liquidation", gen=9), battle, tc, attacker_is_own=True
    )
    assert dmg_luc_z < dmg_luc_base * 0.65

    # Run full RL + Max-Min scenario analysis on Champions preset
    advisor = LiveBattleAdvisor(checkpoint_path=None, device="cpu")
    analysis = advisor.analyze_battle(battle, lookahead_depth=2, ots_mode=True)
    assert analysis["turn"] == 3
    assert len(analysis["recommendations"]) >= 1
    assert 0.0 <= analysis["win_prob"] <= 1.0


def test_champions_live_showdown_battle_with_mega_evolution_and_apis():
    svc = TeamBuilderService()
    t1 = svc.get_team_entry("champions_md_dragonite_garchompz")
    t2 = svc.get_team_entry("champions_md_baxcalibur_heatran")
    ok1, msg1 = validate_team_with_showdown(t1, battle_format="gen9championsvgc2026regmd")
    ok2, msg2 = validate_team_with_showdown(t2, battle_format="gen9championsvgc2026regmd")
    assert ok1, msg1
    assert ok2, msg2

    # Run a REAL local Showdown gen9championsvgc2026regmd battle & verify Mega Evolution fires!
    async def _run_champions_match() -> tuple[bool, bool, dict]:
        srv = LocalShowdownServer(port=8036)
        cfg = srv.start()
        try:
            p1 = HeuristicVGCPlayer(
                account_configuration=AccountConfiguration.generate("CmpP1", rand=True),
                battle_format="gen9championsvgc2026regmd",
                server_configuration=cfg,
                team=FixedTeamBuilder(t1),
                max_concurrent_battles=1,
            )
            p2 = HeuristicVGCPlayer(
                account_configuration=AccountConfiguration.generate("CmpP2", rand=True),
                battle_format="gen9championsvgc2026regmd",
                server_configuration=cfg,
                team=FixedTeamBuilder(t2),
                max_concurrent_battles=1,
            )
            await p1.battle_against(p2, n_battles=1)
            b = list(p1.battles.values())[0]
            mega_fired = any(len(row) >= 2 and row[1] == "-mega" for row in b._replay_data)
            trace = extract_turn_execution_and_rng(b, 0)
            await p1.ps_client.stop_listening()
            await p2.ps_client.stop_listening()
            return b.finished, mega_fired, trace
        finally:
            srv.stop()

    finished, mega_fired, trace = asyncio.run(_run_champions_match())
    assert finished is True
    assert mega_fired is True
    assert any("超级进化" in line for line in trace["action_order_zh"])
    assert any("Mega Evolved" in line for line in trace["action_order_en"])

    # Verify FastAPI Champions endpoints
    app = create_app(auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        r_megas = client.get("/api/db/pokemon?category=champions_new_mega&limit=60")
        assert r_megas.status_code == 200
        assert r_megas.json()["total"] == 49

        r_stones = client.get("/api/db/items?category=megastone&champions_only=true&limit=100")
        assert r_stones.status_code == 200
        assert r_stones.json()["total"] >= 85

        r_ab = client.get("/api/db/abilities?champions_new_only=true")
        assert r_ab.status_code == 200
        assert r_ab.json()["total"] == 8

        r_fmts = client.get("/api/db/formats?champions_only=true")
        assert r_fmts.status_code == 200
        assert any(f["id"] == "gen9championsvgc2026regmd" for f in r_fmts.json()["formats"])

        r_stats = client.post(
            "/api/stats/lv50",
            json={
                "species": "Dragonite",
                "evs": {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32},
                "nature": "Timid",
                "battle_format": "gen9championsvgc2026regmd",
            },
        )
        assert r_stats.status_code == 200
        assert r_stats.json()["stat_mode"] == "sp"
        assert r_stats.json()["stats"]["hp"] == 168
        assert r_stats.json()["stats"]["spe"] == 145
