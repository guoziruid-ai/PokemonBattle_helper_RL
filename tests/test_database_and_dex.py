"""Tests for the unified SQLite VGC database, exact Showdown sprite_id map, and Pokédex APIs."""

from __future__ import annotations

from fastapi.testclient import TestClient

from vgc_rl.database import VGCDatabase
from vgc_rl.web.app import create_app


def test_sqlite_vgc_database_completeness_and_sprite_ids():
    db = VGCDatabase()
    summary = db.summary()
    counts = summary["counts"]
    assert counts["pokemon"] >= 1300
    assert counts["moves"] >= 800
    assert counts["items"] >= 500
    assert counts["abilities"] >= 300
    assert counts["formats"] >= 15
    assert counts["teams"] >= 13

    # Exact Showdown sprite_id rules (crucial for hyphenated Paradox/Treasures vs Formes!)
    assert db.resolve_sprite_id("Iron Hands") == "ironhands"
    assert db.resolve_sprite_id("Flutter Mane") == "fluttermane"
    assert db.resolve_sprite_id("Chi-Yu") == "chiyu"
    assert db.resolve_sprite_id("Raging Bolt") == "ragingbolt"
    assert db.resolve_sprite_id("Urshifu-Rapid-Strike") == "urshifu-rapidstrike"
    assert db.resolve_sprite_id("Calyrex-Shadow") == "calyrex-shadow"
    assert db.resolve_sprite_id("Ogerpon-Wellspring") == "ogerpon-wellspring"
    assert db.resolve_sprite_id("密勒顿") == "miraidon"

    # Bilingual search across Pokemon + Gen 9 learnset
    res_p = db.query_pokemon(q="密勒顿")
    assert res_p["total"] >= 1
    assert res_p["items"][0]["id"] == "miraidon"
    detail = db.get_pokemon_detail("miraidon")
    assert detail is not None
    assert any(m["id"] == "electrodrift" for m in detail["learnset"])

    # Moves, items, abilities, formats, multi-regulation teams
    res_m = db.query_moves(q="闪电猛冲")
    assert res_m["total"] >= 1 and res_m["items"][0]["id"] == "electrodrift"
    res_i = db.query_items(q="讲究眼镜")
    assert res_i["total"] >= 1 and res_i["items"][0]["id"] == "choicespecs"
    res_a = db.query_abilities(q="威吓")
    assert res_a["total"] >= 1 and res_a["items"][0]["id"] == "intimidate"

    fmts = db.list_formats()
    fmt_ids = {f["id"] for f in fmts}
    assert {"gen9vgc2025regi", "gen9vgc2024regg", "gen9vgc2023regd", "gen9doublesou"} <= fmt_ids

    reg_i_teams = db.query_teams(regulation="Reg I")
    assert len(reg_i_teams) >= 4
    dou_teams = db.query_teams(format_filter="gen9doublesou")
    assert len(dou_teams) >= 1


def test_pokedex_and_full_catalog_api_endpoints():
    app = create_app(showdown_port=8025, auto_start_showdown=False, device="cpu")
    with TestClient(app) as client:
        # Root and static assets send no-store to prevent stale UI caching
        root_r = client.get("/")
        assert root_r.status_code == 200
        assert "no-store" in root_r.headers.get("cache-control", "")
        assert "综合图鉴与数据库" in root_r.text

        # Un-truncated catalog (previously broken at 100!)
        cat_sp = client.get("/api/catalog/species?limit=2000").json()
        assert len(cat_sp["items"]) >= 1000
        cat_mv = client.get("/api/catalog/moves?limit=2000").json()
        assert len(cat_mv["items"]) >= 800

        # Database hub endpoints
        assert client.get("/api/db/summary").status_code == 200
        smap = client.get("/api/db/sprite-map").json()["map"]
        assert smap["urshifurapidstrike"] == "urshifu-rapidstrike"
        assert smap["ironhands"] == "ironhands"

        poke_r = client.get("/api/db/pokemon?category=restricted&sort=bst").json()
        assert poke_r["total"] >= 20
        assert all(p["is_restricted"] for p in poke_r["items"])

        det_r = client.get("/api/db/pokemon/calyrexshadow")
        assert det_r.status_code == 200
        assert len(det_r.json()["learnset"]) >= 10

        mv_r = client.get("/api/db/moves?tag=spread").json()
        assert mv_r["total"] >= 20
        it_r = client.get("/api/db/items?vgc_only=true").json()
        assert it_r["total"] >= 25
        ab_r = client.get("/api/db/abilities?vgc_only=true").json()
        assert ab_r["total"] >= 50
        fm_r = client.get("/api/db/formats").json()
        assert len(fm_r["formats"]) >= 15
        tm_r = client.get("/api/db/teams").json()
        assert len(tm_r["teams"]) >= 13

        # Schema v3.0 completeness: 0 missing zh names, official zh descriptions, bio/weaknesses/speed tiers/type chart/natures/i18n-maps
        summary = client.get("/api/db/summary").json()
        assert float(summary["schema_version"]) >= 3.0
        assert summary["counts"]["natures"] == 25
        assert summary["counts"]["type_chart"] == 324

        arceus = client.get("/api/db/pokemon/arceusdragon").json()
        assert arceus["name_zh"] == "阿尔宙斯-龙"
        assert arceus["heightm"] > 0 and arceus["weightkg"] > 0
        assert "4x" in arceus["weaknesses"] and "2x" in arceus["weaknesses"]
        assert arceus["speed_tiers"]["max_plus"] > 0
        assert len(arceus["learnset"]) >= 50
        assert arceus["learnset"][0]["short_desc_zh"]

        miraidon = client.get("/api/db/pokemon/miraidon").json()
        assert miraidon["genus_zh"] == "悖谬宝可梦"
        assert miraidon["flavor_zh"] and miraidon["flavor_en"]

        assert client.get("/api/db/natures").status_code == 200
        assert len(client.get("/api/db/natures").json()["natures"]) == 25
        assert len(client.get("/api/db/type-chart").json()["entries"]) == 324

        i18n_maps = client.get("/api/db/i18n-maps").json()["maps"]
        assert i18n_maps["species"]["arceusdragon"]["zh"] == "阿尔宙斯-龙"
        assert i18n_maps["moves"]["dracometeor"]["zh"] == "流星群"
        assert i18n_maps["items"]["choicespecs"]["zh"] == "讲究眼镜"
        assert i18n_maps["abilities"]["multitype"]["zh"] == "多属性"

        # Strict 2-mode language selector (zh/en only; no bilingual mode; no broken <datalist> trap!)
        assert '<option value="bilingual">' not in root_r.text
        assert "i18n_ui.js" in root_r.text
        assert "<datalist" not in root_r.text
