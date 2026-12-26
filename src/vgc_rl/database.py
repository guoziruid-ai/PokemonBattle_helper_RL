"""Unified read-only SQLite query service for the Gen 9 VGC Competitive Database.

Provides fast bilingual (zh + en) search and filtering across:
- 1,380+ Pokemon & forms (exact Showdown sprite_id, base stats, BST, types, abilities, Gen 9 learnsets)
- 860+ Moves (power, accuracy, PP, priority, target, spread/protect/speed-control, RNG metadata, descriptions)
- 560+ Items (VGC common, Choice, Defensive, Offensive, Berries, descriptions)
- 319+ Abilities (competitive rating, descriptions)
- 21+ Official Gen 9 VGC & Doubles Formats/Rulesets extracted directly from Showdown
- 13+ Multi-Regulation Showdown-validated VGC sample teams
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Optional

from vgc_rl.config import PROJECT_ROOT
from vgc_rl.i18n import to_english_id

DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "vgc_database.sqlite"

RECOMMENDED_EXTERNAL_DATABASES: list[dict[str, str]] = [
    {
        "name": "Pokémon Showdown Official Data (smogon/pokemon-showdown)",
        "scope": "规则/条款/图鉴/招式/道具/特性/学习表/属性相性（已全量内置同步）",
        "scope_en": "Rulesets, Pokédex, Moves, Items, Abilities, Learnsets & Type Chart (Built-in)",
        "url": "https://github.com/smogon/pokemon-showdown",
        "format": "TypeScript / Compiled JS -> data/vgc_database.sqlite",
        "status": "已内置同步",
        "status_en": "Built-in Synced",
    },
    {
        "name": "PokéAPI Official Multilingual CSVs (PokeAPI/pokeapi)",
        "scope": "Gen 1-9 官方简体中文/英文标准译名、宝可梦图鉴介绍与招式/道具/特性官方说明（已全量内置同步）",
        "scope_en": "Official Nintendo Gen 1-9 zh-Hans & English names, Pokédex flavor entries, Move/Item/Ability texts (Built-in)",
        "url": "https://github.com/PokeAPI/pokeapi",
        "format": "CSV -> data/i18n/pokemon_zh_en.json + pokeapi_zh_descriptions.json",
        "status": "已内置同步",
        "status_en": "Built-in Synced",
    },
    {
        "name": "Smogon Chaos Usage Stats (pkmn/smogon)",
        "scope": "天梯实战使用率、常见努力值分布、队友搭配与克制对局统计（适合构建 CTS 先验信念）",
        "scope_en": "Ladder usage stats, EV spreads, teammates & matchup checks (ideal for CTS belief priors)",
        "url": "https://www.smogon.com/stats/",
        "format": "Monthly Chaos JSON (gen9vgc2025regi-1760.json)",
        "status": "可扩展接入",
        "status_en": "Extensible",
    },
    {
        "name": "LabMaus / Victory Road VGC Tournament Archives",
        "scope": "官方地区赛/国际赛/世界赛 OTS 公开配置表与实盘晋级阵容库",
        "scope_en": "Official Regional/International/Worlds OTS team sheets & tournament standings",
        "url": "https://labmaus.net/",
        "format": "Open Team Sheet Pastes / Tournament Standings",
        "status": "推荐外部参考",
        "status_en": "Recommended Reference",
    },
    {
        "name": "MunchStats / Pikalytics",
        "scope": "实时 VGC 梯队使用率、太晶属性分布、道具占比与速度线参考",
        "scope_en": "Live VGC usage tiers, Tera type distributions, item shares & speed benchmarks",
        "url": "https://munchstats.com/",
        "format": "Web Analytics / Showdown High-Ladder Aggregation",
        "status": "推荐外部参考",
        "status_en": "Recommended Reference",
    },
]


class VGCDatabase:
    """Thread-safe SQLite query interface for Gen 9 VGC Pokédex, Moves, Items, Abilities, Formats & Teams."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._sprite_map_cache: Optional[dict[str, str]] = None

    def ensure_built(self) -> None:
        if not self.db_path.exists():
            from scripts.build_vgc_database import build_database

            build_database(output_path=self.db_path)

    def _connect(self) -> sqlite3.Connection:
        self.ensure_built()
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM metadata").fetchall()}
            counts = json.loads(meta.get("counts_json", "{}"))
            return {
                "db_path": str(self.db_path),
                "size_kb": round(self.db_path.stat().st_size / 1024.0, 1),
                "schema_version": meta.get("schema_version", "1.0"),
                "built_at": meta.get("built_at", ""),
                "source_engine": meta.get("source_engine", ""),
                "source_i18n": meta.get("source_i18n", ""),
                "counts": counts,
                "external_sources": RECOMMENDED_EXTERNAL_DATABASES,
            }

    def sprite_id_map(self) -> dict[str, str]:
        """Return mapping from canonical ID & normalized names -> exact Showdown sprite_id."""
        if self._sprite_map_cache is not None:
            return self._sprite_map_cache
        mapping: dict[str, str] = {}
        with self._connect() as conn:
            for r in conn.execute("SELECT id, name_en, name_zh, sprite_id FROM pokemon").fetchall():
                sid = r["sprite_id"]
                mapping[r["id"]] = sid
                mapping[r["name_en"].lower()] = sid
                if r["name_zh"]:
                    mapping[r["name_zh"]] = sid
        self._sprite_map_cache = mapping
        return mapping

    def resolve_sprite_id(self, species_name: str) -> str:
        smap = self.sprite_id_map()
        raw = (species_name or "").strip()
        if not raw:
            return "pikachu"
        if raw in smap:
            return smap[raw]
        low = raw.lower()
        if low in smap:
            return smap[low]
        eid = to_english_id("species", raw)
        if eid in smap:
            return smap[eid]
        return eid

    def query_pokemon(
        self,
        *,
        q: str = "",
        type_filter: str = "",
        category: str = "",
        gen_filter: int = 0,
        sort: str = "bst",
        limit: int = 48,
        offset: int = 0,
    ) -> dict[str, Any]:
        where = ["is_nonstandard IN ('', 'Past', 'Future')"]
        params: list[Any] = []

        q_clean = q.strip()
        if q_clean:
            if q_clean.isdigit():
                where.append("(num = ? OR id LIKE ?)")
                params.extend([int(q_clean), f"%{q_clean}%"])
            else:
                # Support Chinese queries like "超级快龙" or "超级烈咬陆鲨Z" as well as "快龙-超级"
                q_norm = q_clean
                extra_clause = ""
                extra_params: list[Any] = []
                if q_clean.startswith("超级") and len(q_clean) > 2:
                    rest = q_clean[2:]
                    extra_clause = " OR (is_mega = 1 AND name_zh LIKE ?)"
                    extra_params.append(f"%{rest.rstrip('XYZxyz')}%")
                elif q_clean.lower().startswith("mega ") and len(q_clean) > 5:
                    rest = q_clean[5:].strip()
                    extra_clause = " OR (is_mega = 1 AND LOWER(name_en) LIKE LOWER(?))"
                    extra_params.append(f"%{rest}%")
                like = f"%{q_norm}%"
                where.append(
                    f"(LOWER(name_en) LIKE LOWER(?) OR name_zh LIKE ? OR id LIKE LOWER(?) OR genus_zh LIKE ? OR LOWER(genus_en) LIKE LOWER(?){extra_clause})"
                )
                params.extend([like, like, f"%{q_clean.replace('-', '').replace(' ', '')}%", like, like] + extra_params)

        if type_filter.strip():
            tf = type_filter.strip()
            where.append("(LOWER(type1_en) = LOWER(?) OR LOWER(type2_en) = LOWER(?) OR type1_zh = ? OR type2_zh = ?)")
            params.extend([tf, tf, tf, tf])

        if gen_filter and int(gen_filter) > 0:
            where.append("gen = ?")
            params.append(int(gen_filter))

        if category == "restricted":
            where.append("is_restricted = 1")
        elif category == "paradox":
            where.append("is_paradox = 1")
        elif category == "sublegend":
            where.append("is_sublegend = 1")
        elif category == "gen9_legal":
            where.append("is_nonstandard = ''")
        elif category == "champions_md":
            where.append("is_champions_legal = 1")
        elif category == "champions_mb":
            where.append("is_champions_regmb_legal = 1")
        elif category == "mega":
            where.append("is_mega = 1")
        elif category == "champions_new_mega":
            where.append("is_champions_new_mega = 1")

        order_map = {
            "num": "num ASC, id ASC",
            "bst": "bst DESC, num ASC",
            "spe": "spe DESC, bst DESC",
            "atk": "atk DESC, bst DESC",
            "spa": "spa DESC, bst DESC",
            "hp": "hp DESC, bst DESC",
        }
        order_sql = order_map.get(sort, "bst DESC, num ASC")
        where_sql = " AND ".join(where)

        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM pokemon WHERE {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"""SELECT id, num, gen, name_en, name_zh, base_species, forme, sprite_id,
                           type1_en, type1_zh, type2_en, type2_zh,
                           hp, atk, def, spa, spd, spe, bst,
                           abilities_json, tier, doubles_tier,
                           is_restricted, is_paradox, is_sublegend, is_nonstandard,
                           is_mega, is_champions_new_mega, is_champions_legal, is_champions_regmb_legal, champions_tier,
                           heightm, weightkg, genus_zh, genus_en, speed_tiers_json, champions_speed_tiers_json, required_items_json
                    FROM pokemon WHERE {where_sql}
                    ORDER BY {order_sql}
                    LIMIT ? OFFSET ?""",
                params + [int(limit), int(offset)],
            ).fetchall()

        items = []
        for r in rows:
            types_en = [x for x in (r["type1_en"], r["type2_en"]) if x]
            types_zh = [x for x in (r["type1_zh"], r["type2_zh"]) if x]
            items.append(
                {
                    "id": r["id"],
                    "num": r["num"],
                    "gen": r["gen"],
                    "name_en": r["name_en"],
                    "name_zh": r["name_zh"],
                    "base_species": r["base_species"],
                    "forme": r["forme"],
                    "sprite_id": r["sprite_id"],
                    "types_en": types_en,
                    "types_zh": types_zh,
                    "stats": {
                        "hp": r["hp"], "atk": r["atk"], "def": r["def"],
                        "spa": r["spa"], "spd": r["spd"], "spe": r["spe"],
                    },
                    "bst": r["bst"],
                    "abilities": json.loads(r["abilities_json"]),
                    "tier": r["tier"],
                    "doubles_tier": r["doubles_tier"],
                    "is_restricted": bool(r["is_restricted"]),
                    "is_paradox": bool(r["is_paradox"]),
                    "is_sublegend": bool(r["is_sublegend"]),
                    "is_gen9_legal": r["is_nonstandard"] == "",
                    "is_mega": bool(r["is_mega"]),
                    "is_champions_new_mega": bool(r["is_champions_new_mega"]),
                    "is_champions_legal": bool(r["is_champions_legal"]),
                    "is_champions_regmb_legal": bool(r["is_champions_regmb_legal"]),
                    "champions_tier": r["champions_tier"],
                    "heightm": r["heightm"],
                    "weightkg": r["weightkg"],
                    "genus_zh": r["genus_zh"],
                    "genus_en": r["genus_en"],
                    "speed_tiers": json.loads(r["speed_tiers_json"]),
                    "champions_speed_tiers": json.loads(r["champions_speed_tiers_json"]),
                    "required_items": json.loads(r["required_items_json"]),
                }
            )
        return {"total": total, "items": items}

    def get_pokemon_detail(self, key: str) -> Optional[dict[str, Any]]:
        eid = to_english_id("species", key)
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM pokemon WHERE id = ? OR LOWER(name_en) = LOWER(?) OR name_zh = ? LIMIT 1",
                (eid, key, key),
            ).fetchone()
            if r is None:
                return None

            def _fetch_moves(ids: list[str]) -> list[dict[str, Any]]:
                if not ids:
                    return []
                placeholders = ",".join("?" for _ in ids)
                mrows = conn.execute(
                    f"""SELECT id, name_en, name_zh, type_en, type_zh, category, base_power, accuracy, pp, priority,
                               vgc_common, is_spread, is_protect, is_speed_control, short_desc_en, short_desc_zh,
                               is_champions_legal, is_champions_changed, champions_bp, champions_acc, champions_pp,
                               champions_note_zh, champions_note_en
                        FROM moves WHERE id IN ({placeholders})
                        ORDER BY vgc_common DESC, base_power DESC, name_en ASC""",
                    ids,
                ).fetchall()
                return [dict(mr) for mr in mrows]

            learnset = _fetch_moves(json.loads(r["gen9_learnset_json"]))
            champions_learnset = _fetch_moves(json.loads(r["champions_learnset_json"]))
            return {
                "id": r["id"],
                "num": r["num"],
                "gen": r["gen"],
                "name_en": r["name_en"],
                "name_zh": r["name_zh"],
                "base_species": r["base_species"],
                "forme": r["forme"],
                "sprite_id": r["sprite_id"],
                "types_en": [x for x in (r["type1_en"], r["type2_en"]) if x],
                "types_zh": [x for x in (r["type1_zh"], r["type2_zh"]) if x],
                "stats": {
                    "hp": r["hp"], "atk": r["atk"], "def": r["def"],
                    "spa": r["spa"], "spd": r["spd"], "spe": r["spe"],
                },
                "bst": r["bst"],
                "abilities": json.loads(r["abilities_json"]),
                "tier": r["tier"],
                "doubles_tier": r["doubles_tier"],
                "is_restricted": bool(r["is_restricted"]),
                "is_paradox": bool(r["is_paradox"]),
                "is_sublegend": bool(r["is_sublegend"]),
                "is_gen9_legal": r["is_nonstandard"] == "",
                "is_mega": bool(r["is_mega"]),
                "is_champions_new_mega": bool(r["is_champions_new_mega"]),
                "is_champions_legal": bool(r["is_champions_legal"]),
                "is_champions_regmb_legal": bool(r["is_champions_regmb_legal"]),
                "champions_tier": r["champions_tier"],
                "heightm": r["heightm"],
                "weightkg": r["weightkg"],
                "color_en": r["color_en"],
                "color_zh": r["color_zh"],
                "egg_groups": json.loads(r["egg_groups_json"]),
                "gender_ratio": json.loads(r["gender_ratio_json"]),
                "prevo_en": r["prevo_en"],
                "prevo_zh": r["prevo_zh"],
                "evos": json.loads(r["evos_json"]),
                "evo_condition": r["evo_condition"],
                "other_formes": json.loads(r["other_formes_json"]),
                "required_items": json.loads(r["required_items_json"]),
                "genus_zh": r["genus_zh"],
                "genus_en": r["genus_en"],
                "flavor_zh": r["flavor_zh"],
                "flavor_en": r["flavor_en"],
                "weaknesses": json.loads(r["weaknesses_json"]),
                "speed_tiers": json.loads(r["speed_tiers_json"]),
                "champions_speed_tiers": json.loads(r["champions_speed_tiers_json"]),
                "learnset": learnset,
                "champions_learnset": champions_learnset,
            }

    def query_moves(
        self,
        *,
        q: str = "",
        type_filter: str = "",
        category: str = "",
        tag: str = "",
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        where = ["1=1"]
        params: list[Any] = []
        if q.strip():
            like = f"%{q.strip()}%"
            where.append("(LOWER(name_en) LIKE LOWER(?) OR name_zh LIKE ? OR LOWER(short_desc_en) LIKE LOWER(?) OR short_desc_zh LIKE ?)")
            params.extend([like, like, like, like])
        if type_filter.strip():
            tf = type_filter.strip()
            where.append("(LOWER(type_en) = LOWER(?) OR type_zh = ?)")
            params.extend([tf, tf])
        if category.strip():
            where.append("LOWER(category) = LOWER(?)")
            params.append(category.strip())
        if tag == "vgc":
            where.append("vgc_common = 1")
        elif tag == "spread":
            where.append("is_spread = 1")
        elif tag == "protect":
            where.append("is_protect = 1")
        elif tag == "speed":
            where.append("is_speed_control = 1")
        elif tag == "priority":
            where.append("priority > 0")
        elif tag == "champions_changed":
            where.append("is_champions_changed = 1")
        elif tag == "champions_legal":
            where.append("is_champions_legal = 1")

        where_sql = " AND ".join(where)
        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM moves WHERE {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"""SELECT * FROM moves WHERE {where_sql}
                    ORDER BY vgc_common DESC, is_champions_changed DESC, base_power DESC, name_en ASC
                    LIMIT ? OFFSET ?""",
                params + [int(limit), int(offset)],
            ).fetchall()
        return {"total": total, "items": [dict(r) for r in rows]}

    def query_items(
        self,
        *,
        q: str = "",
        category: str = "",
        vgc_only: bool = False,
        champions_only: bool = False,
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        where = ["1=1"]
        params: list[Any] = []
        if q.strip():
            like = f"%{q.strip()}%"
            where.append("(LOWER(name_en) LIKE LOWER(?) OR name_zh LIKE ? OR LOWER(short_desc_en) LIKE LOWER(?) OR short_desc_zh LIKE ? OR LOWER(mega_target_en) LIKE LOWER(?) OR mega_target_zh LIKE ?)")
            params.extend([like, like, like, like, like, like])
        if category.strip():
            where.append("category = ?")
            params.append(category.strip())
        if vgc_only:
            where.append("vgc_common = 1")
        if champions_only:
            where.append("is_champions_legal = 1")
        where_sql = " AND ".join(where)
        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM items WHERE {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"""SELECT * FROM items WHERE {where_sql}
                    ORDER BY vgc_common DESC, is_mega_stone DESC, name_en ASC
                    LIMIT ? OFFSET ?""",
                params + [int(limit), int(offset)],
            ).fetchall()
        return {"total": total, "items": [dict(r) for r in rows]}

    def query_abilities(
        self,
        *,
        q: str = "",
        vgc_only: bool = False,
        champions_new_only: bool = False,
        limit: int = 60,
        offset: int = 0,
    ) -> dict[str, Any]:
        where = ["1=1"]
        params: list[Any] = []
        if q.strip():
            like = f"%{q.strip()}%"
            where.append("(LOWER(name_en) LIKE LOWER(?) OR name_zh LIKE ? OR LOWER(short_desc_en) LIKE LOWER(?) OR short_desc_zh LIKE ?)")
            params.extend([like, like, like, like])
        if vgc_only:
            where.append("vgc_common = 1")
        if champions_new_only:
            where.append("is_champions_new = 1")
        where_sql = " AND ".join(where)
        with self._connect() as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM abilities WHERE {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"""SELECT * FROM abilities WHERE {where_sql}
                    ORDER BY is_champions_new DESC, rating DESC, name_en ASC
                    LIMIT ? OFFSET ?""",
                params + [int(limit), int(offset)],
            ).fetchall()
        return {"total": total, "items": [dict(r) for r in rows]}

    def list_formats(self, *, vgc_only: bool = False, champions_only: bool = False) -> list[dict[str, Any]]:
        clauses = []
        if vgc_only:
            clauses.append("picked_size = 4")
        if champions_only:
            clauses.append("is_champions = 1")
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM formats {where} ORDER BY priority_order ASC, id ASC"
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "name_en": r["name_en"],
                    "name_zh": r["name_zh"],
                    "mod": r["mod"],
                    "game_type": r["game_type"],
                    "team_size": r["team_size"],
                    "picked_size": r["picked_size"],
                    "level_cap": r["level_cap"],
                    "restricted_limit": r["restricted_limit"],
                    "ots_default": bool(r["ots_default"]),
                    "is_champions": bool(r["is_champions"]),
                    "gimmick": r["gimmick"],
                    "stat_system": r["stat_system"],
                    "legal_pokemon_count": r["legal_pokemon_count"],
                    "legal_mega_count": r["legal_mega_count"],
                    "ruleset": json.loads(r["ruleset_json"]),
                    "banlist": json.loads(r["banlist_json"]),
                    "restricted": json.loads(r["restricted_json"]),
                    "summary_zh": r["summary_zh"],
                    "summary_en": r["summary_en"],
                }
            )
        return out

    def query_teams(self, *, format_filter: str = "", regulation: str = "", q: str = "") -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM teams ORDER BY regulation ASC, team_id ASC").fetchall()
        out = []
        q_low = q.strip().lower()
        for r in rows:
            fmts = json.loads(r["formats_json"])
            species = json.loads(r["species_json"])
            if format_filter and format_filter not in fmts:
                continue
            if regulation and regulation.lower() not in r["regulation"].lower():
                continue
            if q_low:
                hay = f"{r['name_zh']} {r['name_en']} {r['archetype']} {' '.join(s['zh'] + ' ' + s['en'] for s in species)}".lower()
                if q_low not in hay:
                    continue
            out.append(
                {
                    "team_id": r["team_id"],
                    "display_name": r["display_name"],
                    "name_zh": r["name_zh"],
                    "name_en": r["name_en"],
                    "archetype": r["archetype"],
                    "regulation": r["regulation"],
                    "formats": fmts,
                    "species": species,
                    "description_zh": r["description_zh"],
                    "description_en": r["description_en"],
                    "paste": r["paste"],
                }
            )
        return out

    def list_natures(self) -> list[dict[str, str]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, name_en, name_zh, plus_stat, minus_stat FROM natures ORDER BY id ASC").fetchall()
        return [dict(r) for r in rows]

    def get_type_chart(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT atk_type_en, atk_type_zh, def_type_en, def_type_zh, multiplier FROM type_chart"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_i18n_lookup_maps(self) -> dict[str, dict[str, dict[str, str]]]:
        """Return fast full zh<->en lookup dictionaries for species, moves, items, abilities, types, natures."""
        maps: dict[str, dict[str, dict[str, str]]] = {
            "species": {}, "moves": {}, "items": {}, "abilities": {}, "types": {}, "natures": {},
        }
        with self._connect() as conn:
            for tbl, key_name in (("pokemon", "species"), ("moves", "moves"), ("items", "items"), ("abilities", "abilities")):
                for r in conn.execute(f"SELECT id, name_en, name_zh FROM {tbl}").fetchall():
                    pair = {"en": r["name_en"], "zh": r["name_zh"]}
                    maps[key_name][r["id"]] = pair
                    maps[key_name][r["name_en"].lower()] = pair
                    maps[key_name][r["name_zh"]] = pair
            for r in conn.execute("SELECT DISTINCT atk_type_en, atk_type_zh FROM type_chart").fetchall():
                pair = {"en": r["atk_type_en"], "zh": r["atk_type_zh"]}
                maps["types"][r["atk_type_en"].lower()] = pair
                maps["types"][r["atk_type_zh"]] = pair
            maps["types"]["stellar"] = {"en": "Stellar", "zh": "星晶"}
            maps["types"]["星晶"] = {"en": "Stellar", "zh": "星晶"}
            for r in conn.execute("SELECT id, name_en, name_zh, plus_stat, minus_stat FROM natures").fetchall():
                pair = {"en": r["name_en"], "zh": r["name_zh"], "plus": r["plus_stat"], "minus": r["minus_stat"]}
                maps["natures"][r["id"]] = pair
                maps["natures"][r["name_en"].lower()] = pair
                maps["natures"][r["name_zh"]] = pair
        return maps

    def all_datalist_items(self, category: str) -> list[dict[str, str]]:
        """Return full un-truncated bilingual autocomplete entries for datalists."""
        with self._connect() as conn:
            if category == "species":
                rows = conn.execute(
                    "SELECT id, name_en, name_zh, sprite_id FROM pokemon WHERE is_nonstandard IN ('', 'Past', 'Future') ORDER BY bst DESC, num ASC"
                ).fetchall()
                return [{"id": r["id"], "en": r["name_en"], "zh": r["name_zh"], "sprite_id": r["sprite_id"]} for r in rows]
            if category == "moves":
                rows = conn.execute(
                    "SELECT id, name_en, name_zh FROM moves ORDER BY vgc_common DESC, base_power DESC, name_en ASC"
                ).fetchall()
                return [{"id": r["id"], "en": r["name_en"], "zh": r["name_zh"]} for r in rows]
            if category == "items":
                rows = conn.execute(
                    "SELECT id, name_en, name_zh FROM items ORDER BY vgc_common DESC, name_en ASC"
                ).fetchall()
                return [{"id": r["id"], "en": r["name_en"], "zh": r["name_zh"]} for r in rows]
            if category == "abilities":
                rows = conn.execute(
                    "SELECT id, name_en, name_zh FROM abilities ORDER BY rating DESC, name_en ASC"
                ).fetchall()
                return [{"id": r["id"], "en": r["name_en"], "zh": r["name_zh"]} for r in rows]
        return []
