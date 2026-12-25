"""Bilingual Visual VGC Team Builder service: catalog search, Lv.50 stats, paste I/O, validation & storage."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Optional

from poke_env.data import GenData
from poke_env.teambuilder import Teambuilder

from vgc_rl.config import DEFAULT_SHOWDOWN_DIR, PROJECT_ROOT
from vgc_rl.i18n import (
    _load_lexicon,
    get_ability_pair,
    get_item_pair,
    get_move_pair,
    get_nature_pair,
    get_species_pair,
    get_type_pair,
    norm_key,
    to_english_id,
)
from vgc_rl.teams import TeamEntry, TeamPool, paste_to_packed, validate_team_with_showdown

CUSTOM_TEAMS_DIR = PROJECT_ROOT / "data" / "teams" / "custom"

NATURE_MODIFIERS: dict[str, tuple[Optional[str], Optional[str]]] = {
    "hardy": (None, None),
    "lonely": ("atk", "def"),
    "brave": ("atk", "spe"),
    "adamant": ("atk", "spa"),
    "naughty": ("atk", "spd"),
    "bold": ("def", "atk"),
    "docile": (None, None),
    "relaxed": ("def", "spe"),
    "impish": ("def", "spa"),
    "lax": ("def", "spd"),
    "timid": ("spe", "atk"),
    "hasty": ("spe", "def"),
    "serious": (None, None),
    "jolly": ("spe", "spa"),
    "naive": ("spe", "spd"),
    "modest": ("spa", "atk"),
    "mild": ("spa", "def"),
    "quiet": ("spa", "spe"),
    "bashful": (None, None),
    "rash": ("spa", "spd"),
    "calm": ("spd", "atk"),
    "gentle": ("spd", "def"),
    "sassy": ("spd", "spe"),
    "careful": ("spd", "spa"),
    "quirky": (None, None),
}

STAT_KEYS = ("hp", "atk", "def", "spa", "spd", "spe")
EV_LABELS = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")


def compute_lv50_stats(
    species: str,
    evs: dict[str, int],
    ivs: dict[str, int],
    nature: str = "Serious",
    level: int = 50,
) -> dict[str, int]:
    """Compute exact official Gen 9 Level-50 stats for a Pokemon configuration."""
    dex = GenData.from_gen(9).pokedex
    sp_id = to_english_id("species", species)
    entry = dex.get(sp_id) or dex.get(norm_key(species)) or {}
    base = entry.get("baseStats") or {"hp": 80, "atk": 80, "def": 80, "spa": 80, "spd": 80, "spe": 80}

    nat_key = to_english_id("natures", nature)
    plus_s, minus_s = NATURE_MODIFIERS.get(nat_key, (None, None))

    out: dict[str, int] = {}
    for sk in STAT_KEYS:
        b = int(base.get(sk, 80))
        ev = int(max(0, min(252, evs.get(sk, 0))))
        iv = int(max(0, min(31, ivs.get(sk, 31))))
        core = math.floor(((2 * b + iv + ev // 4) * level) / 100)
        if sk == "hp":
            out[sk] = 1 if b == 1 else core + level + 10
        else:
            val = core + 5
            if sk == plus_s:
                val = math.floor(val * 1.1)
            elif sk == minus_s:
                val = math.floor(val * 0.9)
            out[sk] = val
    return out


class TeamBuilderService:
    """Manages built-in + custom VGC teams, bilingual catalog search, and Showdown validation."""

    def __init__(self, custom_dir: Path = CUSTOM_TEAMS_DIR) -> None:
        self.custom_dir = Path(custom_dir)
        self.custom_dir.mkdir(parents=True, exist_ok=True)
        self._gen_data = GenData.from_gen(9)

    def _safe_team_id(self, name: str) -> str:
        slug = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff-]+", "_", name.strip()).strip("_")
        return slug[:48] or "custom_team"

    def list_all_teams(self) -> list[dict[str, Any]]:
        """Return both built-in starter teams and user-saved custom teams."""
        results: list[dict[str, Any]] = []
        default_pool = TeamPool.load_default()
        for t in default_pool.teams:
            results.append(
                {
                    "team_id": t.team_id,
                    "display_name": t.display_name,
                    "name_zh": t.get_name("zh"),
                    "name_en": t.get_name("en"),
                    "archetype": t.archetype,
                    "is_custom": False,
                    "paste": t.paste,
                    "slots": self.paste_to_slots(t.paste),
                }
            )

        for meta_file in sorted(self.custom_dir.glob("*.json")):
            try:
                raw = json.loads(meta_file.read_text(encoding="utf-8"))
                paste = raw["paste"]
                results.append(
                    {
                        "team_id": raw["team_id"],
                        "display_name": raw.get("display_name", raw["team_id"]),
                        "name_zh": raw.get("name_zh", raw.get("display_name", raw["team_id"])),
                        "name_en": raw.get("name_en", raw.get("display_name", raw["team_id"])),
                        "archetype": raw.get("archetype", "custom"),
                        "is_custom": True,
                        "paste": paste,
                        "slots": self.paste_to_slots(paste),
                    }
                )
            except Exception:
                continue
        return results

    def get_team_entry(self, team_id: str) -> TeamEntry:
        default_pool = TeamPool.load_default()
        if team_id in default_pool.ids:
            return default_pool[team_id]
        meta_file = self.custom_dir / f"{team_id}.json"
        if meta_file.exists():
            raw = json.loads(meta_file.read_text(encoding="utf-8"))
            paste = raw["paste"].strip()
            disp = raw.get("display_name", team_id)
            return TeamEntry(
                team_id=team_id,
                display_name=disp,
                display_name_zh=raw.get("name_zh", disp),
                display_name_en=raw.get("name_en", disp),
                archetype=raw.get("archetype", "custom"),
                paste=paste,
                packed=paste_to_packed(paste),
            )
        raise KeyError(f"Team '{team_id}' not found.")

    def save_custom_team(
        self,
        *,
        name_zh: str,
        name_en: str = "",
        paste: Optional[str] = None,
        slots: Optional[list[dict[str, Any]]] = None,
        team_id: Optional[str] = None,
        archetype: str = "custom",
    ) -> dict[str, Any]:
        if paste is None and slots is not None:
            paste = self.slots_to_paste(slots)
        if not paste or not paste.strip():
            raise ValueError("Team paste or slots must be non-empty.")

        paste = paste.strip()
        # Verify parseability
        packed = paste_to_packed(paste)
        tid = self._safe_team_id(team_id or name_en or name_zh)
        if not tid.startswith("custom_"):
            tid = f"custom_{tid}"
        en_lbl = name_en.strip() or name_zh.strip()
        zh_lbl = name_zh.strip() or en_lbl
        disp = f"{en_lbl} ({zh_lbl})" if en_lbl != zh_lbl else zh_lbl

        payload = {
            "team_id": tid,
            "display_name": disp,
            "name_zh": zh_lbl,
            "name_en": en_lbl,
            "archetype": archetype,
            "paste": paste,
            "packed": packed,
        }
        (self.custom_dir / f"{tid}.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        (self.custom_dir / f"{tid}.txt").write_text(paste, encoding="utf-8")
        payload["is_custom"] = True
        payload["slots"] = self.paste_to_slots(paste)
        return payload

    def delete_custom_team(self, team_id: str) -> bool:
        jf = self.custom_dir / f"{team_id}.json"
        tf = self.custom_dir / f"{team_id}.txt"
        deleted = False
        if jf.exists():
            jf.unlink()
            deleted = True
        if tf.exists():
            tf.unlink()
        return deleted

    def paste_to_slots(self, paste: str) -> list[dict[str, Any]]:
        """Parse a Showdown paste into structured bilingual slot dicts for visual editing."""
        mons = Teambuilder.parse_showdown_team(paste.strip())
        slots: list[dict[str, Any]] = []
        for mon in mons[:6]:
            sp_raw = mon.species or mon.nickname or ""
            sp_zh, sp_en = get_species_pair(sp_raw)
            it_zh, it_en = get_item_pair(mon.item) if mon.item else ("", "")
            ab_zh, ab_en = get_ability_pair(mon.ability) if mon.ability else ("", "")
            tt_zh, tt_en = get_type_pair(mon.tera_type) if mon.tera_type else ("", "")
            nat_zh, nat_en = get_nature_pair(mon.nature or "Serious")

            evs_arr = mon.evs or [0, 0, 0, 0, 0, 0]
            ivs_arr = mon.ivs or [31, 31, 31, 31, 31, 31]
            evs_d = {STAT_KEYS[i]: int(evs_arr[i]) for i in range(6)}
            ivs_d = {STAT_KEYS[i]: int(ivs_arr[i]) for i in range(6)}

            mv_list = []
            for m in (mon.moves or [])[:4]:
                m_zh, m_en = get_move_pair(m)
                mv_list.append({"id": norm_key(m), "en": m_en, "zh": m_zh})
            while len(mv_list) < 4:
                mv_list.append({"id": "", "en": "", "zh": ""})

            stats50 = compute_lv50_stats(sp_en, evs_d, ivs_d, nat_en, level=mon.level or 50)
            slots.append(
                {
                    "species_en": sp_en,
                    "species_zh": sp_zh,
                    "item_en": it_en,
                    "item_zh": it_zh,
                    "ability_en": ab_en,
                    "ability_zh": ab_zh,
                    "tera_type_en": tt_en,
                    "tera_type_zh": tt_zh,
                    "nature_en": nat_en,
                    "nature_zh": nat_zh,
                    "level": int(mon.level or 50),
                    "evs": evs_d,
                    "ivs": ivs_d,
                    "moves": mv_list,
                    "stats_lv50": stats50,
                }
            )
        return slots

    def slots_to_paste(self, slots: list[dict[str, Any]]) -> str:
        """Convert structured slot dicts (supporting either Chinese or English names) to Showdown paste."""
        blocks: list[str] = []
        for s in slots[:6]:
            sp_in = (s.get("species_en") or s.get("species_zh") or "").strip()
            if not sp_in:
                continue
            _, sp_en = get_species_pair(sp_in)
            it_in = (s.get("item_en") or s.get("item_zh") or "").strip()
            _, it_en = get_item_pair(it_in) if it_in else ("", "")
            ab_in = (s.get("ability_en") or s.get("ability_zh") or "").strip()
            _, ab_en = get_ability_pair(ab_in) if ab_in else ("", "")
            tt_in = (s.get("tera_type_en") or s.get("tera_type_zh") or "").strip()
            _, tt_en = get_type_pair(tt_in) if tt_in else ("", "")
            nat_in = (s.get("nature_en") or s.get("nature_zh") or "Serious").strip()
            _, nat_en = get_nature_pair(nat_in)
            level = int(s.get("level", 50) or 50)

            lines = [f"{sp_en} @ {it_en}" if it_en else sp_en]
            if ab_en:
                lines.append(f"Ability: {ab_en}")
            lines.append(f"Level: {level}")
            if tt_en:
                lines.append(f"Tera Type: {tt_en}")

            evs = s.get("evs") or {}
            ev_parts = [f"{int(evs.get(k, 0))} {lbl}" for k, lbl in zip(STAT_KEYS, EV_LABELS) if int(evs.get(k, 0)) > 0]
            if ev_parts:
                lines.append("EVs: " + " / ".join(ev_parts))

            lines.append(f"{nat_en} Nature")

            ivs = s.get("ivs") or {}
            iv_parts = [f"{int(ivs.get(k, 31))} {lbl}" for k, lbl in zip(STAT_KEYS, EV_LABELS) if int(ivs.get(k, 31)) != 31]
            if iv_parts:
                lines.append("IVs: " + " / ".join(iv_parts))

            for mv in (s.get("moves") or [])[:4]:
                mv_in = (mv.get("en") or mv.get("zh") or "").strip() if isinstance(mv, dict) else str(mv).strip()
                if mv_in:
                    _, mv_en = get_move_pair(mv_in)
                    lines.append(f"- {mv_en}")
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def validate_paste(
        self,
        paste: str,
        battle_format: str = "gen9vgc2025regi",
    ) -> dict[str, Any]:
        try:
            packed = paste_to_packed(paste)
        except Exception as exc:
            return {"valid": False, "errors": [f"Team paste parse error: {exc}"], "format": battle_format}
        dummy = TeamEntry("tmp", "tmp", "custom", paste, packed)
        ok, msg = validate_team_with_showdown(dummy, battle_format=battle_format, showdown_dir=DEFAULT_SHOWDOWN_DIR)
        errors = [ln.strip() for ln in msg.splitlines() if ln.strip()] if not ok else []
        return {"valid": ok, "errors": errors, "format": battle_format}

    def get_species_details(self, species: str) -> dict[str, Any]:
        """Return Gen 9 Pokedex base stats, types, legal abilities, and learnset for UI auto-fill."""
        sp_id = to_english_id("species", species)
        dex = self._gen_data.pokedex
        entry = dex.get(sp_id) or dex.get(norm_key(species))
        if not entry:
            return {"found": False, "species": species}

        sp_zh, sp_en = get_species_pair(entry.get("name", species))
        types = []
        for t in entry.get("types", []):
            tz, te = get_type_pair(t)
            types.append({"en": te, "zh": tz})

        abilities = []
        for ab in entry.get("abilities", {}).values():
            az, ae = get_ability_pair(ab)
            abilities.append({"id": norm_key(ab), "en": ae, "zh": az})

        learnset_ids = sorted(self._gen_data.obtain_learnset(sp_id, 9))
        moves = []
        for mid in learnset_ids:
            mz, me = get_move_pair(mid)
            moves.append({"id": mid, "en": me, "zh": mz})

        return {
            "found": True,
            "id": sp_id,
            "en": sp_en,
            "zh": sp_zh,
            "base_stats": entry.get("baseStats", {}),
            "types": types,
            "abilities": abilities,
            "learnset": moves,
        }

    def search_catalog(self, category: str, query: str = "", limit: int = 30) -> list[dict[str, str]]:
        """Search species/moves/abilities/items/types/natures by Chinese OR English substring."""
        lex = _load_lexicon().get(category, {})
        q = query.strip().lower()
        q_norm = norm_key(query)
        seen_en: set[str] = set()
        matches: list[tuple[int, dict[str, str]]] = []

        for key, pair in lex.items():
            en = pair.get("en", "")
            zh = pair.get("zh", "")
            if en in seen_en:
                continue
            if not q:
                seen_en.add(en)
                matches.append((0, {"id": key, "en": en, "zh": zh}))
                if len(matches) >= limit:
                    break
                continue
            en_l = en.lower()
            score = 99
            if q == zh or q == en_l or (q_norm and q_norm == key):
                score = 0
            elif zh.startswith(q) or en_l.startswith(q):
                score = 1
            elif q in zh or q in en_l or (q_norm and q_norm in key):
                score = 2
            if score < 99:
                seen_en.add(en)
                matches.append((score, {"id": key, "en": en, "zh": zh}))

        matches.sort(key=lambda x: (x[0], len(x[1]["en"])))
        return [m[1] for m in matches[:limit]]
