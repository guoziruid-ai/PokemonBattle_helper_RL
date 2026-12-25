"""VGC team pool management, Showdown paste conversion, and CLI legality verification."""

from __future__ import annotations

import importlib.util
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

from poke_env.teambuilder import Teambuilder

from vgc_rl.config import DEFAULT_SHOWDOWN_DIR, PROJECT_ROOT
from vgc_rl.i18n import (
    LangMode,
    tr_ability,
    tr_item,
    tr_move,
    tr_nature,
    tr_species,
    tr_type,
)


@dataclass(frozen=True)
class TeamEntry:
    team_id: str
    display_name: str
    archetype: str
    paste: str
    packed: str
    display_name_zh: str = ""
    display_name_en: str = ""

    def get_name(self, lang: LangMode = "bilingual") -> str:
        zh = self.display_name_zh or self.display_name
        en = self.display_name_en or self.display_name
        if lang == "zh":
            return zh
        if lang == "en":
            return en
        return self.display_name

    def describe_roster(self, lang: LangMode = "bilingual") -> list[str]:
        """Return localized roster summary lines for all 6 Pokemon in this team."""
        mons = Teambuilder.parse_showdown_team(self.paste)
        lines: list[str] = []
        for idx, mon in enumerate(mons, start=1):
            sp_raw = mon.species or mon.nickname or "?"
            sp = tr_species(sp_raw, lang)
            item = tr_item(mon.item, lang) if mon.item else "-"
            ab = tr_ability(mon.ability, lang) if mon.ability else "-"
            tera = tr_type(mon.tera_type, lang) if mon.tera_type else "-"
            nat = tr_nature(mon.nature, lang) if mon.nature else "-"
            mvs = ", ".join(tr_move(m, lang) for m in (mon.moves or [])[:4])
            lines.append(f"{idx}. {sp} @ {item} | {ab} | Tera:{tera} | {nat} | [{mvs}]")
        return lines


def paste_to_packed(paste: str) -> str:
    mons = Teambuilder.parse_showdown_team(paste.strip())
    if len(mons) == 0:
        raise ValueError("Parsed 0 Pokemon from Showdown team paste.")
    return Teambuilder.join_team(mons)


class FixedTeamBuilder(Teambuilder):
    """Always yields one fixed VGC team."""

    def __init__(self, team_entry: TeamEntry) -> None:
        self.team_entry = team_entry

    def yield_team(self) -> str:
        return self.team_entry.packed


class PoolTeamBuilder(Teambuilder):
    """Samples a team from a TeamPool (uniformly or by custom Nash/meta weights)."""

    def __init__(
        self,
        pool: "TeamPool",
        weights: Optional[list[float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.pool = pool
        self.weights = weights
        self._rng = random.Random(seed)
        self.last_team: Optional[TeamEntry] = None

    def yield_team(self) -> str:
        teams = self.pool.teams
        if self.weights is not None:
            chosen = self._rng.choices(teams, weights=self.weights, k=1)[0]
        else:
            chosen = self._rng.choice(teams)
        self.last_team = chosen
        return chosen.packed


class TeamPool:
    """Collection of named VGC teams for training and Meta analysis."""

    def __init__(self, entries: Iterable[TeamEntry]) -> None:
        self.teams: list[TeamEntry] = list(entries)
        if not self.teams:
            raise ValueError("TeamPool must contain at least one team.")
        self._by_id: dict[str, TeamEntry] = {t.team_id: t for t in self.teams}

    def __len__(self) -> int:
        return len(self.teams)

    def __getitem__(self, key: str | int) -> TeamEntry:
        if isinstance(key, int):
            return self.teams[key]
        return self._by_id[key]

    @property
    def ids(self) -> list[str]:
        return [t.team_id for t in self.teams]

    @classmethod
    def load_default(cls) -> "TeamPool":
        teams_file = PROJECT_ROOT / "data" / "teams" / "vgc_gen9_teams.py"
        spec = importlib.util.spec_from_file_location("vgc_gen9_teams", teams_file)
        if spec is None or spec.loader is None:
            raise FileNotFoundError(f"Could not load default teams module at {teams_file}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        entries = []
        for tid, info in mod.SAMPLE_VGC_TEAMS.items():
            paste = info["paste"].strip()
            disp = info.get("display_name", tid)
            # Extract clean EN / ZH names if formatted like "English Name (中文名)"
            en_name = disp.split("(")[0].strip() if "(" in disp else disp
            zh_name = disp.split("(")[1].rstrip(")").strip() if "(" in disp else disp
            entries.append(
                TeamEntry(
                    team_id=tid,
                    display_name=disp,
                    display_name_zh=zh_name,
                    display_name_en=en_name,
                    archetype=info.get("archetype", "unknown"),
                    paste=paste,
                    packed=paste_to_packed(paste),
                )
            )
        return cls(entries)

    @classmethod
    def from_paste_directory(cls, directory: str | Path) -> "TeamPool":
        entries = []
        for path in sorted(Path(directory).glob("*.txt")):
            paste = path.read_text(encoding="utf-8").strip()
            if not paste:
                continue
            entries.append(
                TeamEntry(
                    team_id=path.stem,
                    display_name=path.stem,
                    archetype="custom",
                    paste=paste,
                    packed=paste_to_packed(paste),
                )
            )
        return cls(entries)


def validate_team_with_showdown(
    team: TeamEntry,
    battle_format: str = "gen9vgc2025regi",
    showdown_dir: str | Path = DEFAULT_SHOWDOWN_DIR,
) -> tuple[bool, str]:
    """Validate a team against the local Pokemon Showdown TeamValidator engine."""
    sd_dir = Path(showdown_dir)
    validator_js = (
        "const fs = require('fs');"
        "const {Teams} = require('./dist/sim/teams.js');"
        "const {TeamValidator} = require('./dist/sim/team-validator.js');"
        "const fmt = process.argv[1];"
        "const raw = fs.readFileSync(0, 'utf8');"
        "const parsed = Teams.import(raw);"
        "const problems = TeamValidator.get(fmt).validateTeam(parsed);"
        "if (problems && problems.length) { console.error(problems.join('\\n')); process.exit(1); }"
        "process.exit(0);"
    )
    run_kwargs: dict = {
        "input": team.packed.encode("utf-8"),
        "cwd": str(sd_dir),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": 15,
    }
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

    proc = subprocess.run(
        ["node", "-e", validator_js, battle_format],
        **run_kwargs,
    )
    output = (proc.stdout + proc.stderr).decode("utf-8", errors="replace").strip()
    return proc.returncode == 0, output
