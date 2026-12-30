"""Direct local Pokemon Showdown Battle Bridge with Exact RNG Telemetry & O(1) Turn Rollback.

Launches ``tools/showdown_sim_worker.js`` against our compiled ``external/pokemon-showdown``
engine and synchronizes authentic ``poke-env`` ``DoubleBattle`` objects for both P1 and P2.

Advantages over WebSocket-only stepping for interactive L2 simulation:
- Exact ground-truth Showdown PRNG rolls captured for every turn (16-roll 85%-100% damage tier,
  accuracy roll/100, crit roll/den, secondary flinch/status/stat-drop rolls, consecutive Protect
  1/3^k rolls, status immobilize checks, and 50/50 speed ties).
- Instantaneous O(1) rollback to ANY past decision step (Team Preview, any mid-battle turn, or
  even after battle completion) via ``Battle.toJSON()`` / ``Battle.fromJSON()``.
- Full support for both Gen 9 Scarlet/Violet VGC (Terastallization) and Pokémon Champions
  VGC 2026 Reg M-D / Reg M-B (Omni Ring Mega Evolution & SP stats).
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from poke_env.battle.double_battle import DoubleBattle
from poke_env.data import GenData
from poke_env.teambuilder import Teambuilder

from vgc_rl.config import DEFAULT_SHOWDOWN_DIR, PROJECT_ROOT
from vgc_rl.env.vgc_env import VGCDoublesEnv
from vgc_rl.teams import TeamEntry
from vgc_rl.vgc_mechanics import (
    _norm_id,
    get_format_brought_size,
    get_mega_target_species,
    has_team_mega_evolved,
    is_mega_species,
)

WORKER_SCRIPT_PATH = PROJECT_ROOT / "tools" / "showdown_sim_worker.js"


def _apply_showteam_packed(b: DoubleBattle, role: str, packed_str: str) -> None:
    """Populate OTS moves/item/ability/tera from a Showdown packed team string (mirrors poke-env Player)."""
    if not packed_str:
        return
    try:
        tb_team = Teambuilder.parse_packed_team(packed_str)
    except Exception:
        return
    teampreview_team = (
        b.teampreview_team if role == b.player_role else b.teampreview_opponent_team
    )
    if not teampreview_team:
        return
    is_opp_side = bool(b.player_role and role != b.player_role)
    used_indices: set[int] = set()
    for preview_mon in teampreview_team:
        matched = None
        matched_i = -1
        for i, tb_mon in enumerate(tb_team):
            if i in used_indices:
                continue
            cand = tb_mon.nickname or tb_mon.species or ""
            sp = tb_mon.species or tb_mon.nickname or ""
            if (cand and preview_mon.identifies_as(cand)) or (sp and preview_mon.identifies_as(sp)):
                matched = tb_mon
                matched_i = i
                break
        if matched is None:
            continue
        used_indices.add(matched_i)
        ident_name = matched.nickname or matched.species or preview_mon.species
        try:
            mon = b.get_pokemon(f"{role}: {ident_name}", details=preview_mon._last_details)
            mon._update_from_teambuilder(matched)
            # Even in official VGC OTS, opponent EVs/IVs/Nature remain hidden; never leak or lock 0-EV stats.
            if is_opp_side:
                mon._stats = {}
                mon._evs = None
                mon._ivs = None
                mon._nature = None
        except Exception:
            continue


def _sync_mega_flags(b: DoubleBattle) -> None:
    """Guarantee strict single-Mega state flags on DoubleBattle after protocol/request updates."""
    if has_team_mega_evolved(b.team.values()) or getattr(b, "used_mega_evolve", False):
        b._used_mega_evolve = True
        if isinstance(getattr(b, "_can_mega_evolve", None), list):
            b._can_mega_evolve = [False] * len(b._can_mega_evolve)
    if has_team_mega_evolved(b.opponent_team.values()):
        b._opponent_used_mega_evolve = True


def apply_showdown_protocol_line(
    b: DoubleBattle,
    parts: list[str],
    *,
    ots_mode: bool = True,
) -> bool:
    """Feed one split Showdown protocol line into a poke-env DoubleBattle with full Gen 9 / Champions fidelity.

    Fixes three poke-env 0.17.x bugs:
    1. ``|win|`` and ``|tie`` raise NotImplementedError in AbstractBattle.parse_message() -> explicitly
       invoke ``b.won_by()`` / ``b.tied()`` and preserve the line in ``b._replay_data``.
    2. ``|detailschange|`` / ``|-formechange|`` call ``_update_from_pokedex(..., store_species=False)``,
       leaving opponent Mega Pokemon stuck on base species IDs and stale base-form stats.
    3. ``|-mega|p1a: Mon|BaseSpecies|MegaStone`` passes ``parts[3]`` (base species) instead of ``parts[4]``
       (Mega Stone) to ``mon.mega_evolve()``, corrupting Mega-X/Y/Z forms (e.g. Garchomp-Mega-Z -> Garchomp-Mega).
    """
    if len(parts) < 2:
        return False
    tag = parts[1]
    pokedex = GenData.from_gen(b.gen).pokedex

    if tag == "showteam":
        if ots_mode and len(parts) >= 4:
            _apply_showteam_packed(b, parts[2], "|".join(parts[3:]))
        return True

    if tag == "win":
        b._replay_data.append(parts)
        winner = parts[2].strip() if len(parts) > 2 else ""
        if not b.finished:
            b.won_by(winner)
        return True

    if tag == "tie":
        b._replay_data.append(parts)
        if not b.finished:
            b.tied()
        return True

    if tag == "-mega":
        b._replay_data.append(parts)
        ident = parts[2] if len(parts) > 2 else ""
        base_sp = parts[3] if len(parts) > 3 else ""
        stone = parts[4] if len(parts) > 4 else ""
        my_role = b.player_role or "p1"
        is_own = ident.startswith(my_role)
        if is_own:
            b._used_mega_evolve = True
        else:
            b._opponent_used_mega_evolve = True
        if ident:
            mon = b.get_pokemon(ident)
            # Prefer exact Mega species already set by the preceding |detailschange| line;
            # otherwise resolve canonically from (base_species, mega_stone).
            if is_mega_species(mon.species):
                target_mega = _norm_id(mon.species)
            else:
                target_mega = (
                    get_mega_target_species(base_sp, stone)
                    or get_mega_target_species(mon.species, stone)
                )
            mon.temporary_ability = None
            if target_mega and target_mega in pokedex:
                mon._update_from_pokedex(target_mega, store_species=True)
            if stone:
                mon._item = _norm_id(stone)
            if not is_own:
                mon._stats = {}
        _sync_mega_flags(b)
        return True

    if tag in ("detailschange", "-formechange"):
        b.parse_message(parts)
        if len(parts) >= 4:
            ident = parts[2]
            sp_raw = parts[3].split(",")[0].strip()
            sid = _norm_id(sp_raw)
            my_role = b.player_role or "p1"
            is_own = ident.startswith(my_role)
            if sid in pokedex:
                mon = b.get_pokemon(ident)
                mon._update_from_pokedex(sid, store_species=True)
                if not is_own:
                    mon._stats = {}
            if is_mega_species(sid):
                if is_own:
                    b._used_mega_evolve = True
                else:
                    b._opponent_used_mega_evolve = True
        _sync_mega_flags(b)
        return True

    if tag in ("switch", "drag"):
        b.parse_message(parts)
        if len(parts) >= 4:
            ident = parts[2]
            sp_raw = parts[3].split(",")[0].strip()
            sid = _norm_id(sp_raw)
            my_role = b.player_role or "p1"
            is_own = ident.startswith(my_role)
            if is_mega_species(sid):
                if is_own:
                    b._used_mega_evolve = True
                else:
                    b._opponent_used_mega_evolve = True
            if not is_own:
                mon = b.get_pokemon(ident)
                if not getattr(mon, "_nature", None) and not any(getattr(mon, "_evs", None) or []):
                    mon._stats = {}
        _sync_mega_flags(b)
        return True

    b.parse_message(parts)
    return True


def _build_double_battle(
    *,
    battle_tag: str,
    username: str,
    battle_format: str,
    lines: list[str],
    request: Optional[dict[str, Any]],
    initial_request: Optional[dict[str, Any]] = None,
    tp_picks: Optional[list[int]] = None,
    ots_mode: bool = True,
    opp_role: str = "p2",
    opp_packed: str = "",
) -> DoubleBattle:
    """Reconstruct an exact poke-env DoubleBattle from Showdown protocol lines + active request."""
    logger = logging.getLogger(f"vgc_rl.sim_bridge.{username}")
    logger.setLevel(logging.ERROR)
    b = DoubleBattle(
        battle_tag=battle_tag,
        username=username,
        logger=logger,
        gen=9,
    )
    b._format = battle_format
    need_init_req = bool(
        initial_request is not None
        and not (isinstance(request, dict) and request.get("teamPreview"))
    )
    applied_init_req = False
    applied_showteam = False
    for ln in lines:
        if not ln:
            continue
        parts = ln.split("|")
        tag = parts[1] if len(parts) > 1 else ""
        if tag == "showteam":
            if ots_mode and len(parts) >= 4:
                _apply_showteam_packed(b, parts[2], "|".join(parts[3:]))
                if parts[2] == opp_role:
                    applied_showteam = True
            # Note: DoubleBattle.parse_message does not handle |showteam|; never leak in CTS
            continue
        # Inject initial Team Preview request & OTS sheet right before |start so all 6 roster mons
        # are registered in b.team in exact order before battle turns overwrite active 4.
        if tag == "start":
            if ots_mode and not applied_showteam and opp_packed:
                _apply_showteam_packed(b, opp_role, opp_packed)
                applied_showteam = True
            if need_init_req and not applied_init_req:
                try:
                    b.parse_request(initial_request, strict_battle_tracking=False)
                except Exception:
                    pass
                applied_init_req = True
        try:
            apply_showdown_protocol_line(b, parts, ots_mode=ots_mode)
        except Exception:
            continue
        if tag == "teampreview":
            if ots_mode and not applied_showteam and opp_packed:
                _apply_showteam_packed(b, opp_role, opp_packed)
                applied_showteam = True
            if need_init_req and not applied_init_req:
                try:
                    b.parse_request(initial_request, strict_battle_tracking=False)
                except Exception:
                    pass
                applied_init_req = True
    if ots_mode and not applied_showteam and opp_packed:
        _apply_showteam_packed(b, opp_role, opp_packed)
    if need_init_req and not applied_init_req:
        try:
            b.parse_request(initial_request, strict_battle_tracking=False)
        except Exception:
            pass
    if request is not None:
        try:
            b.parse_request(request, strict_battle_tracking=False)
        except Exception:
            pass
    if tp_picks:
        team_list = list(b.team.values())
        for idx_1 in tp_picks:
            if 1 <= idx_1 <= len(team_list):
                team_list[idx_1 - 1]._selected_in_teampreview = True
    _sync_mega_flags(b)
    return b


def _feed_lines_into_battle(
    b: DoubleBattle,
    lines: list[str],
    request: Optional[dict[str, Any]],
    *,
    ots_mode: bool = True,
) -> None:
    for ln in lines:
        if not ln:
            continue
        parts = ln.split("|")
        try:
            apply_showdown_protocol_line(b, parts, ots_mode=ots_mode)
        except Exception:
            continue
    if request is not None:
        try:
            b.parse_request(request, strict_battle_tracking=False)
        except Exception:
            pass
    _sync_mega_flags(b)


def _action_to_showdown_choice(action: np.ndarray, battle: DoubleBattle) -> str:
    """Convert a discrete (a0, a1) DoublesEnv action to Showdown's choice string (without '/choose ')."""
    order = VGCDoublesEnv.action_to_order(action, battle, fake=False, strict=False)
    msg = str(order.message or "").strip()
    if msg.startswith("/choose "):
        return msg[len("/choose "):].strip()
    if msg.startswith("/"):
        return msg[1:].strip()
    return msg or "default"


@dataclass
class BridgeCheckpointMeta:
    checkpoint_id: str
    p1_tp_picks: list[int] = field(default_factory=list)
    p2_tp_picks: list[int] = field(default_factory=list)
    p1_all_selected_tp: list[int] = field(default_factory=list)


class ShowdownSimBridge:
    """Persistent subprocess driver around ``tools/showdown_sim_worker.js``."""

    def __init__(
        self,
        *,
        battle_format: str,
        p1_team: TeamEntry,
        p2_team: TeamEntry,
        ots_mode: bool = True,
        p1_name: str = "Player1",
        p2_name: str = "Player2",
        showdown_dir: Path = DEFAULT_SHOWDOWN_DIR,
    ) -> None:
        self.battle_format = battle_format
        self.p1_team = p1_team
        self.p2_team = p2_team
        self.ots_mode = bool(ots_mode)
        self.p1_name = p1_name
        self.p2_name = p2_name
        self.showdown_dir = Path(showdown_dir)
        self.battle_tag = f"battle-{battle_format}-local"

        popen_kwargs: dict[str, Any] = {
            "cwd": str(self.showdown_dir),
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "bufsize": 1,
        }
        if hasattr(subprocess, "CREATE_NO_WINDOW"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW

        self._proc = subprocess.Popen(
            ["node", str(WORKER_SCRIPT_PATH)],
            **popen_kwargs,
        )
        self._closed = False
        self._p1_tp_picks: list[int] = []
        self._p2_tp_picks: list[int] = []
        self._p1_all_selected_tp: list[int] = []
        self._p1_to_move: bool = False
        self._p2_to_move: bool = False
        self._ended: bool = False
        self._initial_p1_request: Optional[dict[str, Any]] = None
        self._initial_p2_request: Optional[dict[str, Any]] = None
        self._prng_seed: str = ""
        self._last_rng_events: list[dict[str, Any]] = []
        self._checkpoint_meta: dict[str, BridgeCheckpointMeta] = {}

        self.battle1: DoubleBattle
        self.battle2: DoubleBattle
        self.reset()

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._closed or self._proc.poll() is not None:
            raise RuntimeError("Showdown sim worker process is not running.")
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()
        raw = self._proc.stdout.readline()
        if not raw:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Showdown sim worker terminated unexpectedly: {err}")
        resp = json.loads(raw)
        if not resp.get("ok"):
            raise RuntimeError(str(resp.get("error", "Unknown Showdown worker error")))
        return resp

    def reset(self) -> None:
        self._p1_tp_picks = []
        self._p2_tp_picks = []
        self._p1_all_selected_tp = []
        self._last_rng_events = []
        self._checkpoint_meta.clear()

        resp = self._rpc(
            {
                "cmd": "start",
                "format": self.battle_format,
                "p1_name": self.p1_name,
                "p2_name": self.p2_name,
                "p1_packed": self.p1_team.packed,
                "p2_packed": self.p2_team.packed,
                "ots_mode": self.ots_mode,
            }
        )
        self._ended = bool(resp.get("ended"))
        self._p1_to_move = bool(resp.get("p1_to_move"))
        self._p2_to_move = bool(resp.get("p2_to_move"))
        self._initial_p1_request = resp.get("p1_request")
        self._initial_p2_request = resp.get("p2_request")
        self._prng_seed = str(resp.get("prng_seed") or "")

        self.battle1 = _build_double_battle(
            battle_tag=self.battle_tag,
            username=self.p1_name,
            battle_format=self.battle_format,
            lines=list(resp.get("p1_full_lines") or resp.get("p1_lines") or []),
            request=resp.get("p1_request"),
            ots_mode=self.ots_mode,
            opp_role="p2",
            opp_packed=self.p2_team.packed,
        )
        self.battle2 = _build_double_battle(
            battle_tag=self.battle_tag,
            username=self.p2_name,
            battle_format=self.battle_format,
            lines=list(resp.get("p2_full_lines") or resp.get("p2_lines") or []),
            request=resp.get("p2_request"),
            ots_mode=self.ots_mode,
            opp_role="p1",
            opp_packed=self.p1_team.packed,
        )

    @property
    def prng_seed(self) -> str:
        return self._prng_seed

    def set_ots_mode(self, ots_mode: bool) -> None:
        """Dynamically switch OTS / CTS visibility mid-battle and rebuild DoubleBattle state cleanly."""
        self.ots_mode = bool(ots_mode)
        resp = self._rpc({"cmd": "snapshot"})
        self.battle1 = _build_double_battle(
            battle_tag=self.battle_tag,
            username=self.p1_name,
            battle_format=self.battle_format,
            lines=list(resp.get("p1_full_lines") or []),
            request=resp.get("p1_request"),
            initial_request=self._initial_p1_request,
            tp_picks=(self._p1_all_selected_tp or self._p1_tp_picks),
            ots_mode=self.ots_mode,
            opp_role="p2",
            opp_packed=self.p2_team.packed,
        )
        self.battle2 = _build_double_battle(
            battle_tag=self.battle_tag,
            username=self.p2_name,
            battle_format=self.battle_format,
            lines=list(resp.get("p2_full_lines") or []),
            request=resp.get("p2_request"),
            initial_request=self._initial_p2_request,
            tp_picks=self._p2_tp_picks,
            ots_mode=self.ots_mode,
            opp_role="p1",
            opp_packed=self.p1_team.packed,
        )

    @property
    def last_rng_events(self) -> list[dict[str, Any]]:
        return list(self._last_rng_events)

    def pop_rng_events(self) -> list[dict[str, Any]]:
        ev = list(self._last_rng_events)
        self._last_rng_events = []
        return ev

    def is_p1_to_move(self) -> bool:
        if self._ended or self.battle1.finished:
            return False
        if self.battle1.teampreview:
            return len(self._p1_tp_picks) < 4
        return bool(self._p1_to_move)

    def is_p2_to_move(self) -> bool:
        if self._ended or self.battle2.finished:
            return False
        if self.battle2.teampreview:
            return len(self._p2_tp_picks) < 4
        return bool(self._p2_to_move)

    def step(
        self,
        p1_action: Optional[np.ndarray],
        p2_action: Optional[np.ndarray],
    ) -> list[dict[str, Any]]:
        """Advance one decision step (handling VGC 2-stage Team Preview seamlessly)."""
        if self._ended or self.battle1.finished:
            return []

        # VGC 6-pick-4 (or 6v6 Doubles OU lead-order) Team Preview (2 interactive picks of 2 mons each)
        if self.battle1.teampreview:
            p1_choice: Optional[str] = None
            p2_choice: Optional[str] = None
            brought_size = get_format_brought_size(self.battle1)

            if p1_action is not None and len(self._p1_tp_picks) < 4:
                a0, a1 = int(p1_action[0]), int(p1_action[1])
                team_list = list(self.battle1.team.values())
                for idx_1 in (a0, a1):
                    if 1 <= idx_1 <= len(team_list) and idx_1 not in self._p1_tp_picks:
                        self._p1_tp_picks.append(idx_1)
                        team_list[idx_1 - 1]._selected_in_teampreview = True
                if len(self._p1_tp_picks) >= min(4, len(team_list)):
                    full_picks = list(self._p1_tp_picks[:4])
                    if brought_size > len(full_picks):
                        for extra_i in range(1, len(team_list) + 1):
                            if extra_i not in full_picks and len(full_picks) < brought_size:
                                full_picks.append(extra_i)
                                team_list[extra_i - 1]._selected_in_teampreview = True
                    self._p1_all_selected_tp = full_picks
                    p1_choice = "team " + "".join(str(x) for x in full_picks)

            if p2_action is not None and len(self._p2_tp_picks) < 4:
                b0, b1 = int(p2_action[0]), int(p2_action[1])
                t2_list = list(self.battle2.team.values())
                for idx_1 in (b0, b1):
                    if 1 <= idx_1 <= len(t2_list) and idx_1 not in self._p2_tp_picks:
                        self._p2_tp_picks.append(idx_1)
                        t2_list[idx_1 - 1]._selected_in_teampreview = True
                if len(self._p2_tp_picks) >= min(4, len(t2_list)):
                    full_p2 = list(self._p2_tp_picks[:4])
                    if brought_size > len(full_p2):
                        for extra_i in range(1, len(t2_list) + 1):
                            if extra_i not in full_p2 and len(full_p2) < brought_size:
                                full_p2.append(extra_i)
                                t2_list[extra_i - 1]._selected_in_teampreview = True
                    p2_choice = "team " + "".join(str(x) for x in full_p2)

            # Only send to Showdown once at least one side finishes all 4 picks
            if not p1_choice and not p2_choice:
                return []

            resp = self._rpc(
                {
                    "cmd": "choose",
                    "p1_choice": p1_choice,
                    "p2_choice": p2_choice,
                }
            )
            return self._apply_delta(resp)

        # Normal battle / forced switch turn
        p1_str: Optional[str] = None
        p2_str: Optional[str] = None
        if p1_action is not None and self._p1_to_move:
            p1_str = _action_to_showdown_choice(p1_action, self.battle1)
        if p2_action is not None and self._p2_to_move:
            p2_str = _action_to_showdown_choice(p2_action, self.battle2)

        resp = self._rpc(
            {
                "cmd": "choose",
                "p1_choice": p1_str,
                "p2_choice": p2_str,
            }
        )
        return self._apply_delta(resp)

    def _apply_delta(self, resp: dict[str, Any]) -> list[dict[str, Any]]:
        self._ended = bool(resp.get("ended"))
        self._p1_to_move = bool(resp.get("p1_to_move"))
        self._p2_to_move = bool(resp.get("p2_to_move"))
        rng = list(resp.get("rng_events") or [])
        if rng:
            self._last_rng_events.extend(rng)

        _feed_lines_into_battle(self.battle1, list(resp.get("p1_lines") or []), resp.get("p1_request"), ots_mode=self.ots_mode)
        _feed_lines_into_battle(self.battle2, list(resp.get("p2_lines") or []), resp.get("p2_request"), ots_mode=self.ots_mode)

        # Guarantee terminal state sync even if Showdown ended via |end| without explicit |win|/|tie| line
        if self._ended:
            winner = str(resp.get("winner") or "").strip()
            for b_obj in (self.battle1, self.battle2):
                if not b_obj.finished:
                    if winner:
                        b_obj.won_by(winner)
                    else:
                        b_obj.tied()

        # Preserve P1 teampreview brought markers cleanly across turns
        if self._p1_all_selected_tp:
            team_list = list(self.battle1.team.values())
            for idx_1 in self._p1_all_selected_tp:
                if 1 <= idx_1 <= len(team_list):
                    team_list[idx_1 - 1]._selected_in_teampreview = True
        return rng

    def save_checkpoint(self, checkpoint_id: str) -> None:
        self._rpc({"cmd": "checkpoint", "checkpoint_id": checkpoint_id})
        self._checkpoint_meta[checkpoint_id] = BridgeCheckpointMeta(
            checkpoint_id=checkpoint_id,
            p1_tp_picks=list(self._p1_tp_picks),
            p2_tp_picks=list(self._p2_tp_picks),
            p1_all_selected_tp=list(self._p1_all_selected_tp),
        )

    def restore_checkpoint(self, checkpoint_id: str, *, reseed_rng: bool = True) -> None:
        meta = self._checkpoint_meta.get(checkpoint_id)
        if meta is None:
            raise KeyError(f"Unknown checkpoint '{checkpoint_id}'")
        resp = self._rpc(
            {
                "cmd": "restore",
                "checkpoint_id": checkpoint_id,
                "reseed_rng": bool(reseed_rng),
            }
        )
        self._ended = bool(resp.get("ended"))
        self._p1_to_move = bool(resp.get("p1_to_move"))
        self._p2_to_move = bool(resp.get("p2_to_move"))
        self._p1_tp_picks = list(meta.p1_tp_picks)
        self._p2_tp_picks = list(meta.p2_tp_picks)
        self._p1_all_selected_tp = list(meta.p1_all_selected_tp)
        self._prng_seed = str(resp.get("prng_seed") or self._prng_seed)
        self._last_rng_events = []

        self.battle1 = _build_double_battle(
            battle_tag=self.battle_tag,
            username=self.p1_name,
            battle_format=self.battle_format,
            lines=list(resp.get("p1_full_lines") or []),
            request=resp.get("p1_request"),
            initial_request=self._initial_p1_request,
            tp_picks=(self._p1_all_selected_tp or self._p1_tp_picks),
            ots_mode=self.ots_mode,
            opp_role="p2",
            opp_packed=self.p2_team.packed,
        )
        self.battle2 = _build_double_battle(
            battle_tag=self.battle_tag,
            username=self.p2_name,
            battle_format=self.battle_format,
            lines=list(resp.get("p2_full_lines") or []),
            request=resp.get("p2_request"),
            initial_request=self._initial_p2_request,
            tp_picks=self._p2_tp_picks,
            ots_mode=self.ots_mode,
            opp_role="p1",
            opp_packed=self.p1_team.packed,
        )

    def prune_checkpoints(self, keep_ids: list[str]) -> None:
        keep_set = set(keep_ids)
        self._checkpoint_meta = {k: v for k, v in self._checkpoint_meta.items() if k in keep_set}
        self._rpc({"cmd": "prune_checkpoints", "keep_ids": list(keep_set)})

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
