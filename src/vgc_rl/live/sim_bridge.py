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
from poke_env.teambuilder import Teambuilder

from vgc_rl.config import DEFAULT_SHOWDOWN_DIR, PROJECT_ROOT
from vgc_rl.env.vgc_env import VGCDoublesEnv
from vgc_rl.teams import TeamEntry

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
        except Exception:
            continue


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
            # poke-env's parse_message ALREADY appends `parts` into `b._replay_data`!
            b.parse_message(parts)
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
        tag = parts[1] if len(parts) > 1 else ""
        if tag == "showteam":
            if ots_mode and len(parts) >= 4:
                _apply_showteam_packed(b, parts[2], "|".join(parts[3:]))
            continue
        try:
            # poke-env's parse_message ALREADY appends `parts` into `b._replay_data`!
            b.parse_message(parts)
        except Exception:
            continue
    if request is not None:
        try:
            b.parse_request(request, strict_battle_tracking=False)
        except Exception:
            pass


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

        # VGC 6-pick-4 Team Preview (2 interactive picks of 2 mons each)
        if self.battle1.teampreview:
            p1_choice: Optional[str] = None
            p2_choice: Optional[str] = None

            if p1_action is not None and len(self._p1_tp_picks) < 4:
                a0, a1 = int(p1_action[0]), int(p1_action[1])
                team_list = list(self.battle1.team.values())
                for idx_1 in (a0, a1):
                    if 1 <= idx_1 <= len(team_list) and idx_1 not in self._p1_tp_picks:
                        self._p1_tp_picks.append(idx_1)
                        team_list[idx_1 - 1]._selected_in_teampreview = True
                if len(self._p1_tp_picks) >= 4:
                    self._p1_all_selected_tp = list(self._p1_tp_picks[:4])
                    p1_choice = "team " + "".join(str(x) for x in self._p1_tp_picks[:4])

            if p2_action is not None and len(self._p2_tp_picks) < 4:
                b0, b1 = int(p2_action[0]), int(p2_action[1])
                t2_list = list(self.battle2.team.values())
                for idx_1 in (b0, b1):
                    if 1 <= idx_1 <= len(t2_list) and idx_1 not in self._p2_tp_picks:
                        self._p2_tp_picks.append(idx_1)
                        t2_list[idx_1 - 1]._selected_in_teampreview = True
                if len(self._p2_tp_picks) >= 4:
                    p2_choice = "team " + "".join(str(x) for x in self._p2_tp_picks[:4])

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
