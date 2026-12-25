"""FastAPI application powering the VGC Live In-Game Analyzer & Custom-Team Simulation Workbench."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from poke_env.ps_client import AccountConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.rl_player import RLVGCPlayer
from vgc_rl.analysis.recorder import AnalyzingRLVGCPlayer
from vgc_rl.analysis.visualizer import export_battle_report
from vgc_rl.config import PROJECT_ROOT
from vgc_rl.i18n import LangMode, lexicon_stats
from vgc_rl.live.advisor import LiveBattleAdvisor, LiveProtocolRoomTracker
from vgc_rl.live.interactive_session import InteractiveBattleManager
from vgc_rl.live.team_builder import TeamBuilderService, compute_lv50_stats
from vgc_rl.server import LocalShowdownServer, is_port_open, make_server_configuration
from vgc_rl.teams import FixedTeamBuilder, TeamEntry, paste_to_packed

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORTS_ROOT = PROJECT_ROOT / "outputs" / "reports"
CHECKPOINTS_ROOT = PROJECT_ROOT / "outputs" / "checkpoints"
USERSCRIPT_PATH = PROJECT_ROOT / "tools" / "showdown_live_advisor.user.js"


# --- Pydantic Request Schemas ---

class StatsRequest(BaseModel):
    species: str
    evs: dict[str, int] = Field(default_factory=dict)
    ivs: dict[str, int] = Field(default_factory=dict)
    nature: str = "Serious"
    level: int = 50


class ParsePasteRequest(BaseModel):
    paste: str


class ExportSlotsRequest(BaseModel):
    slots: list[dict[str, Any]]


class ValidateTeamRequest(BaseModel):
    paste: Optional[str] = None
    slots: Optional[list[dict[str, Any]]] = None
    battle_format: str = "gen9vgc2025regi"


class SaveTeamRequest(BaseModel):
    name_zh: str
    name_en: str = ""
    paste: Optional[str] = None
    slots: Optional[list[dict[str, Any]]] = None
    team_id: Optional[str] = None
    archetype: str = "custom"


class LoadModelRequest(BaseModel):
    checkpoint_path: Optional[str] = None


class StartSimRequest(BaseModel):
    p1_team_id: Optional[str] = None
    p1_paste: Optional[str] = None
    p1_name: str = "Custom P1"
    p2_team_id: Optional[str] = None
    p2_paste: Optional[str] = None
    p2_name: str = "Custom P2"
    battle_format: str = "gen9vgc2025regi"
    p2_agent_kind: Literal["heuristic", "rl", "random"] = "heuristic"


class HumanActRequest(BaseModel):
    a0: Optional[int] = None
    a1: Optional[int] = None
    use_recommended: Optional[Literal["best_ev", "policy", "heuristic"]] = None


class ExportReportRequest(BaseModel):
    lang: LangMode = "bilingual"


class BatchSimRequest(BaseModel):
    p1_team_id: Optional[str] = None
    p1_paste: Optional[str] = None
    p1_name: str = "P1 Team"
    p2_team_id: Optional[str] = None
    p2_paste: Optional[str] = None
    p2_name: str = "P2 Team"
    battle_format: str = "gen9vgc2025regi"
    p1_agent: Literal["rl", "heuristic", "random"] = "rl"
    p2_agent: Literal["rl", "heuristic", "random"] = "heuristic"
    n_games: int = Field(default=3, ge=1, le=20)
    export_sample_report: bool = True
    lang: LangMode = "bilingual"


class LiveIngestRequest(BaseModel):
    room_id: str = "live-room-1"
    raw_chunk: str
    username: str = "Player"
    reset: bool = False


class WorkbenchState:
    """Shared application state holding local Showdown, advisor, team builder, and live rooms."""

    def __init__(
        self,
        *,
        showdown_port: int = 8000,
        auto_start_showdown: bool = False,
        checkpoint_path: Optional[str] = None,
        device: str = "auto",
    ) -> None:
        self.showdown_port = showdown_port
        self.auto_start_showdown = auto_start_showdown
        self.showdown_server = LocalShowdownServer(port=showdown_port) if auto_start_showdown else None
        self.server_cfg = make_server_configuration(port=showdown_port)

        default_ckpt = checkpoint_path
        if default_ckpt is None:
            candidate = CHECKPOINTS_ROOT / "ppo_latest.pt"
            if candidate.exists():
                default_ckpt = str(candidate)

        self.advisor = LiveBattleAdvisor(checkpoint_path=default_ckpt, device=device)
        self.live_tracker = LiveProtocolRoomTracker(self.advisor)
        self.team_service = TeamBuilderService()
        self.sim_manager = InteractiveBattleManager(self.server_cfg, self.advisor)
        self.ws_clients: set[WebSocket] = set()

    def startup(self) -> None:
        if self.showdown_server is not None:
            self.server_cfg = self.showdown_server.start()
            self.sim_manager.server_configuration = self.server_cfg

    def shutdown(self) -> None:
        self.sim_manager.close_all()
        if self.showdown_server is not None:
            self.showdown_server.stop()

    def resolve_team(
        self,
        team_id: Optional[str],
        paste: Optional[str],
        fallback_name: str,
    ) -> TeamEntry:
        if paste and paste.strip():
            clean = paste.strip()
            return TeamEntry(
                team_id=f"adhoc_{uuid.uuid4().hex[:6]}",
                display_name=fallback_name,
                display_name_zh=fallback_name,
                display_name_en=fallback_name,
                archetype="custom",
                paste=clean,
                packed=paste_to_packed(clean),
            )
        if team_id:
            return self.team_service.get_team_entry(team_id)
        raise ValueError("Either team_id or paste must be provided.")

    async def broadcast_live(self, payload: dict[str, Any]) -> None:
        dead: list[WebSocket] = []
        text = json.dumps(payload, ensure_ascii=False)
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)


def create_app(
    *,
    showdown_port: int = 8000,
    auto_start_showdown: bool = False,
    checkpoint_path: Optional[str] = None,
    device: str = "auto",
) -> FastAPI:
    state = WorkbenchState(
        showdown_port=showdown_port,
        auto_start_showdown=auto_start_showdown,
        checkpoint_path=checkpoint_path,
        device=device,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state.startup()
        try:
            yield
        finally:
            state.shutdown()

    app = FastAPI(
        title="Gen 9 VGC RL Live Analyzer & Team Simulation Workbench",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.wb = state

    # Enable CORS so PlayShowdown browser userscript / NW.js desktop client can stream directly
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount static frontend & generated reports
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_ROOT.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
    app.mount("/reports", StaticFiles(directory=str(REPORTS_ROOT)), name="reports")

    @app.get("/", response_class=HTMLResponse)
    async def index():
        idx_file = STATIC_DIR / "index.html"
        if not idx_file.exists():
            return HTMLResponse("<h1>VGC Workbench UI missing</h1>", status_code=404)
        return HTMLResponse(idx_file.read_text(encoding="utf-8"))

    @app.get("/tools/showdown_live_advisor.user.js", response_class=PlainTextResponse)
    async def serve_userscript():
        if not USERSCRIPT_PATH.exists():
            raise HTTPException(status_code=404, detail="Userscript not found")
        return PlainTextResponse(
            USERSCRIPT_PATH.read_text(encoding="utf-8"),
            media_type="application/javascript; charset=utf-8",
        )

    # --- Status & Model ---
    @app.get("/api/status")
    async def get_status():
        ckpts = [
            {"name": p.name, "path": str(p.resolve())}
            for p in sorted(CHECKPOINTS_ROOT.glob("*.pt"))
        ] if CHECKPOINTS_ROOT.exists() else []
        return {
            "device": str(state.advisor.device),
            "checkpoint": state.advisor.checkpoint_path,
            "available_checkpoints": ckpts,
            "showdown_port": state.showdown_port,
            "showdown_online": is_port_open("127.0.0.1", state.showdown_port, timeout=0.2),
            "lexicon_counts": lexicon_stats(),
            "active_sim_sessions": list(state.sim_manager.sessions.keys()),
            "active_live_rooms": state.live_tracker.list_rooms(),
        }

    @app.post("/api/model/load")
    async def load_model(req: LoadModelRequest):
        try:
            return state.advisor.reload_checkpoint(req.checkpoint_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Bilingual Catalog & Team Builder ---
    @app.get("/api/catalog/{category}")
    async def search_catalog(category: str, q: str = "", limit: int = 30):
        if category not in {"species", "moves", "abilities", "items", "types", "natures"}:
            raise HTTPException(status_code=400, detail=f"Unsupported category: {category}")
        return {"items": state.team_service.search_catalog(category, query=q, limit=min(limit, 100))}

    @app.get("/api/species/{name}")
    async def species_details(name: str):
        return state.team_service.get_species_details(name)

    @app.post("/api/stats/lv50")
    async def calc_stats_lv50(req: StatsRequest):
        return {
            "stats": compute_lv50_stats(
                req.species, req.evs, req.ivs, nature=req.nature, level=req.level
            )
        }

    @app.get("/api/teams")
    async def list_teams():
        return {"teams": state.team_service.list_all_teams()}

    @app.post("/api/teams/parse")
    async def parse_paste(req: ParsePasteRequest):
        try:
            return {"slots": state.team_service.paste_to_slots(req.paste)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/teams/export")
    async def export_slots(req: ExportSlotsRequest):
        try:
            paste = state.team_service.slots_to_paste(req.slots)
            return {"paste": paste}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/teams/validate")
    async def validate_team(req: ValidateTeamRequest):
        paste = req.paste
        if not paste and req.slots is not None:
            paste = state.team_service.slots_to_paste(req.slots)
        if not paste:
            raise HTTPException(status_code=400, detail="Provide either paste or slots.")
        return state.team_service.validate_paste(paste, battle_format=req.battle_format)

    @app.post("/api/teams/save")
    async def save_team(req: SaveTeamRequest):
        try:
            saved = state.team_service.save_custom_team(
                name_zh=req.name_zh,
                name_en=req.name_en,
                paste=req.paste,
                slots=req.slots,
                team_id=req.team_id,
                archetype=req.archetype,
            )
            return {"team": saved}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.delete("/api/teams/{team_id}")
    async def delete_team(team_id: str):
        ok = state.team_service.delete_custom_team(team_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Custom team not found")
        return {"deleted": True, "team_id": team_id}

    # --- Interactive Human vs AI Simulated Battle ---
    @app.post("/api/sim/start")
    async def start_sim(req: StartSimRequest):
        if not is_port_open("127.0.0.1", state.showdown_port, timeout=0.3):
            raise HTTPException(
                status_code=503,
                detail=f"Local Pokemon Showdown is not running on port {state.showdown_port}. Launch with --auto-server or start_showdown.ps1.",
            )
        try:
            t1 = state.resolve_team(req.p1_team_id, req.p1_paste, req.p1_name)
            t2 = state.resolve_team(req.p2_team_id, req.p2_paste, req.p2_name)
            sess = await asyncio.to_thread(
                state.sim_manager.create_session,
                p1_team=t1,
                p2_team=t2,
                battle_format=req.battle_format,
                p2_agent_kind=req.p2_agent_kind,
            )
            return sess.get_state()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/sim/{session_id}")
    async def get_sim_state(session_id: str):
        sess = state.sim_manager.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Simulation session not found")
        return sess.get_state()

    @app.post("/api/sim/{session_id}/act")
    async def sim_act(session_id: str, req: HumanActRequest):
        sess = state.sim_manager.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Simulation session not found")
        cur = sess.get_state()["analysis"]
        if req.use_recommended == "best_ev":
            a0, a1 = cur["recommended_best_ev_action"]
        elif req.use_recommended == "policy":
            a0, a1 = cur["recommended_policy_action"]
        elif req.use_recommended == "heuristic":
            a0, a1 = cur["recommended_heuristic_action"]
        elif req.a0 is not None and req.a1 is not None:
            a0, a1 = req.a0, req.a1
        else:
            raise HTTPException(status_code=400, detail="Provide (a0, a1) or use_recommended.")

        try:
            return await asyncio.to_thread(sess.step_human_action, int(a0), int(a1))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/sim/{session_id}/export-report")
    async def export_sim_report(session_id: str, req: ExportReportRequest):
        sess = state.sim_manager.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Simulation session not found")
        artifacts = await asyncio.to_thread(sess.export_report, req.lang)
        rid = artifacts["report_id"]
        pdf_name = Path(artifacts["pdf_path"]).name if artifacts.get("pdf_path") else "battle_report.pdf"
        pages_folder = f"pages_{req.lang}" if req.lang != "bilingual" else "pages"
        return {
            "report_id": rid,
            "num_pages": artifacts["num_pages"],
            "pdf_url": f"/reports/{rid}/{pdf_name}",
            "json_url": f"/reports/{rid}/battle_trace.json",
            "overview_png_url": f"/reports/{rid}/{pages_folder}/page_01_overview.png",
        }

    @app.delete("/api/sim/{session_id}")
    async def close_sim(session_id: str):
        ok = state.sim_manager.close_session(session_id)
        return {"closed": ok, "session_id": session_id}

    # --- Batch Automated Matchup Simulation ---
    @app.post("/api/sim/batch")
    async def run_batch_sim(req: BatchSimRequest):
        if not is_port_open("127.0.0.1", state.showdown_port, timeout=0.3):
            raise HTTPException(
                status_code=503,
                detail=f"Local Pokemon Showdown is not running on port {state.showdown_port}.",
            )
        try:
            t1 = state.resolve_team(req.p1_team_id, req.p1_paste, req.p1_name)
            t2 = state.resolve_team(req.p2_team_id, req.p2_paste, req.p2_name)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        def _make_player(kind: str, acct_prefix: str, team_entry: TeamEntry, record_analysis: bool = False):
            common = dict(
                account_configuration=AccountConfiguration.generate(acct_prefix, rand=True),
                battle_format=req.battle_format,
                server_configuration=state.server_cfg,
                accept_open_team_sheet=True,
                team=FixedTeamBuilder(team_entry),
                log_level=40,
            )
            if record_analysis:
                return AnalyzingRLVGCPlayer(
                    policy=state.advisor.policy,
                    device=state.advisor.device,
                    deterministic=False,
                    checkpoint_path=state.advisor.checkpoint_path,
                    **common,
                )
            if kind == "rl":
                return RLVGCPlayer(policy=state.advisor.policy, device=state.advisor.device, deterministic=False, **common)
            if kind == "random":
                return RandomVGCPlayer(**common)
            return HeuristicVGCPlayer(noise_std=0.06, **common)

        p1 = _make_player(req.p1_agent, "SimP1", t1, record_analysis=False)
        p2 = _make_player(req.p2_agent, "SimP2", t2, record_analysis=False)
        try:
            await p1.battle_against(p2, n_battles=req.n_games)
            wins_p1 = int(p1.n_won_battles)
            turns_list = [b.turn for b in p1.battles.values()]
            avg_turns = sum(turns_list) / max(1, len(turns_list))
            tp_hist = list(getattr(p1, "teampreview_history", []))
        finally:
            await p1.ps_client.stop_listening()
            await p2.ps_client.stop_listening()

        report_urls = None
        if req.export_sample_report:
            rec_p1 = _make_player("rl", "RecP1", t1, record_analysis=True)
            rec_p2 = _make_player(req.p2_agent, "RecP2", t2, record_analysis=False)
            try:
                await rec_p1.battle_against(rec_p2, n_battles=1)
                doc = rec_p1.finalize_document(
                    p1_team_id=t1.team_id,
                    p1_team_name=t1.display_name,
                    p2_team_id=t2.team_id,
                    p2_team_name=t2.display_name,
                    p2_agent_type=req.p2_agent,
                )
                rid = f"batch_{uuid.uuid4().hex[:8]}"
                out_dir = REPORTS_ROOT / rid
                doc.save_json(out_dir / "battle_trace.json")
                arts = await asyncio.to_thread(
                    export_battle_report, doc, out_dir, lang=req.lang, export_pdf=True, export_pngs=True
                )
                pdf_name = Path(arts["pdf_path"]).name
                pages_folder = f"pages_{req.lang}" if req.lang != "bilingual" else "pages"
                report_urls = {
                    "report_id": rid,
                    "pdf_url": f"/reports/{rid}/{pdf_name}",
                    "json_url": f"/reports/{rid}/battle_trace.json",
                    "overview_png_url": f"/reports/{rid}/{pages_folder}/page_01_overview.png",
                    "rationality_score": round(doc.result.rationality_score, 1),
                }
            finally:
                await rec_p1.ps_client.stop_listening()
                await rec_p2.ps_client.stop_listening()

        return {
            "p1_team": t1.display_name,
            "p2_team": t2.display_name,
            "n_games": req.n_games,
            "p1_wins": wins_p1,
            "p2_wins": req.n_games - wins_p1,
            "p1_winrate": wins_p1 / max(1, req.n_games),
            "avg_turns": round(avg_turns, 1),
            "teampreview_samples": tp_hist[:5],
            "sample_report": report_urls,
        }

    # --- Live PlayShowdown In-Game Protocol Bridge ---
    @app.post("/api/live/ingest")
    async def ingest_live_protocol(req: LiveIngestRequest):
        analysis = await asyncio.to_thread(
            state.live_tracker.ingest_protocol,
            req.room_id,
            req.raw_chunk,
            username=req.username,
            reset=req.reset,
        )
        await state.broadcast_live({"type": "live_analysis", "data": analysis})
        return analysis

    @app.get("/api/live/rooms")
    async def list_live_rooms():
        return {"rooms": state.live_tracker.list_rooms()}

    @app.get("/api/live/rooms/{room_id}")
    async def get_live_room(room_id: str):
        snap = state.live_tracker.latest_analysis.get(room_id)
        if snap is None:
            raise HTTPException(status_code=404, detail="Live room not found")
        return snap

    @app.delete("/api/live/rooms/{room_id}")
    async def clear_live_room(room_id: str):
        state.live_tracker.reset_room(room_id)
        return {"cleared": True, "room_id": room_id}

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket):
        await websocket.accept()
        state.ws_clients.add(websocket)
        try:
            # Push latest rooms on connect
            await websocket.send_text(
                json.dumps(
                    {
                        "type": "rooms_snapshot",
                        "rooms": state.live_tracker.list_rooms(),
                        "latest": state.live_tracker.latest_analysis,
                    },
                    ensure_ascii=False,
                )
            )
            while True:
                # Keepalive / optional ping
                await websocket.receive_text()
        except WebSocketDisconnect:
            state.ws_clients.discard(websocket)
        except Exception:
            state.ws_clients.discard(websocket)

    return app
