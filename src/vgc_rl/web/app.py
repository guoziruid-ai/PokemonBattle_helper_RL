"""FastAPI application powering the VGC Live In-Game Analyzer & Custom-Team Simulation Workbench."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import httpx

from poke_env.ps_client import AccountConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.rl_player import RLVGCPlayer
from vgc_rl.analysis.recorder import AnalyzingRLVGCPlayer, snapshot_battle
from vgc_rl.analysis.schema import (
    BattleAnalysisDocument,
    BattleResultSummary,
    CandidateDecision,
    DecisionAudit,
    DecisionRecord,
    OpponentResponseCandidate,
    OutcomeBranch,
    PlayerSummary,
)
from vgc_rl.analysis.visualizer import export_battle_report
from vgc_rl.config import MetaConfig, PROJECT_ROOT
from vgc_rl.database import VGCDatabase
from vgc_rl.i18n import LangMode, lexicon_stats, tr_species
from vgc_rl.live.advisor import LiveBattleAdvisor, LiveProtocolRoomTracker
from vgc_rl.live.interactive_session import InteractiveBattleManager
from vgc_rl.live.scenario import build_battle_from_scenario, list_scenario_presets
from vgc_rl.live.team_builder import TeamBuilderService, compute_lv50_stats
from vgc_rl.meta.evaluator import MetaTournamentEvaluator
from vgc_rl.meta.nash import evaluate_candidate_against_meta, evaluate_candidate_holdout
from vgc_rl.server import LocalShowdownServer, is_port_open, make_server_configuration
from vgc_rl.teams import FixedTeamBuilder, TeamEntry, TeamPool, paste_to_packed
from vgc_rl.vgc_mechanics import is_champions_format

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPORTS_ROOT = PROJECT_ROOT / "outputs" / "reports"
CHECKPOINTS_ROOT = PROJECT_ROOT / "outputs" / "checkpoints"
SPRITES_CACHE_DIR = PROJECT_ROOT / "data" / "sprites_cache" / "dex"
USERSCRIPT_PATH = PROJECT_ROOT / "tools" / "showdown_live_advisor.user.js"


# --- Pydantic Request Schemas ---

class StatsRequest(BaseModel):
    species: str
    evs: dict[str, int] = Field(default_factory=dict)
    ivs: dict[str, int] = Field(default_factory=dict)
    nature: str = "Serious"
    level: int = 50
    battle_format: str = ""
    champions_sp: Optional[bool] = None


class ParsePasteRequest(BaseModel):
    paste: str
    battle_format: str = ""


class ExportSlotsRequest(BaseModel):
    slots: list[dict[str, Any]]
    battle_format: str = ""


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
    battle_format: str = ""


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
    p2_agent_kind: Literal["heuristic", "rl", "rl_minimax", "random"] = "heuristic"
    ots_mode: bool = True
    lookahead_depth: int = Field(default=2, ge=1, le=3)
    risk_mode: Literal["auto", "protect_lead", "balanced", "comeback"] = "auto"


class SimSettingsRequest(BaseModel):
    lookahead_depth: Optional[int] = Field(default=None, ge=1, le=3)
    risk_mode: Optional[Literal["auto", "protect_lead", "balanced", "comeback"]] = None
    ots_mode: Optional[bool] = None


class HumanActRequest(BaseModel):
    a0: Optional[int] = None
    a1: Optional[int] = None
    use_recommended: Optional[Literal["best_ev", "nash_minimax", "policy", "heuristic"]] = None


class RewindSimRequest(BaseModel):
    step_index: Optional[int] = None
    step: Optional[int] = None
    reseed_rng: bool = True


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
    p1_agent: Literal["rl", "rl_minimax", "heuristic", "random"] = "rl_minimax"
    p2_agent: Literal["rl", "rl_minimax", "heuristic", "random"] = "heuristic"
    ots_mode: bool = True
    lookahead_depth: int = Field(default=2, ge=1, le=3)
    n_games: int = Field(default=3, ge=1, le=20)
    export_sample_report: bool = True
    lang: LangMode = "bilingual"


class ScenarioAnalyzeRequest(BaseModel):
    battle_format: str = "gen9vgc2025regi"
    ots_mode: bool = True
    turn: int = Field(default=2, ge=1, le=30)
    weather: str = "none"
    weather_turns: int = Field(default=4, ge=0, le=8)
    terrain: str = "none"
    terrain_turns: int = Field(default=4, ge=0, le=8)
    trick_room: bool = False
    trick_room_turns: int = Field(default=4, ge=0, le=8)
    my_tailwind: bool = False
    my_tailwind_turns: int = Field(default=3, ge=0, le=8)
    opp_tailwind: bool = False
    opp_tailwind_turns: int = Field(default=3, ge=0, le=8)
    my_reflect: bool = False
    my_reflect_turns: int = Field(default=4, ge=0, le=8)
    my_lightscreen: bool = False
    my_lightscreen_turns: int = Field(default=4, ge=0, le=8)
    opp_reflect: bool = False
    opp_reflect_turns: int = Field(default=4, ge=0, le=8)
    opp_lightscreen: bool = False
    opp_lightscreen_turns: int = Field(default=4, ge=0, le=8)
    my_used_tera: bool = False
    opp_used_tera: bool = False
    my_used_mega: bool = False
    opp_used_mega: bool = False
    lookahead_depth: int = Field(default=2, ge=1, le=3)
    risk_mode: Literal["auto", "protect_lead", "balanced", "comeback"] = "auto"
    lang: LangMode = "bilingual"
    my_team: list[dict[str, Any]]
    opp_team: list[dict[str, Any]]


class MetaExploreRequest(BaseModel):
    battle_format: str = "gen9vgc2025regi"
    team_ids: list[str] = Field(default_factory=list)
    games_per_pair: int = Field(default=1, ge=1, le=8)
    agent_kind: Literal["heuristic", "rl", "rl_minimax"] = "heuristic"
    ots_mode: bool = True
    lookahead_depth: int = Field(default=2, ge=1, le=3)
    candidate_team_id: Optional[str] = None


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
        self.db = VGCDatabase()
        self.sim_manager = InteractiveBattleManager(self.server_cfg, self.advisor)
        self.ws_clients: set[WebSocket] = set()
        SPRITES_CACHE_DIR.mkdir(parents=True, exist_ok=True)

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

    @app.middleware("http")
    async def disable_static_stale_cache(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return response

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
    async def search_catalog(category: str, q: str = "", limit: int = 1500):
        if category not in {"species", "moves", "abilities", "items", "types", "natures"}:
            raise HTTPException(status_code=400, detail=f"Unsupported category: {category}")
        if not q.strip() and category in {"species", "moves", "abilities", "items"}:
            db_items = state.db.all_datalist_items(category)
            if db_items:
                return {"items": db_items[: min(limit, 3000)]}
        return {"items": state.team_service.search_catalog(category, query=q, limit=min(limit, 3000))}

    # --- Unified SQLite VGC Encyclopedia & Database APIs ---
    @app.get("/api/db/summary")
    async def db_summary():
        return state.db.summary()

    @app.get("/api/db/sprite-map")
    async def db_sprite_map():
        return {"map": state.db.sprite_id_map()}

    @app.get("/api/db/pokemon")
    async def db_query_pokemon(
        q: str = "",
        type_filter: str = "",
        category: str = "",
        gen_filter: int = 0,
        sort: str = "bst",
        limit: int = 48,
        offset: int = 0,
    ):
        return state.db.query_pokemon(
            q=q, type_filter=type_filter, category=category, gen_filter=gen_filter, sort=sort,
            limit=min(limit, 200), offset=max(0, offset),
        )

    @app.get("/api/db/natures")
    async def db_list_natures():
        return {"natures": state.db.list_natures()}

    @app.get("/api/db/type-chart")
    async def db_type_chart():
        return {"entries": state.db.get_type_chart()}

    @app.get("/api/db/i18n-maps")
    async def db_i18n_maps():
        return {"maps": state.db.get_i18n_lookup_maps()}

    @app.get("/api/db/pokemon/{name_or_id}")
    async def db_pokemon_detail(name_or_id: str):
        detail = state.db.get_pokemon_detail(name_or_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Pokemon '{name_or_id}' not found")
        return detail

    @app.get("/api/db/moves")
    async def db_query_moves(
        q: str = "",
        type_filter: str = "",
        category: str = "",
        tag: str = "",
        limit: int = 60,
        offset: int = 0,
    ):
        return state.db.query_moves(
            q=q, type_filter=type_filter, category=category, tag=tag,
            limit=min(limit, 200), offset=max(0, offset),
        )

    @app.get("/api/db/items")
    async def db_query_items(
        q: str = "",
        category: str = "",
        vgc_only: bool = False,
        champions_only: bool = False,
        limit: int = 60,
        offset: int = 0,
    ):
        return state.db.query_items(
            q=q, category=category, vgc_only=vgc_only, champions_only=champions_only,
            limit=min(limit, 200), offset=max(0, offset),
        )

    @app.get("/api/db/abilities")
    async def db_query_abilities(
        q: str = "",
        vgc_only: bool = False,
        champions_new_only: bool = False,
        limit: int = 60,
        offset: int = 0,
    ):
        return state.db.query_abilities(
            q=q, vgc_only=vgc_only, champions_new_only=champions_new_only,
            limit=min(limit, 200), offset=max(0, offset),
        )

    @app.get("/api/db/formats")
    async def db_list_formats(vgc_only: bool = False, champions_only: bool = False):
        return {"formats": state.db.list_formats(vgc_only=vgc_only, champions_only=champions_only)}

    @app.get("/api/db/teams")
    async def db_query_teams(format_filter: str = "", regulation: str = "", q: str = ""):
        built_in = state.db.query_teams(format_filter=format_filter, regulation=regulation, q=q)
        custom_teams = [t for t in state.team_service.list_all_teams() if t.get("is_custom")]
        for ct in custom_teams:
            if regulation and regulation != "自定义":
                continue
            sp_list = [
                {
                    "en": s.get("species_en", ""),
                    "zh": s.get("species_zh", ""),
                    "sprite_id": state.db.resolve_sprite_id(s.get("species_en", "")),
                    "types": [],
                }
                for s in ct.get("slots", [])
                if s.get("species_en")
            ]
            if q and q.strip().lower() not in f"{ct.get('name_zh', '')} {ct.get('name_en', '')}".lower():
                continue
            built_in.append(
                {
                    "team_id": ct["team_id"],
                    "display_name": ct["display_name"],
                    "name_zh": ct["name_zh"],
                    "name_en": ct["name_en"],
                    "archetype": ct.get("archetype", "custom"),
                    "regulation": "自定义",
                    "formats": ct.get("formats", ["gen9vgc2025regi", "gen9vgc2024regg"]),
                    "species": sp_list,
                    "description_zh": "用户自定义保存阵容。",
                    "description_en": "User-saved custom VGC team.",
                    "paste": ct["paste"],
                    "is_custom": True,
                }
            )
        return {"teams": built_in}

    # --- Local Caching Official Showdown Pokedex Sprite Proxy ---
    @app.get("/api/sprites/pokemon/{species_slug}.png")
    async def get_cached_pokemon_sprite(species_slug: str):
        sprite_id = state.db.resolve_sprite_id(species_slug)
        safe_id = "".join(ch for ch in sprite_id.lower() if ch.isalnum() or ch == "-")
        if not safe_id:
            raise HTTPException(status_code=404, detail="Invalid sprite id")
        cache_file = SPRITES_CACHE_DIR / f"{safe_id}.png"
        if cache_file.exists() and cache_file.stat().st_size > 100:
            return FileResponse(
                str(cache_file),
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=86400"},
            )

        urls = [
            f"https://play.pokemonshowdown.com/sprites/dex/{safe_id}.png",
            f"https://play.pokemonshowdown.com/sprites/home/{safe_id}.png",
            f"https://play.pokemonshowdown.com/sprites/gen5/{safe_id}.png",
        ]
        # Fallback to base species sprite if a brand-new Legends Z-A/Champions Mega sprite isn't yet uploaded
        if "-mega" in safe_id or safe_id.endswith("mega"):
            base_part = safe_id.split("-")[0]
            if base_part and base_part != safe_id:
                urls.append(f"https://play.pokemonshowdown.com/sprites/dex/{base_part}.png")
        try:
            async with httpx.AsyncClient(timeout=3.0, follow_redirects=True, trust_env=True) as client:
                for u in urls:
                    resp = await client.get(u)
                    if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("image/"):
                        cache_file.write_bytes(resp.content)
                        return Response(
                            content=resp.content,
                            media_type="image/png",
                            headers={"Cache-Control": "public, max-age=86400"},
                        )
        except Exception:
            pass
        raise HTTPException(status_code=404, detail="Showdown Dex sprite unavailable")

    @app.get("/api/species/{name}")
    async def species_details(name: str, battle_format: str = ""):
        return state.team_service.get_species_details(name, battle_format=battle_format)

    @app.post("/api/stats/lv50")
    async def calc_stats_lv50(req: StatsRequest):
        use_sp = req.champions_sp if req.champions_sp is not None else is_champions_format(req.battle_format)
        return {
            "stats": compute_lv50_stats(
                req.species, req.evs, req.ivs, nature=req.nature, level=req.level, champions_sp=use_sp
            ),
            "stat_mode": "sp" if use_sp else "ev",
        }

    @app.get("/api/teams")
    async def list_teams():
        return {"teams": state.team_service.list_all_teams()}

    @app.post("/api/teams/parse")
    async def parse_paste(req: ParsePasteRequest):
        try:
            use_sp = True if is_champions_format(req.battle_format) else None
            return {"slots": state.team_service.paste_to_slots(req.paste, champions_sp=use_sp)}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/teams/export")
    async def export_slots(req: ExportSlotsRequest):
        try:
            paste = state.team_service.slots_to_paste(req.slots, battle_format=req.battle_format)
            return {"paste": paste}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/teams/validate")
    async def validate_team(req: ValidateTeamRequest):
        paste = req.paste
        if not paste and req.slots is not None:
            paste = state.team_service.slots_to_paste(req.slots, battle_format=req.battle_format)
        if not paste:
            raise HTTPException(status_code=400, detail="Provide either paste or slots.")
        return state.team_service.validate_paste(paste, battle_format=req.battle_format)

    @app.post("/api/teams/save")
    async def save_team(req: SaveTeamRequest):
        try:
            paste = req.paste
            if not paste and req.slots is not None:
                paste = state.team_service.slots_to_paste(req.slots, battle_format=req.battle_format)
            saved = state.team_service.save_custom_team(
                name_zh=req.name_zh,
                name_en=req.name_en,
                paste=paste,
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

    # --- Interactive Human vs AI Simulated Battle (with Exact RNG & Turn Rollback) ---
    @app.post("/api/sim/start")
    async def start_sim(req: StartSimRequest):
        try:
            t1 = state.resolve_team(req.p1_team_id, req.p1_paste, req.p1_name)
            t2 = state.resolve_team(req.p2_team_id, req.p2_paste, req.p2_name)
            sess = await asyncio.to_thread(
                state.sim_manager.create_session,
                p1_team=t1,
                p2_team=t2,
                battle_format=req.battle_format,
                p2_agent_kind=req.p2_agent_kind,
                ots_mode=req.ots_mode,
                lookahead_depth=req.lookahead_depth,
                risk_mode=req.risk_mode,
            )
            return sess.get_state()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/sim/{session_id}/settings")
    async def update_sim_settings(session_id: str, req: SimSettingsRequest):
        sess = state.sim_manager.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Simulation session not found")
        return await asyncio.to_thread(
            sess.update_settings,
            lookahead_depth=req.lookahead_depth,
            risk_mode=req.risk_mode,
            ots_mode=req.ots_mode,
        )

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
        if req.use_recommended == "nash_minimax":
            a0, a1 = cur.get("recommended_nash_action") or cur["recommended_best_ev_action"]
        elif req.use_recommended == "best_ev":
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

    @app.post("/api/sim/{session_id}/rewind")
    async def sim_rewind(session_id: str, req: RewindSimRequest):
        sess = state.sim_manager.get_session(session_id)
        if sess is None:
            raise HTTPException(status_code=404, detail="Simulation session not found")
        if req.step_index is not None:
            idx = int(req.step_index)
        elif req.step is not None:
            idx = int(req.step) - 1
        else:
            idx = max(0, len(sess.records) - 1)
        try:
            return await asyncio.to_thread(sess.rewind_to_step, idx, reseed_rng=req.reseed_rng)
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
                accept_open_team_sheet=req.ots_mode,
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
            if kind == "rl_minimax":
                return RLVGCPlayer(
                    policy=state.advisor.policy,
                    device=state.advisor.device,
                    deterministic=False,
                    search_depth=req.lookahead_depth,
                    use_nash_minimax=True,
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

    # --- Level 1: Single Tactical Scenario Sandbox ---
    @app.get("/api/scenario/presets")
    async def get_scenario_presets():
        return {"presets": list_scenario_presets()}

    @app.post("/api/scenario/analyze")
    async def analyze_custom_scenario(req: ScenarioAnalyzeRequest):
        try:
            battle = await asyncio.to_thread(build_battle_from_scenario, req.model_dump())
            analysis = await asyncio.to_thread(
                state.advisor.analyze_battle,
                battle,
                top_k=6,
                lookahead_depth=req.lookahead_depth,
                risk_mode=req.risk_mode,
                ots_mode=req.ots_mode,
            )
            return {"scenario": req.model_dump(), "analysis": analysis}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/scenario/export-report")
    async def export_scenario_report(req: ScenarioAnalyzeRequest):
        from datetime import datetime as _dt

        try:
            battle = await asyncio.to_thread(build_battle_from_scenario, req.model_dump())
            an = await asyncio.to_thread(
                state.advisor.analyze_battle,
                battle,
                top_k=6,
                lookahead_depth=req.lookahead_depth,
                risk_mode=req.risk_mode,
                ots_mode=req.ots_mode,
            )
            snap = snapshot_battle(battle)
            opp_resps = [
                OpponentResponseCandidate(
                    rank=int(o["rank"]),
                    description=o["description"],
                    short_label=o["short_label"],
                    prob=float(o["prob"]),
                    description_zh=o.get("description_zh", ""),
                    description_en=o.get("description_en", ""),
                    short_label_zh=o.get("short_label_zh", ""),
                    short_label_en=o.get("short_label_en", ""),
                    nash_prob=float(o.get("nash_prob", 0.0)),
                    is_dominated=bool(o.get("is_dominated", False)),
                    dominated_by=o.get("dominated_by"),
                )
                for o in an.get("opp_responses", [])
            ]
            cands = []
            for c in an.get("recommendations", []):
                branches = [OutcomeBranch(**b) for b in c.get("outcomes_vs_opp", [])]
                cands.append(
                    CandidateDecision(
                        rank=int(c["rank"]),
                        action=(int(c["action"][0]), int(c["action"][1])),
                        description=c["description"],
                        short_label=c["short_label"],
                        is_chosen=bool(c.get("is_nash_best") or c.get("is_chosen")),
                        policy_prob=float(c["policy_prob"]),
                        slot0_prob=float(c["slot0_prob"]),
                        slot1_cond_prob=float(c["slot1_cond_prob"]),
                        heuristic_score=float(c["heuristic_score"]),
                        expected_outcome_score=float(c["expected_outcome_score"]),
                        worst_case_score=float(c["worst_case_score"]),
                        best_case_score=float(c["best_case_score"]),
                        hit_reliability=float(c["hit_reliability"]),
                        outcomes_vs_opp=branches,
                        description_zh=c.get("description_zh", ""),
                        description_en=c.get("description_en", ""),
                        short_label_zh=c.get("short_label_zh", ""),
                        short_label_en=c.get("short_label_en", ""),
                        cvar_20_score=float(c.get("cvar_20_score", 0.0)),
                        volatility=float(c.get("volatility", 0.0)),
                        adaptive_risk_score=float(c.get("adaptive_risk_score", 0.0)),
                        nash_prob=float(c.get("nash_prob", 0.0)),
                        maxmin_value=float(c.get("maxmin_value", 0.0)),
                        nash_ev=float(c.get("nash_ev", 0.0)),
                        is_dominated=bool(c.get("is_dominated", False)),
                        dominated_by=c.get("dominated_by"),
                    )
                )
            chosen_c = next((c for c in cands if c.is_chosen), cands[0] if cands else None)
            aud_raw = an.get("audit")
            audit = DecisionAudit(**aud_raw) if aud_raw else None
            reas = an.get("reasoning") or {}
            rec = DecisionRecord(
                step_index=0,
                turn=int(battle.turn),
                phase=an["phase"],
                board_before=snap,
                value_before=float(an["value_estimate"]),
                win_prob_before=float(an["win_prob"]),
                slot0_entropy=float(an["joint_entropy"]) * 0.5,
                slot1_entropy=float(an["joint_entropy"]) * 0.5,
                joint_entropy=float(an["joint_entropy"]),
                chosen_action=chosen_c.action if chosen_c else (0, 0),
                chosen_description=chosen_c.description if chosen_c else "",
                chosen_description_zh=chosen_c.description_zh if chosen_c else "",
                chosen_description_en=chosen_c.description_en if chosen_c else "",
                chosen_prob=chosen_c.policy_prob if chosen_c else 0.0,
                opp_responses_considered=opp_resps,
                candidates=cands,
                actual_outcome=None,
                audit=audit,
                value_std=float(an.get("value_std", 0.0)),
                value_cvar_20=float(an.get("value_cvar_20", 0.0)),
                risk_regime=str(an.get("risk_regime", "Balanced")),
                opp_brought_belief={b["species"]: float(b["brought_prob"]) for b in an.get("opp_brought_belief", [])},
                game_theory=an.get("game_theory"),
                reasoning_steps_zh=list(reas.get("reasoning_steps_zh", [])),
                reasoning_steps_en=list(reas.get("reasoning_steps_en", [])),
                speed_analysis_zh=list(reas.get("speed_analysis_zh", [])),
                speed_analysis_en=list(reas.get("speed_analysis_en", [])),
                rng_forecast_zh=list(reas.get("rng_forecast_zh", [])),
                rng_forecast_en=list(reas.get("rng_forecast_en", [])),
            )
            p1_sp = [m.species for m in snap.my_team]
            p2_sp = [m.species for m in snap.opp_team]
            doc = BattleAnalysisDocument(
                schema_version="1.3",
                battle_id=battle.battle_tag,
                battle_format=req.battle_format,
                timestamp=_dt.now().strftime("%Y-%m-%d %H:%M:%S"),
                p1_meta=PlayerSummary(
                    name="L1 Custom Scenario P1",
                    agent_type=f"RL + {req.lookahead_depth}-Ply Max-Min Nash",
                    checkpoint=state.advisor.checkpoint_path,
                    team_id="l1_p1",
                    team_name="L1 自定义场景己方阵容",
                    team_name_zh="L1 自定义场景己方阵容",
                    team_name_en="L1 Custom Scenario P1",
                    roster=[tr_species(s, "en") for s in p1_sp],
                    roster_zh=[tr_species(s, "zh") for s in p1_sp],
                ),
                p2_meta=PlayerSummary(
                    name="L1 Custom Scenario P2",
                    agent_type="Custom Tactical Board",
                    checkpoint=None,
                    team_id="l1_p2",
                    team_name="L1 自定义场景对手阵容",
                    team_name_zh="L1 自定义场景对手阵容",
                    team_name_en="L1 Custom Scenario P2",
                    roster=[tr_species(s, "en") for s in p2_sp],
                    roster_zh=[tr_species(s, "zh") for s in p2_sp],
                ),
                result=BattleResultSummary(
                    winner="Tie",
                    total_turns=int(battle.turn),
                    final_alive_p1=snap.my_alive_count,
                    final_alive_p2=snap.opp_alive_estimate,
                    p1_brought=[tr_species(s, "en") for s in p1_sp[:4]],
                    p1_brought_zh=[tr_species(s, "zh") for s in p1_sp[:4]],
                    p2_revealed=[tr_species(m.species, "en") for m in snap.opp_team if m.revealed][:4],
                    p2_revealed_zh=[tr_species(m.species, "zh") for m in snap.opp_team if m.revealed][:4],
                    p2_leads=[tr_species(s, "en") for s in p2_sp[:2]],
                    p2_leads_zh=[tr_species(s, "zh") for s in p2_sp[:2]],
                    rationality_score=max(0.0, 100.0 - (audit.regret_vs_best_ev * 50.0 if audit else 0.0)),
                    avg_regret=audit.regret_vs_best_ev if audit else 0.0,
                    avg_entropy=float(an["joint_entropy"]),
                    heuristic_agreement_rate=1.0 if (audit and audit.agreement_with_heuristic) else 0.0,
                    tag_counts={audit.tag: 1} if audit else {},
                ),
                decisions=[rec],
            )
            rid = f"scenario_{uuid.uuid4().hex[:8]}"
            out_dir = REPORTS_ROOT / rid
            doc.save_json(out_dir / "battle_trace.json")
            arts = await asyncio.to_thread(
                export_battle_report, doc, out_dir, lang=req.lang, export_pdf=True, export_pngs=True
            )
            pdf_name = Path(arts["pdf_path"]).name
            pages_folder = f"pages_{req.lang}" if req.lang != "bilingual" else "pages"
            return {
                "report_id": rid,
                "num_pages": arts["num_pages"],
                "pdf_url": f"/reports/{rid}/{pdf_name}",
                "json_url": f"/reports/{rid}/battle_trace.json",
                "overview_png_url": f"/reports/{rid}/{pages_folder}/page_02_step_00_t{battle.turn}_{an['phase']}.png",
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Level 3: Format / Rule Environment Meta Explorer (EGTA Nash Equilibrium) ---
    @app.post("/api/meta/explore")
    async def explore_format_meta(req: MetaExploreRequest):
        if not is_port_open("127.0.0.1", state.showdown_port, timeout=0.3):
            raise HTTPException(
                status_code=503,
                detail=f"Local Pokemon Showdown is not running on port {state.showdown_port}.",
            )
        all_teams = state.team_service.list_all_teams()
        chosen_ids = req.team_ids if len(req.team_ids) >= 2 else [t["team_id"] for t in all_teams[:4]]
        entries: list[TeamEntry] = []
        for tid in chosen_ids[:6]:
            try:
                entries.append(state.team_service.get_team_entry(tid))
            except Exception:
                pass
        if len(entries) < 2:
            raise HTTPException(status_code=400, detail="Need at least 2 valid teams to run Meta exploration.")

        pool = TeamPool(entries)

        def _meta_player_factory(acct, tb):
            common = dict(
                account_configuration=acct,
                battle_format=req.battle_format,
                server_configuration=state.server_cfg,
                accept_open_team_sheet=req.ots_mode,
                team=tb,
                log_level=40,
            )
            if req.agent_kind == "rl_minimax":
                return RLVGCPlayer(
                    policy=state.advisor.policy,
                    device=state.advisor.device,
                    deterministic=False,
                    search_depth=req.lookahead_depth,
                    use_nash_minimax=True,
                    **common,
                )
            if req.agent_kind == "rl":
                return RLVGCPlayer(
                    policy=state.advisor.policy,
                    device=state.advisor.device,
                    deterministic=False,
                    **common,
                )
            return HeuristicVGCPlayer(noise_std=0.06, **common)

        evaluator = MetaTournamentEvaluator(
            team_pool=pool,
            server_configuration=state.server_cfg,
            player_factory=_meta_player_factory,
            meta_config=MetaConfig(
                battle_format=req.battle_format,
                games_per_pair=req.games_per_pair,
                accept_open_team_sheet=req.ots_mode,
            ),
        )
        meta_res, matchup_stats = await evaluator.run_round_robin_async(verbose=False)
        mat = meta_res.winrate_matrix
        team_names = [e.display_name for e in entries]
        team_names_zh = [e.get_name("zh") for e in entries]
        team_names_en = [e.get_name("en") for e in entries]

        cand_eval = None
        if req.candidate_team_id and req.candidate_team_id in [e.team_id for e in entries]:
            c_idx = [e.team_id for e in entries].index(req.candidate_team_id)
            ce = evaluate_candidate_holdout(c_idx, [e.team_id for e in entries], mat)
            cand_eval = {
                "team_id": req.candidate_team_id,
                "team_name": team_names[c_idx],
                "expected_winrate_vs_nash": round(float(ce.expected_winrate_vs_nash), 4),
                "worst_matchup_winrate": round(float(ce.worst_matchup[1]), 4),
                "worst_matchup_team": str(ce.worst_matchup[0]),
                "is_meta_breaker": bool(ce.is_meta_breaker),
                "holdout_mode": len(entries) >= 3,
            }

        display_map = {e.team_id: e.display_name for e in entries}
        return {
            "battle_format": req.battle_format,
            "ots_mode": req.ots_mode,
            "agent_kind": req.agent_kind,
            "games_per_pair": req.games_per_pair,
            "team_ids": [e.team_id for e in entries],
            "team_names": team_names,
            "team_names_zh": team_names_zh,
            "team_names_en": team_names_en,
            "winrate_matrix": [[round(float(v), 4) for v in row] for row in mat],
            "nash_weights": [round(float(w), 4) for w in meta_res.nash_weights],
            "replicator_weights": [round(float(w), 4) for w in meta_res.replicator_final],
            "elo": [round(float(e), 1) for e in meta_res.elo],
            "expected_vs_nash": [round(float(v), 4) for v in meta_res.expected_vs_nash],
            "exploitability": round(float(meta_res.exploitability), 5),
            "matchups": [
                {
                    "team_a": s.team_a,
                    "team_b": s.team_b,
                    "wins_a": s.wins_a,
                    "games": s.games,
                    "ci_low": round(s.wilson_ci_95[0], 4),
                    "ci_high": round(s.wilson_ci_95[1], 4),
                    "top_leads_a": s.top_leads_a,
                }
                for s in matchup_stats
            ],
            "candidate_eval": cand_eval,
            "markdown_report": meta_res.format_markdown_report(display_names=display_map),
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
