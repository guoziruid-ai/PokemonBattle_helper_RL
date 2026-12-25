"""Run a Gen 9 VGC battle (or load saved JSON) and export visual PDF + PNG decision analysis reports."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from poke_env.ps_client import AccountConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.analysis.recorder import AnalyzingRLVGCPlayer
from vgc_rl.analysis.schema import BattleAnalysisDocument
from vgc_rl.analysis.visualizer import export_battle_report
from vgc_rl.config import ModelConfig, resolve_device
from vgc_rl.server import LocalShowdownServer, make_server_configuration
from vgc_rl.teams import FixedTeamBuilder, TeamPool


async def _run_and_record(
    *,
    server_cfg,
    battle_format: str,
    team1_id: str,
    team2_id: str,
    checkpoint: str | None,
    device,
    top_k: int,
    deterministic: bool,
) -> BattleAnalysisDocument:
    pool = TeamPool.load_default()
    t1 = pool[team1_id]
    t2 = pool[team2_id]

    if checkpoint and Path(checkpoint).exists():
        policy, _ = VGCAutoregressivePolicy.load_checkpoint(checkpoint, device=device)
        ckpt_label = str(checkpoint)
    else:
        policy = VGCAutoregressivePolicy(ModelConfig()).to(device)
        ckpt_label = None

    p1 = AnalyzingRLVGCPlayer(
        policy=policy,
        device=device,
        top_k=top_k,
        deterministic=deterministic,
        checkpoint_path=ckpt_label,
        account_configuration=AccountConfiguration.generate("RLAudit", rand=True),
        battle_format=battle_format,
        server_configuration=server_cfg,
        accept_open_team_sheet=True,
        team=FixedTeamBuilder(t1),
        log_level=40,
    )
    p2 = HeuristicVGCPlayer(
        seed=42,
        account_configuration=AccountConfiguration.generate("OppHeur", rand=True),
        battle_format=battle_format,
        server_configuration=server_cfg,
        accept_open_team_sheet=True,
        team=FixedTeamBuilder(t2),
        log_level=40,
    )

    try:
        await p1.battle_against(p2, n_battles=1)
        return p1.finalize_document(
            p1_team_id=t1.team_id,
            p1_team_name=t1.display_name,
            p2_team_id=t2.team_id,
            p2_team_name=t2.display_name,
            p2_agent_type="HeuristicVGCPlayer",
        )
    finally:
        await p1.ps_client.stop_listening()
        await p2.ps_client.stop_listening()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PDF/PNG VGC battle decision analysis reports.")
    parser.add_argument("--from-json", default=None, help="Re-render PDF/PNG from an existing battle_trace.json")
    parser.add_argument("--format", default="gen9vgc2025regi", help="Showdown VGC battle format")
    parser.add_argument("--team1", default="miraidon_offense", help="Team ID for P1 (RL model)")
    parser.add_argument("--team2", default="calyrex_shadow_balance", help="Team ID for P2 (opponent)")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/ppo_latest.pt", help="RL checkpoint path")
    parser.add_argument("--top-k", type=int, default=5, help="Top-K candidates per turn")
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of greedy argmax")
    parser.add_argument("--key-turns-only", action="store_true", help="Export only key/notable turns + teampreview")
    parser.add_argument("--max-pages", type=int, default=None, help="Optional max turn pages to render")
    parser.add_argument("--lang", choices=["zh", "en", "bilingual"], default="bilingual", help="Report language mode")
    parser.add_argument("--all-langs", action="store_true", help="Export zh, en, and bilingual reports simultaneously")
    parser.add_argument("--output-dir", default="outputs/reports/latest", help="Output directory")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--auto-server", action="store_true", help="Auto-start local Showdown server")
    args = parser.parse_args()

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.from_json:
        print(f"Loading existing battle trace: {args.from_json}")
        doc = BattleAnalysisDocument.load_json(args.from_json)
    else:
        device = resolve_device(args.device)
        ckpt = args.checkpoint if (args.checkpoint and Path(args.checkpoint).exists()) else None
        print(f"Running instrumented {args.format} battle on {device} (ckpt={ckpt or 'random-init'})...")
        if args.auto_server:
            with LocalShowdownServer(port=args.port) as server_cfg:
                doc = asyncio.run(
                    _run_and_record(
                        server_cfg=server_cfg,
                        battle_format=args.format,
                        team1_id=args.team1,
                        team2_id=args.team2,
                        checkpoint=ckpt,
                        device=device,
                        top_k=args.top_k,
                        deterministic=not args.stochastic,
                    )
                )
        else:
            doc = asyncio.run(
                _run_and_record(
                    server_cfg=make_server_configuration(port=args.port),
                    battle_format=args.format,
                    team1_id=args.team1,
                    team2_id=args.team2,
                    checkpoint=ckpt,
                    device=device,
                    top_k=args.top_k,
                    deterministic=not args.stochastic,
                )
            )
        json_path = doc.save_json(out_dir / "battle_trace.json")
        print(f"Saved structured trace JSON -> {json_path}")

    langs_to_export = ["bilingual", "zh", "en"] if args.all_langs else [args.lang]
    for lang_mode in langs_to_export:
        artifacts = export_battle_report(
            doc,
            out_dir,
            lang=lang_mode,
            export_pdf=True,
            export_pngs=True,
            key_turns_only=args.key_turns_only,
            max_turn_pages=args.max_pages,
        )
        print(f"\n=== Battle Analysis Report Generated [{lang_mode}] ===")
        print(f"  Winner            : {doc.result.winner} ({doc.result.total_turns} turns, {len(doc.decisions)} decisions)")
        print(f"  Rationality Score : {doc.result.rationality_score:.1f} / 100 (avg regret={doc.result.avg_regret:.2f})")
        print(f"  Audit Tags        : {doc.result.tag_counts}")
        print(f"  Multi-page PDF    : {artifacts['pdf_path']} ({artifacts['num_pages']} pages)")
        print(f"  PNG Gallery       : {len(artifacts['png_paths'])} images")


if __name__ == "__main__":
    main()
