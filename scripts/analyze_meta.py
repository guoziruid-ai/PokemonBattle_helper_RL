"""Phase 1 CLI: Automated Round-Robin Gen 9 VGC Meta Exploration & Nash Equilibrium Discovery."""

from __future__ import annotations

import argparse
from pathlib import Path

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.agents.rl_player import RLVGCPlayer
from vgc_rl.config import MetaConfig, resolve_device
from vgc_rl.meta.evaluator import MetaTournamentEvaluator
from vgc_rl.server import LocalShowdownServer, make_server_configuration
from vgc_rl.teams import FixedTeamBuilder, TeamPool


def main() -> None:
    parser = argparse.ArgumentParser(description="Explore a VGC format Meta via automated round-robin + Nash LP.")
    parser.add_argument("--format", default="gen9vgc2025regi", help="VGC Showdown format ID")
    parser.add_argument("--games-per-pair", type=int, default=2, help="Battles per unique team pair")
    parser.add_argument("--agent", choices=["heuristic", "rl", "random"], default="heuristic")
    parser.add_argument("--checkpoint", default=None, help="RL checkpoint path (required when --agent rl)")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--teams-dir", default=None, help="Optional directory of .txt Showdown team pastes")
    parser.add_argument("--team-limit", type=int, default=0, help="Optional limit on number of teams (0 = all)")
    parser.add_argument("--lang", choices=["zh", "en", "bilingual"], default="bilingual", help="Report language")
    parser.add_argument("--output-dir", default="outputs/meta", help="Directory for Markdown/JSON reports")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--auto-server", action="store_true", help="Auto-start/stop local Showdown server")
    args = parser.parse_args()

    pool = TeamPool.from_paste_directory(args.teams_dir) if args.teams_dir else TeamPool.load_default()
    if args.team_limit and args.team_limit > 0:
        pool = TeamPool(pool.teams[: args.team_limit])

    device = resolve_device(args.device)
    loaded_policy = None
    if args.agent == "rl":
        if not args.checkpoint or not Path(args.checkpoint).exists():
            raise FileNotFoundError("Please specify a valid --checkpoint path when using --agent rl")
        loaded_policy, _ = VGCAutoregressivePolicy.load_checkpoint(args.checkpoint, device=device)

    meta_cfg = MetaConfig(
        battle_format=args.format,
        games_per_pair=args.games_per_pair,
        output_dir=str(Path(args.output_dir).resolve()),
    )

    print("=== Gen 9 VGC Meta Exploration & Advantageous Team Discovery ===")
    print(f"  Format         : {meta_cfg.battle_format}")
    print(f"  Agent          : {args.agent}" + (f" ({args.checkpoint})" if args.checkpoint else ""))
    print(f"  Teams ({len(pool)})      : {', '.join(pool.ids)}")
    print(f"  Games per pair : {meta_cfg.games_per_pair}")

    def _run(server_cfg) -> None:
        def factory(account_cfg, team_builder: FixedTeamBuilder):
            common = dict(
                account_configuration=account_cfg,
                battle_format=meta_cfg.battle_format,
                server_configuration=server_cfg,
                accept_open_team_sheet=meta_cfg.accept_open_team_sheet,
                team=team_builder,
                log_level=40,
            )
            if args.agent == "rl":
                assert loaded_policy is not None
                return RLVGCPlayer(policy=loaded_policy, device=device, deterministic=False, **common)
            if args.agent == "random":
                return RandomVGCPlayer(**common)
            return HeuristicVGCPlayer(noise_std=0.08, **common)

        evaluator = MetaTournamentEvaluator(
            team_pool=pool,
            server_configuration=server_cfg,
            player_factory=factory,
            meta_config=meta_cfg,
        )
        analysis, _ = evaluator.run_round_robin(verbose=True, save_outputs=True)
        display_names = {t.team_id: t.get_name(args.lang) for t in pool.teams}
        print("\n" + analysis.format_markdown_report(display_names=display_names, lang=args.lang))
        print(f"Saved report & JSON to: {meta_cfg.output_dir}")

    if args.auto_server:
        with LocalShowdownServer(port=args.port) as server_cfg:
            _run(server_cfg)
    else:
        _run(make_server_configuration(port=args.port))


if __name__ == "__main__":
    main()
