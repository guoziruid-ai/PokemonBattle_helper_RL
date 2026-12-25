"""Launch the local Gen 9 VGC Live In-Game Analyzer & Team Simulation Workbench."""

from __future__ import annotations

import argparse

import uvicorn

from vgc_rl.web.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Start the Gen 9 VGC RL Live In-Game Analyzer & Custom-Team Simulation Workbench."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Web UI & API port (default 8080)")
    parser.add_argument("--showdown-port", type=int, default=8000, help="Local Showdown port (default 8000)")
    parser.add_argument(
        "--auto-server",
        action="store_true",
        help="Automatically start and stop the local Pokemon Showdown server",
    )
    parser.add_argument("--checkpoint", default=None, help="Optional RL checkpoint (.pt) path")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    args = parser.parse_args()

    print("=== Gen 9 VGC RL Live Analyzer & Team Simulation Workbench ===")
    print(f"  Workbench URL : http://{args.host}:{args.port}")
    print(f"  Showdown Port : {args.showdown_port} (auto_start={args.auto_start if hasattr(args, 'auto_start') else args.auto_server})")
    print(f"  Userscript    : http://{args.host}:{args.port}/tools/showdown_live_advisor.user.js")

    app = create_app(
        showdown_port=args.showdown_port,
        auto_start_showdown=args.auto_server,
        checkpoint_path=args.checkpoint,
        device=args.device,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
