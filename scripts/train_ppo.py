"""Phase 1 CLI: Train Maskable Autoregressive PPO on Gen 9 VGC Doubles."""

from __future__ import annotations

import argparse
from pathlib import Path

from vgc_rl.config import EnvConfig, ModelConfig, PPOConfig, resolve_device
from vgc_rl.server import LocalShowdownServer, make_server_configuration
from vgc_rl.teams import TeamPool
from vgc_rl.training.ppo_trainer import AutoregressivePPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Maskable Autoregressive PPO on Gen 9 VGC Doubles.")
    parser.add_argument("--format", default="gen9vgc2025regi", help="VGC Showdown format ID")
    parser.add_argument("--mode", choices=["heuristic", "selfplay", "random"], default="heuristic")
    parser.add_argument("--episodes", type=int, default=40, help="Number of training battles")
    parser.add_argument("--update-every", type=int, default=4, help="Episodes per PPO update")
    parser.add_argument("--lr", type=float, default=3e-4, help="AdamW learning rate")
    parser.add_argument("--d-model", type=int, default=128, help="Transformer hidden dimension")
    parser.add_argument("--n-layers", type=int, default=2, help="Transformer encoder layers")
    parser.add_argument("--cts-dropout", type=float, default=0.25, help="Probability of masking unrevealed opp OTS info per episode")
    parser.add_argument("--belief-coef", type=float, default=0.20, help="CTDE auxiliary opponent-brought belief loss weight")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from")
    parser.add_argument("--checkpoint-dir", default="outputs/checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--teams-dir", default=None, help="Optional directory of .txt Showdown team pastes")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--auto-server", action="store_true", help="Auto-start/stop local Showdown server")
    args = parser.parse_args()

    pool = TeamPool.from_paste_directory(args.teams_dir) if args.teams_dir else TeamPool.load_default()
    env_cfg = EnvConfig(battle_format=args.format)
    model_cfg = ModelConfig(d_model=args.d_model, n_layers=args.n_layers)
    ppo_cfg = PPOConfig(
        episodes=args.episodes,
        mode=args.mode,
        device=args.device,
        seed=args.seed,
        learning_rate=args.lr,
        update_every_episodes=args.update_every,
        cts_dropout_prob=args.cts_dropout,
        belief_loss_coef=args.belief_coef,
        checkpoint_dir=str(Path(args.checkpoint_dir).resolve()),
    )

    device = resolve_device(args.device)
    print(f"=== VGC Autoregressive PPO Training ===")
    print(f"  Format    : {env_cfg.battle_format}")
    print(f"  Mode      : {ppo_cfg.mode}")
    print(f"  Episodes  : {ppo_cfg.episodes}")
    print(f"  Team Pool : {len(pool)} teams ({', '.join(pool.ids)})")
    print(f"  Device    : {device}")

    def _run(server_cfg) -> None:
        trainer = AutoregressivePPOTrainer(
            server_configuration=server_cfg,
            team_pool=pool,
            env_config=env_cfg,
            model_config=model_cfg,
            ppo_config=ppo_cfg,
            resume_checkpoint=args.resume,
        )
        try:
            updates = trainer.train(verbose=True)
            print(f"\nTraining complete! Total PPO updates: {len(updates)}")
            print(f"Checkpoints saved to: {ppo_cfg.checkpoint_dir}")
        finally:
            trainer.close()

    if args.auto_server:
        with LocalShowdownServer(port=args.port) as server_cfg:
            _run(server_cfg)
    else:
        _run(make_server_configuration(port=args.port))


if __name__ == "__main__":
    main()
