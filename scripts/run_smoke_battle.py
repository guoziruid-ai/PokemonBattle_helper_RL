"""End-to-end smoke test: automated Gen 9 VGC battle + Top-K lead & move recommendations."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import torch

from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.battle.double_battle import DoubleBattle
from poke_env.ps_client import AccountConfiguration

from vgc_rl.agents.heuristics import HeuristicVGCPlayer
from vgc_rl.agents.network import VGCAutoregressivePolicy
from vgc_rl.agents.rl_player import RLVGCPlayer
from vgc_rl.config import ModelConfig, resolve_device
from vgc_rl.env.action_space import describe_action
from vgc_rl.server import LocalShowdownServer, make_server_configuration
from vgc_rl.teams import FixedTeamBuilder, TeamPool


class DemoAdvisorRLPlayer(RLVGCPlayer):
    """RLVGCPlayer that logs Top-3 Team Preview and Turn-1 tactical move recommendations."""

    def __init__(self, *args, lang: str = "bilingual", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.lang = lang
        self._logged_turn1 = False

    def teampreview(self, battle: AbstractBattle) -> str:
        assert isinstance(battle, DoubleBattle)
        recs = self.recommend_decisions(battle, top_k=3, lang=self.lang)
        print(f"\n=== [Assistant] Top-3 Team Preview Lead Recommendations ({self.lang}) ===")
        for idx, rec in enumerate(recs, start=1):
            print(
                f"  #{idx} {rec['description']} | "
                f"prob={rec['probability']*100:.1f}% | V(s)={rec['value_estimate']:+.3f}"
            )
        cmd = super().teampreview(battle)
        print(f"  => Chosen Team Preview Order: {cmd}")
        return cmd

    def choose_move(self, battle: AbstractBattle):
        assert isinstance(battle, DoubleBattle)
        if not self._logged_turn1 and battle.turn == 1:
            self._logged_turn1 = True
            recs = self.recommend_decisions(battle, top_k=3, lang=self.lang)
            print(f"\n=== [Assistant] Turn 1 Top-3 Joint Move Recommendations ({self.lang}) ===")
            for idx, rec in enumerate(recs, start=1):
                print(
                    f"  #{idx} {rec['description']} | "
                    f"prob={rec['probability']*100:.1f}% | V(s)={rec['value_estimate']:+.3f}"
                )
        return super().choose_move(battle)


async def _run_battle(
    server_cfg,
    battle_format: str,
    team1_id: str,
    team2_id: str,
    checkpoint: str | None,
    device: torch.device,
    lang: str = "bilingual",
) -> None:
    pool = TeamPool.load_default()
    t1 = pool[team1_id]
    t2 = pool[team2_id]

    if checkpoint and Path(checkpoint).exists():
        policy, extra = VGCAutoregressivePolicy.load_checkpoint(checkpoint, device=device)
        print(f"Loaded checkpoint {checkpoint} (extra={extra})")
    else:
        policy = VGCAutoregressivePolicy(ModelConfig()).to(device)
        print("Using freshly initialized VGCAutoregressivePolicy (demo mode)")

    p1 = DemoAdvisorRLPlayer(
        policy=policy,
        device=device,
        deterministic=True,
        lang=lang,
        account_configuration=AccountConfiguration.generate("RLDemo", rand=True),
        battle_format=battle_format,
        server_configuration=server_cfg,
        accept_open_team_sheet=True,
        team=FixedTeamBuilder(t1),
        log_level=40,
    )
    p2 = HeuristicVGCPlayer(
        seed=42,
        account_configuration=AccountConfiguration.generate("HeurBot", rand=True),
        battle_format=battle_format,
        server_configuration=server_cfg,
        accept_open_team_sheet=True,
        team=FixedTeamBuilder(t2),
        log_level=40,
    )

    print(f"\nStarting local {battle_format} battle:")
    print(f"  P1 (RL Assistant): {t1.display_name}")
    print(f"  P2 (HeuristicBot): {t2.display_name}")
    try:
        await p1.battle_against(p2, n_battles=1)
        battle = list(p1.battles.values())[0]
        outcome = "P1 WIN" if battle.won else "P2 WIN"
        print(f"\n=== Battle Complete: {outcome} in {battle.turn} turns ===")
        print(f"  P1 Team Preview History: {p1.teampreview_history}")
    finally:
        await p1.ps_client.stop_listening()
        await p2.ps_client.stop_listening()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Gen 9 VGC smoke battle with recommendation logs.")
    parser.add_argument("--format", default="gen9vgc2025regi", help="Showdown VGC battle format")
    parser.add_argument("--team1", default="miraidon_offense", help="Team ID for P1 (RL Assistant)")
    parser.add_argument("--team2", default="calyrex_shadow_balance", help="Team ID for P2 (HeuristicBot)")
    parser.add_argument("--checkpoint", default=None, help="Optional trained checkpoint path")
    parser.add_argument("--device", default="auto", help="Device: auto, cuda, or cpu")
    parser.add_argument("--lang", choices=["zh", "en", "bilingual"], default="bilingual", help="Output language mode")
    parser.add_argument("--port", type=int, default=8000, help="Local Showdown port")
    parser.add_argument("--auto-server", action="store_true", help="Auto-start local Showdown server")
    args = parser.parse_args()

    device = resolve_device(args.device)
    print(f"Running on device: {device}")

    if args.auto_server:
        with LocalShowdownServer(port=args.port) as server_cfg:
            asyncio.run(_run_battle(server_cfg, args.format, args.team1, args.team2, args.checkpoint, device, lang=args.lang))
    else:
        server_cfg = make_server_configuration(port=args.port)
        asyncio.run(_run_battle(server_cfg, args.format, args.team1, args.team2, args.checkpoint, device, lang=args.lang))


if __name__ == "__main__":
    main()
