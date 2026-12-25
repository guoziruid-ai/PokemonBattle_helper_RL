"""Automated Round-Robin Gen 9 VGC Meta Tournament Evaluator."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from poke_env.player.player import Player
from poke_env.ps_client import AccountConfiguration, ServerConfiguration

from vgc_rl.config import MetaConfig
from vgc_rl.meta.nash import MetaAnalysisResult, analyze_meta_matrix
from vgc_rl.teams import FixedTeamBuilder, TeamEntry, TeamPool


@dataclass
class MatchupStats:
    team_a: str
    team_b: str
    wins_a: int = 0
    games: int = 0
    top_leads_a: dict[str, int] = field(default_factory=dict)
    top_leads_b: dict[str, int] = field(default_factory=dict)

    @property
    def winrate_a(self) -> float:
        return self.wins_a / self.games if self.games > 0 else 0.5


PlayerFactory = Callable[[AccountConfiguration, FixedTeamBuilder], Player]


class MetaTournamentEvaluator:
    """Runs automated pairwise VGC battles across a TeamPool to discover Meta equilibria."""

    def __init__(
        self,
        *,
        team_pool: TeamPool,
        server_configuration: ServerConfiguration,
        player_factory: PlayerFactory,
        meta_config: Optional[MetaConfig] = None,
    ) -> None:
        self.team_pool = team_pool
        self.server_configuration = server_configuration
        self.player_factory = player_factory
        self.meta_config = meta_config or MetaConfig()

    async def _play_matchup_async(
        self,
        team_a: TeamEntry,
        team_b: TeamEntry,
        n_games: int,
        pair_index: int,
    ) -> MatchupStats:
        acct_a = AccountConfiguration.generate(f"MA{pair_index}", rand=True)
        acct_b = AccountConfiguration.generate(f"MB{pair_index}", rand=True)
        player_a = self.player_factory(acct_a, FixedTeamBuilder(team_a))
        player_b = self.player_factory(acct_b, FixedTeamBuilder(team_b))

        try:
            await player_a.battle_against(player_b, n_battles=n_games)
            wins_a = int(player_a.n_won_battles)
            leads_a = Counter(
                names for _, names in getattr(player_a, "teampreview_history", [])
            )
            leads_b = Counter(
                names for _, names in getattr(player_b, "teampreview_history", [])
            )
            return MatchupStats(
                team_a=team_a.team_id,
                team_b=team_b.team_id,
                wins_a=wins_a,
                games=n_games,
                top_leads_a=dict(leads_a.most_common(3)),
                top_leads_b=dict(leads_b.most_common(3)),
            )
        finally:
            await player_a.ps_client.stop_listening()
            await player_b.ps_client.stop_listening()

    async def run_round_robin_async(
        self,
        verbose: bool = True,
    ) -> tuple[MetaAnalysisResult, list[MatchupStats]]:
        k = len(self.team_pool)
        n_games = self.meta_config.games_per_pair
        matrix = np.full((k, k), 0.5, dtype=np.float64)
        all_stats: list[MatchupStats] = []

        total_pairs = k * (k - 1) // 2
        pair_idx = 0
        for i in range(k):
            for j in range(i + 1, k):
                pair_idx += 1
                ta = self.team_pool[i]
                tb = self.team_pool[j]
                stats = await self._play_matchup_async(ta, tb, n_games, pair_idx)
                all_stats.append(stats)
                wr = stats.winrate_a
                matrix[i, j] = wr
                matrix[j, i] = 1.0 - wr
                if verbose:
                    print(
                        f"[Matchup {pair_idx:2d}/{total_pairs}] "
                        f"{ta.team_id} vs {tb.team_id}: "
                        f"{stats.wins_a}/{stats.games} ({wr*100:.1f}%)"
                    )

        analysis = analyze_meta_matrix(self.team_pool.ids, matrix)
        return analysis, all_stats

    def run_round_robin(
        self,
        verbose: bool = True,
        save_outputs: bool = True,
    ) -> tuple[MetaAnalysisResult, list[MatchupStats]]:
        analysis, stats = asyncio.run(self.run_round_robin_async(verbose=verbose))

        if save_outputs:
            out_dir = Path(self.meta_config.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            display_names = {t.team_id: t.display_name for t in self.team_pool.teams}
            report_md = analysis.format_markdown_report(display_names=display_names)
            (out_dir / "meta_report.md").write_text(report_md, encoding="utf-8")

            json_payload = {
                "format": self.meta_config.battle_format,
                "games_per_pair": self.meta_config.games_per_pair,
                "team_ids": analysis.team_ids,
                "nash_weights": analysis.nash_weights.tolist(),
                "expected_vs_nash": analysis.expected_vs_nash.tolist(),
                "mean_winrate": analysis.mean_winrate.tolist(),
                "elo": analysis.elo.tolist(),
                "exploitability": analysis.exploitability,
                "winrate_matrix": analysis.winrate_matrix.tolist(),
                "matchups": [
                    {
                        "team_a": s.team_a,
                        "team_b": s.team_b,
                        "wins_a": s.wins_a,
                        "games": s.games,
                        "winrate_a": s.winrate_a,
                        "top_leads_a": s.top_leads_a,
                        "top_leads_b": s.top_leads_b,
                    }
                    for s in stats
                ],
            }
            (out_dir / "meta_results.json").write_text(
                json.dumps(json_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        return analysis, stats
