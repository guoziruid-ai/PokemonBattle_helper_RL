"""Battle decision tracking, counterfactual outcome projection, and PDF/PNG visualization."""

from vgc_rl.analysis.outcome_projector import VGCOutcomeProjector
from vgc_rl.analysis.recorder import AnalyzingRLVGCPlayer, snapshot_battle
from vgc_rl.analysis.schema import (
    ActualTurnOutcome,
    BattleAnalysisDocument,
    BattleResultSummary,
    BoardSnapshot,
    CandidateDecision,
    DecisionAudit,
    DecisionRecord,
    OpponentResponseCandidate,
    OutcomeBranch,
    PlayerSummary,
    PokemonSnapshot,
    TurningPoint,
)

from vgc_rl.analysis.visualizer import configure_chinese_font, export_battle_report

__all__ = [
    "ActualTurnOutcome",
    "AnalyzingRLVGCPlayer",
    "BattleAnalysisDocument",
    "BattleResultSummary",
    "BoardSnapshot",
    "CandidateDecision",
    "DecisionAudit",
    "DecisionRecord",
    "OpponentResponseCandidate",
    "OutcomeBranch",
    "PlayerSummary",
    "PokemonSnapshot",
    "TurningPoint",
    "VGCOutcomeProjector",
    "configure_chinese_font",
    "export_battle_report",
    "snapshot_battle",
]
