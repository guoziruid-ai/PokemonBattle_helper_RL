"""Empirical Game-Theoretic Analysis (EGTA) & Meta Exploration tools for VGC."""

from vgc_rl.meta.evaluator import MatchupStats, MetaTournamentEvaluator
from vgc_rl.meta.nash import (
    CandidateEvaluation,
    MetaAnalysisResult,
    analyze_meta_matrix,
    compute_bradley_terry_elo,
    evaluate_candidate_against_meta,
    replicator_dynamics,
    solve_symmetric_nash,
)

__all__ = [
    "CandidateEvaluation",
    "MatchupStats",
    "MetaAnalysisResult",
    "MetaTournamentEvaluator",
    "analyze_meta_matrix",
    "compute_bradley_terry_elo",
    "evaluate_candidate_against_meta",
    "replicator_dynamics",
    "solve_symmetric_nash",
]
