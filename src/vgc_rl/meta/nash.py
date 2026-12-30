"""Game-theoretic Meta solvers: Nash Equilibrium (LP), Replicator Dynamics, Elo, and Meta-Breaker scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass
class MetaAnalysisResult:
    team_ids: list[str]
    winrate_matrix: np.ndarray  # shape (K, K), M[i, j] = P(i beats j)
    nash_weights: np.ndarray  # shape (K,), sums to 1
    expected_vs_nash: np.ndarray  # shape (K,), win rate of each team vs Nash mix
    mean_winrate: np.ndarray  # shape (K,), unweighted mean win rate vs field
    elo: np.ndarray  # shape (K,), Bradley-Terry Elo ratings (mean 1500)
    worst_matchup_idx: list[int]
    worst_matchup_wr: np.ndarray
    exploitability: float
    replicator_final: np.ndarray

    def ranked_indices(self) -> list[int]:
        """Rank teams primarily by Nash weight, then by expected winrate vs Nash, then Elo."""
        return sorted(
            range(len(self.team_ids)),
            key=lambda i: (round(float(self.nash_weights[i]), 6), float(self.expected_vs_nash[i]), float(self.elo[i])),
            reverse=True,
        )

    def format_markdown_report(
        self,
        display_names: dict[str, str] | None = None,
        lang: str = "bilingual",
    ) -> str:
        names = display_names or {}
        if lang == "en":
            lines = [
                "# Gen 9 VGC Meta Exploration & Nash Equilibrium Report",
                "",
                f"- **Teams Evaluated**: {len(self.team_ids)}",
                f"- **Nash Exploitability**: `{self.exploitability:.4f}` (0.0000 = exact equilibrium)",
                "",
                "## 1. Meta Team Ranking (Nash Equilibrium & Expected Win Rate)",
                "",
                "| Rank | Team | Nash Weight | Exp. WR vs Meta | Avg WR | Elo | Replicator Final | Worst Matchup |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        else:
            lines = [
                "# Gen 9 VGC 环境探索与纳什均衡报告 (Meta Exploration & Nash Equilibrium)",
                "",
                f"- **评测队伍数 (Teams Evaluated)**: {len(self.team_ids)}",
                f"- **纳什可剥削度 (Exploitability)**: `{self.exploitability:.4f}` (0.0000 = 精确均衡)",
                "",
                "## 1. 优势阵容排名（按纳什均衡权重 & 对环境期望胜率）",
                "",
                "| 排名 | 队伍名称 | 均衡占比 (Nash) | 对均衡环境胜率 | 场均胜率 | Elo | 演化终态占比 | 最差对局 |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
            ]
        for rank, idx in enumerate(self.ranked_indices(), start=1):
            tid = self.team_ids[idx]
            label = names.get(tid, tid)
            worst_id = self.team_ids[self.worst_matchup_idx[idx]]
            lines.append(
                f"| {rank} | **{label}** (`{tid}`) | "
                f"{self.nash_weights[idx]*100:.1f}% | "
                f"{self.expected_vs_nash[idx]*100:.1f}% | "
                f"{self.mean_winrate[idx]*100:.1f}% | "
                f"{self.elo[idx]:.0f} | "
                f"{self.replicator_final[idx]*100:.1f}% | "
                f"`{worst_id}` ({self.worst_matchup_wr[idx]*100:.1f}%) |"
            )

        mat_title = (
            "## 2. Pairwise Win-Rate Matrix $M_{ij}$ (Row vs Column)"
            if lang == "en"
            else "## 2. 队伍克制胜率矩阵 $M_{ij}$ (行队 vs 列队)"
        )
        lines.extend(["", mat_title, ""])
        corner = "Row \\ Col" if lang == "en" else "行 \\ 列"
        header = f"| {corner} | " + " | ".join(self.team_ids) + " |"
        sep = "| :--- | " + " | ".join([":---:"] * len(self.team_ids)) + " |"
        lines.extend([header, sep])
        for i, tid in enumerate(self.team_ids):
            row_vals = [f"{self.winrate_matrix[i, j]*100:.0f}%" for j in range(len(self.team_ids))]
            lines.append(f"| `{tid}` | " + " | ".join(row_vals) + " |")
        lines.append("")
        return "\n".join(lines)


@dataclass(frozen=True)
class CandidateEvaluation:
    candidate_id: str
    expected_winrate_vs_nash: float
    edge_over_equilibrium: float
    is_meta_breaker: bool
    best_matchup: tuple[str, float]
    worst_matchup: tuple[str, float]


def symmetrize_winrate_matrix(winrate_matrix: np.ndarray) -> np.ndarray:
    """Ensure M[i, j] + M[j, i] == 1 and diagonal == 0.5."""
    m = np.asarray(winrate_matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"Expected square winrate matrix, got shape {m.shape}")
    m = np.clip(m, 0.0, 1.0)
    sym = 0.5 * (m + (1.0 - m.T))
    np.fill_diagonal(sym, 0.5)
    return sym


def replicator_dynamics(
    winrate_matrix: np.ndarray,
    *,
    steps: int = 1000,
    lr: float = 0.15,
) -> np.ndarray:
    """Run discrete-time exponential replicator dynamics on symmetric zero-sum winrate matrix."""
    m = symmetrize_winrate_matrix(winrate_matrix)
    k = m.shape[0]
    a = m - 0.5  # antisymmetric payoff in [-0.5, 0.5]
    p = np.full(k, 1.0 / k, dtype=np.float64)
    avg_p = np.zeros(k, dtype=np.float64)
    for t in range(steps):
        payoff = a @ p
        # Hedge / exponential replicator update (always stays strictly on simplex)
        weights = p * np.exp(lr * payoff)
        p = weights / np.sum(weights)
        if t >= steps // 2:
            avg_p += p
    avg_p /= max(1, steps - steps // 2)
    return avg_p / np.sum(avg_p)


def solve_symmetric_nash(winrate_matrix: np.ndarray) -> np.ndarray:
    """Solve exact maximin Nash equilibrium p* for a symmetric zero-sum winrate matrix.

    Given antisymmetric payoff A = M - 0.5, solves:
        maximize v
        subject to:  A p <= -v * 1   (equivalently (A^T p)_j >= v -> since A^T = -A, A p <= -v)
                     sum(p) = 1, p >= 0
    Wait: for symmetric zero-sum games the value v is always 0, and maximizing v such that
    (A p)_i <= -v (i.e. A p + v * 1 <= 0, minimizing -v) finds p* minimizing exploitability!
    """
    m = symmetrize_winrate_matrix(winrate_matrix)
    k = m.shape[0]
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    a = m - 0.5
    # Variables x = [p_0, ..., p_{k-1}, u], where we minimize u subject to A p - u * 1 <= 0
    # Here u = max_i (A p)_i >= 0 is the exploitability; at Nash equilibrium u* = 0.
    c = np.zeros(k + 1, dtype=np.float64)
    c[-1] = 1.0

    a_ub = np.hstack([a, -np.ones((k, 1), dtype=np.float64)])
    b_ub = np.zeros(k, dtype=np.float64)

    a_eq = np.zeros((1, k + 1), dtype=np.float64)
    a_eq[0, :k] = 1.0
    b_eq = np.array([1.0], dtype=np.float64)

    bounds = [(0.0, 1.0)] * k + [(0.0, None)]
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")

    if res.success and res.x is not None:
        p = np.maximum(res.x[:k], 0.0)
        total = float(np.sum(p))
        if total > 0:
            p /= total
            p[p < 1e-8] = 0.0
            return p / np.sum(p)

    # Fallback to time-averaged replicator dynamics
    return replicator_dynamics(m, steps=2000, lr=0.1)


def compute_bradley_terry_elo(
    winrate_matrix: np.ndarray,
    *,
    iterations: int = 200,
    smoothing: float = 0.02,
    base_elo: float = 1500.0,
) -> np.ndarray:
    """Compute Bradley-Terry Elo ratings from a pairwise winrate matrix."""
    m = symmetrize_winrate_matrix(winrate_matrix)
    k = m.shape[0]
    if k == 1:
        return np.array([base_elo], dtype=np.float64)

    # Light Laplace smoothing prevents infinite ratings on 100% / 0% matchups
    w = (1.0 - smoothing) * m + smoothing * 0.5
    np.fill_diagonal(w, 0.0)
    n_pair = np.ones((k, k), dtype=np.float64)
    np.fill_diagonal(n_pair, 0.0)

    strength = np.ones(k, dtype=np.float64)
    wins_i = np.sum(w, axis=1)
    for _ in range(iterations):
        denom = np.sum(n_pair / (strength[:, None] + strength[None, :]), axis=1)
        strength = np.maximum(wins_i / np.maximum(denom, 1e-12), 1e-6)
        strength /= np.exp(np.mean(np.log(strength)))

    elo = base_elo + 400.0 * np.log10(strength)
    return elo - np.mean(elo) + base_elo


def analyze_meta_matrix(
    team_ids: list[str],
    winrate_matrix: np.ndarray,
) -> MetaAnalysisResult:
    """Run full EGTA meta analysis on an empirical K x K winrate matrix."""
    m = symmetrize_winrate_matrix(winrate_matrix)
    k = len(team_ids)
    if m.shape != (k, k):
        raise ValueError(f"team_ids length ({k}) does not match matrix shape {m.shape}")

    nash_p = solve_symmetric_nash(m)
    expected_vs_nash = m @ nash_p
    exploitability = float(max(0.0, np.max(expected_vs_nash) - 0.5))

    if k > 1:
        off_diag_sum = np.sum(m, axis=1) - np.diag(m)
        mean_wr = off_diag_sum / (k - 1)
    else:
        mean_wr = np.array([0.5], dtype=np.float64)

    worst_idx: list[int] = []
    worst_wr = np.zeros(k, dtype=np.float64)
    for i in range(k):
        row = m[i].copy()
        if k > 1:
            row[i] = 2.0  # exclude mirror match
        j = int(np.argmin(row))
        worst_idx.append(j)
        worst_wr[i] = float(m[i, j])

    elo = compute_bradley_terry_elo(m)
    rep_final = replicator_dynamics(m)

    return MetaAnalysisResult(
        team_ids=list(team_ids),
        winrate_matrix=m,
        nash_weights=nash_p,
        expected_vs_nash=expected_vs_nash,
        mean_winrate=mean_wr,
        elo=elo,
        worst_matchup_idx=worst_idx,
        worst_matchup_wr=worst_wr,
        exploitability=exploitability,
        replicator_final=rep_final,
    )


def evaluate_candidate_against_meta(
    candidate_id: str,
    winrates_vs_pool: np.ndarray,
    meta: MetaAnalysisResult,
    threshold: float = 0.02,
) -> CandidateEvaluation:
    """Check if a new candidate team beats the current Nash equilibrium meta."""
    wr = np.asarray(winrates_vs_pool, dtype=np.float64)
    if wr.shape != (len(meta.team_ids),):
        raise ValueError(f"Expected {len(meta.team_ids)} winrates, got shape {wr.shape}")

    exp_wr = float(np.dot(wr, meta.nash_weights))
    edge = exp_wr - 0.5
    best_i = int(np.argmax(wr))
    worst_i = int(np.argmin(wr))
    return CandidateEvaluation(
        candidate_id=candidate_id,
        expected_winrate_vs_nash=exp_wr,
        edge_over_equilibrium=edge,
        is_meta_breaker=edge >= threshold,
        best_matchup=(meta.team_ids[best_i], float(wr[best_i])),
        worst_matchup=(meta.team_ids[worst_i], float(wr[worst_i])),
    )


def wilson_interval(wins: float, games: int, z: float = 1.96) -> tuple[float, float]:
    """95% binomial Wilson score confidence interval for small-sample matchup winrates."""
    if games <= 0:
        return 0.0, 1.0
    p = float(np.clip(wins / float(games), 0.0, 1.0))
    n = float(games)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * float(np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n))) / denom
    return float(np.clip(center - half, 0.0, 1.0)), float(np.clip(center + half, 0.0, 1.0))


def evaluate_candidate_holdout(
    candidate_idx: int,
    team_ids: list[str],
    winrate_matrix: np.ndarray,
    threshold: float = 0.02,
) -> CandidateEvaluation:
    """Evaluate a candidate team against the Nash equilibrium of the REMAINING pool (non-circular).

    Fixes the circular evaluation flaw where including the candidate inside the meta pool
    distorts the very Nash weights against which the candidate's edge is tested.
    """
    m = symmetrize_winrate_matrix(winrate_matrix)
    k = len(team_ids)
    if k < 3:
        full_meta = analyze_meta_matrix(team_ids, m)
        return evaluate_candidate_against_meta(team_ids[candidate_idx], m[candidate_idx], full_meta, threshold=threshold)

    other_idx = [i for i in range(k) if i != candidate_idx]
    other_ids = [team_ids[i] for i in other_idx]
    sub_m = m[np.ix_(other_idx, other_idx)]
    base_meta = analyze_meta_matrix(other_ids, sub_m)
    cand_wr_vs_base = m[candidate_idx, other_idx]
    return evaluate_candidate_against_meta(
        team_ids[candidate_idx],
        cand_wr_vs_base,
        base_meta,
        threshold=threshold,
    )
