"""Versioned, bilingual (zh + en), JSON-serializable data structures for VGC battle decision analysis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

DecisionPhase = Literal["teampreview_leads", "teampreview_back", "battle", "force_switch"]
AuditTag = Literal["Optimal", "Good", "Creative", "Risky", "Suboptimal", "Blunder"]


@dataclass
class PokemonSnapshot:
    species: str  # Canonical English species/form name
    hp_fraction: float
    fainted: bool
    active_slot: Optional[int]  # 0, 1, or None
    selected_in_teampreview: bool
    status: Optional[str]
    boosts: dict[str, int]
    types: list[str]
    tera_type: Optional[str]
    is_terastallized: bool
    item: Optional[str]
    ability: Optional[str]
    moves: list[str]
    # Bilingual Simplified Chinese counterparts (v1.1+)
    base_species: str = ""
    species_zh: str = ""
    status_zh: Optional[str] = None
    types_zh: list[str] = field(default_factory=list)
    tera_type_zh: Optional[str] = None
    item_zh: Optional[str] = None
    ability_zh: Optional[str] = None
    moves_zh: list[str] = field(default_factory=list)
    revealed: bool = True
    is_mega: bool = False


@dataclass
class BoardSnapshot:
    turn: int
    teampreview: bool
    my_active: list[Optional[PokemonSnapshot]]
    opp_active: list[Optional[PokemonSnapshot]]
    my_team: list[PokemonSnapshot]
    opp_team: list[PokemonSnapshot]
    weather: list[str]
    fields: list[str]
    my_side_conditions: list[str]
    opp_side_conditions: list[str]
    my_used_tera: bool
    opp_used_tera: bool
    my_alive_count: int
    opp_alive_estimate: int
    my_total_hp: float
    opp_total_hp: float
    # Bilingual Simplified Chinese counterparts
    weather_zh: list[str] = field(default_factory=list)
    fields_zh: list[str] = field(default_factory=list)
    my_side_conditions_zh: list[str] = field(default_factory=list)
    opp_side_conditions_zh: list[str] = field(default_factory=list)
    my_used_mega: bool = False
    opp_used_mega: bool = False
    gimmick_mode: str = "tera"


@dataclass
class OpponentResponseCandidate:
    rank: int
    description: str
    short_label: str
    prob: float
    description_zh: str = ""
    description_en: str = ""
    short_label_zh: str = ""
    short_label_en: str = ""
    # Risk-aware stochastic & game-theory summary (v1.2+)
    cvar_20_score: float = 0.0
    volatility: float = 0.0
    adaptive_risk_score: float = 0.0
    nash_prob: float = 0.0
    is_dominated: bool = False
    dominated_by: Optional[int] = None


@dataclass
class OutcomeBranch:
    opp_response_idx: int
    opp_response_desc: str
    opp_response_prob: float
    branch_label: str
    hit_prob: float
    my_hp_delta: float
    opp_hp_delta: float
    my_kos: int
    opp_kos: int
    net_advantage: float
    summary: str
    summary_zh: str = ""
    summary_en: str = ""
    # Stochastic RNG metrics (v1.2+ / v1.3+)
    cvar_20: float = 0.0
    std_advantage: float = 0.0
    ko_prob: float = 0.0
    upside_p90: float = 0.0
    miss_rate: float = 0.0
    crit_rate: float = 0.0
    flinch_para_rate: float = 0.0
    roll_p10: float = 0.0
    roll_p90: float = 0.0
    rng_note_zh: str = ""
    rng_note_en: str = ""


@dataclass
class CandidateDecision:
    rank: int
    action: tuple[int, int]
    description: str
    short_label: str
    is_chosen: bool
    policy_prob: float
    slot0_prob: float
    slot1_cond_prob: float
    heuristic_score: float
    expected_outcome_score: float
    worst_case_score: float
    best_case_score: float
    hit_reliability: float
    outcomes_vs_opp: list[OutcomeBranch] = field(default_factory=list)
    description_zh: str = ""
    description_en: str = ""
    short_label_zh: str = ""
    short_label_en: str = ""
    # Risk-aware stochastic & game-theory summary (v1.2+ / v1.3+)
    cvar_20_score: float = 0.0
    volatility: float = 0.0
    adaptive_risk_score: float = 0.0
    nash_prob: float = 0.0
    maxmin_value: float = 0.0
    nash_ev: float = 0.0
    is_dominated: bool = False
    dominated_by: Optional[int] = None


@dataclass
class ActualTurnOutcome:
    board_after: BoardSnapshot
    value_after: float
    win_prob_after: float
    value_delta: float
    my_hp_delta_actual: float
    opp_hp_delta_actual: float
    events: list[str] = field(default_factory=list)
    events_en: list[str] = field(default_factory=list)
    # Detailed both-sides execution & real Showdown RNG events (v1.3+)
    opp_action_zh: str = ""
    opp_action_en: str = ""
    opp_strategy_zh: str = ""
    opp_strategy_en: str = ""
    my_strategy_zh: str = ""
    my_strategy_en: str = ""
    action_order_zh: list[str] = field(default_factory=list)
    action_order_en: list[str] = field(default_factory=list)
    rng_events_zh: list[str] = field(default_factory=list)
    rng_events_en: list[str] = field(default_factory=list)
    rng_summary_zh: str = ""
    rng_summary_en: str = ""
    my_events_zh: list[str] = field(default_factory=list)
    my_events_en: list[str] = field(default_factory=list)
    opp_events_zh: list[str] = field(default_factory=list)
    opp_events_en: list[str] = field(default_factory=list)
    field_events_zh: list[str] = field(default_factory=list)
    field_events_en: list[str] = field(default_factory=list)


@dataclass
class DecisionAudit:
    tag: AuditTag
    regret_vs_best_ev: float
    risk_level: Literal["Low", "Medium", "High"]
    agreement_with_heuristic: bool
    rationale_notes: list[str] = field(default_factory=list)
    rationale_notes_en: list[str] = field(default_factory=list)


@dataclass
class DecisionRecord:
    step_index: int
    turn: int
    phase: DecisionPhase
    board_before: BoardSnapshot
    value_before: float
    win_prob_before: float
    slot0_entropy: float
    slot1_entropy: float
    joint_entropy: float
    chosen_action: tuple[int, int]
    chosen_description: str
    chosen_prob: float
    opp_responses_considered: list[OpponentResponseCandidate] = field(default_factory=list)
    candidates: list[CandidateDecision] = field(default_factory=list)
    actual_outcome: Optional[ActualTurnOutcome] = None
    audit: Optional[DecisionAudit] = None
    chosen_description_zh: str = ""
    chosen_description_en: str = ""
    # Distributional critic, belief, game-theory & reasoning trace (v1.2+ / v1.3+)
    value_std: float = 0.0
    value_cvar_20: float = 0.0
    risk_regime: str = "Balanced"
    opp_brought_belief: dict[str, float] = field(default_factory=dict)
    game_theory: Optional[dict[str, Any]] = None
    reasoning_steps_zh: list[str] = field(default_factory=list)
    reasoning_steps_en: list[str] = field(default_factory=list)
    speed_analysis_zh: list[str] = field(default_factory=list)
    speed_analysis_en: list[str] = field(default_factory=list)
    rng_forecast_zh: list[str] = field(default_factory=list)
    rng_forecast_en: list[str] = field(default_factory=list)


@dataclass
class TurningPoint:
    step_index: int
    turn: int
    phase: DecisionPhase
    win_prob_before: float
    win_prob_after: float
    delta_win_prob: float
    chosen_description: str
    tag: str
    reason: str
    reason_en: str = ""


@dataclass
class PlayerSummary:
    name: str
    agent_type: str
    checkpoint: Optional[str]
    team_id: str
    team_name: str
    roster: list[str]
    team_name_zh: str = ""
    team_name_en: str = ""
    roster_zh: list[str] = field(default_factory=list)


@dataclass
class BattleResultSummary:
    winner: str  # "P1" | "P2" | "Tie"
    total_turns: int
    final_alive_p1: int
    final_alive_p2: int
    p1_brought: list[str]
    p2_revealed: list[str]
    rationality_score: float
    avg_regret: float
    avg_entropy: float
    heuristic_agreement_rate: float
    tag_counts: dict[str, int] = field(default_factory=dict)
    turning_points: list[TurningPoint] = field(default_factory=list)
    p1_brought_zh: list[str] = field(default_factory=list)
    p2_revealed_zh: list[str] = field(default_factory=list)
    p2_leads: list[str] = field(default_factory=list)
    p2_leads_zh: list[str] = field(default_factory=list)


@dataclass
class BattleAnalysisDocument:
    schema_version: str
    battle_id: str
    battle_format: str
    timestamp: str
    p1_meta: PlayerSummary
    p2_meta: PlayerSummary
    result: BattleResultSummary
    decisions: list[DecisionRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BattleAnalysisDocument":
        def _mon(d: dict[str, Any]) -> PokemonSnapshot:
            return PokemonSnapshot(**d)

        def _board(d: dict[str, Any]) -> BoardSnapshot:
            return BoardSnapshot(
                turn=d["turn"],
                teampreview=d["teampreview"],
                my_active=[_mon(m) if m else None for m in d["my_active"]],
                opp_active=[_mon(m) if m else None for m in d["opp_active"]],
                my_team=[_mon(m) for m in d["my_team"]],
                opp_team=[_mon(m) for m in d["opp_team"]],
                weather=list(d["weather"]),
                fields=list(d["fields"]),
                my_side_conditions=list(d["my_side_conditions"]),
                opp_side_conditions=list(d["opp_side_conditions"]),
                my_used_tera=bool(d["my_used_tera"]),
                opp_used_tera=bool(d["opp_used_tera"]),
                my_alive_count=int(d["my_alive_count"]),
                opp_alive_estimate=int(d["opp_alive_estimate"]),
                my_total_hp=float(d["my_total_hp"]),
                opp_total_hp=float(d["opp_total_hp"]),
                weather_zh=list(d.get("weather_zh", [])),
                fields_zh=list(d.get("fields_zh", [])),
                my_side_conditions_zh=list(d.get("my_side_conditions_zh", [])),
                opp_side_conditions_zh=list(d.get("opp_side_conditions_zh", [])),
                my_used_mega=bool(d.get("my_used_mega", False)),
                opp_used_mega=bool(d.get("opp_used_mega", False)),
                gimmick_mode=str(d.get("gimmick_mode", "tera")),
            )

        decisions: list[DecisionRecord] = []
        for dec in data.get("decisions", []):
            opp_resps = [OpponentResponseCandidate(**r) for r in dec.get("opp_responses_considered", [])]
            cands: list[CandidateDecision] = []
            for c in dec.get("candidates", []):
                branches = [OutcomeBranch(**b) for b in c.get("outcomes_vs_opp", [])]
                cands.append(
                    CandidateDecision(
                        rank=c["rank"],
                        action=(int(c["action"][0]), int(c["action"][1])),
                        description=c["description"],
                        short_label=c["short_label"],
                        is_chosen=bool(c["is_chosen"]),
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
            act_raw = dec.get("actual_outcome")
            act_out = (
                ActualTurnOutcome(
                    board_after=_board(act_raw["board_after"]),
                    value_after=float(act_raw["value_after"]),
                    win_prob_after=float(act_raw["win_prob_after"]),
                    value_delta=float(act_raw["value_delta"]),
                    my_hp_delta_actual=float(act_raw["my_hp_delta_actual"]),
                    opp_hp_delta_actual=float(act_raw["opp_hp_delta_actual"]),
                    events=list(act_raw.get("events", [])),
                    events_en=list(act_raw.get("events_en", [])),
                    opp_action_zh=str(act_raw.get("opp_action_zh", "")),
                    opp_action_en=str(act_raw.get("opp_action_en", "")),
                    opp_strategy_zh=str(act_raw.get("opp_strategy_zh", "")),
                    opp_strategy_en=str(act_raw.get("opp_strategy_en", "")),
                    my_strategy_zh=str(act_raw.get("my_strategy_zh", "")),
                    my_strategy_en=str(act_raw.get("my_strategy_en", "")),
                    action_order_zh=list(act_raw.get("action_order_zh", [])),
                    action_order_en=list(act_raw.get("action_order_en", [])),
                    rng_events_zh=list(act_raw.get("rng_events_zh", [])),
                    rng_events_en=list(act_raw.get("rng_events_en", [])),
                    rng_summary_zh=str(act_raw.get("rng_summary_zh", "")),
                    rng_summary_en=str(act_raw.get("rng_summary_en", "")),
                    my_events_zh=list(act_raw.get("my_events_zh", [])),
                    my_events_en=list(act_raw.get("my_events_en", [])),
                    opp_events_zh=list(act_raw.get("opp_events_zh", [])),
                    opp_events_en=list(act_raw.get("opp_events_en", [])),
                    field_events_zh=list(act_raw.get("field_events_zh", [])),
                    field_events_en=list(act_raw.get("field_events_en", [])),
                )
                if act_raw
                else None
            )
            aud_raw = dec.get("audit")
            audit = DecisionAudit(**aud_raw) if aud_raw else None
            decisions.append(
                DecisionRecord(
                    step_index=dec["step_index"],
                    turn=dec["turn"],
                    phase=dec["phase"],
                    board_before=_board(dec["board_before"]),
                    value_before=float(dec["value_before"]),
                    win_prob_before=float(dec["win_prob_before"]),
                    slot0_entropy=float(dec["slot0_entropy"]),
                    slot1_entropy=float(dec["slot1_entropy"]),
                    joint_entropy=float(dec["joint_entropy"]),
                    chosen_action=(int(dec["chosen_action"][0]), int(dec["chosen_action"][1])),
                    chosen_description=dec["chosen_description"],
                    chosen_prob=float(dec["chosen_prob"]),
                    opp_responses_considered=opp_resps,
                    candidates=cands,
                    actual_outcome=act_out,
                    audit=audit,
                    chosen_description_zh=dec.get("chosen_description_zh", ""),
                    chosen_description_en=dec.get("chosen_description_en", ""),
                    value_std=float(dec.get("value_std", 0.0)),
                    value_cvar_20=float(dec.get("value_cvar_20", 0.0)),
                    risk_regime=str(dec.get("risk_regime", "Balanced")),
                    opp_brought_belief=dict(dec.get("opp_brought_belief", {})),
                    game_theory=dec.get("game_theory"),
                    reasoning_steps_zh=list(dec.get("reasoning_steps_zh", [])),
                    reasoning_steps_en=list(dec.get("reasoning_steps_en", [])),
                    speed_analysis_zh=list(dec.get("speed_analysis_zh", [])),
                    speed_analysis_en=list(dec.get("speed_analysis_en", [])),
                    rng_forecast_zh=list(dec.get("rng_forecast_zh", [])),
                    rng_forecast_en=list(dec.get("rng_forecast_en", [])),
                )
            )

        res_raw = data["result"]
        result = BattleResultSummary(
            winner=res_raw["winner"],
            total_turns=int(res_raw["total_turns"]),
            final_alive_p1=int(res_raw["final_alive_p1"]),
            final_alive_p2=int(res_raw["final_alive_p2"]),
            p1_brought=list(res_raw["p1_brought"]),
            p2_revealed=list(res_raw["p2_revealed"]),
            rationality_score=float(res_raw["rationality_score"]),
            avg_regret=float(res_raw["avg_regret"]),
            avg_entropy=float(res_raw["avg_entropy"]),
            heuristic_agreement_rate=float(res_raw["heuristic_agreement_rate"]),
            tag_counts=dict(res_raw.get("tag_counts", {})),
            turning_points=[TurningPoint(**tp) for tp in res_raw.get("turning_points", [])],
            p1_brought_zh=list(res_raw.get("p1_brought_zh", [])),
            p2_revealed_zh=list(res_raw.get("p2_revealed_zh", [])),
            p2_leads=list(res_raw.get("p2_leads", [])),
            p2_leads_zh=list(res_raw.get("p2_leads_zh", [])),
        )

        return cls(
            schema_version=data.get("schema_version", "1.1"),
            battle_id=data["battle_id"],
            battle_format=data["battle_format"],
            timestamp=data["timestamp"],
            p1_meta=PlayerSummary(**data["p1_meta"]),
            p2_meta=PlayerSummary(**data["p2_meta"]),
            result=result,
            decisions=decisions,
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "BattleAnalysisDocument":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
