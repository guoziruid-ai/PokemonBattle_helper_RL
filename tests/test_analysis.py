"""Unit tests for BattleAnalysisDocument serialization and PDF/PNG visualization export."""

from __future__ import annotations

from pathlib import Path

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
from vgc_rl.analysis.visualizer import export_battle_report


def _make_sample_doc() -> BattleAnalysisDocument:
    m1 = PokemonSnapshot(
        species="Miraidon",
        hp_fraction=0.82,
        fainted=False,
        active_slot=0,
        selected_in_teampreview=True,
        status=None,
        boosts={"spa": 1},
        types=["ELECTRIC", "DRAGON"],
        tera_type="FAIRY",
        is_terastallized=False,
        item="choicespecs",
        ability="hadronengine",
        moves=["electrodrift", "dracometeor", "dazzlinggleam", "voltswitch"],
    )
    m2 = PokemonSnapshot(
        species="Whimsicott",
        hp_fraction=1.0,
        fainted=False,
        active_slot=1,
        selected_in_teampreview=True,
        status=None,
        boosts={},
        types=["GRASS", "FAIRY"],
        tera_type="DARK",
        is_terastallized=False,
        item="covertcloak",
        ability="prankster",
        moves=["tailwind", "moonblast", "encore", "lightscreen"],
    )
    o1 = PokemonSnapshot(
        species="Tornadus",
        hp_fraction=0.65,
        fainted=False,
        active_slot=0,
        selected_in_teampreview=True,
        status=None,
        boosts={},
        types=["FLYING"],
        tera_type="DARK",
        is_terastallized=False,
        item="covertcloak",
        ability="prankster",
        moves=["bleakwindstorm", "tailwind", "raindance", "protect"],
    )
    o2 = PokemonSnapshot(
        species="Incineroar",
        hp_fraction=0.90,
        fainted=False,
        active_slot=1,
        selected_in_teampreview=True,
        status=None,
        boosts={},
        types=["FIRE", "DARK"],
        tera_type="GHOST",
        is_terastallized=False,
        item="safetygoggles",
        ability="intimidate",
        moves=["fakeout", "flareblitz", "knockoff", "partingshot"],
    )
    snap_before = BoardSnapshot(
        turn=1,
        teampreview=False,
        my_active=[m1, m2],
        opp_active=[o1, o2],
        my_team=[m1, m2],
        opp_team=[o1, o2],
        weather=[],
        fields=["ELECTRIC_TERRAIN"],
        my_side_conditions=[],
        opp_side_conditions=[],
        my_used_tera=False,
        opp_used_tera=False,
        my_alive_count=4,
        opp_alive_estimate=4,
        my_total_hp=3.82,
        opp_total_hp=3.55,
    )
    snap_after = BoardSnapshot(
        turn=2,
        teampreview=False,
        my_active=[m1, m2],
        opp_active=[None, o2],
        my_team=[m1, m2],
        opp_team=[o1, o2],
        weather=[],
        fields=["ELECTRIC_TERRAIN"],
        my_side_conditions=["TAILWIND"],
        opp_side_conditions=[],
        my_used_tera=False,
        opp_used_tera=False,
        my_alive_count=4,
        opp_alive_estimate=3,
        my_total_hp=3.40,
        opp_total_hp=2.90,
    )

    opp_resps = [
        OpponentResponseCandidate(1, "Tornadus:Tailwind + Incineroar:FakeOut->Miraidon", "Tailwind / FakeOut", 0.55),
        OpponentResponseCandidate(2, "Tornadus:Protect + Incineroar:KnockOff->Whimsicott", "Protect / KnockOff", 0.30),
        OpponentResponseCandidate(3, "Tornadus:Bleakwind + Incineroar:FlareBlitz->Whimsicott", "Bleakwind / Flare", 0.15),
    ]
    cands = [
        CandidateDecision(
            rank=1,
            action=(10, 9),
            description="Slot0(Miraidon): electrodrift -> Opp1(Tornadus) | Slot1(Whimsicott): tailwind",
            short_label="electrodrift->Torn | tailwind",
            is_chosen=True,
            policy_prob=0.58,
            slot0_prob=0.72,
            slot1_cond_prob=0.80,
            heuristic_score=2.4,
            expected_outcome_score=0.82,
            worst_case_score=0.25,
            best_case_score=1.20,
            hit_reliability=1.0,
            outcomes_vs_opp=[
                OutcomeBranch(0, opp_resps[0].description, 0.55, "命中100%", 1.0, -0.15, -0.65, 0, 1, 0.95, "+50%HP | 击倒1 | 开顺风"),
                OutcomeBranch(1, opp_resps[1].description, 0.30, "被守住", 1.0, -0.20, 0.0, 0, 0, 0.25, "-20%HP | 被守住"),
                OutcomeBranch(2, opp_resps[2].description, 0.15, "命中100%", 1.0, -0.40, -0.65, 0, 1, 1.20, "+25%HP | 击倒1"),
            ],
        ),
        CandidateDecision(
            rank=2,
            action=(20, 9),
            description="Slot0(Miraidon): dazzlinggleam | Slot1(Whimsicott): tailwind",
            short_label="dazzlinggleam | tailwind",
            is_chosen=False,
            policy_prob=0.24,
            slot0_prob=0.28,
            slot1_cond_prob=0.85,
            heuristic_score=1.7,
            expected_outcome_score=0.45,
            worst_case_score=-0.10,
            best_case_score=0.75,
            hit_reliability=1.0,
            outcomes_vs_opp=[
                OutcomeBranch(0, opp_resps[0].description, 0.55, "命中100%", 1.0, -0.15, -0.45, 0, 0, 0.55, "+30%HP | 开顺风"),
                OutcomeBranch(1, opp_resps[1].description, 0.30, "命中100%", 1.0, -0.20, -0.25, 0, 0, 0.40, "+5%HP | 范围压血"),
                OutcomeBranch(2, opp_resps[2].description, 0.15, "命中100%", 1.0, -0.55, -0.45, 1, 0, -0.10, "-10%HP | 己倒1"),
            ],
        ),
    ]

    rec = DecisionRecord(
        step_index=0,
        turn=1,
        phase="battle",
        board_before=snap_before,
        value_before=0.35,
        win_prob_before=0.60,
        slot0_entropy=0.85,
        slot1_entropy=0.42,
        joint_entropy=1.27,
        chosen_action=(10, 9),
        chosen_description=cands[0].description,
        chosen_prob=0.58,
        opp_responses_considered=opp_resps,
        candidates=cands,
        actual_outcome=ActualTurnOutcome(
            board_after=snap_after,
            value_after=1.10,
            win_prob_after=0.78,
            value_delta=0.75,
            my_hp_delta_actual=-0.42,
            opp_hp_delta_actual=-0.65,
            events=["对手 Tornadus 濒死倒下", "己方场地新增 TAILWIND"],
        ),
        audit=DecisionAudit(
            tag="Optimal",
            regret_vs_best_ev=0.0,
            risk_level="Low",
            agreement_with_heuristic=True,
            rationale_notes=["模型决策与反事实最优方案一致，成功击倒对手顺风手并夺取控速权。"],
        ),
    )

    return BattleAnalysisDocument(
        schema_version="1.0",
        battle_id="battle-test-1",
        battle_format="gen9vgc2025regi",
        timestamp="2026-12-25 19:55:00",
        p1_meta=PlayerSummary("RLAudit", "RLVGCPlayer", "ppo_latest.pt", "miraidon_offense", "密勒顿电场地强攻", ["Miraidon", "Whimsicott", "Iron Hands", "Farigiraf", "Chi-Yu", "Urshifu"]),
        p2_meta=PlayerSummary("OppHeur", "HeuristicVGCPlayer", None, "calyrex_shadow_balance", "黑马平衡", ["Calyrex-Shadow", "Incineroar", "Rillaboom", "Urshifu", "Tornadus", "Raging Bolt"]),
        result=BattleResultSummary(
            winner="P1",
            total_turns=1,
            final_alive_p1=4,
            final_alive_p2=3,
            p1_brought=["Miraidon", "Whimsicott", "Iron Hands", "Chi-Yu"],
            p2_revealed=["Tornadus", "Incineroar"],
            rationality_score=96.5,
            avg_regret=0.0,
            avg_entropy=1.27,
            heuristic_agreement_rate=1.0,
            tag_counts={"Optimal": 1},
            turning_points=[TurningPoint(0, 1, "battle", 0.60, 0.78, 0.18, cands[0].description, "Optimal", "胜率显著提升 +18%")],
        ),
        decisions=[rec],
    )


def test_analysis_json_roundtrip_and_pdf_png_export(tmp_path: Path):
    doc = _make_sample_doc()
    json_path = doc.save_json(tmp_path / "battle_trace.json")
    reloaded = BattleAnalysisDocument.load_json(json_path)
    assert reloaded.battle_id == doc.battle_id
    assert len(reloaded.decisions) == 1
    assert reloaded.decisions[0].candidates[0].outcomes_vs_opp[0].opp_kos == 1

    artifacts = export_battle_report(reloaded, tmp_path / "report", export_pdf=True, export_pngs=True)
    pdf_file = Path(artifacts["pdf_path"])
    assert pdf_file.exists() and pdf_file.stat().st_size > 10_000
    assert artifacts["num_pages"] == 2
    assert len(artifacts["png_paths"]) == 2
    for p in artifacts["png_paths"]:
        assert Path(p).exists() and Path(p).stat().st_size > 10_000
