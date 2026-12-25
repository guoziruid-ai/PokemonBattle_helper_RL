"""Publication-grade multi-page PDF & high-DPI PNG visualizer supporting zh / en / bilingual modes."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages

from vgc_rl.analysis.schema import (
    BattleAnalysisDocument,
    BoardSnapshot,
    CandidateDecision,
    DecisionRecord,
    OpponentResponseCandidate,
    OutcomeBranch,
    PokemonSnapshot,
)
from vgc_rl.i18n import LangMode, format_pair, tr_species, tr_stat

# Palette & Visual Theme
BG_CANVAS = "#F8FAFC"
BG_CARD = "#FFFFFF"
BG_HEADER = "#0F172A"
BORDER_COLOR = "#CBD5E1"
TEXT_PRIMARY = "#0F172A"
TEXT_MUTED = "#475569"
BLUE_PRIMARY = "#2563EB"
RED_OPP = "#DC2626"

TAG_COLORS: dict[str, str] = {
    "Optimal": "#16A34A",
    "Good": "#0284C7",
    "Creative": "#7C3AED",
    "Risky": "#D97706",
    "Suboptimal": "#EA580C",
    "Blunder": "#DC2626",
}

TAG_LABELS: dict[str, dict[str, str]] = {
    "Optimal": {"zh": "最优稳健", "en": "Optimal", "bilingual": "Optimal 最优稳健"},
    "Good": {"zh": "合理决策", "en": "Good", "bilingual": "Good 合理决策"},
    "Creative": {"zh": "高阶协同", "en": "Creative", "bilingual": "Creative 高阶协同"},
    "Risky": {"zh": "高波动博弈", "en": "Risky", "bilingual": "Risky 高波动博弈"},
    "Suboptimal": {"zh": "次优决策", "en": "Suboptimal", "bilingual": "Suboptimal 次优"},
    "Blunder": {"zh": "疑似失误", "en": "Blunder", "bilingual": "Blunder 疑似失误"},
}

PHASE_LABELS: dict[str, dict[str, str]] = {
    "teampreview_leads": {
        "zh": "选出阶段 · 首发 2 只",
        "en": "Team Preview · Lead Pair",
        "bilingual": "选出阶段 · 首发 (Team Preview Leads)",
    },
    "teampreview_back": {
        "zh": "选出阶段 · 后排 2 只",
        "en": "Team Preview · Back Pair",
        "bilingual": "选出阶段 · 后排 (Team Preview Back)",
    },
    "battle": {
        "zh": "正式回合决策",
        "en": "Battle Turn",
        "bilingual": "正式回合决策 (Battle Turn)",
    },
    "force_switch": {
        "zh": "濒死强制换人",
        "en": "Forced Switch",
        "bilingual": "濒死强制换人 (Force Switch)",
    },
}


def configure_chinese_font() -> str:
    candidate_paths = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/Deng.ttf"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for fpath in candidate_paths:
        if fpath.exists():
            try:
                font_manager.fontManager.addfont(str(fpath))
            except Exception:
                pass

    preferred = ["Microsoft YaHei", "SimHei", "DengXian", "PingFang SC", "Noto Sans CJK SC", "DejaVu Sans"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in preferred if name in available), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    return chosen


def _t(zh: str, en: str, lang: LangMode) -> str:
    return en if lang == "en" else zh


def _tag_label(tag: str, lang: LangMode) -> str:
    return TAG_LABELS.get(tag, {}).get(lang, tag)


def _mon_name(mon: PokemonSnapshot, lang: LangMode) -> str:
    zh = mon.species_zh or tr_species(mon.species, "zh")
    en = mon.species
    return format_pair(zh, en, lang)


def _mon_tera_badge(mon: PokemonSnapshot, lang: LangMode) -> str:
    if not mon.tera_type and not mon.tera_type_zh:
        return ""
    tz = mon.tera_type_zh or mon.tera_type or ""
    te = mon.tera_type or tz
    if lang == "en":
        lbl = te
        return f" [Tera:{lbl}]" if mon.is_terastallized else f" (Tera:{lbl})"
    if lang == "zh":
        lbl = tz
        return f" [太晶:{lbl}]" if mon.is_terastallized else f" (太晶:{lbl})"
    lbl = f"{tz}/{te}" if tz != te else te
    return f" [太晶:{lbl}]" if mon.is_terastallized else f" (太晶:{lbl})"


def _join_env_items(zh_list: list[str], en_list: list[str], lang: LangMode) -> str:
    if not en_list and not zh_list:
        return "None" if lang == "en" else "无"
    if lang == "en":
        return ", ".join(en_list or zh_list)
    if lang == "zh":
        return ", ".join(zh_list or en_list)
    pairs = []
    for z, e in zip(zh_list or en_list, en_list or zh_list):
        pairs.append(f"{z}({e})" if z != e else e)
    return ", ".join(pairs)


def _cand_short(c: CandidateDecision, lang: LangMode) -> str:
    if lang == "en":
        return c.short_label_en or c.short_label
    return c.short_label_zh or c.short_label


def _opp_short(o: OpponentResponseCandidate, lang: LangMode) -> str:
    if lang == "en":
        return o.short_label_en or o.short_label
    return o.short_label_zh or o.short_label


def _branch_summary(b: OutcomeBranch, lang: LangMode) -> str:
    if lang == "en":
        return b.summary_en or b.summary
    return b.summary_zh or b.summary


def _hp_color(frac: float) -> str:
    if frac > 0.50:
        return "#22C55E"
    if frac > 0.25:
        return "#EAB308"
    return "#EF4444"


def _draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    facecolor: str = BG_CARD,
    edgecolor: str = BORDER_COLOR,
    lw: float = 1.0,
    radius: float = 0.02,
    zorder: int = 1,
) -> None:
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(box)


def _draw_mon_slot(
    ax: plt.Axes,
    mon: Optional[PokemonSnapshot],
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    accent: str,
    slot_title: str,
    lang: LangMode,
) -> None:
    _draw_card(ax, x, y, w, h, facecolor="#FFFFFF", edgecolor=accent if mon else BORDER_COLOR, lw=1.2, radius=0.015)
    if mon is None:
        empty_lbl = "Empty" if lang == "en" else "空位"
        ax.text(x + w / 2, y + h / 2, f"{slot_title}\n({empty_lbl})", ha="center", va="center", fontsize=9, color=TEXT_MUTED)
        return

    name_txt = _mon_name(mon, lang)
    tera_txt = _mon_tera_badge(mon, lang)
    ax.text(
        x + 0.015,
        y + h - 0.085,
        f"{slot_title}: {name_txt}{tera_txt}"[:56],
        fontsize=8.8 if lang == "bilingual" else 9.2,
        fontweight="bold",
        color=TEXT_PRIMARY,
        va="center",
    )

    # HP bar
    bar_x = x + 0.015
    bar_y = y + h * 0.40
    bar_w = w - 0.095
    bar_h = h * 0.18
    ax.add_patch(mpatches.Rectangle((bar_x, bar_y), bar_w, bar_h, facecolor="#E2E8F0", edgecolor="none", zorder=2))
    hp_frac = 0.0 if mon.fainted else float(np.clip(mon.hp_fraction, 0.0, 1.0))
    if hp_frac > 0:
        ax.add_patch(mpatches.Rectangle((bar_x, bar_y), bar_w * hp_frac, bar_h, facecolor=_hp_color(hp_frac), edgecolor="none", zorder=3))
    ax.text(
        bar_x + bar_w + 0.01,
        bar_y + bar_h / 2,
        f"{int(round(hp_frac * 100))}%",
        fontsize=8.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        va="center",
    )

    # Meta chips (types, status, boosts, item, ability)
    tags: list[str] = []
    if mon.types or mon.types_zh:
        t_zh = "/".join((mon.types_zh or mon.types)[:2])
        t_en = "/".join((mon.types or mon.types_zh)[:2])
        tags.append(t_en if lang == "en" else (t_zh if lang == "zh" else f"{t_zh}({t_en})"))
    if mon.status or mon.status_zh:
        st_lbl = (mon.status or "") if lang == "en" else (mon.status_zh or mon.status or "")
        tags.append(st_lbl)
    if mon.boosts:
        b_str = " ".join(f"{tr_stat(k, 'en' if lang == 'en' else 'zh')}{v:+d}" for k, v in mon.boosts.items())
        tags.append(b_str)
    if mon.item or mon.item_zh:
        it_lbl = (mon.item or "") if lang == "en" else (mon.item_zh or mon.item or "")
        tags.append(f"@{it_lbl}")
    if mon.ability or mon.ability_zh:
        ab_lbl = (mon.ability or "") if lang == "en" else (mon.ability_zh or mon.ability or "")
        tags.append(ab_lbl)
    meta_text = " | ".join(tags) if tags else ("No active modifiers" if lang == "en" else "无额外状态")
    ax.text(x + 0.015, y + 0.115, meta_text[:62], fontsize=7.5, color=TEXT_MUTED, va="center")


def _render_overview_page(doc: BattleAnalysisDocument, lang: LangMode) -> plt.Figure:
    fig = plt.figure(figsize=(16, 10.5), facecolor=BG_CANVAS)
    gs = gridspec.GridSpec(
        3,
        2,
        height_ratios=[1.05, 2.30, 2.0],
        width_ratios=[1.12, 1.0],
        hspace=0.36,
        wspace=0.22,
        left=0.115,
        right=0.955,
        top=0.955,
        bottom=0.06,
    )

    # --- Header Banner ---
    ax_hdr = fig.add_subplot(gs[0, :])
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    _draw_card(ax_hdr, 0.0, 0.02, 1.0, 0.96, facecolor=BG_HEADER, edgecolor="none", radius=0.02)

    if doc.result.winner == "P1":
        winner_label, winner_color = ("P1 WIN" if lang == "en" else "P1 获胜"), "#22C55E"
    elif doc.result.winner == "P2":
        winner_label, winner_color = ("P2 WIN" if lang == "en" else "P2 获胜"), "#EF4444"
    else:
        winner_label, winner_color = ("TIE" if lang == "en" else "平局"), "#94A3B8"

    hdr_title = {
        "zh": f"Gen 9 VGC 对战决策与可能结果复盘报告 · [{doc.battle_format}]",
        "en": f"Gen 9 VGC Battle Decision & Counterfactual Outcome Report · [{doc.battle_format}]",
        "bilingual": f"Gen 9 VGC 对战复盘与决策分析报告 (Battle Review) · [{doc.battle_format}]",
    }[lang]
    ax_hdr.text(0.02, 0.74, hdr_title, fontsize=13.0, fontweight="bold", color="#FFFFFF", va="center")

    p1_tn = doc.p1_meta.team_name_en if lang == "en" else (doc.p1_meta.team_name_zh if lang == "zh" else doc.p1_meta.team_name)
    p2_tn = doc.p2_meta.team_name_en if lang == "en" else (doc.p2_meta.team_name_zh if lang == "zh" else doc.p2_meta.team_name)
    p1_tn = p1_tn or doc.p1_meta.team_name
    p2_tn = p2_tn or doc.p2_meta.team_name
    ax_hdr.text(0.02, 0.42, f"P1: {p1_tn[:30]}  VS  P2: {p2_tn[:30]}", fontsize=8.8, color="#E2E8F0", va="center")
    sub_meta = (
        f"Turns: {doc.result.total_turns}   |   Decisions: {len(doc.decisions)}   |   Time: {doc.timestamp}"
        if lang == "en"
        else f"总回合: {doc.result.total_turns}   |   决策步数: {len(doc.decisions)}   |   时间: {doc.timestamp}"
    )
    ax_hdr.text(0.02, 0.18, sub_meta, fontsize=8.3, color="#94A3B8", va="center")

    kpis = [
        (_t("比赛结果", "Result", lang), winner_label, winner_color),
        (_t("合理性评分", "Rationality", lang), f"{doc.result.rationality_score:.1f} / 100", "#38BDF8"),
        (_t("平均遗憾值", "Avg Regret", lang), f"{doc.result.avg_regret:.2f}", "#FBBF24"),
        (_t("启发式一致率", "Heur. Agree", lang), f"{doc.result.heuristic_agreement_rate*100:.0f}%", "#A78BFA"),
    ]
    pill_w = 0.098
    start_x = 0.575
    for idx, (k_lbl, k_val, k_col) in enumerate(kpis):
        px = start_x + idx * (pill_w + 0.008)
        _draw_card(ax_hdr, px, 0.14, pill_w, 0.72, facecolor="#1E293B", edgecolor=k_col, lw=1.2, radius=0.015)
        ax_hdr.text(px + pill_w / 2, 0.65, k_lbl, fontsize=7.8, color="#94A3B8", ha="center", va="center")
        ax_hdr.text(px + pill_w / 2, 0.34, k_val, fontsize=9.2, fontweight="bold", color=k_col, ha="center", va="center")

    # --- Hero Chart: Win Probability & Net HP Advantage Curve ---
    ax_curve = fig.add_subplot(gs[1, :])
    ax_curve.set_facecolor(BG_CARD)

    steps = list(range(len(doc.decisions)))
    x_labels = [
        (_t("选出1", "TP-1", lang) if r.phase == "teampreview_leads" else (_t("选出2", "TP-2", lang) if r.phase == "teampreview_back" else (f"T{r.turn}*" if r.phase == "force_switch" else f"T{r.turn}")))
        for r in doc.decisions
    ]
    win_probs = [r.win_prob_before * 100.0 for r in doc.decisions]
    hp_diffs = [(r.board_before.my_total_hp - r.board_before.opp_total_hp) * 100.0 for r in doc.decisions]

    if doc.decisions and doc.decisions[-1].actual_outcome is not None:
        final_out = doc.decisions[-1].actual_outcome
        steps.append(len(doc.decisions))
        x_labels.append(_t("终局", "End", lang))
        win_probs.append(final_out.win_prob_after * 100.0)
        hp_diffs.append((final_out.board_after.my_total_hp - final_out.board_after.opp_total_hp) * 100.0)

    ax_curve.axhline(50.0, color="#94A3B8", linestyle="--", linewidth=1.0, zorder=1)
    ax_curve.plot(steps, win_probs, color=BLUE_PRIMARY, linewidth=2.4, label=_t("模型胜率评估 P(win)%", "Win Prob P(win)%", lang), zorder=3)
    wp_arr = np.array(win_probs)
    ax_curve.fill_between(steps, wp_arr, 50.0, where=(wp_arr >= 50.0), interpolate=True, color="#BFDBFE", alpha=0.45, zorder=2)
    ax_curve.fill_between(steps, wp_arr, 50.0, where=(wp_arr < 50.0), interpolate=True, color="#FECACA", alpha=0.45, zorder=2)

    for r in doc.decisions:
        tag = r.audit.tag if r.audit else "Good"
        ax_curve.scatter(
            [r.step_index],
            [r.win_prob_before * 100.0],
            color=TAG_COLORS.get(tag, BLUE_PRIMARY),
            edgecolor="#FFFFFF",
            linewidth=1.1,
            s=72,
            zorder=5,
        )

    for tp in doc.result.turning_points[:3]:
        y_val = tp.win_prob_before * 100.0
        offset_y = 14 if y_val < 75 else -22
        ax_curve.annotate(
            f"T{tp.turn} ({tp.delta_win_prob*100:+.0f}%)",
            xy=(tp.step_index, y_val),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#991B1B" if tp.delta_win_prob < 0 else "#166534",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF3C7", edgecolor="#F59E0B", lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#64748B", lw=0.8),
            zorder=6,
        )

    ax_curve.set_ylim(-5, 108)
    ax_curve.set_ylabel(_t("模型估算胜率 (%)", "Estimated Win Prob (%)", lang), fontsize=10, fontweight="bold", color=BLUE_PRIMARY)
    ax_curve.set_xticks(steps)
    ax_curve.set_xticklabels(x_labels, fontsize=8.5, rotation=20 if len(steps) > 14 else 0)
    ax_curve.grid(axis="y", linestyle=":", alpha=0.5)
    ax_curve.set_title(
        _t("全场胜率评估轨迹、总血量差与决策质量节点分布", "Win Probability Trajectory, HP Advantage & Decision Quality", lang),
        fontsize=11.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
        pad=8,
    )

    ax_hp = ax_curve.twinx()
    ax_hp.plot(steps, hp_diffs, color="#0D9488", linestyle="-.", linewidth=1.6, alpha=0.85, label=_t("双方总血量差 (己-敌 %)", "Net HP Diff (P1-P2 %)", lang))
    ax_hp.set_ylabel(_t("双方总血量差 (%)", "Net HP Diff (%)", lang), fontsize=9.5, color="#0D9488")
    hp_lim = max(120.0, max((abs(v) for v in hp_diffs), default=100.0) * 1.2)
    ax_hp.set_ylim(-hp_lim, hp_lim)

    legend_handles = [
        mpatches.Patch(color=TAG_COLORS[t], label=t)
        for t in ("Optimal", "Good", "Creative", "Risky", "Suboptimal", "Blunder")
        if doc.result.tag_counts.get(t, 0) > 0
    ]
    h1, l1 = ax_curve.get_legend_handles_labels()
    h2, l2 = ax_hp.get_legend_handles_labels()
    ax_curve.legend(handles=h1 + h2 + legend_handles, loc="upper left", ncol=5, fontsize=8, framealpha=0.92)

    # --- Bottom Left: Decision Quality Breakdown ---
    ax_audit = fig.add_subplot(gs[2, 0])
    ax_audit.set_facecolor(BG_CARD)
    tag_order = ["Optimal", "Good", "Creative", "Risky", "Suboptimal", "Blunder"]
    counts = [doc.result.tag_counts.get(t, 0) for t in tag_order]
    y_pos = np.arange(len(tag_order))
    bars = ax_audit.barh(y_pos, counts, color=[TAG_COLORS[t] for t in tag_order], height=0.62, alpha=0.9)
    ax_audit.set_yticks(y_pos)
    ax_audit.set_yticklabels([_tag_label(t, lang) for t in tag_order], fontsize=8.8)
    ax_audit.invert_yaxis()
    ax_audit.set_xlabel(_t("决策步数", "Decision Count", lang), fontsize=9)
    ax_audit.set_xlim(0, max(max(counts, default=1) + 2, 4))
    ax_audit.grid(axis="x", linestyle=":", alpha=0.5)
    ax_audit.set_title(
        _t(
            f"决策合理性评级分布 (平均联合熵 H={doc.result.avg_entropy:.2f})",
            f"Decision Audit Distribution (Avg Entropy H={doc.result.avg_entropy:.2f})",
            lang,
        ),
        fontsize=10.5,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )
    for bar, c in zip(bars, counts):
        ax_audit.text(bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2, str(c), va="center", fontsize=9, fontweight="bold", color=TEXT_PRIMARY)

    # --- Bottom Right: 6v6 Team Preview Summary Card ---
    ax_tp = fig.add_subplot(gs[2, 1])
    ax_tp.set_xlim(0, 1)
    ax_tp.set_ylim(0, 1)
    ax_tp.axis("off")
    _draw_card(ax_tp, 0.0, 0.0, 1.0, 1.0, facecolor=BG_CARD, edgecolor=BORDER_COLOR, lw=1.0, radius=0.02)
    ax_tp.text(0.03, 0.91, _t("6选4 选出复盘与双方阵容对照", "6-Pick-4 Team Preview & Roster Summary", lang), fontsize=10.5, fontweight="bold", color=TEXT_PRIMARY)

    brought_set = set(doc.result.p1_brought)
    leads_set = set(doc.result.p1_brought[:2])
    opp_rev_set = set(doc.result.p2_revealed)

    ax_tp.text(0.03, 0.80, _t("己方阵容 (P1)", "Own Roster (P1)", lang), fontsize=9, fontweight="bold", color=BLUE_PRIMARY)
    ax_tp.text(0.52, 0.80, _t("对手阵容 (P2)", "Opponent Roster (P2)", lang), fontsize=9, fontweight="bold", color=RED_OPP)

    p1_zh_list = doc.p1_meta.roster_zh or [tr_species(s, "zh") for s in doc.p1_meta.roster]
    p2_zh_list = doc.p2_meta.roster_zh or [tr_species(s, "zh") for s in doc.p2_meta.roster]

    for idx in range(6):
        ry = 0.69 - idx * 0.115
        if idx < len(doc.p1_meta.roster):
            sp_en = doc.p1_meta.roster[idx]
            sp_zh = p1_zh_list[idx] if idx < len(p1_zh_list) else sp_en
            sp_disp = format_pair(sp_zh, sp_en, lang)
            if sp_en in leads_set:
                badge, col = _t("首发", "LEAD", lang), "#2563EB"
            elif sp_en in brought_set:
                badge, col = _t("后排", "BACK", lang), "#0D9488"
            else:
                badge, col = _t("未选", "OUT", lang), "#94A3B8"
            _draw_card(ax_tp, 0.03, ry - 0.04, 0.088, 0.08, facecolor=col, edgecolor="none", radius=0.01)
            ax_tp.text(0.074, ry, badge, fontsize=7.2, color="#FFFFFF", ha="center", va="center", fontweight="bold")
            ax_tp.text(0.132, ry, sp_disp[:25], fontsize=8.0 if lang == "bilingual" else 8.6, color=TEXT_PRIMARY, va="center")

        if idx < len(doc.p2_meta.roster):
            sp2_en = doc.p2_meta.roster[idx]
            sp2_zh = p2_zh_list[idx] if idx < len(p2_zh_list) else sp2_en
            sp2_disp = format_pair(sp2_zh, sp2_en, lang)
            if sp2_en in opp_rev_set:
                badge2, col2 = _t("登场", "SEEN", lang), "#DC2626"
            else:
                badge2, col2 = _t("未见", "NONE", lang), "#94A3B8"
            _draw_card(ax_tp, 0.52, ry - 0.04, 0.088, 0.08, facecolor=col2, edgecolor="none", radius=0.01)
            ax_tp.text(0.564, ry, badge2, fontsize=7.2, color="#FFFFFF", ha="center", va="center", fontweight="bold")
            ax_tp.text(0.622, ry, sp2_disp[:25], fontsize=8.0 if lang == "bilingual" else 8.6, color=TEXT_PRIMARY, va="center")

    return fig


def _render_decision_page(doc: BattleAnalysisDocument, rec: DecisionRecord, lang: LangMode) -> plt.Figure:
    fig = plt.figure(figsize=(16, 10.5), facecolor=BG_CANVAS)
    gs_outer = gridspec.GridSpec(
        4,
        1,
        height_ratios=[0.62, 1.55, 2.55, 1.48],
        hspace=0.34,
        left=0.04,
        right=0.965,
        top=0.955,
        bottom=0.045,
    )
    gs_mid = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[2], width_ratios=[1.15, 1.05], wspace=0.22
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[3], width_ratios=[1.0, 1.05], wspace=0.08
    )

    tag = rec.audit.tag if rec.audit else "Good"
    tag_col = TAG_COLORS.get(tag, BLUE_PRIMARY)

    # --- Row 0: Decision Page Header ---
    ax_hdr = fig.add_subplot(gs_outer[0])
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    _draw_card(ax_hdr, 0.0, 0.0, 1.0, 1.0, facecolor=BG_HEADER, edgecolor="none", radius=0.02)

    phase_txt = PHASE_LABELS.get(rec.phase, {}).get(lang, rec.phase)
    ax_hdr.text(0.02, 0.64, f"Step #{rec.step_index + 1}  ·  Turn {rec.turn} ({phase_txt})", fontsize=13.0, fontweight="bold", color="#FFFFFF", va="center")

    chosen_desc = (
        rec.chosen_description_en
        if lang == "en"
        else (rec.chosen_description_zh if lang == "zh" else rec.chosen_description)
    ) or rec.chosen_description
    hdr_sub = (
        f"Action: {chosen_desc[:78]}  |  P={rec.chosen_prob*100:.1f}%  |  V={rec.value_before:+.2f} ({rec.win_prob_before*100:.1f}%)  |  H={rec.joint_entropy:.2f}"
        if lang == "en"
        else f"实际决策: {chosen_desc[:72]}  |  概率: {rec.chosen_prob*100:.1f}%  |  V={rec.value_before:+.2f} (胜率 {rec.win_prob_before*100:.1f}%)  |  熵 H={rec.joint_entropy:.2f}"
    )
    ax_hdr.text(0.02, 0.22, hdr_sub, fontsize=8.4, color="#CBD5E1", va="center")
    _draw_card(ax_hdr, 0.80, 0.16, 0.185, 0.68, facecolor=tag_col, edgecolor="#FFFFFF", lw=1.0, radius=0.015)
    ax_hdr.text(0.892, 0.50, _tag_label(tag, lang), fontsize=9.3, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    # --- Row 1: 2v2 Visual Board Snapshot (or 6v6 Teampreview Panel) ---
    ax_board = fig.add_subplot(gs_outer[1])
    ax_board.set_xlim(0, 1)
    ax_board.set_ylim(0, 1)
    ax_board.axis("off")
    snap: BoardSnapshot = rec.board_before

    if snap.teampreview:
        _draw_card(ax_board, 0.0, 0.02, 0.48, 0.96, facecolor="#EFF6FF", edgecolor=BLUE_PRIMARY, lw=1.1, radius=0.018)
        _draw_card(ax_board, 0.52, 0.02, 0.48, 0.96, facecolor="#FEF2F2", edgecolor=RED_OPP, lw=1.1, radius=0.018)
        ax_board.text(0.02, 0.88, _t("己方 6 只备选宝可梦 (★=已选入首发)", "Own 6 Roster (★=Selected Lead)", lang), fontsize=9.3, fontweight="bold", color=BLUE_PRIMARY)
        ax_board.text(0.54, 0.88, _t("对手 6 只预览阵容 (OTS 可见配招/太晶)", "Opponent 6 Preview (OTS Moves & Tera)", lang), fontsize=9.3, fontweight="bold", color=RED_OPP)
        for i, mon in enumerate(snap.my_team[:6]):
            col_i, row_i = i % 2, i // 2
            mx, my = 0.02 + col_i * 0.232, 0.64 - row_i * 0.25
            star = "★ " if mon.selected_in_teampreview else ""
            nm = _mon_name(mon, lang)
            mvs = (mon.moves if lang == "en" else (mon.moves_zh or mon.moves))[:2]
            tera_s = _mon_tera_badge(mon, lang)
            ax_board.text(mx, my, f"{star}{i+1}. {nm[:22]}{tera_s[:14]}", fontsize=7.9, fontweight="bold" if star else "normal", color=TEXT_PRIMARY)
            ax_board.text(mx + 0.01, my - 0.10, f"{_t('招式', 'Moves', lang)}: {', '.join(mvs)}"[:34], fontsize=7.1, color=TEXT_MUTED)
        for i, mon in enumerate(snap.opp_team[:6]):
            col_i, row_i = i % 2, i // 2
            mx, my = 0.54 + col_i * 0.232, 0.64 - row_i * 0.25
            nm = _mon_name(mon, lang)
            mvs = (mon.moves if lang == "en" else (mon.moves_zh or mon.moves))[:2]
            tera_s = _mon_tera_badge(mon, lang)
            ax_board.text(mx, my, f"{i+1}. {nm[:22]}{tera_s[:14]}", fontsize=7.9, color=TEXT_PRIMARY)
            ax_board.text(mx + 0.01, my - 0.10, f"{_t('招式', 'Moves', lang)}: {', '.join(mvs) if mvs else _t('未知', 'Unknown', lang)}"[:34], fontsize=7.1, color=TEXT_MUTED)
    else:
        _draw_mon_slot(ax_board, snap.my_active[0], 0.00, 0.52, 0.37, 0.44, accent=BLUE_PRIMARY, slot_title=_t("己方左位", "Ally Left", lang), lang=lang)
        _draw_mon_slot(ax_board, snap.my_active[1], 0.00, 0.04, 0.37, 0.44, accent=BLUE_PRIMARY, slot_title=_t("己方右位", "Ally Right", lang), lang=lang)

        _draw_card(ax_board, 0.385, 0.04, 0.23, 0.92, facecolor="#FFFFFF", edgecolor=BORDER_COLOR, lw=1.0, radius=0.018)
        ax_board.text(0.50, 0.87, _t("场上环境与资源", "Field & Resources", lang), ha="center", va="center", fontsize=9.3, fontweight="bold", color=TEXT_PRIMARY)
        if lang == "en":
            env_lines = [
                f"Alive: P1 {snap.my_alive_count}/4  vs  P2 {snap.opp_alive_estimate}/4",
                f"Tera: P1 {'Used' if snap.my_used_tera else 'Ready'} | P2 {'Used' if snap.opp_used_tera else 'Ready'}",
                f"Weather: {_join_env_items(snap.weather_zh, snap.weather, lang)}",
                f"Field: {_join_env_items(snap.fields_zh, snap.fields, lang)}",
                f"P1 Side: {_join_env_items(snap.my_side_conditions_zh, snap.my_side_conditions, lang)}",
                f"P2 Side: {_join_env_items(snap.opp_side_conditions_zh, snap.opp_side_conditions, lang)}",
            ]
        else:
            env_lines = [
                f"存活: 己 {snap.my_alive_count}/4  vs  敌 {snap.opp_alive_estimate}/4",
                f"太晶: 己{'已交' if snap.my_used_tera else '可用'} | 敌{'已交' if snap.opp_used_tera else '可用'}",
                f"天气: {_join_env_items(snap.weather_zh, snap.weather, lang)}",
                f"场地: {_join_env_items(snap.fields_zh, snap.fields, lang)}",
                f"己方侧场: {_join_env_items(snap.my_side_conditions_zh, snap.my_side_conditions, lang)}",
                f"对手侧场: {_join_env_items(snap.opp_side_conditions_zh, snap.opp_side_conditions, lang)}",
            ]
        for li, line in enumerate(env_lines):
            ax_board.text(0.50, 0.71 - li * 0.115, line[:34], ha="center", va="center", fontsize=7.8, color=TEXT_MUTED)

        _draw_mon_slot(ax_board, snap.opp_active[0], 0.63, 0.52, 0.37, 0.44, accent=RED_OPP, slot_title=_t("对手左位", "Opp Left", lang), lang=lang)
        _draw_mon_slot(ax_board, snap.opp_active[1], 0.63, 0.04, 0.37, 0.44, accent=RED_OPP, slot_title=_t("对手右位", "Opp Right", lang), lang=lang)

    # --- Row 2 Left: Top-K Candidates (guaranteeing chosen & best-EV alternative) ---
    ax_cand = fig.add_subplot(gs_mid[0])
    pos_c = ax_cand.get_position()
    ax_cand.set_position([pos_c.x0 + 0.145, pos_c.y0, pos_c.width - 0.155, pos_c.height])
    ax_cand.set_facecolor(BG_CARD)

    best_ev_cand = max(rec.candidates, key=lambda c: c.expected_outcome_score) if rec.candidates else None
    chosen_cand = next((c for c in rec.candidates if c.is_chosen), None)
    cands = list(rec.candidates[:5])
    for must_c in (chosen_cand, best_ev_cand):
        if must_c is not None and must_c not in cands:
            if len(cands) >= 5:
                for rep_idx in range(len(cands) - 1, -1, -1):
                    if cands[rep_idx] is not chosen_cand and cands[rep_idx] is not best_ev_cand:
                        cands[rep_idx] = must_c
                        break
            else:
                cands.append(must_c)

    y_idx = np.arange(len(cands))
    probs = [c.policy_prob * 100.0 for c in cands]
    colors = [
        BLUE_PRIMARY
        if c.is_chosen
        else ("#16A34A" if (best_ev_cand is not None and c is best_ev_cand) else "#94A3B8")
        for c in cands
    ]
    labels = []
    for i, c in enumerate(cands, start=1):
        prefix = f"★ #{i} " if c.is_chosen else (f"◆ #{i} " if (best_ev_cand is not None and c is best_ev_cand) else f"#{i} ")
        short_txt = _cand_short(c, lang)
        parts = short_txt.split(" | ")
        if len(parts) == 2:
            labels.append(f"{prefix}{parts[0][:22]}\n    {parts[1][:22]}")
        else:
            labels.append(f"{prefix}{short_txt[:24]}")

    ax_cand.barh(y_idx, probs, color=colors, height=0.58, alpha=0.92)
    ax_cand.set_yticks(y_idx)
    ax_cand.set_yticklabels(labels, fontsize=7.6)
    ax_cand.invert_yaxis()
    max_p = max(probs, default=10.0)
    ax_cand.set_xlim(0, max(max_p * 2.15, 16.0))
    ax_cand.set_xlabel(
        _t("模型策略概率 (%)  [蓝★=实际选择  绿◆=最优推演参考]", "Policy Prob (%)  [Blue★=Chosen  Green◆=Best Projected EV]", lang),
        fontsize=8.3,
    )
    ax_cand.grid(axis="x", linestyle=":", alpha=0.5)
    ax_cand.set_title(
        _t("候选决策对比：策略概率 vs 推演期望收益 (EV / 下限)", "Candidate Decisions: Policy Prob vs Projected EV & Worst-Case", lang),
        fontsize=9.6,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )

    for i, c in enumerate(cands):
        floor_lbl = _t("下限", "Min", lang)
        ev_str = f" {c.policy_prob*100:.1f}% | EV:{c.expected_outcome_score:+.2f} ({floor_lbl}:{c.worst_case_score:+.2f})"
        ax_cand.text(
            c.policy_prob * 100.0 + max_p * 0.03,
            i,
            ev_str,
            va="center",
            fontsize=7.6,
            fontweight="bold" if c.is_chosen else "normal",
            color=TEXT_PRIMARY,
        )

    # --- Row 2 Right: Decision x Opponent Response Payoff Heatmap ---
    ax_hm = fig.add_subplot(gs_mid[1])
    hm_cands = cands[:5]
    opp_resps = rec.opp_responses_considered[:3]
    if hm_cands and opp_resps:
        mat = np.zeros((len(hm_cands), len(opp_resps)), dtype=np.float64)
        cell_texts: list[list[str]] = [["" for _ in opp_resps] for _ in hm_cands]
        for r_i, cand in enumerate(hm_cands):
            by_opp = {b.opp_response_idx: b for b in cand.outcomes_vs_opp}
            for c_i in range(len(opp_resps)):
                br = by_opp.get(c_i)
                if br is not None:
                    mat[r_i, c_i] = br.net_advantage
                    cell_texts[r_i][c_i] = f"{br.net_advantage:+.2f}\n{_branch_summary(br, lang)}"

        im = ax_hm.imshow(mat, cmap="RdYlGn", vmin=-1.0, vmax=1.0, aspect="auto")
        ax_hm.set_xticks(range(len(opp_resps)))
        ax_hm.set_xticklabels(
            [f"{_opp_short(o, lang)[:22]}\n(P={o.prob*100:.0f}%)" for o in opp_resps],
            fontsize=7.9,
        )
        ax_hm.set_yticks(range(len(hm_cands)))
        hm_ylabels = []
        cand_word = _t("候选", "Opt", lang)
        for i, c in enumerate(hm_cands, start=1):
            if c.is_chosen:
                hm_ylabels.append(f"★ {cand_word} #{i}")
            elif best_ev_cand is not None and c is best_ev_cand:
                hm_ylabels.append(f"◆ {cand_word} #{i}")
            else:
                hm_ylabels.append(f"{cand_word} #{i}")
        ax_hm.set_yticklabels(hm_ylabels, fontsize=8.5, fontweight="bold")
        for r_i in range(len(hm_cands)):
            for c_i in range(len(opp_resps)):
                val = mat[r_i, c_i]
                txt_col = "#FFFFFF" if abs(val) > 0.65 else TEXT_PRIMARY
                ax_hm.text(
                    c_i,
                    r_i,
                    cell_texts[r_i][c_i],
                    ha="center",
                    va="center",
                    fontsize=7.7,
                    fontweight="bold" if hm_cands[r_i].is_chosen else "normal",
                    color=txt_col,
                )
        ax_hm.set_title(
            _t("候选 #1~#5 × 对手可能响应：可能结果收益矩阵", "Options #1~#5 x Plausible Opponent Lines: Outcome Matrix", lang),
            fontsize=9.6,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
        cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.02)
        cbar.set_label(_t("净优势估值", "Net Advantage", lang), fontsize=8)
        cbar.ax.tick_params(labelsize=7.5)
    else:
        ax_hm.text(0.5, 0.5, _t("无可用对手响应推演数据", "No opponent response projections", lang), ha="center", va="center", fontsize=10, color=TEXT_MUTED)
        ax_hm.axis("off")

    # --- Row 3 Left: Actual Turn Outcome ---
    ax_act = fig.add_subplot(gs_bot[0])
    ax_act.set_xlim(0, 1)
    ax_act.set_ylim(0, 1)
    ax_act.axis("off")
    _draw_card(ax_act, 0.0, 0.0, 1.0, 1.0, facecolor=BG_CARD, edgecolor=BORDER_COLOR, lw=1.0, radius=0.02)
    ax_act.text(0.03, 0.87, _t("实际回合结果对照 (Actual Execution)", "Actual Turn Outcome", lang), fontsize=9.8, fontweight="bold", color=TEXT_PRIMARY)

    if rec.actual_outcome is not None:
        ao = rec.actual_outcome
        d_wp = (ao.win_prob_after - rec.win_prob_before) * 100.0
        wp_col = "#16A34A" if d_wp >= 0 else "#DC2626"
        act_hdr = (
            f"Win Prob: {rec.win_prob_before*100:.1f}% -> {ao.win_prob_after*100:.1f}% ({d_wp:+.1f}%)   |   HP Delta: P1 {ao.my_hp_delta_actual*100:+.0f}% / P2 {ao.opp_hp_delta_actual*100:+.0f}%"
            if lang == "en"
            else f"胜率变化: {rec.win_prob_before*100:.1f}% → {ao.win_prob_after*100:.1f}% ({d_wp:+.1f}%)   |   实际血量变化: 己 {ao.my_hp_delta_actual*100:+.0f}% / 敌 {ao.opp_hp_delta_actual*100:+.0f}%"
        )
        ax_act.text(0.03, 0.70, act_hdr, fontsize=8.3, fontweight="bold", color=wp_col)
        ev_list = ao.events_en if (lang == "en" and ao.events_en) else ao.events
        for ei, ev in enumerate(ev_list[:4]):
            ax_act.text(0.03, 0.52 - ei * 0.145, f"• {ev[:72]}", fontsize=8.0, color=TEXT_MUTED)
    else:
        ax_act.text(0.03, 0.50, _t("（暂无回合后记录）", "(No post-turn record)", lang), fontsize=8.5, color=TEXT_MUTED)

    # --- Row 3 Right: Automated Rationality Audit ---
    ax_aud = fig.add_subplot(gs_bot[1])
    ax_aud.set_xlim(0, 1)
    ax_aud.set_ylim(0, 1)
    ax_aud.axis("off")
    _draw_card(ax_aud, 0.0, 0.0, 1.0, 1.0, facecolor=BG_CARD, edgecolor=tag_col, lw=1.3, radius=0.02)
    ax_aud.text(0.03, 0.87, _t("模型决策合理性诊断 (Rationality Audit)", "Model Decision Rationality Audit", lang), fontsize=9.8, fontweight="bold", color=TEXT_PRIMARY)

    if rec.audit is not None:
        aud = rec.audit
        aud_hdr = (
            f"Verdict: {_tag_label(aud.tag, lang)}   |   Regret={aud.regret_vs_best_ev:.2f}   |   Risk: {aud.risk_level}"
            if lang == "en"
            else f"评级: {_tag_label(aud.tag, lang)}   |   遗憾值 Regret={aud.regret_vs_best_ev:.2f}   |   风险等级: {aud.risk_level}"
        )
        ax_aud.text(0.03, 0.70, aud_hdr, fontsize=8.4, fontweight="bold", color=tag_col)
        notes = aud.rationale_notes_en if (lang == "en" and aud.rationale_notes_en) else aud.rationale_notes
        wrap_w = 64 if lang == "en" else 46
        y_cursor = 0.53
        for note in notes[:3]:
            for wl in textwrap.wrap(note, width=wrap_w)[:2]:
                if y_cursor < 0.08:
                    break
                ax_aud.text(0.03, y_cursor, f"• {wl}", fontsize=8.0, color=TEXT_MUTED)
                y_cursor -= 0.135

    return fig


def export_battle_report(
    doc: BattleAnalysisDocument,
    output_dir: str | Path,
    *,
    lang: LangMode = "bilingual",
    export_pdf: bool = True,
    export_pngs: bool = True,
    key_turns_only: bool = False,
    max_turn_pages: Optional[int] = None,
    dpi: int = 160,
) -> dict[str, object]:
    """Render BattleAnalysisDocument into a multi-page PDF and/or individual PNG pages (zh/en/bilingual)."""
    configure_chinese_font()
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pages_dir = out_root / f"pages_{lang}" if lang != "bilingual" else out_root / "pages"
    if export_pngs:
        pages_dir.mkdir(parents=True, exist_ok=True)
        for old_png in pages_dir.glob("page_*.png"):
            old_png.unlink(missing_ok=True)

    tp_steps = {tp.step_index for tp in doc.result.turning_points}
    selected_records: list[DecisionRecord] = []
    for rec in doc.decisions:
        if key_turns_only:
            is_tp = rec.step_index in tp_steps
            is_preview = rec.phase.startswith("teampreview")
            is_notable = rec.audit is not None and rec.audit.tag in {"Blunder", "Suboptimal", "Risky", "Creative"}
            if is_preview or is_tp or is_notable or rec.turn == 1:
                selected_records.append(rec)
        else:
            selected_records.append(rec)

    if max_turn_pages is not None and len(selected_records) > max_turn_pages:
        selected_records = selected_records[:max_turn_pages]

    pdf_name = "battle_report.pdf" if lang == "bilingual" else f"battle_report_{lang}.pdf"
    pdf_path = out_root / pdf_name
    png_paths: list[Path] = []
    pdf_ctx = PdfPages(pdf_path) if export_pdf else None

    try:
        fig_ov = _render_overview_page(doc, lang=lang)
        if pdf_ctx is not None:
            pdf_ctx.savefig(fig_ov, dpi=dpi)
        if export_pngs:
            p1 = pages_dir / "page_01_overview.png"
            fig_ov.savefig(p1, dpi=dpi)
            png_paths.append(p1)
        plt.close(fig_ov)

        for page_num, rec in enumerate(selected_records, start=2):
            fig_step = _render_decision_page(doc, rec, lang=lang)
            if pdf_ctx is not None:
                pdf_ctx.savefig(fig_step, dpi=dpi)
            if export_pngs:
                fname = f"page_{page_num:02d}_step_{rec.step_index:02d}_t{rec.turn}_{rec.phase}.png"
                pp = pages_dir / fname
                fig_step.savefig(pp, dpi=dpi)
                png_paths.append(pp)
            plt.close(fig_step)
    finally:
        if pdf_ctx is not None:
            pdf_ctx.close()

    return {
        "lang": lang,
        "pdf_path": str(pdf_path) if export_pdf else None,
        "png_paths": [str(p) for p in png_paths],
        "num_pages": 1 + len(selected_records),
    }
