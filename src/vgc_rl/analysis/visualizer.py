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

from poke_env.data import GenData

from vgc_rl.analysis.schema import (
    BattleAnalysisDocument,
    BoardSnapshot,
    CandidateDecision,
    DecisionRecord,
    OpponentResponseCandidate,
    OutcomeBranch,
    PokemonSnapshot,
)
from vgc_rl.i18n import LangMode, format_pair, to_english_id, tr_species, tr_stat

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


_EMOJI_FALLBACK_MAP: dict[str, str] = {
    "🎲": "[RNG]",
    "🎯": "[Roll]",
    "🔮": "[PV]",
    "⚡": "[!]",
    "⛔": "[X]",
    "💀": "[KO]",
    "⚖️": "[N]",
    "⚖": "[N]",
    "✦": "*",
    "↳": "->",
    "🛡️": "[Prot]",
    "🛡": "[Prot]",
    "⚠️": "[!]",
    "⚠": "[!]",
    "✋": "[FO]",
    "✅": "[OK]",
    "❌": "[MISS]",
    "💥": "[CRIT]",
    "✨": "[SEC]",
    "🪙": "[TIE]",
    "💤": "[ST]",
    "🧊": "[FRZ]",
    "😵": "[CONF]",
}


def _pdf_safe(text: str) -> str:
    """Replace emoji glyphs unsupported by Microsoft YaHei with clean printable text for PDF/PNG."""
    out = str(text or "")
    for k, v in _EMOJI_FALLBACK_MAP.items():
        if k in out:
            out = out.replace(k, v)
    return out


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


_GEN9_POKEDEX = GenData.from_gen(9).pokedex


def _canonical_base_key(species_name: str) -> str:
    """Resolve any species/form display string (e.g. 'Urshifu-Rapid-Strike' or 'Urshifu') to its VGC base key."""
    if not species_name:
        return ""
    sid = to_english_id("species", species_name)
    entry = _GEN9_POKEDEX.get(sid)
    if entry:
        base = entry.get("baseSpecies") or entry.get("name") or sid
        return "".join(ch for ch in str(base).lower() if ch.isalnum())
    return sid


def _resolve_teampreview_panel_data(
    doc: BattleAnalysisDocument,
) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]], int]:
    """Build clean role-sorted (role, species_en, species_zh) rows for P1 and P2 (strictly <=4 active/side).

    Also self-heals legacy JSON traces where OTS showteam accidentally populated 5-6 entries in
    ``p2_revealed`` or left masked preview names like 'Urshifu' instead of 'Urshifu-Rapid-Strike'.
    """
    # --- P1 rows: Lead (2) -> Back (2) -> Out (2) ---
    p1_roster_en = list(doc.p1_meta.roster)
    p1_roster_zh = list(doc.p1_meta.roster_zh or [tr_species(s, "zh") for s in p1_roster_en])
    p1_lead_keys = {_canonical_base_key(s) for s in doc.result.p1_brought[:2]}
    p1_brought_keys = {_canonical_base_key(s) for s in doc.result.p1_brought[:4]}

    p1_leads_rows: list[tuple[str, str, str]] = []
    p1_back_rows: list[tuple[str, str, str]] = []
    p1_out_rows: list[tuple[str, str, str]] = []
    for idx, sp_en in enumerate(p1_roster_en[:6]):
        sp_zh = p1_roster_zh[idx] if idx < len(p1_roster_zh) else tr_species(sp_en, "zh")
        key = _canonical_base_key(sp_en)
        if key in p1_lead_keys:
            p1_leads_rows.append(("lead", sp_en, sp_zh))
        elif key in p1_brought_keys:
            p1_back_rows.append(("back", sp_en, sp_zh))
        else:
            p1_out_rows.append(("out", sp_en, sp_zh))
    p1_rows = (p1_leads_rows + p1_back_rows + p1_out_rows)[:6]

    # --- P2 rows: Lead (<=2) -> Back (<=2) -> Unseen (remaining) ---
    # Reconstruct actual field appearances from decision snapshots for exact Leads vs Back
    # and to heal any legacy v1.1 traces where OTS leaked all 6 mons into p2_revealed.
    seen_leads_order: list[str] = []
    seen_all_order: list[str] = []
    upgraded_name_by_key: dict[str, tuple[str, str]] = {}

    def _register_name(sp_en: str, sp_zh: str = "") -> str:
        key = _canonical_base_key(sp_en)
        if not key:
            return ""
        zh_val = sp_zh or tr_species(sp_en, "zh")
        prev = upgraded_name_by_key.get(key)
        # Prefer more specific form names (e.g. 'Urshifu-Rapid-Strike' over masked 'Urshifu')
        if prev is None or len(sp_en) > len(prev[0]):
            upgraded_name_by_key[key] = (sp_en, zh_val)
        return key

    for dec in doc.decisions:
        snaps = [dec.board_before]
        if dec.actual_outcome is not None:
            snaps.append(dec.actual_outcome.board_after)
        for snap in snaps:
            for mon in snap.opp_team:
                _register_name(mon.species, mon.species_zh)
            if snap.teampreview:
                continue
            for act in snap.opp_active:
                if act is None:
                    continue
                key = _register_name(act.species, act.species_zh)
                if key and key not in seen_all_order and len(seen_all_order) < 4:
                    seen_all_order.append(key)
                if snap.turn == 1 and key and key not in seen_leads_order and len(seen_leads_order) < 2:
                    seen_leads_order.append(key)
            for mon in snap.opp_team:
                if mon.fainted:
                    key = _register_name(mon.species, mon.species_zh)
                    if key and key not in seen_all_order and len(seen_all_order) < 4:
                        seen_all_order.append(key)

    # Prefer explicit p2_leads / p2_revealed if valid (<=4), otherwise use reconstructed timeline
    explicit_leads = [_canonical_base_key(s) for s in doc.result.p2_leads if _canonical_base_key(s)]
    explicit_rev = [_canonical_base_key(s) for s in doc.result.p2_revealed if _canonical_base_key(s)]
    for s in doc.result.p2_revealed:
        _register_name(s)

    if seen_all_order and (len(explicit_rev) > 4 or not explicit_leads):
        p2_lead_keys = set(seen_leads_order[:2] if seen_leads_order else seen_all_order[:2])
        p2_seen_keys = set(seen_all_order[:4])
    else:
        p2_lead_keys = set(explicit_leads[:2])
        p2_seen_keys = set(explicit_rev[:4]) | p2_lead_keys
        if not p2_lead_keys and seen_leads_order:
            p2_lead_keys = set(seen_leads_order[:2])

    p2_roster_en = list(doc.p2_meta.roster)
    p2_roster_zh = list(doc.p2_meta.roster_zh or [tr_species(s, "zh") for s in p2_roster_en])

    p2_leads_rows: list[tuple[str, str, str]] = []
    p2_back_rows: list[tuple[str, str, str]] = []
    p2_out_rows: list[tuple[str, str, str]] = []
    seen_roster_keys: set[str] = set()

    for idx, sp_en in enumerate(p2_roster_en[:6]):
        sp_zh = p2_roster_zh[idx] if idx < len(p2_roster_zh) else tr_species(sp_en, "zh")
        key = _canonical_base_key(sp_en)
        if key in seen_roster_keys:
            continue
        seen_roster_keys.add(key)
        # Upgrade masked preview name (e.g. 'Urshifu' -> 'Urshifu-Rapid-Strike') when true form is known
        if key in upgraded_name_by_key and len(upgraded_name_by_key[key][0]) > len(sp_en):
            sp_en, sp_zh = upgraded_name_by_key[key]
        if key in p2_lead_keys:
            p2_leads_rows.append(("lead", sp_en, sp_zh))
        elif key in p2_seen_keys:
            role_tag = "back" if p2_lead_keys else "seen"
            p2_back_rows.append((role_tag, sp_en, sp_zh))
        else:
            p2_out_rows.append(("out", sp_en, sp_zh))

    p2_rows = (p2_leads_rows + p2_back_rows + p2_out_rows)[:6]
    p2_seen_count = len(p2_leads_rows) + len(p2_back_rows)
    return p1_rows, p2_rows, p2_seen_count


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

    # Aggregate battle-wide RNG & Game-Theory telemetry for overview banner
    tot_rng_events = sum(len(r.actual_outcome.rng_events_zh) for r in doc.decisions if r.actual_outcome)
    tot_iesds_pruned = sum(
        len((r.game_theory or {}).get("eliminated_rows", [])) + len((r.game_theory or {}).get("eliminated_cols", []))
        for r in doc.decisions
    )
    gt_vals = [float(r.game_theory["game_value"]) for r in doc.decisions if r.game_theory and "game_value" in r.game_theory]
    avg_gt_str = f"{np.mean(gt_vals):+.2f}" if gt_vals else "--"
    sub_meta = (
        f"Turns: {doc.result.total_turns} | Steps: {len(doc.decisions)} | Avg Nash v*: {avg_gt_str} | IESDS Pruned: {tot_iesds_pruned} | RNG Events: {tot_rng_events} | {doc.timestamp}"
        if lang == "en"
        else f"总回合: {doc.result.total_turns} | 决策步: {len(doc.decisions)} | 均值Nash v*: {avg_gt_str} | IESDS剪枝: {tot_iesds_pruned} | 记录RNG事件: {tot_rng_events} | {doc.timestamp}"
    )
    ax_hdr.text(0.02, 0.18, sub_meta, fontsize=7.9, color="#94A3B8", va="center")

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
    if len(steps) > 16:
        tick_step = max(1, int(np.ceil(len(steps) / 16.0)))
        tick_idx = list(range(0, len(steps), tick_step))
        if (len(steps) - 1) not in tick_idx:
            tick_idx.append(len(steps) - 1)
        ax_curve.set_xticks([steps[i] for i in tick_idx])
        ax_curve.set_xticklabels([x_labels[i] for i in tick_idx], fontsize=8.0, rotation=28)
    else:
        ax_curve.set_xticks(steps)
        ax_curve.set_xticklabels(x_labels, fontsize=8.5, rotation=20 if len(steps) > 12 else 0)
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
    ax_tp.text(
        0.03,
        0.92,
        _t("6选4 选出复盘与双方阵容对照 (按首发 / 后排 / 未出场排序)", "6-Pick-4 Team Preview & Roster Summary (Sorted by Role)", lang),
        fontsize=9.8,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )

    p1_rows, p2_rows, p2_seen_count = _resolve_teampreview_panel_data(doc)
    p1_brought_cnt = sum(1 for r, _, _ in p1_rows if r in {"lead", "back"})

    ax_tp.text(
        0.03,
        0.815,
        _t(f"己方阵容 (P1 · {p1_brought_cnt}/4出战)", f"Own Roster (P1 · {p1_brought_cnt}/4)", lang),
        fontsize=8.8,
        fontweight="bold",
        color=BLUE_PRIMARY,
    )
    p2_hdr_zh = f"对手阵容 (P2 · 已现{p2_seen_count}/4)" if p2_seen_count == 4 else f"对手阵容 (P2 · 已现{p2_seen_count}/4, {max(0, 4 - p2_seen_count)}未现)"
    p2_hdr_en = f"Opp Roster (P2 · {p2_seen_count}/4 Seen)"
    ax_tp.text(
        0.52,
        0.815,
        _t(p2_hdr_zh, p2_hdr_en, lang),
        fontsize=8.8,
        fontweight="bold",
        color=RED_OPP,
    )

    # Subtle separator between the 4 brought slots (rows 0..3) and the 2 bench/unseen slots (rows 4..5)
    sep_y = 0.70 - 3.5 * 0.114
    ax_tp.plot([0.03, 0.475], [sep_y, sep_y], color="#E2E8F0", linestyle="--", linewidth=0.9)
    ax_tp.plot([0.52, 0.965], [sep_y, sep_y], color="#E2E8F0", linestyle="--", linewidth=0.9)

    for idx in range(6):
        ry = 0.70 - idx * 0.114
        if idx < len(p1_rows):
            role1, sp_en, sp_zh = p1_rows[idx]
            sp_disp = format_pair(sp_zh, sp_en, lang)
            if role1 == "lead":
                badge, col, txt_col = _t("首发", "LEAD", lang), "#2563EB", TEXT_PRIMARY
            elif role1 == "back":
                badge, col, txt_col = _t("后排", "BACK", lang), "#0D9488", TEXT_PRIMARY
            else:
                badge, col, txt_col = _t("未选", "OUT", lang), "#94A3B8", TEXT_MUTED
            _draw_card(ax_tp, 0.03, ry - 0.038, 0.088, 0.076, facecolor=col, edgecolor="none", radius=0.01)
            ax_tp.text(0.074, ry, badge, fontsize=7.2, color="#FFFFFF", ha="center", va="center", fontweight="bold")
            ax_tp.text(
                0.132,
                ry,
                sp_disp[:25],
                fontsize=7.9 if lang == "bilingual" else 8.5,
                fontweight="bold" if role1 == "lead" else "normal",
                color=txt_col,
                va="center",
            )

        if idx < len(p2_rows):
            role2, sp2_en, sp2_zh = p2_rows[idx]
            sp2_disp = format_pair(sp2_zh, sp2_en, lang)
            if role2 == "lead":
                badge2, col2, txt_col2 = _t("首发", "LEAD", lang), "#DC2626", TEXT_PRIMARY
            elif role2 == "back":
                badge2, col2, txt_col2 = _t("后排", "BACK", lang), "#EA580C", TEXT_PRIMARY
            elif role2 == "seen":
                badge2, col2, txt_col2 = _t("登场", "SEEN", lang), "#DC2626", TEXT_PRIMARY
            else:
                badge2, col2, txt_col2 = _t("未见", "NONE", lang), "#94A3B8", TEXT_MUTED
            _draw_card(ax_tp, 0.52, ry - 0.038, 0.088, 0.076, facecolor=col2, edgecolor="none", radius=0.01)
            ax_tp.text(0.564, ry, badge2, fontsize=7.2, color="#FFFFFF", ha="center", va="center", fontweight="bold")
            ax_tp.text(
                0.622,
                ry,
                sp2_disp[:25],
                fontsize=7.9 if lang == "bilingual" else 8.5,
                fontweight="bold" if role2 == "lead" else "normal",
                color=txt_col2,
                va="center",
            )

    return fig


def _render_decision_page(doc: BattleAnalysisDocument, rec: DecisionRecord, lang: LangMode) -> plt.Figure:
    fig = plt.figure(figsize=(16, 11.4), facecolor=BG_CANVAS)
    gs_outer = gridspec.GridSpec(
        4,
        1,
        height_ratios=[0.60, 1.68, 2.42, 2.05],
        hspace=0.32,
        left=0.04,
        right=0.965,
        top=0.96,
        bottom=0.04,
    )
    gs_mid = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[2], width_ratios=[1.12, 1.08], wspace=0.22
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[3], width_ratios=[1.0, 1.08], wspace=0.08
    )

    tag = rec.audit.tag if rec.audit else "Good"
    tag_col = TAG_COLORS.get(tag, BLUE_PRIMARY)
    gt = rec.game_theory or {}

    # --- Row 0: Decision Page Header ---
    ax_hdr = fig.add_subplot(gs_outer[0])
    ax_hdr.set_xlim(0, 1)
    ax_hdr.set_ylim(0, 1)
    ax_hdr.axis("off")
    _draw_card(ax_hdr, 0.0, 0.0, 1.0, 1.0, facecolor=BG_HEADER, edgecolor="none", radius=0.02)

    phase_txt = PHASE_LABELS.get(rec.phase, {}).get(lang, rec.phase)
    depth_lbl = f" · {gt.get('lookahead_depth', 1)}-Ply MaxMin" if gt else ""
    ax_hdr.text(
        0.02,
        0.66,
        f"Step #{rec.step_index + 1}  ·  Turn {rec.turn} ({phase_txt}){depth_lbl}",
        fontsize=12.6,
        fontweight="bold",
        color="#FFFFFF",
        va="center",
    )

    chosen_desc = (
        rec.chosen_description_en
        if lang == "en"
        else (rec.chosen_description_zh if lang == "zh" else rec.chosen_description)
    ) or rec.chosen_description
    v_sigma_str = f"±{rec.value_std:.2f}" if rec.value_std > 1e-4 else ""
    regime_zh = {"Protect Lead": "优势求稳", "Comeback": "劣势搏杀", "Balanced": "均势平衡"}.get(rec.risk_regime, rec.risk_regime)
    hdr_sub = (
        f"Action: {chosen_desc[:62]} | P={rec.chosen_prob*100:.1f}% | V={rec.value_before:+.2f}{v_sigma_str} ({rec.win_prob_before*100:.1f}%) | {rec.risk_regime} | H={rec.joint_entropy:.2f}"
        if lang == "en"
        else f"实际决策: {chosen_desc[:54]} | 概率 {rec.chosen_prob*100:.1f}% | V={rec.value_before:+.2f}{v_sigma_str} (胜率 {rec.win_prob_before*100:.1f}%) | {regime_zh} | 熵 H={rec.joint_entropy:.2f}"
    )
    ax_hdr.text(0.02, 0.22, hdr_sub, fontsize=8.1, color="#CBD5E1", va="center")
    _draw_card(ax_hdr, 0.80, 0.16, 0.185, 0.68, facecolor=tag_col, edgecolor="#FFFFFF", lw=1.0, radius=0.015)
    ax_hdr.text(0.892, 0.50, _tag_label(tag, lang), fontsize=9.2, fontweight="bold", color="#FFFFFF", ha="center", va="center")

    # --- Row 1: 2v2 Visual Board Snapshot + Bench Strip (or 6v6 Teampreview Panel) ---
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
        _draw_mon_slot(ax_board, snap.my_active[0], 0.00, 0.56, 0.37, 0.41, accent=BLUE_PRIMARY, slot_title=_t("己方左位", "Ally Left", lang), lang=lang)
        _draw_mon_slot(ax_board, snap.my_active[1], 0.00, 0.13, 0.37, 0.41, accent=BLUE_PRIMARY, slot_title=_t("己方右位", "Ally Right", lang), lang=lang)

        _draw_card(ax_board, 0.385, 0.13, 0.23, 0.84, facecolor="#FFFFFF", edgecolor=BORDER_COLOR, lw=1.0, radius=0.018)
        ax_board.text(0.50, 0.89, _t("场上环境与资源", "Field & Resources", lang), ha="center", va="center", fontsize=9.1, fontweight="bold", color=TEXT_PRIMARY)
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
            ax_board.text(0.50, 0.74 - li * 0.108, line[:35], ha="center", va="center", fontsize=7.6, color=TEXT_MUTED)

        _draw_mon_slot(ax_board, snap.opp_active[0], 0.63, 0.56, 0.37, 0.41, accent=RED_OPP, slot_title=_t("对手左位", "Opp Left", lang), lang=lang)
        _draw_mon_slot(ax_board, snap.opp_active[1], 0.63, 0.13, 0.37, 0.41, accent=RED_OPP, slot_title=_t("对手右位", "Opp Right", lang), lang=lang)

        # Compact Bench State Strip (P1 Bench & P2 Bench)
        my_act_keys = {(m.base_species or m.species).lower() for m in snap.my_active if m is not None}
        opp_act_keys = {(m.base_species or m.species).lower() for m in snap.opp_active if m is not None}
        my_bench = [m for i, m in enumerate(snap.my_team) if (m.selected_in_teampreview or i < 4) and (m.base_species or m.species).lower() not in my_act_keys][:2]
        opp_bench = [m for m in snap.opp_team if (m.base_species or m.species).lower() not in opp_act_keys][:3]

        def _fmt_bench(mons: list[PokemonSnapshot], is_opp: bool) -> str:
            parts = []
            for m in mons:
                nm = _mon_name(m, "en" if lang == "en" else "zh")
                if m.fainted:
                    st = _t("濒死", "FNT", lang)
                elif is_opp and not m.revealed:
                    st = _t("未现", "Hidden", lang)
                else:
                    st = f"{int(round(m.hp_fraction * 100))}%"
                    if m.status or m.status_zh:
                        st += f"/{(m.status if lang == 'en' else (m.status_zh or m.status))}"
                parts.append(f"{nm}({st})")
            return "  ·  ".join(parts) if parts else _t("无", "None", lang)

        _draw_card(ax_board, 0.00, 0.00, 0.49, 0.105, facecolor="#EFF6FF", edgecolor="#BFDBFE", lw=0.8, radius=0.01)
        ax_board.text(0.012, 0.052, f"{_t('己方后备', 'P1 Bench', lang)}: {_fmt_bench(my_bench, False)}"[:68], fontsize=7.5, color=BLUE_PRIMARY, va="center", fontweight="bold")
        _draw_card(ax_board, 0.51, 0.00, 0.49, 0.105, facecolor="#FEF2F2", edgecolor="#FECACA", lw=0.8, radius=0.01)
        ax_board.text(0.522, 0.052, f"{_t('对手后备/未现', 'P2 Bench', lang)}: {_fmt_bench(opp_bench, True)}"[:68], fontsize=7.5, color=RED_OPP, va="center", fontweight="bold")

    # --- Row 2 Left: Top-K Candidates (RL Prob vs EV / Nash Max-Min / IESDS) ---
    ax_cand = fig.add_subplot(gs_mid[0])
    pos_c = ax_cand.get_position()
    ax_cand.set_position([pos_c.x0 + 0.145, pos_c.y0, pos_c.width - 0.155, pos_c.height])
    ax_cand.set_facecolor(BG_CARD)

    best_ev_cand = max(rec.candidates, key=lambda c: c.expected_outcome_score) if rec.candidates else None
    best_nash_cand = max(rec.candidates, key=lambda c: c.nash_prob) if (rec.candidates and any(c.nash_prob > 0 for c in rec.candidates)) else None
    chosen_cand = next((c for c in rec.candidates if c.is_chosen), None)
    cands = list(rec.candidates[:5])
    for must_c in (chosen_cand, best_nash_cand, best_ev_cand):
        if must_c is not None and must_c not in cands:
            if len(cands) >= 5:
                for rep_idx in range(len(cands) - 1, -1, -1):
                    if cands[rep_idx] not in (chosen_cand, best_nash_cand, best_ev_cand):
                        cands[rep_idx] = must_c
                        break
            else:
                cands.append(must_c)

    y_idx = np.arange(len(cands))
    probs = [c.policy_prob * 100.0 for c in cands]
    colors = [
        BLUE_PRIMARY
        if c.is_chosen
        else ("#7C3AED" if (best_nash_cand is not None and c is best_nash_cand) else ("#16A34A" if (best_ev_cand is not None and c is best_ev_cand) else ("#CBD5E1" if c.is_dominated else "#94A3B8")))
        for c in cands
    ]
    labels = []
    for i, c in enumerate(cands, start=1):
        prefix = f"★ #{i} " if c.is_chosen else (f"[N] #{i} " if (best_nash_cand is not None and c is best_nash_cand) else (f"◆ #{i} " if (best_ev_cand is not None and c is best_ev_cand) else f"#{i} "))
        dom_s = _t(" [劣势]", " [Dom]", lang) if c.is_dominated else ""
        short_txt = _cand_short(c, lang)
        parts = short_txt.split(" | ")
        if len(parts) == 2:
            labels.append(f"{prefix}{parts[0][:20]}\n    {parts[1][:20]}{dom_s}")
        else:
            labels.append(f"{prefix}{short_txt[:22]}{dom_s}")

    ax_cand.barh(y_idx, probs, color=colors, height=0.58, alpha=0.92)
    ax_cand.set_yticks(y_idx)
    ax_cand.set_yticklabels(labels, fontsize=7.4)
    ax_cand.invert_yaxis()
    max_p = max(probs, default=10.0)
    ax_cand.set_xlim(0, max(max_p * 2.45, 20.0))
    ax_cand.set_xlabel(
        _t("策略概率 (%)  [蓝★=所选  紫[N]=Nash均衡  绿◆=最优EV  灰=IESDS劣势]", "Policy Prob (%)  [Blue★=Chosen  Purple[N]=Nash  Green◆=Best EV]", lang),
        fontsize=7.9,
    )
    ax_cand.grid(axis="x", linestyle=":", alpha=0.5)
    ax_cand.set_title(
        _t("候选策略对比：RL 概率 vs Nash 权重 / EV / Max-Min 保底", "Candidates: RL Prob vs Nash p* / EV / Max-Min Floor", lang),
        fontsize=9.4,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )

    for i, c in enumerate(cands):
        nash_s = f" | Nash:{int(round(c.nash_prob*100))}%" if c.nash_prob >= 0.01 else ""
        floor_val = c.maxmin_value if abs(c.maxmin_value) > 1e-4 else (c.cvar_20_score if abs(c.cvar_20_score) > 1e-4 else c.worst_case_score)
        ev_str = f" {c.policy_prob*100:.1f}%{nash_s} | EV:{c.expected_outcome_score:+.2f} (MM:{floor_val:+.2f})"
        ax_cand.text(
            c.policy_prob * 100.0 + max_p * 0.03,
            i,
            ev_str,
            va="center",
            fontsize=7.2,
            fontweight="bold" if (c.is_chosen or c is best_nash_cand) else "normal",
            color=TEXT_MUTED if c.is_dominated else TEXT_PRIMARY,
        )

    # --- Row 2 Right: Game-Theoretic IESDS + Nash + Monte Carlo RNG Payoff Heatmap ---
    ax_hm = fig.add_subplot(gs_mid[1])
    surv_r = [r for r in (gt.get("surviving_rows") or []) if r < len(rec.candidates)]
    surv_c = [c for c in (gt.get("surviving_cols") or []) if c < len(rec.opp_responses_considered)]
    # Prefer non-dominated rational core (while always guaranteeing chosen row is visible!)
    chosen_orig_idx = next((i for i, c in enumerate(rec.candidates) if c.is_chosen), 0)
    if surv_r and len(surv_r) >= 1:
        hm_row_indices = list(surv_r[:5])
        if chosen_orig_idx not in hm_row_indices and chosen_orig_idx < len(rec.candidates):
            hm_row_indices = (hm_row_indices[:4] + [chosen_orig_idx])
    else:
        hm_row_indices = list(range(min(5, len(rec.candidates))))

    if surv_c and len(surv_c) >= 1:
        hm_col_indices = list(surv_c[:4])
    else:
        hm_col_indices = list(range(min(4, len(rec.opp_responses_considered))))

    hm_cands = [rec.candidates[i] for i in hm_row_indices]
    opp_resps = [rec.opp_responses_considered[j] for j in hm_col_indices]
    if hm_cands and opp_resps:
        mat = np.zeros((len(hm_cands), len(opp_resps)), dtype=np.float64)
        cell_texts: list[list[str]] = [["" for _ in opp_resps] for _ in hm_cands]
        for r_i, cand in enumerate(hm_cands):
            by_opp = {b.opp_response_idx: b for b in cand.outcomes_vs_opp}
            for c_i, orig_ci in enumerate(hm_col_indices):
                br = by_opp.get(orig_ci)
                if br is not None:
                    mat[r_i, c_i] = br.net_advantage
                    rng_tail = f"\nσ={br.std_advantage:.2f}" if br.std_advantage > 0.01 else ""
                    if br.miss_rate > 0.03:
                        rng_tail = f"\nMiss{int(round(br.miss_rate*100))}% σ={br.std_advantage:.2f}"
                    cell_texts[r_i][c_i] = f"{br.net_advantage:+.2f}\n{_branch_summary(br, lang)[:22]}{rng_tail}"

        im = ax_hm.imshow(mat, cmap="RdYlGn", vmin=-1.0, vmax=1.0, aspect="auto")
        ax_hm.set_xticks(range(len(opp_resps)))
        ax_hm.set_xticklabels(
            [
                f"{_opp_short(o, lang)[:15]}\nP={o.prob*100:.0f}% | q*={o.nash_prob*100:.0f}%"
                if o.nash_prob > 0.005
                else f"{_opp_short(o, lang)[:15]}\n(P={o.prob*100:.0f}%)"
                for o in opp_resps
            ],
            fontsize=7.0,
        )
        ax_hm.set_yticks(range(len(hm_cands)))
        hm_ylabels = []
        cand_word = _t("候选", "Opt", lang)
        for orig_ri, c in zip(hm_row_indices, hm_cands):
            n_tag = f" p*={int(round(c.nash_prob*100))}%" if c.nash_prob >= 0.05 else ""
            if c.is_chosen:
                hm_ylabels.append(f"★ {cand_word}#{orig_ri+1}{n_tag}")
            elif best_nash_cand is not None and c is best_nash_cand:
                hm_ylabels.append(f"[N] {cand_word}#{orig_ri+1}{n_tag}")
            else:
                hm_ylabels.append(f"{cand_word}#{orig_ri+1}{n_tag}")
        ax_hm.set_yticklabels(hm_ylabels, fontsize=7.9, fontweight="bold")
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
                    fontsize=7.0,
                    fontweight="bold" if hm_cands[r_i].is_chosen else "normal",
                    color=txt_col,
                )
        elim_r_n = len(gt.get("eliminated_rows", []))
        elim_c_n = len(gt.get("eliminated_cols", []))
        gv_str = f"v*={float(gt['game_value']):+.2f}" if "game_value" in gt else ""
        hm_title = (
            _t(
                f"博弈矩阵 [IESDS剔除 {elim_r_n}行/{elim_c_n}列 · Nash {gv_str}]",
                f"Payoff Matrix [IESDS -{elim_r_n}R/-{elim_c_n}C · Nash {gv_str}]",
                lang,
            )
            if gt
            else _t("候选 × 对手可能响应：收益矩阵", "Options x Opponent Lines: Payoff Matrix", lang)
        )
        ax_hm.set_title(hm_title, fontsize=9.2, fontweight="bold", color=TEXT_PRIMARY)
        cbar = fig.colorbar(im, ax=ax_hm, fraction=0.042, pad=0.02)
        cbar.set_label(_t("净优势", "Net Adv", lang), fontsize=7.8)
        cbar.ax.tick_params(labelsize=7.3)
    else:
        ax_hm.text(0.5, 0.5, _t("无可用对手响应推演数据", "No opponent response projections", lang), ha="center", va="center", fontsize=10, color=TEXT_MUTED)
        ax_hm.axis("off")

    # --- Row 3 Left: Actual Turn Execution (Both Sides' Moves + Real RNG State + Timeline) ---
    ax_act = fig.add_subplot(gs_bot[0])
    ax_act.set_xlim(0, 1)
    ax_act.set_ylim(0, 1)
    ax_act.axis("off")
    _draw_card(ax_act, 0.0, 0.0, 1.0, 1.0, facecolor=BG_CARD, edgecolor=BORDER_COLOR, lw=1.0, radius=0.02)

    if rec.actual_outcome is not None:
        ao = rec.actual_outcome
        ax_act.text(
            0.025,
            0.91,
            _t("实际回合执行：双方出招、行动顺序与随机数 (RNG) 状态", "Actual Execution: Both Sides, Turn Order & Observed RNG", lang),
            fontsize=9.3,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
        d_wp = (ao.win_prob_after - rec.win_prob_before) * 100.0
        wp_col = "#16A34A" if d_wp >= 0 else "#DC2626"
        act_hdr = (
            f"Win: {rec.win_prob_before*100:.1f}%->{ao.win_prob_after*100:.1f}% ({d_wp:+.1f}%) | HP: P1 {ao.my_hp_delta_actual*100:+.0f}% / P2 {ao.opp_hp_delta_actual*100:+.0f}%"
            if lang == "en"
            else f"胜率: {rec.win_prob_before*100:.1f}%→{ao.win_prob_after*100:.1f}% ({d_wp:+.1f}%) | 血量: 己{ao.my_hp_delta_actual*100:+.0f}% / 敌{ao.opp_hp_delta_actual*100:+.0f}%"
        )
        ax_act.text(0.025, 0.795, act_hdr, fontsize=8.0, fontweight="bold", color=wp_col)

        # Both sides' actual moves & inferred strategy
        p1_str = _pdf_safe(chosen_desc)[:50]
        p2_str = _pdf_safe((ao.opp_action_en if lang == "en" else ao.opp_action_zh) or _t("未记录", "N/A", lang))
        p2_st = _pdf_safe((ao.opp_strategy_en if lang == "en" else ao.opp_strategy_zh) or "")
        ax_act.text(0.025, 0.685, f"{_t('己方 P1', 'P1', lang)}: {p1_str}", fontsize=7.6, color=BLUE_PRIMARY, fontweight="bold")
        ax_act.text(
            0.025,
            0.585,
            f"{_t('对手 P2', 'P2', lang)}{f' [{p2_st}]' if p2_st else ''}: {p2_str[:52]}",
            fontsize=7.6,
            color=RED_OPP,
            fontweight="bold",
        )

        # Observed RNG status banner
        rng_sum = _pdf_safe((ao.rng_summary_en if lang == "en" else ao.rng_summary_zh) or "")
        rng_evs = [_pdf_safe(x) for x in ((ao.rng_events_en if lang == "en" else ao.rng_events_zh) or [])]
        y_cur = 0.475
        if rng_sum:
            rng_bg = "#FEF3C7" if rng_evs else "#F1F5F9"
            rng_fg = "#92400E" if rng_evs else TEXT_MUTED
            _draw_card(ax_act, 0.02, y_cur - 0.055, 0.96, 0.10, facecolor=rng_bg, edgecolor="#F59E0B" if rng_evs else "#CBD5E1", lw=0.7, radius=0.01)
            ax_act.text(0.032, y_cur - 0.005, f"RNG: {rng_sum[:64]}", fontsize=7.4, fontweight="bold", color=rng_fg, va="center")
            y_cur -= 0.125

        # Show key RNG triggers + chronological action order / board events
        detail_lines: list[str] = []
        for re_ln in rng_evs[:2]:
            detail_lines.append(re_ln)
        order_lns = [_pdf_safe(x) for x in ((ao.action_order_en if lang == "en" else ao.action_order_zh) or [])]
        if order_lns:
            for ol in order_lns[:4]:
                if len(detail_lines) >= 4:
                    break
                detail_lines.append(ol)
        else:
            ev_list = ao.events_en if (lang == "en" and ao.events_en) else ao.events
            for ev in ev_list[:4]:
                if len(detail_lines) >= 4:
                    break
                detail_lines.append(_pdf_safe(ev))

        for ln in detail_lines[:4]:
            if y_cur < 0.05:
                break
            ax_act.text(0.025, y_cur, f"• {ln[:70]}", fontsize=7.3, color=TEXT_MUTED, va="center")
            y_cur -= 0.095
    else:
        # L1 Custom Scenario (no post-turn execution yet): show Speed-Line & Pre-Turn RNG Risk Forecast!
        ax_act.text(
            0.025,
            0.91,
            _t("速度线先手率与本回合潜在随机数 (RNG) 风险预警", "Speed Order P(outspeed) & Pre-Turn RNG Risk Forecast", lang),
            fontsize=9.2,
            fontweight="bold",
            color=TEXT_PRIMARY,
        )
        sp_lines = [_pdf_safe(x) for x in ((rec.speed_analysis_en if lang == "en" else rec.speed_analysis_zh) or [])]
        fc_lines = [_pdf_safe(x) for x in ((rec.rng_forecast_en if lang == "en" else rec.rng_forecast_zh) or [])]
        y_cur = 0.78
        ax_act.text(0.025, y_cur, _t("[Speed] 场上速度线对比：", "[Speed] Speed Matchups:", lang), fontsize=8.0, fontweight="bold", color=BLUE_PRIMARY)
        y_cur -= 0.10
        for s_ln in (sp_lines[:3] or [_t("常规速度序", "Standard order", lang)]):
            ax_act.text(0.035, y_cur, f"• {s_ln[:68]}", fontsize=7.5, color=TEXT_PRIMARY)
            y_cur -= 0.095
        y_cur -= 0.03
        ax_act.text(0.025, y_cur, _t("[RNG] 潜在随机数风险因素：", "[RNG] Pre-Turn Risk Factors:", lang), fontsize=8.0, fontweight="bold", color="#B45309")
        y_cur -= 0.10
        for f_ln in (fc_lines[:3] or [_t("16段伤害乱数[0.85..1.00]与1/24随机暴击", "16-roll damage [0.85..1.00] & 1/24 crit", lang)]):
            if y_cur < 0.06:
                break
            ax_act.text(0.035, y_cur, f"• {f_ln[:68]}", fontsize=7.4, color=TEXT_MUTED)
            y_cur -= 0.095

    # --- Row 3 Right: 4-Stage Transparent Reasoning Process + Multi-Step PV + Audit ---
    ax_aud = fig.add_subplot(gs_bot[1])
    ax_aud.set_xlim(0, 1)
    ax_aud.set_ylim(0, 1)
    ax_aud.axis("off")
    _draw_card(ax_aud, 0.0, 0.0, 1.0, 1.0, facecolor=BG_CARD, edgecolor=tag_col, lw=1.3, radius=0.02)
    ax_aud.text(
        0.025,
        0.91,
        _t("深度推理过程、多步 Max-Min 路径与决策合理性审计", "4-Stage Reasoning Trace, Multi-Step PV & Rationality Audit", lang),
        fontsize=9.3,
        fontweight="bold",
        color=TEXT_PRIMARY,
    )

    if rec.audit is not None:
        aud = rec.audit
        aud_hdr = (
            f"Verdict: {_tag_label(aud.tag, lang)} | Regret={aud.regret_vs_best_ev:.2f} | Risk: {aud.risk_level}"
            if lang == "en"
            else f"评级: {_tag_label(aud.tag, lang)} | 遗憾值 Regret={aud.regret_vs_best_ev:.2f} | 风险: {aud.risk_level}"
        )
        ax_aud.text(0.025, 0.80, aud_hdr, fontsize=8.1, fontweight="bold", color=tag_col)

    r_steps = [_pdf_safe(x) for x in ((rec.reasoning_steps_en if lang == "en" else rec.reasoning_steps_zh) or [])]
    if not r_steps and rec.audit is not None:
        r_steps = [_pdf_safe(x) for x in (rec.audit.rationale_notes_en if (lang == "en" and rec.audit.rationale_notes_en) else rec.audit.rationale_notes)]

    wrap_w = 72 if lang == "en" else 52
    y_cursor = 0.705
    for note in r_steps[:4]:
        for w_idx, wl in enumerate(textwrap.wrap(note, width=wrap_w)[:2]):
            if y_cursor < 0.255:
                break
            prefix_b = "" if (note.startswith(("①", "②", "③", "④", "1.", "2.", "3.", "4.")) and w_idx == 0) else ("• " if w_idx == 0 else "  ")
            ax_aud.text(0.025, y_cursor, f"{prefix_b}{wl}", fontsize=7.2, color=TEXT_PRIMARY if w_idx == 0 else TEXT_MUTED, va="center")
            y_cursor -= 0.082

    # Append top Multi-Step Max-Min Principal Variation (PV) trajectory if present
    pv_lines = gt.get("pv_lines") or []
    if pv_lines:
        pv0 = pv_lines[0]
        pv_steps = [_pdf_safe(s) for s in ((pv0.get("steps_en") if lang == "en" else pv0.get("steps_zh")) or [])]
        if pv_steps:
            _draw_card(ax_aud, 0.02, 0.025, 0.96, 0.185, facecolor="#F5F3FF", edgecolor="#A78BFA", lw=0.8, radius=0.01)
            pv_txt = "  ->  ".join(s[:40] for s in pv_steps[:2])
            ax_aud.text(
                0.032,
                0.158,
                _t(
                    f"[PV] 多步 Max-Min 关键路径 (Nash EV {pv0.get('nash_value', 0):+.2f} / 保底 {pv0.get('maxmin_value', 0):+.2f}):",
                    f"[PV] Multi-Step PV (Nash EV {pv0.get('nash_value', 0):+.2f} / MaxMin {pv0.get('maxmin_value', 0):+.2f}):",
                    lang,
                ),
                fontsize=7.2,
                fontweight="bold",
                color="#5B21B6",
                va="center",
            )
            ax_aud.text(0.032, 0.074, pv_txt[:82], fontsize=6.9, color="#4C1D95", va="center")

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
