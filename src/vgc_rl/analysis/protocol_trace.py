"""Real Showdown protocol execution & RNG event extractor + structured RL/Game-Theory reasoning trace."""

from __future__ import annotations

from typing import Any, Optional

from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.field import Field
from poke_env.battle.status import Status
from poke_env.data import GenData

from vgc_rl.analysis.schema import (
    CandidateDecision,
    DecisionAudit,
    OpponentResponseCandidate,
)
from vgc_rl.env.belief import BattleBeliefSnapshot
from vgc_rl.i18n import (
    to_english_id,
    tr_ability,
    tr_item,
    tr_move,
    tr_species,
    tr_stat,
    tr_status,
    tr_type,
)
from vgc_rl.vgc_mechanics import (
    FLINCH_SECONDARY_PROBS,
    GUARANTEED_CRIT_MOVES,
    PROTECT_MOVES,
    REDIRECTION_MOVES,
    SPEED_CONTROL_MOVES,
    get_protect_success_prob,
    get_speed_ev_bounds,
    normalize_accuracy,
)

_GEN9_MOVES = GenData.from_gen(9).moves

# Moves with probabilistic secondary stat drops / status effects
_SECONDARY_RNG_MOVES = {
    "bleakwindstorm": ("30% 降速", "30% Spe-1"),
    "moonblast": ("30% 降特攻", "30% SpA-1"),
    "shadowball": ("20% 降特防", "20% SpD-1"),
    "earthpower": ("10% 降特防", "10% SpD-1"),
    "psychic": ("10% 降特防", "10% SpD-1"),
    "flareblitz": ("10% 灼伤", "10% Burn"),
    "heatwave": ("10% 灼伤", "10% Burn"),
    "scald": ("30% 灼伤", "30% Burn"),
    "icebeam": ("10% 冰冻", "10% Freeze"),
    "blizzard": ("10% 冰冻", "10% Freeze"),
    "thunderbolt": ("10% 麻痹", "10% Par"),
    "thunder": ("30% 麻痹", "30% Par"),
    "discharge": ("30% 麻痹", "30% Par"),
    "wildboltstorm": ("20% 麻痹", "20% Par"),
    "rockslide": ("30% 畏缩", "30% Flinch"),
    "iciclecrash": ("30% 畏缩", "30% Flinch"),
    "darkpulse": ("20% 畏缩", "20% Flinch"),
    "airslash": ("30% 畏缩", "30% Flinch"),
    "ironhead": ("30% 畏缩", "30% Flinch"),
    "muddywater": ("30% 降命中", "30% Acc-1"),
}


def _parse_ident(ident: str, my_role: str) -> tuple[bool, str, str]:
    """Return (is_own, slot_code 'a'|'b'|'', raw_species_or_nick)."""
    raw = (ident or "").strip()
    if ":" in raw:
        prefix, name = raw.split(":", 1)
        prefix = prefix.strip().lower()
        name = name.strip()
    else:
        prefix, name = "", raw
    side = prefix[:2] if len(prefix) >= 2 else ""
    slot = prefix[2:3] if len(prefix) >= 3 else ""
    is_own = (side == my_role) if side in ("p1", "p2") else True
    return is_own, slot, name


def _parse_hp_pct(cond: str) -> Optional[int]:
    c = (cond or "").strip()
    if not c:
        return None
    if c.startswith("0 ") or c == "0 fnt" or c == "0":
        return 0
    token = c.split()[0]
    if "/" in token:
        a, b = token.split("/", 1)
        try:
            num, den = float(a), float(b)
            if den > 0:
                return max(0, min(100, int(round(num / den * 100.0))))
        except ValueError:
            return None
    return None


def _side_label(is_own: bool, lang: str) -> str:
    if lang == "en":
        return "P1" if is_own else "P2"
    return "己方" if is_own else "敌方"


def _slot_prefix(slot: str, lang: str) -> str:
    if slot == "a":
        return "Left" if lang == "en" else "左位"
    if slot == "b":
        return "Right" if lang == "en" else "右位"
    return ""


def _infer_strategy_from_move_ids(
    move_ids: list[str], *, has_tera: bool, has_mega: bool = False, switch_cnt: int
) -> tuple[str, str]:
    mset = set(move_ids)
    zh: list[str] = []
    en: list[str] = []
    if has_mega:
        zh.append("超级进化爆发")
        en.append("Mega Burst")
    if has_tera:
        zh.append("太晶爆发")
        en.append("Tera Burst")
    if mset & SPEED_CONTROL_MOVES:
        zh.append("控速展开")
        en.append("Speed Control")
    if "fakeout" in mset:
        zh.append("击掌压制")
        en.append("Fake Out Tempo")
    if mset & REDIRECTION_MOVES or "spore" in mset:
        zh.append("掩护控场")
        en.append("Redirection / Control")
    if mset & PROTECT_MOVES:
        zh.append("守住博弈")
        en.append("Protect Mindgame")
    if switch_cnt >= 1:
        zh.append("轮转换防")
        en.append("Defensive Pivot")
    if not zh:
        if len(move_ids) >= 2:
            return "双攻压制", "Double Offense"
        if len(move_ids) == 1:
            return "单点进攻", "Focused Attack"
        return "待机调整", "Positioning"
    return " · ".join(zh[:2]), " / ".join(en[:2])


def _effect_label_pair(raw_eff: str) -> tuple[str, str]:
    eff = str(raw_eff or "").strip()
    if eff == "flinch":
        return "畏缩", "Flinch"
    if eff.startswith("status:"):
        st = eff.split(":", 1)[1]
        return tr_status(st, "zh"), tr_status(st, "en")
    if eff.startswith("boost:") or eff.startswith("selfboost:"):
        parts_zh, parts_en = [], []
        for item in eff.split(","):
            toks = item.split(":")
            if len(toks) == 3:
                prefix_z = "自身" if toks[0] == "selfboost" else ""
                prefix_e = "Self " if toks[0] == "selfboost" else ""
                st_k, delta = toks[1], int(toks[2])
                parts_zh.append(f"{prefix_z}{tr_stat(st_k, 'zh')}{delta:+d}")
                parts_en.append(f"{prefix_e}{tr_stat(st_k, 'en')}{delta:+d}")
        if parts_zh:
            return "/".join(parts_zh), "/".join(parts_en)
    return "追加效果", "Secondary"


def _roll_tier_badge(roll_pct: int) -> tuple[str, str, str]:
    """Classify a 16-roll damage percentage [85..100] into tier tag + color class."""
    if roll_pct >= 100:
        return "100% 最高满档", "100% Max Roll", "red"
    if roll_pct >= 96:
        return f"{roll_pct}% 高乱数", f"{roll_pct}% High Roll", "amber"
    if roll_pct <= 85:
        return "85% 最低档", "85% Min Roll", "blue"
    if roll_pct <= 89:
        return f"{roll_pct}% 低乱数", f"{roll_pct}% Low Roll", "blue"
    return f"{roll_pct}% 中位档", f"{roll_pct}% Mid Roll", "green"


def _format_engine_rng_events(
    engine_rng_events: list[dict[str, Any]],
    my_role: str,
) -> dict[str, Any]:
    """Format exact ground-truth Showdown PRNG rolls into rich bilingual & structured audit items."""
    details: list[dict[str, Any]] = []
    lines_zh: list[str] = []
    lines_en: list[str] = []

    dmg_rolls: list[int] = []
    crit_hits = 0
    crit_checks = 0
    acc_hits = 0
    acc_misses = 0
    sec_procs = 0
    sec_checks = 0
    prot_checks = 0
    prot_fails = 0
    status_fails = 0
    speed_ties = 0

    def _side_lbl(side_id: str, lang: str) -> str:
        is_own = (side_id == my_role) if side_id in ("p1", "p2") else True
        return _side_label(is_own, lang)

    for ev in engine_rng_events:
        kind = str(ev.get("kind") or "")
        act = ev.get("actor") or {}
        tgt = ev.get("target") or {}
        a_sp = str(act.get("species") or "")
        t_sp = str(tgt.get("species") or "")
        a_zh, a_en = tr_species(a_sp, "zh"), tr_species(a_sp, "en")
        t_zh, t_en = tr_species(t_sp, "zh"), tr_species(t_sp, "en")
        a_s_zh, a_s_en = _side_lbl(str(act.get("side") or ""), "zh"), _side_lbl(str(act.get("side") or ""), "en")
        t_s_zh, t_s_en = _side_lbl(str(tgt.get("side") or ""), "zh"), _side_lbl(str(tgt.get("side") or ""), "en")
        mid = to_english_id("moves", str(ev.get("move_id") or ev.get("move") or ""))
        mv_zh = tr_move(mid, "zh") if mid else str(ev.get("move") or "")
        mv_en = tr_move(mid, "en") if mid else str(ev.get("move") or "")

        if kind == "damage_roll":
            r_pct = int(ev.get("roll_pct", 92))
            r_slot = int(ev.get("roll_slot", max(1, r_pct - 84)))
            dmg_hp = int(ev.get("damage_hp", 0))
            max_hp = max(1, int(ev.get("target_max_hp", 100)))
            dmg_pct = float(ev.get("damage_pct", 0.0))
            min_pct = float(ev.get("min_pct", 0.0))
            max_pct = float(ev.get("max_pct", 0.0))
            is_crit = bool(ev.get("is_crit"))
            ko = bool(ev.get("ko"))
            eff = float(ev.get("effectiveness", 1.0))
            tier_zh, tier_en, tier_cls = _roll_tier_badge(r_pct)
            dmg_rolls.append(r_pct)

            extra_zh = []
            extra_en = []
            if is_crit:
                extra_zh.append("💥暴击×1.5")
                extra_en.append("CRIT x1.5")
            if eff >= 2.0:
                extra_zh.append(f"效果绝佳×{eff:g}")
                extra_en.append(f"SE x{eff:g}")
            elif 0 < eff < 1.0:
                extra_zh.append(f"抵抗×{eff:g}")
                extra_en.append(f"Resisted x{eff:g}")
            if ko:
                extra_zh.append("💀击倒")
                extra_en.append("KO")
            ex_z = f" [{' · '.join(extra_zh)}]" if extra_zh else ""
            ex_e = f" [{' | '.join(extra_en)}]" if extra_en else ""

            txt_zh = (
                f"🎯 伤害乱数【{tier_zh} · 第{r_slot}/16档】: {a_s_zh} {a_zh}「{mv_zh}」→ {t_s_zh} {t_zh} "
                f"造成 {dmg_hp}/{max_hp} HP (-{dmg_pct:.1f}%，85%~100%区间 -{min_pct:.1f}%~-{max_pct:.1f}%){ex_z}"
            )
            txt_en = (
                f"Damage Roll [{tier_en} · #{r_slot}/16]: {a_s_en} {a_en} {mv_en} -> {t_s_en} {t_en} "
                f"dealt {dmg_hp}/{max_hp} HP (-{dmg_pct:.1f}%, 85-100% range -{min_pct:.1f}%~-{max_pct:.1f}%){ex_e}"
            )
            lines_zh.append(txt_zh)
            lines_en.append(txt_en)
            details.append(
                {
                    "kind": "damage_roll",
                    "severity": tier_cls,
                    "roll_pct": r_pct,
                    "roll_slot": r_slot,
                    "damage_hp": dmg_hp,
                    "target_max_hp": max_hp,
                    "damage_pct": dmg_pct,
                    "min_pct": min_pct,
                    "max_pct": max_pct,
                    "is_crit": is_crit,
                    "ko": ko,
                    "badge_zh": tier_zh,
                    "badge_en": tier_en,
                    "text_zh": txt_zh,
                    "text_en": txt_en,
                }
            )

        elif kind == "accuracy":
            num = int(ev.get("num", 100))
            den = max(1, int(ev.get("den", 100)))
            roll = int(ev.get("roll", 0))
            passed = bool(ev.get("passed"))
            if passed:
                acc_hits += 1
                txt_zh = f"✅ 命中检定通过 ({num}%): {a_s_zh} {a_zh}「{mv_zh}」→ {t_s_zh} {t_zh}（系统随机数 {roll}/{den} < {num}）"
                txt_en = f"Accuracy HIT ({num}%): {a_s_en} {a_en} {mv_en} -> {t_s_en} {t_en} (roll {roll}/{den} < {num})"
                sev = "green"
                b_zh, b_en = f"命中 ({num}%)", f"HIT ({num}%)"
            else:
                acc_misses += 1
                txt_zh = f"❌ 招式未命中 Miss ({num}%): {a_s_zh} {a_zh}「{mv_zh}」→ {t_s_zh} {t_zh}（系统随机数 {roll}/{den} ≥ {num}，落入失手区间）"
                txt_en = f"Accuracy MISS ({num}%): {a_s_en} {a_en} {mv_en} -> {t_s_en} {t_en} (roll {roll}/{den} >= {num})"
                sev = "red"
                b_zh, b_en = f"未命中 ({num}%)", f"MISS ({num}%)"
            lines_zh.append(txt_zh)
            lines_en.append(txt_en)
            details.append(
                {
                    "kind": "accuracy",
                    "severity": sev,
                    "passed": passed,
                    "num": num,
                    "den": den,
                    "roll": roll,
                    "badge_zh": b_zh,
                    "badge_en": b_en,
                    "text_zh": txt_zh,
                    "text_en": txt_en,
                }
            )

        elif kind == "crit":
            num = int(ev.get("num", 1))
            den = max(1, int(ev.get("den", 24)))
            roll = int(ev.get("roll", 1))
            passed = bool(ev.get("passed"))
            crit_checks += 1
            prob_pct = num / den * 100.0
            if passed:
                crit_hits += 1
                txt_zh = f"💥 触发随机要害 ({num}/{den} = {prob_pct:.1f}%): {a_s_zh} {a_zh}「{mv_zh}」→ {t_s_zh} {t_zh}（随机数 {roll}/{den} = 0，伤害 ×1.5 且无视光墙/反射壁）"
                txt_en = f"Random CRIT ({num}/{den} = {prob_pct:.1f}%): {a_s_en} {a_en} {mv_en} -> {t_s_en} {t_en} (roll {roll}/{den}, 1.5x ignoring screens)"
                lines_zh.append(txt_zh)
                lines_en.append(txt_en)
                details.append(
                    {
                        "kind": "crit",
                        "severity": "red",
                        "passed": True,
                        "num": num,
                        "den": den,
                        "roll": roll,
                        "badge_zh": f"随机暴击 ({prob_pct:.1f}%)",
                        "badge_en": f"CRIT ({prob_pct:.1f}%)",
                        "text_zh": txt_zh,
                        "text_en": txt_en,
                    }
                )

        elif kind == "secondary":
            chance = int(ev.get("chance", 0))
            roll = int(ev.get("roll", 0))
            passed = bool(ev.get("passed"))
            eff_zh, eff_en = _effect_label_pair(str(ev.get("effect") or ""))
            sec_checks += 1
            if passed:
                sec_procs += 1
                txt_zh = f"🎲 副效果触发 ({chance}% {eff_zh}): {a_s_zh} {a_zh}「{mv_zh}」→ {t_s_zh} {t_zh}（随机数 {roll}/100 < {chance}）"
                txt_en = f"Secondary PROC ({chance}% {eff_en}): {a_s_en} {a_en} {mv_en} -> {t_s_en} {t_en} (roll {roll}/100 < {chance})"
                sev = "amber"
                b_zh, b_en = f"触发 {eff_zh} ({chance}%)", f"PROC {eff_en} ({chance}%)"
            else:
                txt_zh = f"○ 副效果未触发 ({chance}% {eff_zh}): {a_s_zh} {a_zh}「{mv_zh}」→ {t_s_zh} {t_zh}（随机数 {roll}/100 ≥ {chance}）"
                txt_en = f"Secondary No-Proc ({chance}% {eff_en}): {a_s_en} {a_en} {mv_en} -> {t_s_en} {t_en} (roll {roll}/100 >= {chance})"
                sev = "muted"
                b_zh, b_en = f"未触发 {eff_zh} ({chance}%)", f"No {eff_en} ({chance}%)"
            lines_zh.append(txt_zh)
            lines_en.append(txt_en)
            details.append(
                {
                    "kind": "secondary",
                    "severity": sev,
                    "passed": passed,
                    "chance": chance,
                    "roll": roll,
                    "badge_zh": b_zh,
                    "badge_en": b_en,
                    "text_zh": txt_zh,
                    "text_en": txt_en,
                }
            )

        elif kind == "protect":
            num = int(ev.get("num", 1))
            den = max(1, int(ev.get("den", 3)))
            roll = int(ev.get("roll", 0))
            passed = bool(ev.get("passed"))
            prob_pct = num / den * 100.0
            prot_checks += 1
            if not passed:
                prot_fails += 1
            txt_zh = (
                f"{'🛡️ 连续守住成功' if passed else '🎲 连续守住失败'} ({num}/{den} = {prob_pct:.1f}%): "
                f"{a_s_zh} {a_zh}「{mv_zh}」（随机数 {roll}/{den} {'<' if passed else '≥'} {num}）"
            )
            txt_en = (
                f"{'Consecutive Protect PASSED' if passed else 'Consecutive Protect FAILED'} ({num}/{den} = {prob_pct:.1f}%): "
                f"{a_s_en} {a_en} {mv_en} (roll {roll}/{den})"
            )
            lines_zh.append(txt_zh)
            lines_en.append(txt_en)
            details.append(
                {
                    "kind": "protect",
                    "severity": "green" if passed else "red",
                    "passed": passed,
                    "num": num,
                    "den": den,
                    "roll": roll,
                    "badge_zh": f"连守{'成功' if passed else '失败'} ({prob_pct:.0f}%)",
                    "badge_en": f"Protect {'OK' if passed else 'FAIL'} ({prob_pct:.0f}%)",
                    "text_zh": txt_zh,
                    "text_en": txt_en,
                }
            )

        elif kind == "status_check":
            st_code = str(ev.get("status") or "")
            num = int(ev.get("num", 1))
            den = max(1, int(ev.get("den", 4)))
            roll = int(ev.get("roll", 0))
            passed = bool(ev.get("passed"))
            prob_pct = num / den * 100.0
            if st_code == "par":
                if passed:
                    status_fails += 1
                txt_zh = f"{'⛔ 触发麻痹停动' if passed else '✅ 通过麻痹行动检定'} (停动率 {prob_pct:.0f}%): {a_s_zh} {a_zh}（随机数 {roll}/{den}）"
                txt_en = f"{'Full Paralysis' if passed else 'Moved through Paralysis'} ({prob_pct:.0f}%): {a_s_en} {a_en} (roll {roll}/{den})"
                sev = "red" if passed else "green"
                b_zh, b_en = ("麻痹停动" if passed else "克服麻痹"), ("Full Par" if passed else "Par OK")
            elif st_code == "frz":
                if not passed:
                    status_fails += 1
                txt_zh = f"{'🔥 冰冻解冻成功' if passed else '🧊 持续冰冻停动'} (解冻率 {prob_pct:.0f}%): {a_s_zh} {a_zh}（随机数 {roll}/{den}）"
                txt_en = f"{'Thawed from Freeze' if passed else 'Stayed Frozen'} ({prob_pct:.0f}%): {a_s_en} {a_en} (roll {roll}/{den})"
                sev = "green" if passed else "red"
                b_zh, b_en = ("解冻" if passed else "冰冻停动"), ("Thawed" if passed else "Frozen")
            else:
                if passed:
                    status_fails += 1
                txt_zh = f"{'😵 混乱自伤' if passed else '✅ 克服混乱'} ({prob_pct:.0f}%): {a_s_zh} {a_zh}（随机数 {roll}/{den}）"
                txt_en = f"{'Hurt self in confusion' if passed else 'Snapped through confusion'} ({prob_pct:.0f}%): {a_s_en} {a_en} (roll {roll}/{den})"
                sev = "red" if passed else "green"
                b_zh, b_en = ("混乱自伤" if passed else "混乱正常"), ("Confuse Hit" if passed else "Confuse OK")
            lines_zh.append(txt_zh)
            lines_en.append(txt_en)
            details.append(
                {
                    "kind": "status_check",
                    "severity": sev,
                    "passed": passed,
                    "badge_zh": b_zh,
                    "badge_en": b_en,
                    "text_zh": txt_zh,
                    "text_en": txt_en,
                }
            )

        elif kind == "speed_tie":
            speed_ties += 1
            w = ev.get("winner") or {}
            l = ev.get("loser") or {}
            w_zh, w_en = tr_species(str(w.get("species") or ""), "zh"), tr_species(str(w.get("species") or ""), "en")
            l_zh, l_en = tr_species(str(l.get("species") or ""), "zh"), tr_species(str(l.get("species") or ""), "en")
            ws_z, ws_e = _side_lbl(str(w.get("side") or ""), "zh"), _side_lbl(str(w.get("side") or ""), "en")
            ls_z, ls_e = _side_lbl(str(l.get("side") or ""), "zh"), _side_lbl(str(l.get("side") or ""), "en")
            spe_v = int(ev.get("speed", 0))
            txt_zh = f"⚡ 50% 同速乱数拼速 (速度={spe_v}): {ws_z} {w_zh} 胜出先手 > {ls_z} {l_zh}"
            txt_en = f"50% Speed Tie Coin Flip (Spe={spe_v}): {ws_e} {w_en} won priority over {ls_e} {l_en}"
            lines_zh.append(txt_zh)
            lines_en.append(txt_en)
            details.append(
                {
                    "kind": "speed_tie",
                    "severity": "purple",
                    "badge_zh": "50% 同速拼速",
                    "badge_en": "50% Speed Tie",
                    "text_zh": txt_zh,
                    "text_en": txt_en,
                }
            )

    summary_zh: list[str] = []
    summary_en: list[str] = []
    if dmg_rolls:
        avg_r = sum(dmg_rolls) / len(dmg_rolls)
        summary_zh.append(f"伤害乱数×{len(dmg_rolls)}（均值 {avg_r:.1f}%，区间 {min(dmg_rolls)}%~{max(dmg_rolls)}%）")
        summary_en.append(f"Dmg Rolls x{len(dmg_rolls)} (avg {avg_r:.1f}%, {min(dmg_rolls)}%–{max(dmg_rolls)}%)")
    if acc_misses:
        summary_zh.append(f"未命中×{acc_misses}")
        summary_en.append(f"Miss x{acc_misses}")
    if acc_hits:
        summary_zh.append(f"非必中命中×{acc_hits}")
        summary_en.append(f"Acc Passed x{acc_hits}")
    if crit_hits:
        summary_zh.append(f"随机暴击×{crit_hits}")
        summary_en.append(f"Crit x{crit_hits}")
    if sec_procs:
        summary_zh.append(f"副效果触发×{sec_procs}/{sec_checks}")
        summary_en.append(f"Secondary Proc {sec_procs}/{sec_checks}")
    elif sec_checks:
        summary_zh.append(f"副效果检定 0/{sec_checks}")
        summary_en.append(f"Secondary 0/{sec_checks}")
    if prot_checks:
        summary_zh.append(f"连守检定×{prot_checks}" + (f" (失败×{prot_fails})" if prot_fails else " (全部成功)"))
        summary_en.append(f"Protect Streak x{prot_checks}" + (f" (Fail x{prot_fails})" if prot_fails else " (Passed)"))
    if speed_ties:
        summary_zh.append(f"50%同速拼速×{speed_ties}")
        summary_en.append(f"Speed Tie x{speed_ties}")

    return {
        "details": details,
        "lines_zh": lines_zh,
        "lines_en": lines_en,
        "summary_zh": " · ".join(summary_zh),
        "summary_en": " | ".join(summary_en),
        "counts": {
            "damage_rolls": len(dmg_rolls),
            "crit": crit_hits,
            "crit_checks": crit_checks,
            "miss": acc_misses,
            "acc_pass": acc_hits,
            "cant": status_fails,
            "secondary": sec_procs,
            "secondary_checks": sec_checks,
            "protect_fail": prot_fails,
            "speed_ties": speed_ties,
        },
    }


def extract_turn_execution_and_rng(
    battle: DoubleBattle,
    start_replay_idx: int,
    engine_rng_events: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Parse exact Showdown protocol lines emitted since ``start_replay_idx``.

    Extracts:
    - Exact chronological action order (revealing real Speed/Priority resolution).
    - Exact P1 & P2 executed moves, switches, Tera triggers, and inferred strategies.
    - Exact actual RNG outcomes: Crits (random vs guaranteed), Misses, sub-100% Accuracy
      checks passed, Flinch, Full Paralysis, Sleep/Freeze turns, Consecutive Protect fails,
      Secondary Status/Stat-drop procs, Observed HP% damage rolls, Focus Sash / Berry procs.
    """
    my_role = (getattr(battle, "player_role", None) or "p1").lower()
    raw_lines: list[list[str]] = list(getattr(battle, "_replay_data", []) or [])
    slice_lines = raw_lines[max(0, start_replay_idx) :]

    # Resolve nickname/ident -> canonical species using battle roster
    name_lookup: dict[str, str] = {}
    for mon in list(battle.team.values()) + list(battle.opponent_team.values()):
        name_lookup[mon.species.lower()] = mon.species
        if mon.name:
            name_lookup[mon.name.lower()] = mon.species
        if mon.base_species:
            name_lookup[mon.base_species.lower()] = mon.species

    def _sp_name(raw_name: str, lang: str) -> str:
        canon = name_lookup.get(raw_name.lower(), raw_name)
        return tr_species(canon, lang)

    action_order_zh: list[str] = []
    action_order_en: list[str] = []
    rng_events_zh: list[str] = []
    rng_events_en: list[str] = []

    p1_slot_acts_zh: dict[str, list[str]] = {"a": [], "b": []}
    p1_slot_acts_en: dict[str, list[str]] = {"a": [], "b": []}
    p2_slot_acts_zh: dict[str, list[str]] = {"a": [], "b": []}
    p2_slot_acts_en: dict[str, list[str]] = {"a": [], "b": []}

    p1_move_ids: list[str] = []
    p2_move_ids: list[str] = []
    p1_tera = False
    p2_tera = False
    p1_mega = False
    p2_mega = False
    p1_sw = 0
    p2_sw = 0

    last_move_ctx: Optional[dict[str, Any]] = None
    last_hp_by_ident: dict[str, int] = {}

    crit_cnt = 0
    miss_cnt = 0
    acc_pass_cnt = 0
    cant_cnt = 0
    sec_proc_cnt = 0
    prot_fail_cnt = 0
    step_num = 0

    for parts in slice_lines:
        if len(parts) < 2:
            continue
        cmd = parts[1]

        if cmd in {"switch", "drag"} and len(parts) >= 5:
            is_own, slot, raw_nm = _parse_ident(parts[2], my_role)
            sp_details = parts[3].split(",")[0].strip()
            name_lookup[raw_nm.lower()] = sp_details
            hp_pct = _parse_hp_pct(parts[4])
            if hp_pct is not None:
                last_hp_by_ident[parts[2].strip()] = hp_pct
            sp_zh = _sp_name(sp_details, "zh")
            sp_en = _sp_name(sp_details, "en")
            step_num += 1
            verb_zh = "换上" if cmd == "switch" else "被强制拖出"
            verb_en = "switched in" if cmd == "switch" else "dragged in"
            action_order_zh.append(f"{step_num}. {_side_label(is_own, 'zh')}{_slot_prefix(slot, 'zh')} {verb_zh} {sp_zh}")
            action_order_en.append(f"{step_num}. {_side_label(is_own, 'en')} {_slot_prefix(slot, 'en')} {verb_en} {sp_en}")
            if slot in ("a", "b"):
                if is_own:
                    p1_sw += 1
                    p1_slot_acts_zh[slot].append(f"换入 {sp_zh}")
                    p1_slot_acts_en[slot].append(f"Switch -> {sp_en}")
                else:
                    p2_sw += 1
                    p2_slot_acts_zh[slot].append(f"换入 {sp_zh}")
                    p2_slot_acts_en[slot].append(f"Switch -> {sp_en}")
            last_move_ctx = None

        elif cmd == "-mega" and len(parts) >= 4:
            is_own, slot, raw_nm = _parse_ident(parts[2], my_role)
            base_sp = parts[3].strip()
            stone_raw = parts[4].strip() if len(parts) >= 5 else ""
            sp_zh = _sp_name(base_sp, "zh")
            sp_en = _sp_name(base_sp, "en")
            st_zh = tr_item(stone_raw, "zh") if stone_raw else "超级石"
            st_en = tr_item(stone_raw, "en") if stone_raw else "Mega Stone"
            if is_own:
                p1_mega = True
                if slot in ("a", "b"):
                    p1_slot_acts_zh[slot].append(f"🧬超级进化[{st_zh}]")
                    p1_slot_acts_en[slot].append(f"🧬Mega[{st_en}]")
            else:
                p2_mega = True
                if slot in ("a", "b"):
                    p2_slot_acts_zh[slot].append(f"🧬超级进化[{st_zh}]")
                    p2_slot_acts_en[slot].append(f"🧬Mega[{st_en}]")
            action_order_zh.append(f"   🧬 {_side_label(is_own, 'zh')} {sp_zh} 触发超级进化 ({st_zh})")
            action_order_en.append(f"   🧬 {_side_label(is_own, 'en')} {sp_en} Mega Evolved ({st_en})")

        elif cmd == "-terastallize" and len(parts) >= 4:
            is_own, slot, raw_nm = _parse_ident(parts[2], my_role)
            sp_zh = _sp_name(raw_nm, "zh")
            sp_en = _sp_name(raw_nm, "en")
            t_zh = tr_type(parts[3], "zh")
            t_en = tr_type(parts[3], "en")
            if is_own:
                p1_tera = True
                if slot in ("a", "b"):
                    p1_slot_acts_zh[slot].append(f"✦太晶[{t_zh}]")
                    p1_slot_acts_en[slot].append(f"✦Tera[{t_en}]")
            else:
                p2_tera = True
                if slot in ("a", "b"):
                    p2_slot_acts_zh[slot].append(f"✦太晶[{t_zh}]")
                    p2_slot_acts_en[slot].append(f"✦Tera[{t_en}]")
            action_order_zh.append(f"   ✦ {_side_label(is_own, 'zh')} {sp_zh} 触发太晶化 ({t_zh})")
            action_order_en.append(f"   ✦ {_side_label(is_own, 'en')} {sp_en} Terastallized ({t_en})")

        elif cmd == "move" and len(parts) >= 4:
            is_own, slot, raw_nm = _parse_ident(parts[2], my_role)
            raw_mv = parts[3]
            mid = to_english_id("moves", raw_mv)
            mv_zh = tr_move(mid, "zh")
            mv_en = tr_move(mid, "en")
            sp_zh = _sp_name(raw_nm, "zh")
            sp_en = _sp_name(raw_nm, "en")

            tgt_raw = parts[4] if len(parts) >= 5 and not parts[4].startswith("[") else ""
            tgt_zh, tgt_en = "", ""
            if tgt_raw:
                t_own, _, t_nm = _parse_ident(tgt_raw, my_role)
                if t_nm:
                    tgt_zh = f" → {_side_label(t_own, 'zh')}{_sp_name(t_nm, 'zh')}"
                    tgt_en = f" -> {_side_label(t_own, 'en')} {_sp_name(t_nm, 'en')}"

            flags = parts[4:]
            is_miss_inline = "[miss]" in flags
            is_spread = any(f.startswith("[spread]") for f in flags)
            mv_info = _GEN9_MOVES.get(mid, {})
            acc_raw = mv_info.get("accuracy", 100)
            acc_val = 1.0 if acc_raw is True else normalize_accuracy(float(acc_raw or 100))

            step_num += 1
            spread_zh = " [范围]" if is_spread else ""
            spread_en = " [Spread]" if is_spread else ""
            miss_zh = " [未命中!]" if is_miss_inline else ""
            miss_en = " [MISS!]" if is_miss_inline else ""
            action_order_zh.append(f"{step_num}. {_side_label(is_own, 'zh')} {sp_zh}: {mv_zh}{tgt_zh}{spread_zh}{miss_zh}")
            action_order_en.append(f"{step_num}. {_side_label(is_own, 'en')} {sp_en}: {mv_en}{tgt_en}{spread_en}{miss_en}")

            if slot in ("a", "b"):
                if is_own:
                    p1_move_ids.append(mid)
                    p1_slot_acts_zh[slot].append(f"{sp_zh}: {mv_zh}{tgt_zh}")
                    p1_slot_acts_en[slot].append(f"{sp_en}: {mv_en}{tgt_en}")
                else:
                    p2_move_ids.append(mid)
                    p2_slot_acts_zh[slot].append(f"{sp_zh}: {mv_zh}{tgt_zh}")
                    p2_slot_acts_en[slot].append(f"{sp_en}: {mv_en}{tgt_en}")

            last_move_ctx = {
                "is_own": is_own,
                "sp_zh": sp_zh,
                "sp_en": sp_en,
                "mid": mid,
                "mv_zh": mv_zh,
                "mv_en": mv_en,
                "acc": acc_val,
                "category": str(mv_info.get("category", "")),
                "had_miss": is_miss_inline,
                "recorded_acc_pass": False,
            }
            if is_miss_inline:
                miss_cnt += 1
                rng_events_zh.append(
                    f"🎲 未命中 (Miss): {_side_label(is_own, 'zh')} {sp_zh} 的「{mv_zh}」落空 (命中率 {int(round(acc_val*100))}%)"
                )
                rng_events_en.append(
                    f"RNG Miss: {_side_label(is_own, 'en')} {sp_en}'s {mv_en} missed ({int(round(acc_val*100))}% acc)"
                )

        elif cmd == "-miss" and len(parts) >= 3:
            is_own, _, raw_nm = _parse_ident(parts[2], my_role)
            sp_zh = _sp_name(raw_nm, "zh")
            sp_en = _sp_name(raw_nm, "en")
            t_zh = _sp_name(_parse_ident(parts[3], my_role)[2], "zh") if len(parts) >= 4 else ""
            t_en = _sp_name(_parse_ident(parts[3], my_role)[2], "en") if len(parts) >= 4 else ""
            mv_zh = last_move_ctx["mv_zh"] if last_move_ctx else "招式"
            mv_en = last_move_ctx["mv_en"] if last_move_ctx else "Move"
            acc_pct = int(round((last_move_ctx["acc"] if last_move_ctx else 0.85) * 100))
            if not (last_move_ctx and last_move_ctx.get("had_miss")):
                miss_cnt += 1
                rng_events_zh.append(
                    f"🎲 未命中 (Miss): {_side_label(is_own, 'zh')} {sp_zh} 的「{mv_zh}」未击中 {t_zh} (命中率 {acc_pct}%)"
                )
                rng_events_en.append(
                    f"RNG Miss: {_side_label(is_own, 'en')} {sp_en}'s {mv_en} missed {t_en} ({acc_pct}% acc)"
                )
            if last_move_ctx:
                last_move_ctx["had_miss"] = True

        elif cmd == "-crit" and len(parts) >= 3:
            t_own, _, t_nm = _parse_ident(parts[2], my_role)
            t_zh = _sp_name(t_nm, "zh")
            t_en = _sp_name(t_nm, "en")
            mid = last_move_ctx["mid"] if last_move_ctx else ""
            mv_zh = last_move_ctx["mv_zh"] if last_move_ctx else "攻击"
            mv_en = last_move_ctx["mv_en"] if last_move_ctx else "Attack"
            atk_lbl_zh = f"{_side_label(last_move_ctx['is_own'], 'zh')} {last_move_ctx['sp_zh']}" if last_move_ctx else ""
            atk_lbl_en = f"{_side_label(last_move_ctx['is_own'], 'en')} {last_move_ctx['sp_en']}" if last_move_ctx else ""
            if mid in GUARANTEED_CRIT_MOVES:
                rng_events_zh.append(f"⚡ 必定要害: {atk_lbl_zh}「{mv_zh}」→ {t_zh} (机制必爆 1.5×)")
                rng_events_en.append(f"Guaranteed Crit: {atk_lbl_en} {mv_en} -> {t_en} (1.5x)")
            else:
                crit_cnt += 1
                rng_events_zh.append(
                    f"🎲 随机暴击触发 (1/24): {atk_lbl_zh}「{mv_zh}」击中 {t_zh} 要害! (1.5× 伤害，无视双墙/防御增益)"
                )
                rng_events_en.append(
                    f"RNG Crit (1/24): {atk_lbl_en} {mv_en} landed a critical hit on {t_en}! (1.5x, ignores screens)"
                )

        elif cmd == "-damage" and len(parts) >= 4:
            ident_k = parts[2].strip()
            t_own, _, t_nm = _parse_ident(parts[2], my_role)
            t_zh = _sp_name(t_nm, "zh")
            t_en = _sp_name(t_nm, "en")
            new_hp = _parse_hp_pct(parts[3])
            old_hp = last_hp_by_ident.get(ident_k)
            if new_hp is not None:
                last_hp_by_ident[ident_k] = new_hp
            from_tag = next((p for p in parts[4:] if p.startswith("[from]")), "")
            if last_move_ctx and not from_tag:
                if last_move_ctx["acc"] < 0.995 and not last_move_ctx["recorded_acc_pass"]:
                    last_move_ctx["recorded_acc_pass"] = True
                    acc_pass_cnt += 1
                    rng_events_zh.append(
                        f"🎯 命中判定通过: {last_move_ctx['sp_zh']}「{last_move_ctx['mv_zh']}」({int(round(last_move_ctx['acc']*100))}%命中) 成功命中"
                    )
                    rng_events_en.append(
                        f"Accuracy Roll Passed: {last_move_ctx['sp_en']} {last_move_ctx['mv_en']} ({int(round(last_move_ctx['acc']*100))}%) hit"
                    )
                if new_hp is not None:
                    delta_str = f"-{old_hp - new_hp}%" if (old_hp is not None and old_hp > new_hp) else f"余 {new_hp}%"
                    action_order_zh.append(f"   ↳ {_side_label(t_own, 'zh')} {t_zh} 受损 ({delta_str}, 当前 {new_hp}% HP)")
                    action_order_en.append(f"   ↳ {_side_label(t_own, 'en')} {t_en} took damage ({delta_str}, now {new_hp}% HP)")

        elif cmd == "-supereffective" and len(parts) >= 3:
            _, _, t_nm = _parse_ident(parts[2], my_role)
            if action_order_zh:
                action_order_zh[-1] += " [效果绝佳!]"
                action_order_en[-1] += " [Super Effective!]"

        elif cmd == "-resisted" and len(parts) >= 3:
            if action_order_zh:
                action_order_zh[-1] += " [效果不好]"
                action_order_en[-1] += " [Resisted]"

        elif cmd == "-immune" and len(parts) >= 3:
            t_own, _, t_nm = _parse_ident(parts[2], my_role)
            action_order_zh.append(f"   ↳ 对 {_side_label(t_own, 'zh')} {_sp_name(t_nm, 'zh')} 无效果 (免疫)")
            action_order_en.append(f"   ↳ {_side_label(t_own, 'en')} {_sp_name(t_nm, 'en')} is immune")

        elif cmd == "cant" and len(parts) >= 4:
            is_own, slot, raw_nm = _parse_ident(parts[2], my_role)
            sp_zh = _sp_name(raw_nm, "zh")
            sp_en = _sp_name(raw_nm, "en")
            reason = parts[3].lower()
            cant_cnt += 1
            step_num += 1
            r_map = {
                "flinch": ("畏缩停动", "flinched"),
                "par": ("麻痹停动 (25% RNG)", "fully paralyzed (25% RNG)"),
                "slp": ("沉睡无法行动", "fast asleep"),
                "frz": ("冰冻无法行动", "frozen solid"),
            }
            rz, re_txt = r_map.get(reason, (f"无法行动 ({reason})", f"couldn't move ({reason})"))
            action_order_zh.append(f"{step_num}. {_side_label(is_own, 'zh')} {sp_zh}: ⛔ {rz}")
            action_order_en.append(f"{step_num}. {_side_label(is_own, 'en')} {sp_en}: ⛔ {re_txt}")
            rng_events_zh.append(f"🎲 行动受阻 RNG: {_side_label(is_own, 'zh')} {sp_zh} {rz}")
            rng_events_en.append(f"RNG Immobilized: {_side_label(is_own, 'en')} {sp_en} {re_txt}")
            if slot in ("a", "b"):
                if is_own:
                    p1_slot_acts_zh[slot].append(f"{sp_zh}: ⛔{rz}")
                    p1_slot_acts_en[slot].append(f"{sp_en}: ⛔{re_txt}")
                else:
                    p2_slot_acts_zh[slot].append(f"{sp_zh}: ⛔{rz}")
                    p2_slot_acts_en[slot].append(f"{sp_en}: ⛔{re_txt}")

        elif cmd == "-status" and len(parts) >= 4:
            t_own, _, t_nm = _parse_ident(parts[2], my_role)
            st_zh = tr_status(parts[3], "zh")
            st_en = tr_status(parts[3], "en")
            t_zh = _sp_name(t_nm, "zh")
            t_en = _sp_name(t_nm, "en")
            if last_move_ctx and last_move_ctx.get("category") != "Status":
                sec_proc_cnt += 1
                rng_events_zh.append(
                    f"🎲 附加异常触发: {last_move_ctx['sp_zh']}「{last_move_ctx['mv_zh']}」令 {t_zh} 陷入【{st_zh}】"
                )
                rng_events_en.append(
                    f"RNG Status Proc: {last_move_ctx['sp_en']} {last_move_ctx['mv_en']} inflicted {st_en} on {t_en}"
                )
            else:
                action_order_zh.append(f"   ↳ {_side_label(t_own, 'zh')} {t_zh} 陷入【{st_zh}】状态")
                action_order_en.append(f"   ↳ {_side_label(t_own, 'en')} {t_en} afflicted with {st_en}")

        elif cmd == "-curestatus" and len(parts) >= 4:
            t_own, _, t_nm = _parse_ident(parts[2], my_role)
            st_code = parts[3].lower()
            if st_code in {"slp", "frz"}:
                t_zh = _sp_name(t_nm, "zh")
                t_en = _sp_name(t_nm, "en")
                label_zh = "苏醒" if st_code == "slp" else "解冻"
                label_en = "woke up" if st_code == "slp" else "thawed out"
                rng_events_zh.append(f"🎲 状态解除判定: {_side_label(t_own, 'zh')} {t_zh} {label_zh}!")
                rng_events_en.append(f"RNG Recovery: {_side_label(t_own, 'en')} {t_en} {label_en}!")

        elif cmd in {"-unboost", "-boost"} and len(parts) >= 5:
            if last_move_ctx and last_move_ctx["mid"] in _SECONDARY_RNG_MOVES:
                t_own, _, t_nm = _parse_ident(parts[2], my_role)
                t_zh = _sp_name(t_nm, "zh")
                t_en = _sp_name(t_nm, "en")
                stat_k = parts[3]
                amt = int(parts[4]) if parts[4].isdigit() else 1
                sign = "+" if cmd == "-boost" else "-"
                hint_zh, hint_en = _SECONDARY_RNG_MOVES[last_move_ctx["mid"]]
                sec_proc_cnt += 1
                rng_events_zh.append(
                    f"🎲 副效果触发 ({hint_zh}): {t_zh} {tr_stat(stat_k, 'zh')}{sign}{amt}"
                )
                rng_events_en.append(
                    f"RNG Secondary ({hint_en}): {t_en} {tr_stat(stat_k, 'en')}{sign}{amt}"
                )

        elif cmd == "-fail" and len(parts) >= 3:
            is_own, _, raw_nm = _parse_ident(parts[2], my_role)
            if last_move_ctx and last_move_ctx["mid"] in PROTECT_MOVES:
                prot_fail_cnt += 1
                rng_events_zh.append(
                    f"🎲 连续守住失败: {_side_label(is_own, 'zh')} {_sp_name(raw_nm, 'zh')} 连守 RNG 未通过"
                )
                rng_events_en.append(
                    f"RNG Protect Fail: {_side_label(is_own, 'en')} {_sp_name(raw_nm, 'en')} failed consecutive Protect"
                )

        elif cmd == "-activate" and len(parts) >= 4:
            if "protect" in parts[3].lower():
                t_own, _, t_nm = _parse_ident(parts[2], my_role)
                action_order_zh.append(f"   ↳ {_side_label(t_own, 'zh')} {_sp_name(t_nm, 'zh')} 成功守住攻击!")
                action_order_en.append(f"   ↳ {_side_label(t_own, 'en')} {_sp_name(t_nm, 'en')} Protected itself!")

        elif cmd == "-enditem" and len(parts) >= 4:
            t_own, _, t_nm = _parse_ident(parts[2], my_role)
            it_id = to_english_id("items", parts[3])
            if it_id == "focussash":
                action_order_zh.append(f"   ↳ {_side_label(t_own, 'zh')} {_sp_name(t_nm, 'zh')} 触发【气势披带】锁 1 HP!")
                action_order_en.append(f"   ↳ {_side_label(t_own, 'en')} {_sp_name(t_nm, 'en')} hung on with Focus Sash!")
            elif "berry" in it_id:
                action_order_zh.append(f"   ↳ {_side_label(t_own, 'zh')} {_sp_name(t_nm, 'zh')} 食用【{tr_item(it_id, 'zh')}】")
                action_order_en.append(f"   ↳ {_side_label(t_own, 'en')} {_sp_name(t_nm, 'en')} consumed {tr_item(it_id, 'en')}")

        elif cmd == "-ability" and len(parts) >= 4:
            ab_id = to_english_id("abilities", parts[3])
            if ab_id in {"intimidate", "hadronengine", "orichalcumpulse", "drizzle", "drought", "grassysurge", "psychicsurge"}:
                t_own, _, t_nm = _parse_ident(parts[2], my_role)
                action_order_zh.append(
                    f"   ★ {_side_label(t_own, 'zh')} {_sp_name(t_nm, 'zh')} 特性发动【{tr_ability(ab_id, 'zh')}】"
                )
                action_order_en.append(
                    f"   ★ {_side_label(t_own, 'en')} {_sp_name(t_nm, 'en')} Ability [{tr_ability(ab_id, 'en')}]"
                )

        elif cmd == "faint" and len(parts) >= 3:
            t_own, _, t_nm = _parse_ident(parts[2], my_role)
            action_order_zh.append(f"   💀 {_side_label(t_own, 'zh')} {_sp_name(t_nm, 'zh')} 濒死倒下!")
            action_order_en.append(f"   💀 {_side_label(t_own, 'en')} {_sp_name(t_nm, 'en')} fainted!")

    # Merge exact engine PRNG telemetry (when available from ShowdownSimBridge) with protocol trace
    rng_details: list[dict[str, Any]] = []
    if engine_rng_events:
        eng = _format_engine_rng_events(engine_rng_events, my_role)
        rng_details = eng["details"]
        if eng["lines_zh"]:
            rng_events_zh = eng["lines_zh"]
            rng_events_en = eng["lines_en"]
        if eng["summary_zh"]:
            rng_summary_zh = "🎲 " + eng["summary_zh"]
            rng_summary_en = "RNG: " + eng["summary_en"]
        else:
            rng_summary_zh = "本回合无随机检定触发（纯换人 / 必中变化招式结算）"
            rng_summary_en = "No stochastic RNG rolls triggered this turn (switches / deterministic status moves)"
        rng_counts = eng["counts"]
    else:
        # Fallback for external PlayShowdown rooms (protocol-only extraction)
        summary_parts_zh: list[str] = []
        summary_parts_en: list[str] = []
        if crit_cnt:
            summary_parts_zh.append(f"随机暴击×{crit_cnt}")
            summary_parts_en.append(f"Random Crit x{crit_cnt}")
        if miss_cnt:
            summary_parts_zh.append(f"招式未命中×{miss_cnt}")
            summary_parts_en.append(f"Miss x{miss_cnt}")
        if acc_pass_cnt:
            summary_parts_zh.append(f"非必中命中通过×{acc_pass_cnt}")
            summary_parts_en.append(f"Sub-100% Acc Hit x{acc_pass_cnt}")
        if cant_cnt:
            summary_parts_zh.append(f"畏缩/麻痹/异常停动×{cant_cnt}")
            summary_parts_en.append(f"Flinch/Para/Status Skip x{cant_cnt}")
        if sec_proc_cnt:
            summary_parts_zh.append(f"副效果触发×{sec_proc_cnt}")
            summary_parts_en.append(f"Secondary Proc x{sec_proc_cnt}")
        if prot_fail_cnt:
            summary_parts_zh.append(f"连守失败×{prot_fail_cnt}")
            summary_parts_en.append(f"Protect Fail x{prot_fail_cnt}")

        if summary_parts_zh:
            rng_summary_zh = "🎲 " + " · ".join(summary_parts_zh)
            rng_summary_en = "RNG: " + " | ".join(summary_parts_en)
        else:
            rng_summary_zh = "常规乱数结算（全招式命中，无随机暴击/停动触发；16段伤害乱数正常结算）"
            rng_summary_en = "Normal RNG resolution (all moves hit, no random crit/immobilize; standard 16-roll damage)"
        rng_counts = {
            "crit": crit_cnt,
            "miss": miss_cnt,
            "acc_pass": acc_pass_cnt,
            "cant": cant_cnt,
            "secondary": sec_proc_cnt,
            "protect_fail": prot_fail_cnt,
        }

    # Assemble opponent slot summaries from real protocol
    p2_s0_zh = " + ".join(p2_slot_acts_zh["a"])
    p2_s1_zh = " + ".join(p2_slot_acts_zh["b"])
    p2_s0_en = " + ".join(p2_slot_acts_en["a"])
    p2_s1_en = " + ".join(p2_slot_acts_en["b"])
    opp_act_zh = " | ".join([x for x in (p2_s0_zh, p2_s1_zh) if x])
    opp_act_en = " | ".join([x for x in (p2_s0_en, p2_s1_en) if x])

    my_strat_zh, my_strat_en = _infer_strategy_from_move_ids(
        p1_move_ids, has_tera=p1_tera, has_mega=p1_mega, switch_cnt=p1_sw
    )
    opp_strat_zh, opp_strat_en = _infer_strategy_from_move_ids(
        p2_move_ids, has_tera=p2_tera, has_mega=p2_mega, switch_cnt=p2_sw
    )

    return {
        "action_order_zh": action_order_zh[:120],
        "action_order_en": action_order_en[:120],
        "rng_events_zh": rng_events_zh[:100],
        "rng_events_en": rng_events_en[:100],
        "rng_details": rng_details[:100],
        "rng_summary_zh": rng_summary_zh,
        "rng_summary_en": rng_summary_en,
        "opp_slot0_zh": f"左位: {p2_s0_zh}" if p2_s0_zh else "",
        "opp_slot1_zh": f"右位: {p2_s1_zh}" if p2_s1_zh else "",
        "opp_slot0_en": f"Left: {p2_s0_en}" if p2_s0_en else "",
        "opp_slot1_en": f"Right: {p2_s1_en}" if p2_s1_en else "",
        "opp_action_zh": opp_act_zh,
        "opp_action_en": opp_act_en,
        "opp_strategy_zh": opp_strat_zh,
        "opp_strategy_en": opp_strat_en,
        "my_strategy_zh": my_strat_zh,
        "my_strategy_en": my_strat_en,
        "rng_counts": rng_counts,
    }


def build_reasoning_trace(
    battle: DoubleBattle,
    *,
    belief: Optional[BattleBeliefSnapshot],
    value_mean: float,
    value_std: float,
    value_cvar: float,
    win_prob: float,
    risk_regime: str,
    joint_entropy: float,
    candidates: list[CandidateDecision],
    opp_responses: list[OpponentResponseCandidate],
    game_theory: Optional[dict[str, Any]],
    audit: Optional[DecisionAudit],
) -> dict[str, list[str]]:
    """Build transparent 4-stage bilingual reasoning, speed-line analysis, and pre-turn RNG forecast."""
    speed_zh: list[str] = []
    speed_en: list[str] = []
    rng_fc_zh: list[str] = []
    rng_fc_en: list[str] = []
    steps_zh: list[str] = []
    steps_en: list[str] = []

    tr_active = Field.TRICK_ROOM in battle.fields
    if not battle.teampreview:
        # 1. Speed order & hidden-EV P(outspeed) breakdown
        my_act = [m for m in battle.active_pokemon if m is not None and not m.fainted]
        opp_act = [m for m in battle.opponent_active_pokemon if m is not None and not m.fainted]
        for mm in my_act:
            m_lo, m_nom, m_hi = get_speed_ev_bounds(mm, battle, is_own=True)
            m_zh, m_en = tr_species(mm.species, "zh"), tr_species(mm.species, "en")
            for om in opp_act:
                o_lo, _, o_hi = get_speed_ev_bounds(om, battle, is_own=False)
                o_zh, o_en = tr_species(om.species, "zh"), tr_species(om.species, "en")
                if tr_active:
                    if m_nom < o_lo:
                        p_first = 1.0
                    elif m_nom > o_hi:
                        p_first = 0.0
                    else:
                        p_first = float((o_hi - m_nom) / max(1.0, o_hi - o_lo))
                else:
                    if m_nom > o_hi:
                        p_first = 1.0
                    elif m_nom < o_lo:
                        p_first = 0.0
                    else:
                        p_first = float((m_nom - o_lo) / max(1.0, o_hi - o_lo))
                tr_tag_zh = "[空间下低速先手]" if tr_active else ""
                tr_tag_en = "[TR]" if tr_active else ""
                speed_zh.append(
                    f"{m_zh}({int(round(m_nom))}) vs 敌{o_zh}({int(round(o_lo))}~{int(round(o_hi))}) {tr_tag_zh}: 先手率 {int(round(p_first*100))}%"
                )
                speed_en.append(
                    f"{m_en}({int(round(m_nom))}) vs {o_en}({int(round(o_lo))}~{int(round(o_hi))}) {tr_tag_en}: P(first)={int(round(p_first*100))}%"
                )

        # 2. Pre-turn RNG risk factors on the active board
        for side_zh, side_en, mons in (("己方", "P1", my_act), ("敌方", "P2", opp_act)):
            for m in mons:
                sp_zh, sp_en = tr_species(m.species, "zh"), tr_species(m.species, "en")
                if m.status == Status.PAR:
                    rng_fc_zh.append(f"⚠️ {side_zh}{sp_zh} 处于麻痹状态：速度减半且每回合 25% 停动")
                    rng_fc_en.append(f"{side_en} {sp_en} is Paralyzed: 0.5x Speed & 25% full-para risk")
                elif m.status in {Status.SLP, Status.FRZ}:
                    st_zh = tr_status(m.status.name, "zh")
                    rng_fc_zh.append(f"⚠️ {side_zh}{sp_zh} 处于{st_zh}状态：存在随机回合无法行动/解控波动")
                    rng_fc_en.append(f"{side_en} {sp_en} is {m.status.name}: stochastic wake/thaw uncertainty")
                if getattr(m, "protect_counter", 0) >= 1:
                    p_suc = get_protect_success_prob(m.protect_counter)
                    rng_fc_zh.append(
                        f"🛡️ {side_zh}{sp_zh} 已连续守住 {m.protect_counter} 次：再次守住成功率仅 {int(round(p_suc*100))}%"
                    )
                    rng_fc_en.append(
                        f"{side_en} {sp_en} Protect streak={m.protect_counter}: next Protect only {int(round(p_suc*100))}%"
                    )
                if getattr(m, "first_turn", False) and any(mv.id == "fakeout" for mv in m.moves.values()):
                    rng_fc_zh.append(f"✋ {side_zh}{sp_zh} 刚出场：存在击掌奇袭 100% 畏缩先手压制")
                    rng_fc_en.append(f"{side_en} {sp_en} First Turn: Fake Out (+3 priority flinch threat)")
                for mv in list(m.moves.values())[:4]:
                    acc = normalize_accuracy(mv.accuracy)
                    if acc < 0.995:
                        rng_fc_zh.append(
                            f"🎯 {side_zh}{sp_zh}「{tr_move(mv.id, 'zh')}」命中率 {int(round(acc*100))}%（存在 {int(round((1-acc)*100))}% 未命中风险）"
                        )
                        rng_fc_en.append(
                            f"{side_en} {sp_en} {tr_move(mv.id, 'en')}: {int(round(acc*100))}% accuracy ({int(round((1-acc)*100))}% miss risk)"
                        )
                    elif mv.id in FLINCH_SECONDARY_PROBS and mv.id != "fakeout":
                        fp = int(round(FLINCH_SECONDARY_PROBS[mv.id] * 100))
                        rng_fc_zh.append(f"🎲 {side_zh}{sp_zh}「{tr_move(mv.id, 'zh')}」附带 {fp}% 畏缩随机概率")
                        rng_fc_en.append(f"{side_en} {sp_en} {tr_move(mv.id, 'en')}: {fp}% flinch secondary")

    # Deduplicate & cap pre-turn RNG forecast
    rng_fc_zh = list(dict.fromkeys(rng_fc_zh))[:6]
    rng_fc_en = list(dict.fromkeys(rng_fc_en))[:6]

    # Step 1: Board Valuation & Belief State
    regime_zh = {"Protect Lead": "优势求稳(重CVaR)", "Comeback": "劣势搏杀(重P90)", "Balanced": "均势平衡"}.get(risk_regime, risk_regime)
    obs_mode_zh = "OTS 公开表" if (belief is None or belief.is_ots_mode) else f"CTS 闭表(信息完整度 {int(round(belief.avg_opp_info_completeness*100))}%)"
    obs_mode_en = "OTS" if (belief is None or belief.is_ots_mode) else f"CTS ({int(round(belief.avg_opp_info_completeness*100))}% info)"
    unrev_parts_zh, unrev_parts_en = [], []
    if belief is not None:
        for om in belief.opp_roster[:6]:
            key = (om.base_species or om.species).lower()
            ob = belief.opp_beliefs.get(key)
            if ob and not ob.revealed and not ob.eliminated:
                unrev_parts_zh.append(f"{tr_species(om.species, 'zh')}:{int(round(ob.brought_prob*100))}%")
                unrev_parts_en.append(f"{tr_species(om.species, 'en')}:{int(round(ob.brought_prob*100))}%")
    belief_tail_zh = f"；对手未现后排概率 [{', '.join(unrev_parts_zh[:3])}]" if unrev_parts_zh else "；对手登场阵容已基本明牌"
    belief_tail_en = f"; hidden opp backline [{', '.join(unrev_parts_en[:3])}]" if unrev_parts_en else "; opponent lineup mostly revealed"

    steps_zh.append(
        f"① 局面估值与信息信念：分位数 Critic 估值 V={value_mean:+.2f} (胜率 {win_prob*100:.1f}%，波动 σ_V={value_std:.2f}，下尾 CVaR20={value_cvar:+.2f})，启用【{regime_zh}】风险模式；信息规则为 {obs_mode_zh}{belief_tail_zh}。"
    )
    steps_en.append(
        f"1. State & Belief: Distributional Critic V={value_mean:+.2f} (Win {win_prob*100:.1f}%, σ_V={value_std:.2f}, CVaR20={value_cvar:+.2f}), Risk Regime={risk_regime}, Mode={obs_mode_en}{belief_tail_en}."
    )

    # Step 2: Speed Order & Stochastic Monte Carlo RNG Decomposition
    top_c = candidates[0] if candidates else None
    best_ev = max(candidates, key=lambda c: c.adaptive_risk_score) if candidates else None
    spd_snip_zh = "；".join(speed_zh[:2]) if speed_zh else ("选出阶段无速度对位" if battle.teampreview else "常规速度序")
    spd_snip_en = "; ".join(speed_en[:2]) if speed_en else ("Team Preview phase" if battle.teampreview else "Standard speed order")
    if best_ev is not None:
        steps_zh.append(
            f"② 速度线与蒙特卡洛随机剖析：{spd_snip_zh}。经 32 次 16段伤害乱数/命中/暴击/畏缩模拟，风险最优候选「{best_ev.short_label_zh or best_ev.short_label}」期望 EV={best_ev.expected_outcome_score:+.2f}、命中可靠度 {best_ev.hit_reliability*100:.0f}%、波动 σ={best_ev.volatility:.2f}、下尾 CVaR={best_ev.cvar_20_score:+.2f}。"
        )
        steps_en.append(
            f"2. Speed & Monte Carlo RNG: {spd_snip_en}. Across 32 stochastic rollouts (16-roll dmg/acc/crit/flinch), risk-optimal '{best_ev.short_label_en or best_ev.short_label}' yields EV={best_ev.expected_outcome_score:+.2f}, Hit={best_ev.hit_reliability*100:.0f}%, σ={best_ev.volatility:.2f}, CVaR={best_ev.cvar_20_score:+.2f}."
        )

    # Step 3: Game-Theoretic IESDS Pruning + Zero-Sum Nash Max-Min + Lookahead PV
    if game_theory:
        elim_r = game_theory.get("eliminated_rows", [])
        elim_c = game_theory.get("eliminated_cols", [])
        gv = float(game_theory.get("game_value", 0.0))
        depth = int(game_theory.get("lookahead_depth", 1))
        rp = game_theory.get("row_nash_probs", [])
        cp = game_theory.get("col_nash_probs", [])
        top_nash_zh = []
        top_nash_en = []
        for idx, p in enumerate(rp):
            if p >= 0.08 and idx < len(candidates):
                top_nash_zh.append(f"#{idx+1}「{candidates[idx].short_label_zh or candidates[idx].short_label}」({int(round(p*100))}%)")
                top_nash_en.append(f"#{idx+1} '{candidates[idx].short_label_en or candidates[idx].short_label}' ({int(round(p*100))}%)")
        opp_nash_zh = []
        opp_nash_en = []
        for idx, q in enumerate(cp):
            if q >= 0.10 and idx < len(opp_responses):
                opp_nash_zh.append(f"「{opp_responses[idx].short_label_zh or opp_responses[idx].short_label}」({int(round(q*100))}%)")
                opp_nash_en.append(f"'{opp_responses[idx].short_label_en or opp_responses[idx].short_label}' ({int(round(q*100))}%)")
        steps_zh.append(
            f"③ 博弈论 IESDS 剪枝与 {depth} 步 Max-Min 推演：剔除我方 {len(elim_r)} 项、对手 {len(elim_c)} 项严格劣势策略；零和纳什均衡值 v*={gv:+.2f}；我方均衡配置 {' + '.join(top_nash_zh[:2]) or '主选'}，防范对手理性最优反制 {' / '.join(opp_nash_zh[:2]) or '常规反击'}。"
        )
        steps_en.append(
            f"3. Game Theory (IESDS + {depth}-Ply Max-Min): Pruned {len(elim_r)} own / {len(elim_c)} opp strictly dominated lines; Nash value v*={gv:+.2f}; optimal mix {' + '.join(top_nash_en[:2]) or 'Top line'} vs rational opp {' / '.join(opp_nash_en[:2]) or 'best response'}."
        )

    # Step 4: Final Synthesis
    chosen = next((c for c in candidates if c.is_chosen), top_c)
    if chosen and audit:
        c_zh = chosen.short_label_zh or chosen.short_label
        c_en = chosen.short_label_en or chosen.short_label
        steps_zh.append(
            f"④ 综合决策结论：采用「{c_zh}」(RL概率 {chosen.policy_prob*100:.1f}%，策略熵 H={joint_entropy:.2f})，评级【{audit.tag}】，遗憾值 Regret={audit.regret_vs_best_ev:.2f}，风险等级 {audit.risk_level}。"
        )
        steps_en.append(
            f"4. Final Synthesis: Selected '{c_en}' (RL P={chosen.policy_prob*100:.1f}%, Entropy H={joint_entropy:.2f}), Verdict={audit.tag}, Regret={audit.regret_vs_best_ev:.2f}, Risk={audit.risk_level}."
        )

    return {
        "speed_analysis_zh": speed_zh[:6],
        "speed_analysis_en": speed_en[:6],
        "rng_forecast_zh": rng_fc_zh,
        "rng_forecast_en": rng_fc_en,
        "reasoning_steps_zh": steps_zh,
        "reasoning_steps_en": steps_en,
    }
