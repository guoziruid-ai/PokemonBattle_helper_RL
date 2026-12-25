# VGC 双打决策分析数据结构与可视化报告方案

> **目标**：在一场 Gen 9 VGC 双打对局结束后，输出结构化追踪数据（`battle_trace.json`）以及面向人类学习与模型决策审计的**多页 PDF 复盘手册**与**高清 PNG 图卡**，清晰呈现每一步的**局面状态、Top-K 候选决策、对手博弈响应下的多种可能结果、实际发生结果与合理性诊断**。

---

## 1. 核心设计原则：如何让人类真正评价 AI 决策的“合理性”？

仅展示“第 $t$ 回合 AI 选了招式 X”无法判断该决策是神来之笔、稳健选择还是严重失误。本方案在每个决策点同步记录并呈现四个维度：

1. **全局估值轨迹与转折点定位（Macro Diagnostics）**
   - 追踪全场的模型状态估值 $V(s_t)$、校准胜率 $P_{\text{win}}(s_t) = \sigma(V(s_t))$ 与双方血量/存活数差。
   - 自动高亮 **关键转折点（Turning Points）**（$|\Delta P_{\text{win}}|$ 显著跳变的回合），帮助复盘者第一时间定位胜负手。
2. **选出决策拆解（Team Preview Audit）**
   - 展示双方 6v6 完整阵容、己方最终选出的 `[首发2 + 后排2]` 与对手已暴露阵容。
   - 展示策略网络对 6选4 两阶段（首发对、后排对）给出的 Top-K 概率分布及状态估值对比。
3. **候选决策 × 对手响应的“可能结果”矩阵（Counterfactual Outcome Matrix）**
   - 宝可梦双打是**同时行动的非完全信息随机博弈**。同一决策的结果高度依赖对手的应对（守住、联防换人、击掌奇袭、集火、开顺风/空间）以及命中率/伤害浮动。
   - 对我方 Top-$K$ 候选动作 $A_1 \dots A_K$ 与对手 Top-$M$ 高概率战术响应 $B_1 \dots B_M$，运行 **Gen 9 VGC 伤害与速度线推演器（Counterfactual Projector）**，计算每个 $(A_i, B_j)$ 组合下的：
     - 期望血量净变化（Expected HP Swing）与击倒数（KO Count）
     - 命中可靠性（Hit Reliability，含 80%/85% 技能失手分支）
     - 最坏情况收益（Minimax / Worst-Case，暴露“赌命/怕守住”的贪心决策）
     - 期望收益（EV）与**决策遗憾值（Regret = $\max_a \text{EV}(a) - \text{EV}(a_{\text{chosen}})$）**
4. **实际结果对照与合理性评级（Skill vs. Luck Audit）**
   - 对比“决策前预期”与“回合实际发生事件（扣血、倒下、太晶、控速变化、实际 $\Delta V$）”。
   - 结合 `Regret`、`Policy Entropy`、`Hit Reliability` 与 `Worst-Case` 给出可读审计标签：
     - `Optimal（最优稳健）` / `Good（合理）` / `Creative（高阶协同）` / `Risky（高波动博弈）` / `Suboptimal（次优）` / `Blunder（疑似失误）`

---

## 2. 标准化数据结构（`BattleAnalysisDocument` JSON Schema）

所有数据定义于 `src/vgc_rl/analysis/schema.py`，原生支持 JSON 持久化与跨语言复用：

```text
BattleAnalysisDocument
├── schema_version: "1.0"
├── battle_id, battle_format, timestamp
├── p1_meta / p2_meta: PlayerSummary
│   └── name, agent_type, checkpoint, team_id, team_name, roster[6]
├── result: BattleResultSummary
│   ├── winner, total_turns, final_alive_p1, final_alive_p2
│   ├── p1_brought[4], p2_revealed[...]
│   ├── rationality_score (0~100), avg_regret, avg_entropy
│   ├── tag_counts: {Optimal, Good, Risky, Suboptimal, Blunder, ...}
│   └── turning_points: list[TurningPoint]
└── decisions: list[DecisionRecord]
    ├── step_index, turn, phase ("teampreview_leads" | "teampreview_back" | "battle" | "force_switch")
    ├── board_before: BoardSnapshot
    │   ├── my_active[2], opp_active[2]  (PokemonSnapshot: species, hp%, status, boosts, tera, types, moves)
    │   ├── my_team[6], opp_team[6]
    │   └── weather, fields, my_side_conditions, opp_side_conditions, tera flags
    ├── value_before, win_prob_before, slot0_entropy, slot1_entropy, joint_entropy
    ├── chosen_action (a0, a1), chosen_description, chosen_prob
    ├── opp_responses_considered: list[OpponentResponseCandidate]
    ├── candidates: list[CandidateDecision]   # Top-K 候选动作
    │   ├── rank, action, description, is_chosen
    │   ├── policy_prob, slot0_prob, slot1_cond_prob, heuristic_score
    │   ├── expected_outcome_score, worst_case_score, best_case_score, hit_reliability
    │   └── outcomes_vs_opp: list[OutcomeBranch]
    │       └── opp_response_idx, opp_response_desc, opp_response_prob,
    │           branch_label, hit_prob, my_hp_delta, opp_hp_delta, my_kos, opp_kos,
    │           net_advantage, summary
    ├── actual_outcome: ActualTurnOutcome
    │   └── board_after, value_after, win_prob_after, value_delta,
    │       my_hp_delta_actual, opp_hp_delta_actual, events: list[str]
    └── audit: DecisionAudit
        └── tag, regret_vs_best_ev, risk_level, agreement_with_heuristic, rationale_notes: list[str]
```

---

## 3. 可视化文档版式方案（Multi-Page PDF + 高清 PNG）

渲染引擎位于 `src/vgc_rl/analysis/visualizer.py`（基于 `matplotlib` + `PdfPages`，自动加载 Windows 中文字体 `Microsoft YaHei / SimHei`，无需外部浏览器依赖）：

### 第 1 页：全局复盘总览仪表板（`page_01_overview.png`）
- **顶部战报横幅**：赛制、双方阵容名、胜负、总回合数、**综合决策合理性评分（0-100）**、平均遗憾值、关键转折点数量。
- **主图（上）**：**胜率评估曲线 $P_{\text{win}}(s_t)$ + 血量差双轴走势图**，在节点上用颜色标注 `Optimal / Risky / Blunder`、太晶化回合与转折点注释。
- **左下模块**：**决策质量统计柱状图 + 策略熵曲线**（直观看到模型在哪些回合犹豫不决或出现失误）。
- **右下模块**：**6v6 选出复盘与 Top-4 首发推荐对比**（清晰标记己方 `[首发]`/`[后排]`/`[未选]` 与对手出场情况）。

### 第 2 ~ N 页：逐回合决策与“可能结果”深度分析页（`turn_XX.png`）
每一页围绕单个关键回合（默认展示选出页 + 全部对战回合，或按 `--key-turns-only` 聚焦关键回合）划分为四个信息区：
1. **顶部 2v2 战场态势图（Board Diagram）**：
   - 左右对称展示双方活跃双位宝可梦、彩色 HP 血条、能力变化胶囊（如 `+1 Atk`）、异常状态、太晶标记、后排存活圆点，以及中央场地状态标签（如 `戏法空间`、`顺风`、`电场地`、`雨天`）。
2. **中左：Top-K 候选决策对比图（Candidate Comparison）**：
   - 展示模型给出的 Top-5 联合动作、策略概率条（高亮实际选择）、期望收益 `EV` 标记与最坏情况误差线（清晰呈现高风险赌博动作的下限）。
3. **中右：我方决策 × 对手响应“可能结果”热力图（Outcome Payoff Matrix）**：
   - 行 = 我方 Top-4 候选决策；列 = 对手 Top-3 可能响应（附响应概率）。
   - 单元格颜色映射净收益（红负 / 白平 / 绿正），单元格内直接标注血量净变化、击倒数与命中率（如 `+42% HP | 1 KO | 100%`）。
4. **底部：实际战况记录 & 合理性自动审计面板（Actual vs. Audit）**：
   - 左侧展示该回合 Showdown 实际发生的真实事件流与血量/估值变化 $\Delta V$；
   - 右侧展示自动审计徽章（`Optimal` / `Risky` / `Suboptimal` / `Blunder`）及中文诊断要点（解释遗憾值、对手守住/克制风险、与战术启发式的一致性等）。
