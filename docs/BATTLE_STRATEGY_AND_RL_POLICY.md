# Gen 9 VGC 双打强化学习对战策略介绍文档

> 适用范围：第九世代宝可梦官方 VGC 双打（6 选 4，`gen9vgc2025regi` / `gen9vgc2024regg`，兼容 OTS 公开配置表与 CTS 排位闭表）  
> 核心目标：在**高随机性（RNG）**与**部分信息不透明（Imperfect Information）**的双重约束下，完成从 **6 选 4 选出**到 **2v2 联合出招**的端到端智能决策，并支撑离线环境纳什均衡探索与人工复盘学习。

---

## 1. 问题本质：为什么 VGC 双打不是普通 MDP？

与围棋、国际象棋等完全信息确定性博弈不同，宝可梦 VGC 双打在数学上属于**随机不完全信息同时出手扩展式博弈（Stochastic Imperfect-Information Extensive-Form Game / POSG）**，同时具备四大难点：

1. **组合爆炸的双打动作空间**：每回合己方两个站位需同时决策（招式 × 目标 × 太晶化，或换人），加上两槽互斥约束（如不能双太晶、不能同换同一只后排），名义联合动作空间达 $107 \times 107 = 11{,}449$，选出阶段还有 $C_6^2 \times C_4^2 = 90$ 种首发+后排组合。
2. **高度耦合的随机机制（RNG）**：伤害 16 档乱数（85%–100%）、招式命中率、要害率（1/24、1/8、必中要害）、连续守住衰减（$1/3^k$）、畏缩/麻痹等追加效果、同速 50/50 拼速都会导致同一决策出现**多峰/断崖式结果分布**。
3. **多层信息不透明（Partial Observability）**：
   - 即使在官方 **OTS（公开队伍表）** 赛制中，对手**实际选出的 4 只（尤其是未登场的 2 只后排）**与**全部宝可梦的努力值（EV）/个体值（IV）/性格**依然完全隐藏；
   - 在天梯 **CTS（闭表）** 模式下，对手未展示的**配招、道具、特性、太晶属性**同样不可见；
   - 每回合双方**同时提交指令**，存在典型的“守住 / 集火 / 换人 / 太晶联防”猜拳博弈。
4. **强非马尔可夫时间依赖**：顺风（4 回合）、戏法空间（5 回合）、天气与场地（5 回合）、双墙（5 回合）、连续守住计数以及前几回合暴露的速度线关系，无法仅靠单帧静态画面还原。

---

## 2. 系统总体策略架构

本系统采用 **“显式信念编码 + 循环分布强化学习策略 + 蒙特卡洛随机推演与自适应风险决策”** 三层协同架构：

```mermaid
flowchart TD
    B["Live / Sim DoubleBattle 状态"] --> M["官方 Gen 9 VGC 规则引擎<br/>(vgc_mechanics.py)"]
    B --> BT["贝叶斯信念追踪器<br/>(belief.py)"]
    M --> ENC["1224维 实体-信念-随机特征编码器<br/>(observation.py)"]
    BT --> ENC

    ENC --> TR["Entity-Transformer<br/>(13 Tokens: Global + 6己方 + 6对手)"]
    TR --> GRU["循环信念记忆层 GRU<br/>h_t = GRU(ctx_t, h_{t-1})"]
    GRU --> AUX["CTDE 对手后排信念头<br/>P(opp_brought | h_t)"]
    AUX -.->|"残差信念反馈"| CTX["决策潜空间表征 z_t"]
    GRU --> CTX

    CTX --> ACT0["Slot 0 策略头 pi_0(a_0 | z_t)<br/>(带精确层次化合法掩码)"]
    ACT0 -->|"Embedding(a_0)"| ACT1["Slot 1 条件策略头 pi_1(a_1 | z_t, a_0)<br/>(联合协同与互斥掩码)"]
    CTX --> QVAL["分布分位数 Critic<br/>Z(z_t): 11分位 -> E[Z], sigma, CVaR_20, Top_20"]

    ACT0 --> MC["蒙特卡洛随机反事实推演<br/>(32轮 RNG + 速度区间采样)"]
    ACT1 --> MC
    QVAL -->|"当前胜率 P(win) 决定风险模式"| RISK["状态自适应风险决策与复盘审计<br/>(优势求稳 CVaR / 劣势搏杀 P90)"]
    MC --> RISK
```

核心代码模块索引：
- 官方机制与随机分布计算：[vgc_mechanics.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/vgc_mechanics.py)
- 贝叶斯信念追踪器：[belief.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/env/belief.py)
- 观测状态编码器：[observation.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/env/observation.py)
- 联合合法动作掩码：[action_space.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/env/action_space.py)
- 循环分布 CTDE 策略网络：[network.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/agents/network.py)
- Maskable Autoregressive PPO 训练器：[ppo_trainer.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/training/ppo_trainer.py)
- 蒙特卡洛推演与自适应风险审计：[outcome_projector.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/analysis/outcome_projector.py)
- 博弈论矩阵求解与多步 Max-Min 前瞻引擎：[game_theory.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/agents/game_theory.py)
- 三层次场景与环境推理接口：[scenario.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/live/scenario.py)、[interactive_session.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/live/interactive_session.py)、[app.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/web/app.py)
- 离线玩家与实时副驾封装：[rl_player.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/agents/rl_player.py)、[advisor.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/live/advisor.py)

---

## 3. 统一双打动作空间与自回归协同策略

### 3.1 统一 6 选 4 与 2v2 动作编码
每个槽位使用 `107` 维标准离散动作编码（`ACTION_DIM = 107`）：
- `0`：跳过（Pass，仅在单只存场或单槽强制换人时合法）
- `1..6`：换人（或选出阶段选择 1–6 号位宝可梦）
- `7..26`：4 个招式 × 5 个目标位（己方 1/2、无目标/范围、对手 1/2），不交太晶
- `87..106`：同上 20 种招式与目标组合 + **触发太晶化（Terastallize）**

**选出阶段（6 选 4）统一纳入同一策略网络**：
- 第 1 步（`teampreview_leads`）：在合法组合 $a_0 \neq a_1 \in \{1..6\}$ 上自回归选出 2 只首发；
- 第 2 步（`teampreview_back`）：将已选首发写入观测与循环隐状态，再在剩余 4 只中选出 2 只后排。

### 3.2 自回归策略分解与层次化掩码
为同时保留双打双槽联动且控制 RTX 3050 Ti（4GB 显存）开销，联合策略采用**自回归条件分解**：

$$\pi(a_0, a_1 \mid h_t) = \pi_0(a_0 \mid h_t) \cdot \pi_1(a_1 \mid h_t, a_0)$$

- **精确层次掩码（`JointMaskTable`）**：先用 `slot0_mask` 屏蔽非法左位动作；采样或枚举 `a_0` 后，动态取出条件掩码 `slot1_given_0[a_0]`，严格排除：
  1. 双槽换入同一只后排（$a_0 = a_1 \in \{1..6\}$）；
  2. 同回合双槽同时交太晶（$a_0, a_1 \in [87, 106]$）；
  3. 仅剩 1 只可用后排且双方位同时濒死时的非法双换或双跳过。
- **战术意义**：右位策略 $\pi_1$ 通过 `action0_embed(a_0)` 显式感知左位决定，从而能够学出“左位守住 + 右位地震/范围技”“左位击掌奇袭 + 右位顺风/戏法空间”“左位交太晶保命 + 右位集火收割”等 VGC 核心配合。

---

## 4. 专项机制一：如何应对宝可梦对战中的随机数问题（RNG）

宝可梦对战中的随机性不是简单的“高斯白噪声”，而是带有**阈值断崖（Threshold Cliff）**与**双峰尾部风险（Bimodal Downside）**的结构化随机过程。系统从四层逐级建模：

### 4.1 官方随机机制的精细化建模
在 [vgc_mechanics.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/vgc_mechanics.py) 中显式实现了 6 类官方随机要素：

| 随机来源 | 第九世代官方规则 | 本系统建模方式 |
| :--- | :--- | :--- |
| **16 档伤害乱数** | $\{85, 86, \dots, 100\}/100$ 均匀分布 | 重建完整 16 档伤害数组，计算精确乱数击杀概率 `ko_prob`（而非仅看 92.5% 均值） |
| **命中率 / Miss** | 如断崖之剑 85%、根源波动 85%、枯叶风暴 80%、岩崩 90% | 伯努利命中采样，捕捉“打空 = 0 伤害 + 吃满反击”的双峰风险 |
| **击中要害（Crit）** | 基础 $1/24$、高要害 $1/8$、水流连打/暗冥强击/千变万花必中要害；无视双墙与不利能力等级 | 按招式区分要害率并在蒙特卡洛中触发 $1.5\times$ 伤害 |
| **连续守住衰减** | 第 $k$ 次连续守住成功率为 $1/3^k$（$100\% \to 33.3\% \to 11.1\% \dots$） | 编码入观测特征 + 在推演中按 $1/3^k$ 采样守住成败 |
| **追加异常 / 畏缩** | 击掌奇袭 100%（首回合）、岩崩/冰柱坠击/空气斩 30%、热汤 30% 灼伤、麻痹 25% 无法行动 | 结合密探斗篷/精神力/鳞粉免疫规则在模拟回合内即时结算 |
| **速度同速与隐藏速度线** | 同速 50/50 拼速；隐藏 EV 下速度呈区间分布 | 在速度区间内采样并引入同速随机扰动，直接输出解析先手概率 $P(\text{outspeed})$ |

### 4.2 分布分位数 Critic（Distributional Quantile Value Network）
传统的标量 PPO Critic 只预测单一期望值 $V(s) = \mathbb{E}[G_t]$，存在两个缺陷：
1. 随机 Miss 或被要害导致单局回报剧烈波动，标量 MSE 梯度不稳定；
2. 无法区分“稳定拿下的 60% 胜率”和“非赢即崩的高波动 60% 胜率”。

为此，我们在 [network.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/agents/network.py) 中将价值头升级为 **$N=11$ 分位数分布 Critic**，输出回报分布的分位点 $Z(h_t) = (q_{\tau_1}, \dots, q_{\tau_{11}})$，其中 $\tau_i = \frac{i - 0.5}{11}$，训练时采用 **Quantile Huber Loss**（结合小权重均值 MSE 稳定器）：

$$\mathcal{L}_{\text{QR}}(h_t, G_t) = \frac{1}{N}\sum_{i=1}^{N} \left|\tau_i - \mathbb{I}(G_t - q_{\tau_i} < 0)\right| \cdot \mathcal{H}_\kappa(G_t - q_{\tau_i})$$

由此在推理阶段可直接读出 4 个核心统计量：
- **期望价值**：$E[Z] = \frac{1}{N}\sum_i q_{\tau_i}$（映射为胜率估计 $P(\text{win})$）；
- **局面波动率**：$\sigma(Z) = \text{std}(Z)$（衡量随机性与局势不确定度）；
- **下行尾部风险**：$\text{CVaR}_{20\%}(Z)$（最低 20% 分位均值，衡量最坏乱数/Miss 情景）；
- **上行翻盘潜力**：$\text{Top}_{20\%}(Z)$（最高 20% 分位均值）。

### 4.3 蒙特卡洛随机反事实推演与方差分解
在 [outcome_projector.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/analysis/outcome_projector.py) 中，对于每一个“己方候选动作 × 对手可能响应”格子，不再使用确定性的 `dmg * acc` 均值估算，而是执行 **32 轮可复现蒙特卡洛随机世界模拟**（联合采样 16 档乱数、命中、要害、连续守住、畏缩、麻痹与对手速度努力值区间），输出：
- 期望净优势 `EV`、尾部风险 `CVaR_20`、90 分位上限 `Upside_P90`、实际击倒率 `ko_prob`；
- 利用**全方差公式（Law of Total Variance）**汇总单动作总风险：

$$\text{Var}(\text{Outcome}) = \underbrace{\mathbb{E}_{\text{opp}}\!\left[\text{Var}_{\text{RNG}}(\text{Outcome} \mid \text{opp})\right]}_{\text{回合内随机事件方差}} + \underbrace{\text{Var}_{\text{opp}}\!\left(\mathbb{E}_{\text{RNG}}[\text{Outcome} \mid \text{opp}]\right)}_{\text{对手博弈猜拳方差}}$$

### 4.4 胜率自适应风险偏好（Win-Probability-Adaptive Risk Selection）
高水平 VGC 选手的核心直觉之一是**根据当前局势动态切换风险偏好**（优势求稳防翻车，劣势敢拼高上限）。我们在推理与复盘审计中通过 `compute_adaptive_risk_score` 实现三档自适应模式：

| 当前模型估算胜率 $P(\text{win})$ | 风险模式（Risk Regime） | 目标评分函数 | 战术行为特征 |
| :--- | :--- | :--- | :--- |
| $P(\text{win}) \ge 62\%$ | **优势求稳 (`Protect Lead`)** | $\text{EV} + 0.35 \cdot (\text{CVaR}_{20} - \text{EV})$ | 强烈惩罚 80–85% 命中空招与连续守住风险，优先 100% 必中稳定收残与稳健联防 |
| $38\% < P(\text{win}) < 62\%$ | **均势平衡 (`Balanced`)** | $\text{EV} + 0.15 \cdot (\text{CVaR}_{20} - \text{EV})$ | 期望为主，同期望下优先波动更低、乱数击杀更稳的路线 |
| $P(\text{win}) \le 38\%$ | **劣势搏杀 (`Comeback`)** | $\text{EV} + 0.30 \cdot (\text{P90} - \text{EV})$ | 认识到按部就班大概率慢性死亡，主动提升岩崩畏缩、大威力低命中、拼速与赌太晶等翻盘线的权重 |

---

## 5. 专项机制二：如何应对部分信息不透明（Imperfect Information）

### 5.1 信息不透明的 4 个层次
1. **未登场后排隐藏（OTS & CTS 共存）**：即使 OTS 看到了对手全部 6 只配置，也不知道对手究竟选了哪 4 只，更不知道后排 2 只是谁。
2. **努力值 / 个体值 / 性格永久隐藏（OTS & CTS 共存）**：哪怕官方世界赛 OTS 也不会公开 EV/IV/性格，导致对手到底是“极速围巾”“慢速空间”还是“极限耐久”必须靠区间推断与回合交互线索识别。
3. **排位闭表配置隐藏（CTS 特有）**：未使用的招式、道具、特性与未触发的太晶属性全部未知。
4. **同时出手心理盲区**：本回合做出决策时并不知道对手此刻点击的是进攻、守住、换人还是交太晶。

### 5.2 五大不完全信息求解机制

#### ① 显式贝叶斯信念追踪器（[belief.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/env/belief.py)）
在每回合将原始部分观测转化为结构化信念向量并送入 1224 维观测编码：
- **对手 6 选 4 出战后验分布 $b_{\text{brought}} \in [0, 1]^6$**：
  - 严格基于 `is_opponent_mon_revealed`（修复 OTS 下 `|showteam|` 提前把 6 只写入 `opponent_team` 的陷阱，仅将真正上场的宝可梦视为已现身）；
  - 已现身者 $b_i = 1.0$；一旦已现身 4 只，剩余 2 只自动标记为 `eliminated = True`（$b_i = 0.0$），彻底消除无效联防顾虑；
  - 尚有 $r = 4 - k$ 只隐藏后排时，结合一级神/核心种先验、当前场况协同（如对手开空间则低速打手上调、开电场地/晴天则未来/古代活性打手上调），迭代比例归一化保证 $\sum_{i=1}^6 b_i \equiv 4.0$。
- **隐藏速度努力值区间与解析先手概率**：
  - 对己方使用精确 50 级能力值 `mon.stats["spe"]`；
  - 对对手计算合法 50 级全范围速度区间 $[v_{\min}\text{ (0 IV / 0 EV / 减速性格)}, v_{\max}\text{ (31 IV / 252 EV / 加速性格)}]$，叠加顺风、麻痹、围巾、天气加速特性与能力变化，解析计算戏法空间正反向下的精确先手概率 $P(\text{my\_active}_i \text{ faster than opp}_j)$，并支持通过回合出手顺序观测不断收窄上下界。
- **CTS 信息完整度与威胁先验**：
  - 显式编码每只对手的 `info_completeness`（招式/道具/特性/太晶已披露比例）与 `is_ots_mode` 标志；
  - 在配置未知时，依据种族特征与已排除信息（如已知讲究类道具/突击背心则守住概率归零）推断 4 项关键威胁概率：`P(守住)`、`P(先制/击掌奇袭)`、`P(控速)`、`P(气势披带/讲究围巾)`。
- **场地/天气/顺风/空间剩余回合计时器**：跟踪起始回合，显式提供 7 路归一化剩余回合比例，解决“顺风还剩 1 回合要不要拖守住”“空间最后 1 回合如何抢先手”的时间推理难题。

#### ② 跨回合循环信念记忆（Recurrent Belief GRU）
在 Entity-Transformer 之后引入残差门控循环层：

$$h_t = \text{LayerNorm}\!\left(\text{GRUCell}(c_t, h_{t-1}) + 0.5 c_t\right)$$

- 隐状态 $h_t$ 在整场对战的“选出首发 → 选出后排 → Turn 1 → … → 终局”之间连续传递，对战开始时归零；
- 使网络具备跨回合短期记忆，可隐式捕捉对手的换人习惯、控速节奏、历史是否交过关键技能等非马尔可夫信息。

#### ③ 集中训练、分散执行（CTDE 特权辅助信念监督）
借鉴不完全信息博弈经典范式 **CTDE（Centralized Training, Decentralized Execution）**：
- **训练期（拥有上帝视角）**：在本地双人模拟环境 `VGCDoublesEnv` 中，训练器能同时访问己方 `battle1` 与对手 `battle2`，因此可以提取**对手真实选出的 4 只宝可梦 0/1 标签** $y_{\text{brought}} \in \{0,1\}^6$，用二元交叉熵（BCE）监督辅助信念头 `opp_brought_head`；
- **执行期（严格部分观测）**：在真实对战、评估或 PlayShowdown 实时分析中，网络仅依赖自身观测与循环记忆 $h_t$ 输出 $\hat{b}_{\text{brought}} = \sigma(\text{opp\_brought\_head}(h_t))$，并通过残差投影回注到决策潜向量 $z_t$，直接辅助 Actor 做出针对隐藏后排的联防与留人决策。

#### ④ CTS 信息掩码域随机化（CTS Observability Dropout）
训练时在 `AutoregressivePPOTrainer` 中引入 `cts_dropout_prob = 0.25`：每局对战以 25% 概率在编码时遮蔽未登场对手的 OTS 配招、道具、特性与太晶属性。这使同一套模型同时经历 **75% OTS + 25% CTS** 混合分布训练，在进入 PlayShowdown 天梯 CTS 闭表对局时不会因“特征突然全零”而失效。

#### ⑤ 虚拟自博弈快照池（FSP Self-Play）与混合策略防针对
在同时出手博弈中，任何确定性规则或只打固定启发式的策略都极易被针对（例如对手一旦知道你必打进攻，就无限守住白嫖）。训练器在 `selfplay` 模式下采用：
- **FSP 历史快照联赛**：定期冻结策略快照进入对手池，混合 `当前自身镜像自博弈 + 历史快照 + 25% VGC 战术启发式`；
- **熵正则化（Entropy Bonus）**：在均势猜拳节点保留合理混合策略分布（报告中实时展示联合熵 $H$），推理时既可选择确定性最优，也可通过采样/温度控制输出难以被读穿的混合策略。

---

## 6. 训练目标、奖励塑造与启发式/环境协同

### 6.1 严格 VGC 6 选 4 奖励塑造（[vgc_env.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/env/vgc_env.py)）
为了解决稀疏胜负奖励训练过慢，同时避免 `poke-env` 默认按 6 只结算导致选出阶段与未选宝可梦污染梯度，系统采用**势能差分式（Potential-Based）VGC 4v4 稠密奖励**：

$$\Phi(s) = w_{\text{hp}}\left(\sum_{i \in \text{My4}} \text{hp}_i - \sum_{j \in \text{Opp4}} \widehat{\text{hp}}_j\right) + w_{\text{ko}}\left(\text{OppFainted} - \text{MyFainted}\right) + w_{\text{win}} \cdot \mathbb{I}_{\text{win/loss}}$$

- 默认权重：$w_{\text{hp}} = 0.25$，$w_{\text{ko}} = 0.50$，$w_{\text{win}} = \pm 2.0$；
- 对手未登场的 $(4 - k)$ 只出战宝可梦严格按满血 `1.0` 计入，只有真正登场并扣血/濒死时才产生血量差分，消除了“对手换上满血后排反而扣己方奖励”的伪信号。

### 6.2 联合 PPO 优化目标（[ppo_trainer.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/training/ppo_trainer.py)）
每次 PPO 参数更新最小化如下四项加权损失：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{PPO-Clip}} + c_v \left(c_q \mathcal{L}_{\text{QR-Huber}} + 0.5 \mathcal{L}_{\text{MSE}}\right) + c_b \mathcal{L}_{\text{CTDE-Belief}} - c_e H(\pi)$$

- 默认超参：`lr = 3e-4`、`gamma = 0.99`、`gae_lambda = 0.95`、`clip_eps = 0.2`、`c_v = 0.5`、`c_q = 0.5`、`c_b = 0.20`、`c_e = 0.015`。

### 6.3 博弈论多步推理增强：IESDS + 零和纳什 Max-Min 前瞻（[game_theory.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/agents/game_theory.py)）
在神经网络策略先验之外，系统在推理层显式融合了**非合作博弈论**与**多步极小极大搜索（Minimax-Nash Lookahead）**，使模型具备跨回合战术前瞻能力：

1. **严格劣势策略迭代剔除（IESDS）**：
   - 在我方候选 × 对手应对的完整收益矩阵 $M \in \mathbb{R}^{m \times n}$ 上交替剔除双方的严格劣势策略：
     - 我方（最大化收益）：若存在某行 $i'$ 对对手全部存活列满足 $M_{i', j} > M_{i, j} + \epsilon$，则行 $i$ 被严格支配并剔除；
     - 对手（最小化我方收益）：若存在某列 $j'$ 对我方全部存活行满足 $M_{i, j'} < M_{i, j} - \epsilon$，则列 $j$ 被严格支配并剔除；
   - 工作台支持一键切换「仅展示理性较优策略（IESDS 精简矩阵）」与「完整矩阵（标灰并注明支配关系）」。
2. **精确零和矩阵纳什均衡（LP Max-Min / Min-Max）**：
   - 在精简后的理性子矩阵上用 HiGHS 线性规划求解精确博弈均衡值与双方最优混合策略 $(p^*, q^*)$：
     $$v^* = \max_{p \in \Delta} \min_{q \in \Delta} p^\top M q$$
   - 直接输出我方最优混合博弈配比 $p^*$、每条路线的纯策略 **Max-Min 保底收益** $\min_j M_{ij}$，以及对手的理性均衡应对分布 $q^*$。
3. **1–3 回合双打同时出手多步前瞻（Multi-Step Minimax-Nash）**：
   - 基于轻量 VGC 前向推演模型（追踪 HP、击倒换人、威吓/天气/场地入场特性、连续守住 $1/3^k$、首回合击掌奇袭限制，以及每回合递减的顺风/戏法空间/天气/场地/双墙计数器），对每个根节点 `(我方动作, 对手动作)` 向前推演 2–3 个完整回合，并在每个未来同时出手节点执行 **Zero-Sum Nash 均衡回溯**；
   - 由此自然发现“第 1 回合开顺风/戏法空间/守住 → 第 2 回合先手收割”的跨回合联动，并自动提取中英双语**主变推演路径（PV Line: `T+1 → T+2 → T+3`）**供人工核验。

### 6.4 三层次规则与环境推演体系
模型现已支持在三个粒度上自由配置规则（赛制、OTS/CTS 信息透明度、前瞻深度、风险模式）并执行推理：
- **层次 1（单场景残局沙盒）**：通过 [scenario.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/live/scenario.py) 任意拼装特定回合的场上双方宝可梦、血量、异常、天气/场地/空间/顺风与太晶状态，毫秒级执行多步 Max-Min 推理；
- **层次 2（单场完整对战）**：人机交互实时模拟或批量自动对抗，支持双栏己方/对手战报与对手策略意图解析，一键导出 PDF/PNG 复盘手册；
- **层次 3（规则环境 Meta 探索）**：通过 [evaluator.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/meta/evaluator.py) 与 [nash.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/meta/nash.py) 在指定赛制和队伍池中自动循环对抗，求解版本环境的**对称纳什均衡占比**、**Bradley-Terry Elo** 并验证候选自定义队伍是否为“破阵队（Meta-Breaker）”。

---

## 7. 当前能力边界与下一步演进方向

当前版本已经在本地消费级 GPU（RTX 3050 Ti 4GB）上打通了完整的 **观测/信念 → 循环分布 CTDE RL 训练 → 蒙特卡洛随机推演 + IESDS/Nash Max-Min 多步搜索 → 像素风三层次模拟工作台 → PlayShowdown 实时副驾 → 复盘 PDF/PNG** 全链路。面向更高竞技水平，后续可继续演进：

1. **更深层搜索与神经网络价值融合（AlphaZero / ReBeL 风格）**：将目前多步前瞻的叶节点位置估值进一步升级为批量调用分布 Quantile Critic 网络，实现纯神经引导的信息集公共信念树搜索（Public Belief State Search）。
2. **在线伤害与速度反推（Bayesian Stat Inference）**：将对手每回合实际造成的伤害百分比与出手先后顺序自动接入 `VGCBeliefTracker.observe_speed_order`，在线贝叶斯收窄对手攻击/耐久/速度 EV 分布。
3. **对手动作分布网络（Opponent Modeling）**：目前反事实推演中的对手候选策略由 VGC 战术启发式生成；后续可引入克隆自博弈对手网络的轻量 Opponent Policy Head，让反事实矩阵更贴近高分段人类的守住/联防博弈分布。
4. **Bo3 跨局记忆与大规模自博弈**：在三局两胜（Best-of-3）赛制中，将第 1 局暴露的对手速度线、道具、选出偏好跨局注入第 2/3 局的初始信念，并借助云端多进程并行 Showdown 实例将自博弈训练量从百局级扩展至十万局级。
