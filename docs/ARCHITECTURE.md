# Gen 9 VGC 强化学习对战助手与环境探索平台 — 系统架构与路线图

> **定位**：面向 **Pokémon Gen 9 VGC 双打（6选4，支持 OTS / CTS）** 的强化学习对战引擎与版本环境（Meta）探索平台。  
> **硬件路线**：混合算力架构——先在单机 `RTX 3050 Ti (4GB VRAM)` + 本地 `Pokemon Showdown` 引擎上跑通端到端训练、评估与环境博弈闭环，模型、数据与分布式采样接口原生兼容云端多卡扩训。

---

## 1. 核心目标与问题建模

本项目旨在解决宝可梦 VGC 双打中三个递进层次的决策与博弈问题：

1. **选出决策（Team Preview: Bring 4 & Lead 2）**  
   在看到双方 6 只宝可梦（OTS 下含道具、特性、配招、太晶属性；CTS 下含不确定性先验）时，选择最优的 2 只首发 + 2 只后排。  
   - 合法组合数：不区分左右槽位时，共有 $\binom{6}{2} \times \binom{4}{2} = 90$ 种核心选出方案（若区分槽位顺序为 $P_6^4 / 2$，但在 VGC 中左右槽位对速度线无直接影响，90 类规范选出极大压缩了探索空间）。
2. **双打回合决策（In-Battle 2v2 Joint Action）**  
   每个回合需要为己方 2 个活跃位置同时下达指令（招式 × 目标 × 是否太晶化，或换人，或 Pass），且存在**跨槽位联合合法性约束**（同一回合只能太晶化 1 只、不能两只同时换上同一只后排、强制换人阶段与正常回合阶段规则不同）。
3. **版本环境探索与优势阵容发掘（Meta Exploration & Team Discovery）**  
   在固定规则环境（如 `gen9vgc2025regg` / `regh` / `regi` 等）下，通过自动对战引擎评估候选队伍池的胜率克制矩阵 $M_{K\times K}$，求解**纳什均衡（Meta Nash Equilibrium）**与**可剥削度（Exploitability）**，识别版本最优解与反制阵容，并迭代演化出新的优势队伍。

---

## 2. 总体系统架构

```mermaid
flowchart TB
    subgraph SimLayer["1. 本地高速对战引擎层"]
        PS["smogon/pokemon-showdown<br/>(Local Server --no-security / 多实例并行)"]
        TeamPool["VGC 队伍池管理<br/>(Showdown Paste / OTS / CTS)"]
    end

    subgraph EnvLayer["2. VGC 双打环境封装层 (Python / poke-env)"]
        Bridge["VGC 双打协议桥接<br/>(DoubleBattle 解析 / 选出与对局统一追踪)"]
        ObsEnc["结构化状态编码器<br/>(己方6只 + 敌方6只 + 场地/天气/空间/顺风/太晶)"]
        ActMask["联合动作解码与合法性掩码<br/>(Slot 0 -> Slot 1 条件掩码 / 防双太晶与冲突换人)"]
    end

    subgraph AgentLayer["3. 决策与强化学习算法层 (PyTorch)"]
        Heur["启发式 & 战术基线 Bot<br/>(属性克制/伤害估算/守住与控速启发)"]
        PolicyNet["轻量化实体注意力网络 (4GB 友好)<br/>(Entity Encoder + TeamPreview Head + Autoregressive Battle Head)"]
        Trainer["训练引擎<br/>(Phase 1: Masked PPO + Self-Play<br/>Phase 2: Replay BC 冷启动 + FSP/PSRO<br/>Phase 3: 推理期 Expectimax/MCTS 融合)"]
    end

    subgraph MetaLayer["4. 环境探索与优势阵容层 (EGTA)"]
        Arena["自动锦标赛评测器<br/>(Round-Robin / Elo / Bradley-Terry)"]
        Solver["博弈求解器<br/>(LP 纳什均衡 / 复现动力学 Replicator Dynamics)"]
        Evolver["阵容演化器 (Phase 3+)<br/>(基于均衡权重的反制组队变异与筛选)"]
    end

    PS <--> Bridge
    TeamPool --> Bridge
    Bridge --> ObsEnc
    Bridge --> ActMask
    ObsEnc --> PolicyNet
    ActMask --> PolicyNet
    Heur --> Arena
    PolicyNet --> Trainer
    PolicyNet --> Arena
    Trainer <--> Bridge
    Arena --> Solver
    Solver --> Evolver
    Evolver --> TeamPool
```

---

## 3. 核心技术设计（针对 VGC 双打与 4GB 显存专项优化）

### 3.1 联合动作空间分解：自回归因子化策略（Autoregressive Joint Policy）

在 `poke-env` 的 `DoublesEnv` 编码体系下，单个活跃位置约有 **107 个离散动作**（Pass + 换人 + 4 招式 × 5 目标 × 特殊机制/太晶化）。若将双打联合动作直接展平为 $107 \times 107 = 11449$ 维输出：
- 策略探索维度过大，单卡 PPO 极难收敛；
- 难以显式共享两个槽位之间的协同信息（如左位击掌奇袭 + 右位强化、左位地震 + 右位守住、左位帮手 + 右位范围输出）。

**本架构采用自回归条件分解**：
$$\pi(a_0, a_1 \mid s) = \pi_0(a_0 \mid s) \cdot \pi_1(a_1 \mid s, a_0)$$

- **精确联合对数概率**：$\log \pi(a_0, a_1 \mid s) = \log \pi_0(a_0 \mid s) + \log \pi_1(a_1 \mid s, a_0)$，原生兼容 **Maskable PPO**、**Behavior Cloning** 与 **PSRO**。
- **两阶段精确合法性掩码（Hierarchical Action Masking）**：
  1. 对 Slot 0，仅允许存在至少一个合法配对动作 $a_1$ 的动作 $a_0$；
  2. 采样或选取 $a_0$ 后，动态计算条件掩码 $M_1(s, a_0)$：
     - 若 $a_0$ 使用了太晶化，则掩码禁止 $a_1$ 太晶化；
     - 若 $a_0$ 换入后排宝可梦 $p$，则掩码禁止 $a_1$ 换入同一只 $p$；
     - 自动处理单槽位存活、濒死强制补位（`force_switch`）及必须 Pass 的情况。
- **参数量极小**：输出头仅为 $107 + 107$ 维（远小于 $11449$），单机 4GB 显存可轻松支持大批次 PPO 更新。

### 3.2 选出（Team Preview）与对局（Battle）的一体化架构

将 6选4 选出阶段建模为对局轨迹的第 0 步（或前两步联合选出）：
- **Phase 1（MVP）**：提供 **90 维规范选出策略头**（直接枚举全部 90 种 `(Lead2, Back2)` 组合），并结合对位评分启发式基线，支持强化学习利用终局胜负信号端到端回传优化选出价值函数 $V_{\text{preview}}(T_{\text{my}}, T_{\text{opp}})$。
- **Phase 2（进阶）**：支持 OTS 完整配置嵌入（道具/特性/配招/太晶属性 Embedding）+ Cross-Attention 建模双方 6v6 阵容克制图，直接输出对任意敌方阵容的 Top-K 推荐选出与对应预期胜率。

### 3.3 状态表示（Entity-Centric Observation）

宝可梦对战天然具有**置换不变性（Permutation Invariance）**与实体结构：
- **全局战场特征（Global Features）**：回合数、天气及剩余回合、场地（电气/青草/精神/薄雾）及剩余回合、戏法空间（Trick Room）、双方顺风（Tailwind）/光墙/反射壁/极光幕/钉子、己方与敌方是否已交太晶。
- **12 只宝可梦实体特征（6 己方 + 6 敌方）**：
  - 位置状态：是否在场（Slot 0/1）、是否后排、是否未选出、是否濒死；
  - 数值状态：HP 比例、六维能力变化（Boosts -6~+6）、异常状态（灼伤/麻痹/睡眠等）、守住连用计数、基础种族值/属性 One-Hot、当前太晶属性与激活状态；
  - 招式特征（4 招式槽）：威力、命中率、属性、物理/特殊/变化分类、优先度、目标类型（单体/敌方全体/全场）、对当前敌方双位的属性克制倍率（Type Effectiveness）；
  - （Phase 2 扩展）道具/特性/招式 ID 嵌入 + 历史动作与对手未知信息推断（Belief Tracking，用于 CTS 闭队模式）。

### 3.4 轻量化神经网络与 4GB 显存预算控制

为了在 `RTX 3050 Ti (4GB)` 上高速迭代，同时能够无痛扩展到云端 GPU：
- **Phase 1 轻量主干**：`Entity MLP + Self-Attention (d_model=128, 2 layers)` 或高效残差 MLP，总参数量控制在 **0.5M ~ 2M**（FP32 显存占用 < 200MB，留足显存给大 Batch 与多进程采样）。
- **云端扩展接口**：网络宽度、层数、Rollout 环境并发数均通过 YAML/dataclass 配置解耦，迁移到云端 4090/A100 时只需调大 `d_model`、`n_layers`、`num_envs` 和 `batch_size`，无需改动算法代码。

### 3.5 版本环境探索与优势阵容发掘（EGTA + PSRO）

单纯用胜率平均值衡量队伍强度在剪刀石头布式的宝可梦环境中是错误的（容易被冷门针对队拉低，或忽略主流环境占比）。我们采用标准**经验博弈论分析（Empirical Game-Theoretic Analysis, EGTA）**：

1. **构建克制矩阵**：对队伍池 $\mathcal{T} = \{T_1, \dots, T_K\}$，用训练好的 VGC 对战 Bot 执行两两自动化对战，统计带置信区间的胜率矩阵 $M_{ij} = P(T_i \text{ beats } T_j)$，反对称化收益矩阵 $A_{ij} = M_{ij} - 0.5$。
2. **求解环境纳什均衡（Meta Equilibrium）**：
   - 使用线性规划（Maximin LP）求解零和对称博弈均衡分布 $p^* \in \Delta^K$，满足 $\forall i, (A p^*)_i \le 0$；
   - 同时支持**复现动力学（Replicator Dynamics）**模拟环境随时间演化的轨迹，观察版本霸权队伍（Meta Staples）与循环克制生态；
   - 计算每支队伍的 **Elo 评分**、**均衡出场率（Nash Weight）**、**对均衡环境胜率（Expected Winrate vs Meta）** 以及 **最大被克制弱点（Worst-Case Matchup）**。
3. **发掘优势阵容与反制构筑（Phase 3）**：
   - 对任意新构筑的候选队伍 $T_{\text{cand}}$，优先对其与均衡分布中权重最高的代表队进行评测；
   - 若 $\sum_j p^*_j M(T_{\text{cand}}, T_j) > 0.5 + \epsilon$，即判定为**当前版本的正收益破局阵容（Meta-Breaker）**，加入队伍池并重新求解均衡；
   - 结合单品替换/进化搜索（更换 1 只宝可梦、调整太晶属性/道具/配招）实现自动化版本探索。

---

## 4. 分阶段研发路线图（Phased Roadmap）

| 阶段 | 核心里程碑 | 关键交付物 | 算力需求 |
| :--- | :--- | :--- | :--- |
| **Phase 1：基础工程与端到端 MVP（当前阶段）** | 跑通本地 Showdown VGC 双打闭环：环境封装、自回归合法动作掩码、选出模型、启发式基线、Masked PPO 自博弈训练、阵容克制矩阵 + 纳什均衡分析 | `vgc_rl` 可运行工程、本地 Showdown 启动脚本、示例 VGC 队伍池、训练与 Meta 求解 CLI、自动化单元测试与端到端验证 | 本机 CPU / RTX 3050 Ti（分钟级验证） |
| **Phase 2：强对抗策略与高质量选出模型** | 引入 **Showdown 人类高分 VGC 录像（Replays）模仿学习（BC）冷启动** + Entity Transformer 编码器 + OTS 完整配置解析 + **FSP / PSRO 联盟自博弈**，显著提升双打协同与选出准确度 | 录像爬虫与解析管线、BC 预训练脚本、PSRO 对手池调度器、90 选出概率评估报告 | 本机调试 + 建议云端单卡（数小时至天级） |
| **Phase 3：搜索增强与深度环境探索** | 融合**推理期搜索**（伤害计算器 + 浅层 Expectimax / MCTS，用 RL 策略作先验、价值网作叶节点估值）；接入 CTS 隐信息推断（基于 Smogon/Munchstats 统计先验）；搭建**阵容进化搜索（Evolutionary / Co-evolutionary Team Builder）** | 混合搜索推理引擎、CTS 概率信念模块、自动化优势阵容发掘流水线 | 云端 GPU 批量自博弈 + 本地推理分析 |
| **Phase 4：实战助手与可视化平台** | 打造可视化 Web 分析面板（展示选出热力图、回合招式 Top-K 胜率曲线、Meta 演化图谱），并可按需接入 Showdown 对局读取模块用于复盘与实时辅助 | Web Dashboard + 复盘诊断工具 + 实时辅助接口 | 本机轻量推理即可 |

---

## 5. Phase 1（MVP）代码目录规划

```text
e:\Pokemon tools battle\
├── docs/
│   └── ARCHITECTURE.md          # 本架构与路线图文档
├── external/
│   └── pokemon-showdown/        # 本地开源 Pokemon Showdown 对战引擎
├── data/
│   └── teams/
│       └── vgc_sample_teams.py  # 示例 Gen 9 VGC 双打队伍池（多体系原型）
├── src/vgc_rl/
│   ├── config.py                # 训练、环境、格式与超参数配置
│   ├── teams.py                 # 队伍加载、OTS/Showdown 文本解析与采样器
│   ├── env/
│   │   ├── observation.py       # Gen 9 VGC 双打结构化状态编码器
│   │   ├── action_space.py      # 双打联合动作编解码与两阶段合法性掩码
│   │   └── vgc_env.py           # 基于 poke-env 的本地 VGC 双打环境（含选出）
│   ├── agents/
│   │   ├── heuristics.py        # VGC 双打战术启发式基线（含选出评分与伤害/属性克制）
│   │   ├── network.py           # 自回归双打策略-价值网络 + 90 选出策略头
│   │   └── rl_player.py         # 将训练好的策略封装为自动对战 Bot
│   ├── training/
│   │   └── ppo_trainer.py       # Maskable Autoregressive PPO 自博弈/对打训练器
│   └── meta/
│       ├── nash.py              # 纳什均衡 LP 求解、复现动力学、Elo 与可剥削度分析
│       └── evaluator.py         # 自动化队伍克制矩阵评测与优势阵容分析器
├── scripts/
│   ├── start_showdown.ps1       # 一键启动本地无安全限制 Showdown 服务器
│   ├── run_smoke_battle.py      # 本地双打 Bot 端到端对战验证
│   ├── train_ppo.py             # Phase 1 Masked PPO 训练入口
│   └── analyze_meta.py          # 自动跑队伍克制矩阵 + 求解环境纳什均衡与优势阵容
└── tests/
    └── test_core.py             # 掩码、网络、纳什求解器与队伍解析单元测试
```

---

## 6. 关键工程注意事项

1. **合规与使用边界**：大规模强化学习自博弈和环境评测全部在**本地 `pokemon-showdown --no-security`** 上进行，不对官方 `play.pokemonshowdown.com` 天梯产生压力或违反官方 Bot 规则。
2. **CUDA 加速建议**：本机已配备 `RTX 3050 Ti (4GB)`，但当前系统全局 Python 中安装的是 CPU 版 PyTorch（`2.0.1+cpu`）。项目代码会自动检测 `cuda` 并支持 CPU/GPU 无缝切换；后续正式大规模训练时，建议在项目 `.venv` 中安装对应 CUDA 版本的 PyTorch（如 `cu118` / `cu121`）即可立即激活本机 GPU 加速。
3. **版本赛制灵活性**：VGC 规则集（Regulation G / H / I 等）会随赛季轮换。本工程将 `battle_format` 与队伍池配置完全参数化，切换版本只需更新赛制 ID 与对应队伍池文件即可复用全部训练与环境探索管线。
