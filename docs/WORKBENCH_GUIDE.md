# VGC 实时分析与手动配队模拟工作台（Workbench）架构与使用说明

## 1. 核心能力总览

工作台基于 **FastAPI + 本地 Pokemon Showdown + `vgc-rl` 引擎** 构建，支持两种无缝协作模式：

1. **游戏内实时分析（PlayShowdown In-Game Live Analysis）**
   - 提供轻量浏览器/桌面端悬浮脚本 [showdown_live_advisor.user.js](file:///e:/Pokemon%20tools%20battle/tools/showdown_live_advisor.user.js)（支持 Tampermonkey / 油猴插件挂载到 `play.pokemonshowdown.com` 或本地 Showdown 客户端），将游戏房间内实时收到的 Showdown 协议流（`|showteam|`、`|poke|`、`|request|`、`|turn|`、`|switch|`、`|-damage|`、`|-terastallize|` 等）实时推送至本地分析引擎 `POST /api/live/ingest`。
   - 后端直接复用 `poke-env` 的 `DoubleBattle` 协议解析器与我们的 `VGCAutoregressivePolicy` + `VGCOutcomeProjector`，**毫秒级**输出：
     - 选出阶段 Top-5 最优 6选4 推荐与对位收益；
     - 回合阶段 Top-5 联合招式/目标/太晶推荐、胜率评估 $P_{\text{win}}(s)$ 与 **“我方候选 × 对手可能响应”可能结果热力图**；
     - 同时回传给游戏内悬浮 HUD 面板与本地工作台大屏，并支持随时一键导出整局 PDF/PNG 复盘报告。
   - 同时支持**手动粘贴 Showdown 房间实时日志 / 协议文本**直接离线触发实时分析（无需安装任何插件即可体验）。

2. **可视化手动配置阵容与模拟对战（Team Builder & Simulation Studio）**
   - **中英双语可视化配队器**：支持按中文或英文搜索全部 1080+ 宝可梦（含 VGC 形态）、957 招式、380 特性、2595 道具、19 太晶属性与 25 性格；实时计算 50 级能力实数与努力值总和（≤ 510）；支持 Showdown Paste 双向导入导出、**本地 Showdown 官方规则校验**以及持久化保存自定义队伍至 `data/teams/custom/`。
   - **实时交互式人机模拟对战（Human vs AI + Live Copilot）**：任意选择 P1（手动操控）与 P2（AI 对手：启发式或训练好的 RL 权重）阵容，在工作台可视化 2v2 战场上亲自完成 6选4 选出与逐回合操作，右侧实时刷新 AI 建议与可能结果热力图，支持“一键采纳 AI 推荐”与终局导出 PDF/PNG 复盘手册。
   - **批量自动模拟评测（Batch Matchup Simulator）**：任意两支（含自定义）队伍快速跑 $N$ 局自动模拟，统计胜率、平均回合数、选出分布，并可自动输出代表局的 PDF/PNG 复盘报告。

---

## 2. 启动方式

```powershell
# 启动本地 VGC 实时分析与配队模拟工作台（自动启动本地 Showdown 引擎 + 打开 8080 端口 Web 服务）
.venv\Scripts\python.exe scripts\run_workbench.py --auto-server --port 8080
```

启动后在浏览器打开 `http://127.0.0.1:8080` 即可使用全部功能。

### 接入 PlayShowdown 游戏内实时分析（两种方式）
- **方式 A（推荐，浏览器插件自动实时同步）**：在 Chrome / Edge 安装 Tampermonkey 后，导入 [showdown_live_advisor.user.js](file:///e:/Pokemon%20tools%20battle/tools/showdown_live_advisor.user.js)，打开 PlayShowdown 对战即可在游戏内右上角看到实时悬浮建议框，且工作台「游戏内实时分析」标签页会自动同步完整热力图。
- **方式 B（桌面客户端 / 无插件模式）**：工作台内置「本地 Showdown 人机/协议观察」与「实时日志流注入」面板，无需任何浏览器插件即可直接进行实时分析与模拟对战。
