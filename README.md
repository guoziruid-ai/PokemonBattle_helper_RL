# Gen 9 VGC 强化学习对战助手与环境探索平台 (`vgc-rl`)

面向 **Pokémon Gen 9 VGC 双打（6选4，支持 OTS / CTS）** 的强化学习对战与版本环境（Meta）探索工程。

- 完整技术架构与分阶段路线图见：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 环境隔离与 PyCharm 使用说明

1. 本项目使用独立的虚拟环境 `.venv`（位于项目根目录，完全不继承、不修改你电脑上的全局 Python 环境）。
2. 在 **PyCharm** 中直接打开本目录即可：
   - Python Interpreter 选择 `e:\Pokemon tools battle\.venv\Scripts\python.exe`
   - 右键 `src` 目录选择 `Mark Directory as -> Sources Root`
   - 可直接在 PyCharm 中运行或调试 `scripts/` 下的脚本和 `tests/` 下的 pytest 单元测试。

## 快速开始

### 0. 一键双击打开桌面窗口运行（最简单）
直接双击项目根目录的 **[启动VGC对战助手.bat](启动VGC对战助手.bat)**：
- 自动在后台拉起本地 Pokemon Showdown 引擎 + FastAPI 实时分析工作台（自动使用本机 RTX 3050 Ti GPU）；
- 自动弹出**原生中文桌面控制窗**与**独立桌面应用窗口（Edge App 模式）**；
- 关闭控制窗或点击「安全停止全部服务并退出」自动清理所有后台进程，无残留。
- 如需查看完整终端日志，可双击 **[Launch_VGC_Workbench_Console.bat](Launch_VGC_Workbench_Console.bat)**。

### 1. 运行单元测试
```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 2. 一键端到端双打自检（自动启停本地 Showdown 引擎 + 输出选出与招式推荐）
```powershell
.venv\Scripts\python.exe scripts\run_smoke_battle.py --auto-server
```

### 3. 启动 Phase 1 Masked PPO 强化学习训练
```powershell
# 对阵 VGC 战术启发式基线（支持自动检测 CUDA GPU）
.venv\Scripts\python.exe scripts\train_ppo.py --mode heuristic --episodes 50 --auto-server

# 双边自博弈 + 历史快照池（Self-Play / FSP）
.venv\Scripts\python.exe scripts\train_ppo.py --mode selfplay --episodes 200 --auto-server
```

### 4. 运行版本环境探索与优势阵容发掘（克制矩阵 + 纳什均衡求解）
```powershell
# 使用启发式或已训练 RL 模型评测 6 支 Gen 9 VGC 原型队伍
.venv\Scripts\python.exe scripts\analyze_meta.py --games-per-pair 2 --agent heuristic --auto-server

# 若已有训练权重：
.venv\Scripts\python.exe scripts\analyze_meta.py --games-per-pair 4 --agent rl --checkpoint outputs\checkpoints\ppo_latest.pt --auto-server
```

### 5. 生成单局“决策与可能结果”可视化复盘报告（多页 PDF + 高清 PNG + JSON）
```powershell
# 运行一场实战对局并导出多页 battle_report.pdf、逐回合 PNG 图卡及 battle_trace.json
.venv\Scripts\python.exe scripts\generate_battle_report.py --checkpoint outputs\checkpoints\ppo_latest.pt --auto-server

# 若仅需聚焦选出 + 关键转折点/失误回合，或基于历史 JSON 重新渲染：
.venv\Scripts\python.exe scripts\generate_battle_report.py --from-json outputs\reports\latest\battle_trace.json --key-turns-only
```

### 6. 启动 VGC 实时分析与手动配队模拟工作台（Web 工具 + PlayShowdown 游戏内悬浮插件）
```powershell
# 一键启动本地 Showdown 引擎 + 可视化工作台 (http://127.0.0.1:8080)
.venv\Scripts\python.exe scripts\run_workbench.py --auto-server --port 8080
```
- 浏览器访问 `http://127.0.0.1:8080` 即可：
  - **交互式模拟对战 & 实时 AI 副驾**：自选或手动配置阵容进行 2v2 实战模拟，右侧实时刷新 Top-5 推荐与可能结果热力图，并支持一键导出 PDF/PNG 复盘手册；
  - **可视化中英双语手动配队器**：支持中英文检索 1080+ 宝可梦 / 957 招式 / 380 特性 / 2595 道具、50 级能力实时计算与 Showdown 官方规则校验；
  - **PlayShowdown 游戏内实时分析**：在工作台下载/安装 [tools/showdown_live_advisor.user.js](tools/showdown_live_advisor.user.js) 油猴插件，即可在 PlayShowdown 游戏界面内获得悬浮实时推荐。

### 7. 手动常驻运行本地 Pokemon Showdown 服务器（可选）
```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_showdown.ps1 -Port 8000
```
启动后，上述脚本可去掉 `--auto-server`，直接复用已运行的本地 8000 端口服务。
