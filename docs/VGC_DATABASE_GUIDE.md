# Gen 9 VGC 对战系统数据库架构与外部生态适配指南

> 本文档说明本系统内置的本地 SQLite 综合对战数据库（[vgc_database.sqlite](file:///e:/Pokemon%20tools%20battle/data/vgc_database.sqlite)），以及最适配本项目的外部开源宝可梦 VGC 数据库生态。

---

## 1. 本地内置综合数据库（`data/vgc_database.sqlite`）

为保证**前端图鉴展示、规则校验、配队编辑器与底层 Showdown 模拟引擎 100% 机制一致且支持完全离线运行**，系统通过 [build_vgc_database.py](file:///e:/Pokemon%20tools%20battle/scripts/build_vgc_database.py) 直接从本地编译好的 `smogon/pokemon-showdown` 与官方中英双语词典构建统一 SQLite 数据库，并通过 [database.py](file:///e:/Pokemon%20tools%20battle/src/vgc_rl/database.py) 提供毫秒级双语检索接口：

| 数据表 | 数据量 | 数据来源 | 核心字段 |
| :--- | :---: | :--- | :--- |
| `pokemon` | **1,380+** 形态 | Showdown `pokedex.js` + `formats-data.js` + `learnsets.js` + PokeAPI 中文 | 全国编号、`sprite_id` 精确精灵文件名、中英名、双属性、6 维种族值/BST、特性列表、一级神/悖论/二级神标识、Gen 9 完整合法招式池 |
| `moves` | **864+** 招式 | Showdown `moves.js` + `text/moves.js` + 中英词典 | 中英名、属性、物理/特殊/变化、威力、命中、PP、优先度、目标、范围/守住/控速标签、要害/畏缩概率、英文机制说明 |
| `items` | **563+** 道具 | Showdown `items.js` + `text/items.js` + 中英词典 | 中英名、分类（讲究/耐久防守/进攻增伤/树果）、VGC 高频标识、投掷威力、机制说明 |
| `abilities` | **319+** 特性 | Showdown `abilities.js` + `text/abilities.js` + 中英词典 | 中英名、Showdown 竞技评级（`rating`）、VGC 高强度标识、机制说明 |
| `formats` | **21** 个 Gen 9 双打规则 | Showdown `config/formats.js` + `rulesets.js` | 官方规则 ID（`gen9vgc2025regi` / `gen9vgc2024regg` / `gen9vgc2023regd` / `gen9vgc2023regc` / `gen9doublesou` 等）、6选4/6v6、等级上限、一级神限额、OTS 默认、条款与禁表 |
| `teams` | **13+** 套多规则阵容 | [vgc_gen9_teams.py](file:///e:/Pokemon%20tools%20battle/data/teams/vgc_gen9_teams.py) + [multi_reg_teams.py](file:///e:/Pokemon%20tools%20battle/data/teams/multi_reg_teams.py) + 用户自定义阵容 | Reg I 双神、Reg G 单神、Reg D 无神兽、Reg C 帕底亚与 Doubles OU 6v6 阵容，全部经 Showdown `TeamValidator` 校验通过 |

### 随时重建 / 同步最新数据库
当更新本地 `external/pokemon-showdown` 或新增自定义模板队伍后，运行以下命令即可 5 秒重建：
```powershell
.\.venv\Scripts\python.exe scripts\build_vgc_database.py
```

---

## 2. 像素图鉴渲染与本地缓存机制

工作台顶部提供三种精灵图鉴渲染模式（均使用 `pokemon.sprite_id` 精确匹配 Showdown 官方命名规则，例如 `ironhands`、`urshifu-rapidstrike`、`calyrex-shadow`、`fluttermane`、`chiyu`、`ragingbolt`）：
1. **🎨 官方像素图鉴（默认 · 本地缓存 + 离线兜底）**：通过 `/api/sprites/pokemon/{sprite_id}.png` 按需下载官方 Showdown Gen 5/Dex 像素精灵图并自动持久化缓存至 `data/sprites_cache/pokemon/`（二次加载 <1ms 且离线可用）；若断网或无代理则毫秒级无缝降级为本地 16×16 像素 SVG，绝不出现裂图。
2. **🕹️ 纯离线 16×16 像素**：完全零网络请求，使用内置手绘 VGC 核心模板 + 全图鉴属性配色像素生成引擎。
3. **🌐 Showdown 直连图鉴**：浏览器直接加载 Showdown CDN 精灵图，失败自动降级本地像素 SVG。

---

## 3. 最适配本系统的外部开源 VGC 数据库生态

若后续需要进一步扩充实战大数据（如训练 CTS 闭表先验信念分布、导入世界赛真实构筑池），推荐按以下定位对接外部数据库：

| 数据库 / 项目 | 适用模块 | 数据形态 | 对本系统的核心价值 |
| :--- | :--- | :--- | :--- |
| **Pokémon Showdown (`smogon/pokemon-showdown`)** | 规则 / 图鉴 / 招式 / 道具 / 特性 / 学习表 | TypeScript / Compiled JS | **已 100% 内置同步**；所有规则校验与对战模拟的唯一权威真相源 |
| **PokéAPI (`PokeAPI/pokeapi`)** | 多语言译名（简体中文）与标准编号图鉴 | 官方 CSV / REST / Sprites | **已同步中英译名**；可用于补充中文招式/道具长文本描述 |
| **Smogon Chaos Stats (`smogon.com/stats/` & `pkmn/smogon`)** | CTS 不完全信息贝叶斯先验（`belief.py`） | 月度 JSON（如 `gen9vgc2025regi-1760.json`） | 提供高分段每只宝可梦的真实**道具/太晶/招式/队友/努力值分布**，可直接替换 `belief.py` 中的规则先验，大幅增强 CTS 闭表推理精度 |
| **LabMaus / Victory Road VGC** | Level 3 环境探索队伍池与 OTS 实战样本 | 地区赛/国际赛/世界赛 OTS Paste 导出 | 可直接粘贴导入本工作台的「可视化配队 → Paste 导入」或放入 `data/teams/` 参与纳什均衡 Meta 探索 |
| **MunchStats / Pikalytics** | 速度线基准与版本热门度对照 | Showdown 高分段实时聚合统计 | 辅助人工核验不同版本下的主流努力值速度线与太晶分布 |
