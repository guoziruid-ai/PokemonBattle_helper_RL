# Gen 9 VGC 对战机制审计报告与中英双语方案

> 参考基准：`smogon/pokemon-showdown`（本地实机规则引擎）、`hsahovic/poke-env`（v0.17.0）、`cameronangliss/vgc-bench`（开源 VGC 强化学习基准）及 Pokémon Gen 9 VGC 官方对战规则（Bring 6 Pick 4 / Level 50 / Open Team Sheets）。

---

## 1. 对战机制审计发现与修复清单

| 编号 | 模块 | 发现的机制偏差 | VGC 官方规则要求 | 本次修复措施 |
| :--- | :--- | :--- | :--- | :--- |
| **VGC-01** | `poke-env` / 编码器 / 启发式 / 推演器 | `poke-env` 的 `Pokemon.update_from_request` 未读取我方请求 JSON 中的 `teraType` 与 `canTerastallize`，导致我方宝可梦在太晶化前 `tera_type` 为 `None` | 双方在 OTS 与己方操作界面中均已知晓太晶属性 | 在 `vgc_mechanics.py` 实现 `get_effective_tera_type(mon, battle)`，兜底解析 `mon._last_request["teraType"]` 与 `battle._last_request["active"][pos]["canTerastallize"]` |
| **VGC-02** | 属性克制与伤害计算 | 太晶化为 **星晶（Stellar）** 时，旧逻辑将防御属性替换为 `[STELLAR]`，导致所有克制倍率退化为 `1.0x` | 星晶太晶**保留原有防御属性**；进攻端原属性招式首次获得 `2.0x` 本系加成、非本系 `1.2x`；`太晶星晶（Tera Starstorm）` 在太乐巴戈斯星晶形态下变为敌方全体范围技且对太晶目标效果绝佳 | 在 `vgc_mechanics.py` 实现 `get_defensive_types()`、`compute_type_multiplier()`、`compute_stab_multiplier()` 与星晶特判 |
| **VGC-03** | `VGCDoublesEnv` 奖励与终局判定 | 父类 `reward_computing_helper` 默认按 `number_of_pokemons=6` 统计全队 6 只；`calc_term_trunc` 按 `team_size=6` 判断全灭，导致 VGC 4 只倒下被误判为 `truncated=True, terminated=False` | VGC 为 **6选4**，仅 4 只参战，4 只濒死即为正常终局 `terminated=True` | 重写 `VGCDoublesEnv.calc_reward()`（仅统计实际选出的 4 只与对手 4 只）与 `calc_term_trunc()`（按 VGC 4 只判定 `terminated`） |
| **VGC-04** | 能力值与速度线计算 | 伤害与速度推演未优先使用 Showdown 请求 JSON 已下发的我方精确 50 级实数 `mon.stats` 与 `max_hp` | 己方精确 50 级实数（含努力值/性格/个体值）在战斗中完全可见 | `get_effective_stat()` / `get_effective_speed()` 优先读取 `mon.stats` 与 `mon.max_hp`，仅对对手未知 EV 宝可梦做 50 级估算 |
| **VGC-05** | Gen 9 VGC 核心特性/道具/状态/招式机制 | 旧推演器缺少灼伤物攻减半、麻痹速度减半、灾厄四神特性、强子引擎/绯红脉动、尾甲/精神场地禁先制、恶作剧之心对恶系无效、无形拳穿透守住、气势披带锁 1 血、密探斗篷防击掌畏缩、防尘护目镜/草系防蘑菇孢子、太晶甲壳满血减半、青草滑梯先制、欺诈/扑击/闪电猛冲/全开猛撞特殊公式等 | 以上均为 Gen 9 VGC Reg G / H / I 胜负核心机制 | 全部沉淀至统一核心模块 `src/vgc_rl/vgc_mechanics.py`，由状态编码、启发式 Bot、反事实推演共同复用 |
| **VGC-06** | 形态变化槽位匹配 | `observation.py` 与 `recorder.py` 使用 `species` 字符串比对在场宝可梦，太乐巴戈斯等形态变化后 `species` 会改变 | 应以 `base_species` 稳定标识同一实体 | 统一改为 `base_species` 匹配，同时保留展示形态名 |

---

## 2. 全系统宝可梦中英双语（i18n）设计

- **数据来源**：基于官方 **PokeAPI（`zh-Hans` 简体中文 + `en` 英文）** 关系表自动编译全世代（Gen 1–9）离线词典 `data/i18n/pokemon_zh_en.json`，并叠加 VGC 竞技常用形态（如黑马/白马蕾冠王、武道熊师连击/一击流、赫月月月熊、厄诡椪四面具、灵兽形态、剑/盾之王、人马一体双特性等）。
- **覆盖维度**：
  - 全部 1025+ 宝可梦物种与 VGC 竞技形态
  - 全部 900+ 招式
  - 全部 310+ 特性
  - 全部 2000+ 道具
  - 19 种属性（含星晶）、25 种性格、7 种异常状态、6 种能力项、全部天气 / 场地 / 侧场状态
- **统一接口（`src/vgc_rl/i18n.py`）**：
  - 支持三种展示模式：`zh`（纯中文）、`en`（纯英文）、`bilingual`（中英双语，如 `密勒顿 (Miraidon)`、`闪电猛冲 (Electro Drift)`），并支持中英文双向检索。
  - 全系统接入：队伍管理、动作描述、结构化 JSON（同时持久化 `en` 与 `zh` 字段）、PDF/PNG 复盘报告、Meta 环境报告及所有 CLI 脚本（`--lang zh|en|bilingual`）。
