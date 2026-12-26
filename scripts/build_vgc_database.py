"""Compile the authoritative local SQLite VGC & Pokémon Champions Database (`data/vgc_database.sqlite`, Schema v3.0).

Extracts 100% engine-synchronized data directly from our compiled local Pokemon Showdown
(`external/pokemon-showdown/dist/data/*`, `dist/data/mods/champions/*`, `dist/data/mods/championsregmb/*`,
and `dist/config/formats.js`) merged with official Nintendo Simplified Chinese / English names & flavor
texts (`data/i18n/pokemon_zh_en.json` + `data/i18n/pokeapi_zh_descriptions.json`) and curated
multi-regulation + Pokémon Champions VGC 2026 validated teams.

Tables built:
- ``pokemon``    : 1,380+ Pokemon & forms including ALL 97 Mega Evolutions (49 brand-new Pokémon Champions /
                   Legends Z-A Megas), Champions Reg M-D (371) & Reg M-B (310) legality, Champions SP
                   Lv.50 speed tiers, un-truncated Gen 9 & Champions learnsets, official zh/en Pokédex entries.
- ``moves``      : 860+ Moves with Champions balance changes (65+ moves + PP<=20 cap + 11 returning moves).
- ``items``      : 560+ Items including all 89 Mega Stones (85 Champions-legal), Champions legality flags.
- ``abilities``  : 319+ Abilities including all 8 brand-new Pokémon Champions abilities with full zh/en text.
- ``natures``    : All 25 Natures with zh/en names and exact +stat / -stat modifiers.
- ``type_chart`` : Complete 18x18 offensive/defensive type effectiveness chart with zh/en names.
- ``formats``    : Official Gen 9 VGC + Pokémon Champions (Reg M-D, Reg M-B, Doubles OU, BSS, OU) rulesets.
- ``teams``      : Built-in multi-regulation + Pokémon Champions VGC 2026 Showdown-validated teams.
- ``metadata``   : Build version (3.0), counts, Champions summary, and external VGC data sources.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sqlite3
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from poke_env.teambuilder import Teambuilder

from vgc_rl.config import DEFAULT_SHOWDOWN_DIR, PROJECT_ROOT
from vgc_rl.i18n import (
    get_ability_pair,
    get_item_pair,
    get_move_pair,
    get_nature_pair,
    get_species_pair,
    get_type_pair,
    to_english_id,
)

DB_OUTPUT_PATH = PROJECT_ROOT / "data" / "vgc_database.sqlite"
POKEAPI_DESC_PATH = PROJECT_ROOT / "data" / "i18n" / "pokeapi_zh_descriptions.json"
LEXICON_PATH = PROJECT_ROOT / "data" / "i18n" / "pokemon_zh_en.json"

VGC_COMMON_ITEMS = {
    "choicespecs", "choiceband", "choicescarf", "focussash", "assaultvest", "lifeorb",
    "covertcloak", "safetygoggles", "clearamulet", "sitrusberry", "rockyhelmet",
    "boosterenergy", "leftovers", "mysticwater", "charcoal", "miracleseed", "magnet",
    "psychicseed", "electricseed", "grassyseed", "mistyseed", "mentalherb", "whiteherb",
    "eviolite", "weaknesspolicy", "loadeddice", "mirrorherb", "throatspray", "ejectpack",
    "ejectbutton", "rustedsword", "rustedshield", "hearthflamemask", "wellspringmask",
    "cornerstonemask", "griseouscore", "adamantcrystal", "lustrousglobe", "fairyfeather",
    "blackglasses", "abilityshield", "amuletcoin", "powerherb", "roomservice", "ironball",
}

VGC_COMMON_MOVES = {
    "protect", "detect", "spikyshield", "tailwind", "trickroom", "fakeout", "followme",
    "ragepowder", "helpinghand", "spore", "icywind", "electroweb", "snarl", "partingshot",
    "uturn", "voltswitch", "flipturn", "encore", "taunt", "wideguard", "quickguard",
    "electrodrift", "dracometeor", "dazzlinggleam", "astralbarrage", "glaciallance",
    "waterspout", "originpulse", "collisioncourse", "flareblitz", "terastarstorm",
    "surgingstrikes", "wickedblow", "closecombat", "aquajet", "grassyglide", "woodhammer",
    "bleakwindstorm", "moonblast", "shadowball", "heatwave", "overheat", "darkpulse",
    "thunderclap", "drainpunch", "wildcharge", "heavyslam", "knockoff", "willowisp",
    "pollenpuff", "bloodmoon", "earthpower", "expandingforce", "eruption", "behemothblade",
    "nastyplot", "calmmind", "swordsdance", "reflect", "lightscreen", "auroraveil",
    "rockslide", "iciclecrash", "precipiceblades", "sacredsword", "icebeam", "thunderbolt",
    "makeitrain", "ivycudgel", "matchagotcha", "tachyoncutter", "burningbulwark", "upperhand",
}

FORMAT_ZH_LABELS: dict[str, tuple[str, str, str]] = {
    "gen9championsvgc2026regmd": (
        "宝可梦冠军 VGC 2026 Reg M-D (超级进化 · SP能力点)",
        "《宝可梦冠军》最新官方双打赛制（6选4 · Lv.50全满个体）：采用全能手环超级进化（每场限1次，禁用太晶化）、SP能力点数制（单项上限32 / 总计上限66）、招式PP上限20，开放371种宝可梦与88种超级进化（含超级快龙/超级烈咬陆鲨Z/超级戟脊龙/超级雷丘X&Y/超级席多蓝恩/超级米立龙等），默认OTS公开配置。",
        "Pokémon Champions official VGC 2026 Reg M-D (6-pick-4, Lv.50 perfect IVs): Omni Ring Mega Evolution (1/battle, no Tera), Stat Points system (max 32/stat, 66 total), PP<=20 cap, 371 legal Pokémon & 88 Megas (incl. Mega Dragonite, Garchomp Z, Baxcalibur, Raichu X/Y, Heatran, Tatsugiri), OTS enabled.",
    ),
    "gen9championsvgc2026regmdbo3": (
        "宝可梦冠军 VGC 2026 Reg M-D (Bo3 锦标赛)",
        "《宝可梦冠军》Reg M-D 官方三局两胜锦标赛规则（强制 OTS 公开配置表 · 超级进化 · SP能力点）。",
        "Pokémon Champions Reg M-D official Best-of-3 tournament format with Forced Open Team Sheets, Mega Evolution, and Stat Points.",
    ),
    "gen9championsvgc2026regmb": (
        "宝可梦冠军 VGC 2026 Reg M-B (2026 世锦赛规则)",
        "2026 宝可梦世界锦标赛（Worlds）官方《宝可梦冠军》双打赛制：6选4、Lv.50、SP能力点数制、超级进化，收录310种宝可梦与经典+早期新Mega（不含M-D新增的烈咬陆鲨Z/戟脊龙/席多蓝恩/轰擂金刚猩/米立龙等）。",
        "2026 Pokémon World Championships official Champions VGC Reg M-B ruleset: 6-pick-4, Lv.50 SP system, Omni Ring Mega Evolution, 310 legal species (pre-M-D expansion).",
    ),
    "gen9championsvgc2026regmbbo3": (
        "宝可梦冠军 VGC 2026 Reg M-B (世锦赛 Bo3)",
        "2026 世锦赛 Reg M-B 官方三局两胜赛制（强制 OTS 公开配置表 · 超级进化 · SP能力点）。",
        "2026 Worlds Reg M-B Best-of-3 tournament format with Forced OTS, Mega Evolution, and Stat Points.",
    ),
    "gen9championsdoublesou": (
        "宝可梦冠军 Doubles OU (6v6 超级进化双打)",
        "《宝可梦冠军》Smogon 6v6 双打标准分级，采用超级进化、SP能力点数制与 Champions 平衡改动，禁用 DUber。",
        "Pokémon Champions Smogon 6v6 Doubles OU tier with Mega Evolution, SP stats, Champions move balance, and DUber banlist.",
    ),
    "gen9champions4v4doublesuu": (
        "宝可梦冠军 4v4 Doubles UU (次级双打)",
        "基于《宝可梦冠军》Reg M-B 的 6选4 次级双打规则，禁用高使用率热门宝可梦。",
        "Pokémon Champions 4v4 Doubles UU based on Reg M-B, banning top-usage staples.",
    ),
    "gen9champions4v4doublesdraft": (
        "宝可梦冠军 4v4 Doubles Draft (选秀双打)",
        "《宝可梦冠军》6选4 选秀双打规则，支持 SP 能力点数制与超级进化。",
        "Pokémon Champions 4v4 Doubles Draft format with Flat Rules, SP stats, and Mega Evolution.",
    ),
    "gen9championsbssregmd": (
        "宝可梦冠军 BSS Reg M-D (6选3 单打级别对战)",
        "《宝可梦冠军》官方单打 6选3 级别对战（Reg M-D · 超级进化 · SP能力点数制 · Lv.50）。",
        "Pokémon Champions Battle Stadium Singles Reg M-D (Bring 6 Pick 3, Lv.50, SP stats, Mega Evolution).",
    ),
    "gen9championsou": (
        "宝可梦冠军 OU (6v6 超级进化单打)",
        "《宝可梦冠军》Smogon 6v6 标准单打分级，开放超级进化与 Champions 平衡调整。",
        "Pokémon Champions Smogon 6v6 OU singles tier with Mega Evolution and SP stats.",
    ),
    "gen9vgc2025regi": (
        "Gen 9 VGC 2025 Reg I (双一级神 · 朱紫)",
        "《朱/紫》允许携带最多 2 只限制级传说的 6 选 4 官方双打赛制，50 级，太晶化，默认 OTS 公开配置表。",
        "Scarlet/Violet VGC 2025 Reg I (6-pick-4, Lv.50, Terastallization, up to 2 Restricted Legendaries, OTS).",
    ),
    "gen9vgc2024regg": (
        "Gen 9 VGC 2024 Reg G (单一级神 · 朱紫)",
        "《朱/紫》允许携带最多 1 只限制级传说的 6 选 4 官方双打赛制，50 级，太晶化，默认 OTS 公开配置表。",
        "Scarlet/Violet VGC 2024 Reg G (6-pick-4, Lv.50, Terastallization, 1 Restricted Legendary, OTS).",
    ),
    "gen9vgc2023regd": (
        "Gen 9 VGC 2023 Reg D (无神兽/含悖论四灾洗翠)",
        "禁止一级神，开放悖论种、四灾与洗翠形态的 6 选 4 朱紫双打规则。",
        "Scarlet/Violet VGC 2023 Reg D (No Restricted, Paradox + Treasures of Ruin + Hisui legal, Terastallization).",
    ),
    "gen9vgc2023regc": (
        "Gen 9 VGC 2023 Reg C (帕底亚图鉴+四灾)",
        "仅限帕底亚图鉴（含四灾、悖论种），无一级神 6 选 4 朱紫官方规则。",
        "Scarlet/Violet VGC 2023 Reg C (Paldea Dex + Ruin Quartet + Paradox, No Restricted).",
    ),
    "gen9doublesou": (
        "Gen 9 Doubles OU (Smogon 6v6 双打分级)",
        "Smogon 6v6 朱紫双打标准分级，禁用 DUber 一级神、踩影与发号施令。",
        "Smogon Gen 9 6v6 Doubles OU tier banning DUber, Shadow Tag, and Commander.",
    ),
    "gen9doublesubers": (
        "Gen 9 Doubles Ubers (6v6 无限制双打)",
        "Smogon 6v6 无一级神数量限制的朱紫双打环境。",
        "Smogon Gen 9 6v6 Doubles Ubers unrestricted format.",
    ),
    "gen9doublesuu": (
        "Gen 9 Doubles UU (6v6 次级双打)",
        "禁用 Doubles OU 高使用率宝可梦的 6v6 朱紫双打分级。",
        "Smogon Gen 9 6v6 Doubles UU tier.",
    ),
    "gen94v4doublesdraft": (
        "Gen 9 4v4 Doubles Draft (6选4 自定义双打)",
        "6 选 4、50 级、道具条款的灵活 VGC 风格朱紫自定义双打环境。",
        "Gen 9 4v4 Doubles Draft format with Lv.50 and Item Clause.",
    ),
}

RESTRICTED_SPECIES_BASES = {
    "mewtwo", "lugia", "hooh", "kyogre", "groudon", "rayquaza", "dialga", "palkia",
    "giratina", "reshiram", "zekrom", "kyurem", "xerneas", "yveltal", "zygarde",
    "cosmog", "cosmoem", "solgaleo", "lunala", "necrozma", "zacian", "zamazenta",
    "eternatus", "calyrex", "koraidon", "miraidon", "terapagos",
}

FORME_ZH_MAP: dict[str, str] = {
    "Alola": "阿罗拉",
    "Alola-Totem": "阿罗拉-霸主",
    "Galar": "伽勒尔",
    "Galar-Zen": "伽勒尔-达摩模式",
    "Hisui": "洗翠",
    "Paldea": "帕底亚",
    "Paldea-Combat": "帕底亚-斗战种",
    "Paldea-Blaze": "帕底亚-火炽种",
    "Paldea-Aqua": "帕底亚-水澜种",
    "Mega": "超级",
    "Mega-X": "超级X",
    "Mega-Y": "超级Y",
    "Mega-Z": "超级Z",
    "M-Mega": "雄性-超级",
    "F-Mega": "雌性-超级",
    "Original-Mega": "500年前-超级",
    "Curly-Mega": "上弓-超级",
    "Droopy-Mega": "下垂-超级",
    "Stretchy-Mega": "平挺-超级",
    "Primal": "原始回归",
    "Gmax": "超极巨化",
    "Totem": "霸主",
    "Origin": "起源",
    "Therian": "灵兽",
    "Incarnate": "化身",
    "Crowned": "王之形态",
    "Rapid-Strike": "连击流",
    "Rapid-Strike-Gmax": "连击流-超极巨",
    "Single-Strike": "一击流",
    "Shadow": "骑黑马",
    "Ice": "骑白马",
    "Wellspring": "水井面具",
    "Hearthflame": "火灶面具",
    "Cornerstone": "础石面具",
    "Teal": "碧草面具",
    "Wellspring-Tera": "水井面具-太晶",
    "Hearthflame-Tera": "火灶面具-太晶",
    "Cornerstone-Tera": "础石面具-太晶",
    "Teal-Tera": "碧草面具-太晶",
    "Bloodmoon": "赫月",
    "Terastal": "太晶形态",
    "Stellar": "星晶形态",
    "Dusk-Mane": "黄昏之鬃",
    "Dawn-Wings": "拂晓之翼",
    "Ultra": "究极",
    "White": "焰白",
    "Black": "暗黑",
    "Attack": "攻击形态",
    "Defense": "防御形态",
    "Speed": "速度形态",
    "Wash": "清洗",
    "Heat": "加热",
    "Frost": "结冰",
    "Fan": "旋转",
    "Mow": "切割",
    "Sandy": "砂土蓑衣",
    "Trash": "垃圾蓑衣",
    "Sunshine": "晴天形态",
    "Sunny": "太阳",
    "Rainy": "雨水",
    "Snowy": "雪云",
    "Sky": "天空形态",
    "Zen": "达摩模式",
    "Blue-Striped": "蓝条纹",
    "White-Striped": "白条纹",
    "Resolute": "觉悟",
    "Pirouette": "舞步",
    "Burn": "火焰卡带",
    "Chill": "冰冻卡带",
    "Douse": "水流卡带",
    "Shock": "闪电卡带",
    "Ash": "小智版",
    "Bond": "羁绊",
    "Blade": "刀剑形态",
    "Small": "小尺寸",
    "Large": "大尺寸",
    "Super": "特大尺寸",
    "10%": "10%形态",
    "Complete": "完全体",
    "Unbound": "解放",
    "Pom-Pom": "啪滋啪滋",
    "Pa'u": "呼拉呼拉",
    "Sensu": "轻盈轻盈",
    "Midnight": "黑夜",
    "Dusk": "黄昏",
    "School": "鱼群",
    "Meteor": "流星",
    "Busted": "现形",
    "Busted-Totem": "现形-霸主",
    "Original": "初始帽",
    "Hoenn": "丰缘帽",
    "Sinnoh": "神奥帽",
    "Unova": "合众帽",
    "Kalos": "卡洛斯帽",
    "Partner": "就决定是你了帽",
    "World": "世界帽",
    "Starter": "搭档",
    "Cosplay": "换装",
    "Rock-Star": "摇滚",
    "Belle": "贵妇",
    "Pop-Star": "偶像",
    "PhD": "博士",
    "Libre": "摔角手",
    "Low-Key": "低调",
    "Low-Key-Gmax": "低调-超极巨",
    "Noice": "解冻头",
    "Hangry": "空腹花纹",
    "F": "雌性",
    "M": "雄性",
    "Antique": "真品",
    "Masterpiece": "杰作",
    "Artisan": "高档货",
    "Four": "四口",
    "Three-Segment": "三节",
    "Hero": "全能形态",
    "Droopy": "下垂",
    "Stretchy": "平挺",
    "Curly": "上弓",
    "Blue": "蓝色羽毛",
    "Yellow": "黄色羽毛",
    "White": "白色羽毛",
    "Roaming": "徒步形态",
    "Eternamax": "无极巨化",
    "Dada": "阿爸",
    "Pokeball": "球球花纹",
    "Fancy": "幻彩花纹",
    "Spiky-eared": "刺刺耳",
    "Eternal": "永恒之花",
    "Gulping": "一口吞",
    "Gorging": "大口吞",
    "Crowned": "剑/盾之王",
    "Normal": "一般", "Fire": "火", "Water": "水", "Electric": "电", "Grass": "草",
    "Ice": "冰", "Fighting": "格斗", "Poison": "毒", "Ground": "地面", "Flying": "飞行",
    "Psychic": "超能力", "Bug": "虫", "Rock": "岩石", "Ghost": "幽灵", "Dragon": "龙",
    "Dark": "恶", "Steel": "钢", "Fairy": "妖精",
}

SPECIAL_ITEM_ZH: dict[str, str] = {
    "mail": "邮件",
    "berry": "树果(初代)",
    "bitterberry": "苦涩果",
    "burntberry": "烧焦果",
    "goldberry": "黄金果",
    "iceberry": "冰冻果",
    "mintberry": "薄荷果",
    "miracleberry": "奇迹果",
    "mysteryberry": "神秘果",
    "przcureberry": "解麻果",
    "psncureberry": "解毒果",
    "berserkgene": "破坏基因",
    "pinkbow": "粉红丝带",
    "polkadotbow": "圆点丝带",
    "crucibellite": "坩埚石",
    "drashberry": "德拉果",
    "eggantberry": "茄子果",
    "ginemaberry": "基内果",
    "kuoberry": "库欧果",
    "ninikuberry": "蒜头果",
    "nutpeaberry": "坚豆果",
    "pumkinberry": "南瓜果",
    "stribberry": "条纹果",
    "topoberry": "托波果",
    "tougaberry": "辣椒果",
    "yagoberry": "亚戈果",
}

SPECIAL_ABILITY_ZH: dict[str, str] = {
    "noability": "无特性",
    "auraguard": "波导防护",
    "dragonize": "龙皮肤",
    "eelevate": "鳗鳗高升",
    "firemane": "火焰鬃毛",
    "megasol": "超级日光",
    "piercingdrill": "贯穿钻",
    "specialorder": "特别指令",
    "spicyspray": "辣椒喷发",
    "mountaineer": "登山家",
    "persistent": "持久",
    "rebound": "反弹",
}

CHAMPIONS_NEW_ABILITIES_META: dict[str, tuple[str, str, str]] = {
    "auraguard": (
        "波导防护",
        "《宝可梦冠军》新特性：受到直接接触类招式的伤害减半（超级路卡利欧Z 专属）。",
        "Pokémon Champions new ability: This Pokémon receives 1/2 damage from contact moves (Mega Lucario Z).",
    ),
    "dragonize": (
        "龙皮肤",
        "《宝可梦冠军》新特性：自身使出的一般属性招式变为龙属性，且威力提升至 1.2 倍（超级大力鳄 专属）。",
        "Pokémon Champions new ability: Normal-type moves become Dragon-type and gain 1.2× power (Mega Feraligatr).",
    ),
    "eelevate": (
        "鳗鳗高升",
        "《宝可梦冠军》新特性：免疫地面属性招式与钉子；每次击倒对手时，自身最高的一项能力提升 1 级（超级麻麻鳗鱼王 专属）。",
        "Pokémon Champions new ability: Immune to Ground moves & hazards; +1 to highest stat upon KO (Mega Eelektross).",
    ),
    "firemane": (
        "火焰鬃毛",
        "《宝可梦冠军》新特性：使用火属性攻击招式时，自身的攻击或特攻提升至 1.5 倍（超级火炎狮 专属）。",
        "Pokémon Champions new ability: Offensive stat is multiplied by 1.5× when using Fire-type attacks (Mega Pyroar).",
    ),
    "megasol": (
        "超级日光",
        "《宝可梦冠军》新特性：自身使出招式时始终视同场上处于大晴天天气（日光束免蓄力、火系增伤、水系减伤等；超级大竺葵 专属）。",
        "Pokémon Champions new ability: Moves execute as if harsh Sunlight were active (Mega Meganium).",
    ),
    "piercingdrill": (
        "贯穿钻",
        "《宝可梦冠军》新特性：直接接触类招式可穿透对手的守住类防护招式，并造成原本 1/4 的伤害（超级龙头地鼠 专属）。",
        "Pokémon Champions new ability: Contact moves bypass Protect and deal 1/4 of their usual damage (Mega Excadrill).",
    ),
    "specialorder": (
        "特别指令",
        "《宝可梦冠军》新特性：登场时自身的特攻提升 1 级（超级米立龙 专属）。",
        "Pokémon Champions new ability: On switch-in, raises this Pokémon's Sp. Atk by 1 stage (Mega Tatsugiri).",
    ),
    "spicyspray": (
        "辣椒喷发",
        "《宝可梦冠军》新特性：受到攻击招式命中时，使攻击方陷入灼伤状态（超级狠辣椒 专属）。",
        "Pokémon Champions new ability: When hit by an attack, inflicts Burn on the attacker (Mega Scovillain).",
    ),
}

CHAMPIONS_ABILITY_TWEAK_NOTES: dict[str, tuple[str, str]] = {
    "healer": ("（Champions 调整：回合结束治愈队友异常概率提升至 50%）", " (Champions: 50% heal trigger chance)"),
    "runaway": ("（Champions 调整：免疫捉住/禁止替换效果，可自由轮换）", " (Champions: immune to trapping effects)"),
    "stalwart": ("（Champions 调整：除无视吸引目标外还可穿透替身）", " (Champions: also bypasses Substitute)"),
    "flashfire": ("（Champions 调整：引火激活后火系招式威力提升 1.5×）", " (Champions: updated Flash Fire 1.5× boost)"),
}

COLOR_ZH_MAP: dict[str, str] = {
    "Black": "黑色", "Blue": "蓝色", "Brown": "棕色", "Gray": "灰色", "Green": "绿色",
    "Pink": "粉色", "Purple": "紫色", "Red": "红色", "White": "白色", "Yellow": "黄色",
}

EGG_GROUP_ZH_MAP: dict[str, str] = {
    "Monster": "怪兽", "Water 1": "水中1", "Water 2": "水中2", "Water 3": "水中3",
    "Bug": "虫", "Flying": "飞行", "Field": "陆上", "Fairy": "妖精", "Grass": "植物",
    "Human-Like": "人形", "Mineral": "矿物", "Amorphous": "不定形", "Ditto": "百变怪",
    "Dragon": "龙", "Undiscovered": "未发现",
}

NATURE_META: list[tuple[str, str, str, str]] = [
    ("Hardy", "勤奋", "", ""),
    ("Lonely", "怕寂寞", "atk", "def"),
    ("Brave", "勇敢", "atk", "spe"),
    ("Adamant", "固执", "atk", "spa"),
    ("Naughty", "顽皮", "atk", "spd"),
    ("Bold", "大胆", "def", "atk"),
    ("Docile", "坦率", "", ""),
    ("Relaxed", "悠闲", "def", "spe"),
    ("Impish", "淘气", "def", "spa"),
    ("Lax", "乐天", "def", "spd"),
    ("Timid", "胆小", "spe", "atk"),
    ("Hasty", "急躁", "spe", "def"),
    ("Serious", "认真", "", ""),
    ("Jolly", "爽朗", "spe", "spa"),
    ("Naive", "天真", "spe", "spd"),
    ("Modest", "内敛", "spa", "atk"),
    ("Mild", "慢吞吞", "spa", "def"),
    ("Quiet", "冷静", "spa", "spe"),
    ("Bashful", "害羞", "", ""),
    ("Rash", "马虎", "spa", "spd"),
    ("Calm", "温和", "spd", "atk"),
    ("Gentle", "温顺", "spd", "def"),
    ("Sassy", "自大", "spd", "spe"),
    ("Careful", "慎重", "spd", "spa"),
    ("Quirky", "浮躁", "", ""),
]

TYPES_18 = [
    "Normal", "Fire", "Water", "Electric", "Grass", "Ice",
    "Fighting", "Poison", "Ground", "Flying", "Psychic", "Bug",
    "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy",
]


def _dex_num_to_gen(num: int, forme: str, *, is_champions_new_mega: bool = False) -> int:
    if is_champions_new_mega:
        return 9
    f_low = (forme or "").lower()
    if "paldea" in f_low or "bloodmoon" in f_low or "stellar" in f_low or "terastal" in f_low or "wellspring" in f_low or "hearthflame" in f_low or "cornerstone" in f_low:
        return 9
    if "hisui" in f_low or "galar" in f_low or "gmax" in f_low or "crowned" in f_low or "rapid-strike" in f_low:
        return 8
    if "alola" in f_low or "totem" in f_low:
        return 7
    if "mega" in f_low or "primal" in f_low:
        return 6
    if num <= 151:
        return 1
    if num <= 251:
        return 2
    if num <= 386:
        return 3
    if num <= 493:
        return 4
    if num <= 649:
        return 5
    if num <= 721:
        return 6
    if num <= 809:
        return 7
    if num <= 905:
        return 8
    return 9


def _calc_lv50_speed_tiers(base_spe: int) -> dict[str, int]:
    def _stat(iv: int, ev: int, mult: float) -> int:
        core = math.floor(((2 * base_spe + iv + ev // 4) * 50) / 100) + 5
        return math.floor(core * mult)

    max_plus = _stat(31, 252, 1.1)
    return {
        "min_0iv": _stat(0, 0, 0.9),
        "neutral_0ev": _stat(31, 0, 1.0),
        "max_252ev": _stat(31, 252, 1.0),
        "max_plus": max_plus,
        "scarf_max": math.floor(max_plus * 1.5),
    }


def _calc_champions_sp_speed_tiers(base_spe: int) -> dict[str, int]:
    """Exact Pokémon Champions Lv.50 Speed Tiers using SP formula: floor((Base + SP + 20) * Nature)."""
    def _sp_stat(sp: int, mult: float) -> int:
        return math.floor((base_spe + sp + 20) * mult)

    max_plus = _sp_stat(32, 1.1)
    return {
        "min_0sp": _sp_stat(0, 0.9),
        "neutral_0sp": _sp_stat(0, 1.0),
        "max_32sp": _sp_stat(32, 1.0),
        "max_plus": max_plus,
        "scarf_max": math.floor(max_plus * 1.5),
    }


def _resolve_pokemon_zh(p: dict[str, Any]) -> str:
    # Clean up any legacy '·' artifacts on Mega-Z / compound Mega forms first
    base_name = p.get("base_species") or p["name"]
    forme = p.get("forme") or ""
    if forme in {"Mega-Z", "M-Mega", "F-Mega", "Original-Mega", "Curly-Mega", "Droopy-Mega", "Stretchy-Mega"}:
        base_zh, _ = get_species_pair(base_name)
        if (not base_zh or not any("\u4e00" <= c <= "\u9fff" for c in base_zh)) and p.get("base_zh_sd"):
            base_zh = str(p["base_zh_sd"])
        return f"{base_zh}-{FORME_ZH_MAP[forme]}"

    # 1. Exact lexicon overlay / PokeAPI
    sp_zh, sp_en = get_species_pair(p["name"])
    if sp_zh and sp_zh != sp_en and any("\u4e00" <= c <= "\u9fff" for c in sp_zh) and "·" not in sp_zh:
        return sp_zh
    # 2. Showdown zh-cn direct name
    if p.get("zh_sd") and any("\u4e00" <= c <= "\u9fff" for c in p["zh_sd"]):
        return str(p["zh_sd"])
    # 3. Synthesize from Base Species Chinese + Forme Chinese
    base_zh, _ = get_species_pair(base_name)
    if (not base_zh or not any("\u4e00" <= c <= "\u9fff" for c in base_zh)) and p.get("base_zh_sd"):
        base_zh = str(p["base_zh_sd"])
    if not forme:
        return base_zh or p["name"]

    # Special named forms
    if base_name == "Zacian" and forme == "Crowned":
        return "苍响-剑之王"
    if base_name == "Zamazenta" and forme == "Crowned":
        return "藏玛然特-盾之王"
    if base_name == "Calyrex" and forme == "Ice":
        return "蕾冠王-骑白马"
    if base_name == "Calyrex" and forme == "Shadow":
        return "蕾冠王-骑黑马"

    if forme in FORME_ZH_MAP:
        f_zh = FORME_ZH_MAP[forme]
        return f"{base_zh}-{f_zh}"

    # Split compound forme like "Alola-Totem" or "Rapid-Strike-Gmax"
    parts_zh = []
    for tok in forme.split("-"):
        parts_zh.append(FORME_ZH_MAP.get(tok, tok))
    return f"{base_zh}-{'-'.join(parts_zh)}"


def _resolve_move_zh(m: dict[str, Any]) -> str:
    mz, me = get_move_pair(m["name"])
    if mz and mz != me and any("\u4e00" <= c <= "\u9fff" for c in mz):
        return mz
    if m.get("zh_sd") and any("\u4e00" <= c <= "\u9fff" for c in m["zh_sd"]):
        return str(m["zh_sd"])
    if m["name"].startswith("Hidden Power "):
        t_part = m["name"].replace("Hidden Power ", "").strip()
        tz, _ = get_type_pair(t_part)
        return f"觉醒力量-{tz}"
    return mz or m["name"]


def _resolve_item_zh(it: dict[str, Any]) -> str:
    iz, ie = get_item_pair(it["name"])
    if iz and iz != ie and any("\u4e00" <= c <= "\u9fff" for c in iz):
        return iz
    if it.get("zh_sd") and any("\u4e00" <= c <= "\u9fff" for c in it["zh_sd"]):
        return str(it["zh_sd"])
    if it["id"] in SPECIAL_ITEM_ZH:
        return SPECIAL_ITEM_ZH[it["id"]]
    if it["name"].endswith(" TR"):
        return f"招式纪录 {it['name']}"
    return iz or it["name"]


def _resolve_ability_zh(ab: dict[str, Any]) -> str:
    if ab["id"] in CHAMPIONS_NEW_ABILITIES_META:
        return CHAMPIONS_NEW_ABILITIES_META[ab["id"]][0]
    if ab["id"] in SPECIAL_ABILITY_ZH:
        return SPECIAL_ABILITY_ZH[ab["id"]]
    az, ae = get_ability_pair(ab["name"])
    if az and az != ae and any("\u4e00" <= c <= "\u9fff" for c in az):
        return az
    if ab.get("zh_sd") and any("\u4e00" <= c <= "\u9fff" for c in ab["zh_sd"]):
        return str(ab["zh_sd"])
    return az or ab["name"]


def _synthesize_move_desc_zh(m: dict[str, Any], type_zh: str) -> str:
    cat_zh = {"Physical": "物理", "Special": "特殊", "Status": "变化"}.get(m["category"], m["category"])
    bp = int(m.get("base_power") or 0)
    acc = int(m.get("accuracy") or 100)
    prio = int(m.get("priority") or 0)
    parts = [f"{type_zh}属性{cat_zh}招式"]
    if bp > 0:
        parts.append(f"威力 {bp}")
    parts.append(f"命中 {acc}%" if acc < 100 else "必中/100%命中")
    if prio != 0:
        parts.append(f"优先度 {prio:+d}")
    if m.get("target") in {"allAdjacentFoes", "allAdjacent", "all"}:
        parts.append("范围攻击")
    if m.get("will_crit"):
        parts.append("必定击中要害")
    return "，".join(parts) + "。"


def _synthesize_item_desc_zh(it: dict[str, Any], name_zh: str) -> str:
    if it.get("is_berry"):
        return f"{name_zh}：携带型树果道具，满足触发条件时自动食用生效。"
    if it.get("is_choice"):
        return f"{name_zh}：讲究系列强化道具，大幅提升能力但会锁定首次使用的招式。"
    return f"{name_zh}：宝可梦对战携带道具（投掷威力 {int(it.get('fling_power') or 0)}）。"


def _extract_showdown_raw_json(showdown_dir: Path) -> dict[str, Any]:
    """Run a single fast Node.js script to dump Showdown's compiled Gen 9 + Champions data modules to JSON."""
    node_script = r"""
const {Pokedex} = require('./dist/data/pokedex.js');
const {Moves} = require('./dist/data/moves.js');
const {Items} = require('./dist/data/items.js');
const {Abilities} = require('./dist/data/abilities.js');
const {FormatsData} = require('./dist/data/formats-data.js');
const {Learnsets} = require('./dist/data/learnsets.js');
const {Formats} = require('./dist/config/formats.js');
const {TypeChart} = require('./dist/data/typechart.js');
const {MovesText} = require('./dist/data/text/moves.js');
const {ItemsText} = require('./dist/data/text/items.js');
const {AbilitiesText} = require('./dist/data/text/abilities.js');
const zhMoves = (require('./dist/data/text/zh-cn/moves.js').MovesText) || {};
const zhItems = (require('./dist/data/text/zh-cn/items.js').ItemsText) || {};
const zhAbilities = (require('./dist/data/text/zh-cn/abilities.js').AbilitiesText) || {};
const zhPokedex = (require('./dist/data/text/zh-cn/pokedex.js').PokedexText) || {};

// Pokémon Champions (Reg M-D & Reg M-B) compiled mods
const ChampFD = (require('./dist/data/mods/champions/formats-data.js').FormatsData) || {};
const ChampMBFD = (require('./dist/data/mods/championsregmb/formats-data.js').FormatsData) || {};
const ChampLS = (require('./dist/data/mods/champions/learnsets.js').Learnsets) || {};
const ChampItems = (require('./dist/data/mods/champions/items.js').Items) || {};
const ChampAbilities = (require('./dist/data/mods/champions/abilities.js').Abilities) || {};
const ChampMoves = (require('./dist/data/mods/champions/moves.js').Moves) || {};

const toId = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]/g, '');

const pokemon = [];
let champMDCount = 0, champMDMegaCount = 0, champMBCount = 0, champMBMegaCount = 0;
for (const [id, p] of Object.entries(Pokedex)) {
  if (!p || !p.name || !p.num || p.num <= 0 || p.isNonstandard === 'CAP' || p.isNonstandard === 'Custom') continue;
  const baseId = toId(p.baseSpecies || p.name);
  const formeId = p.forme ? toId(p.forme) : '';
  const spriteId = p.baseSpecies && formeId ? `${baseId}-${formeId}` : baseId;
  const fd = FormatsData[id] || {};
  const cfd = ChampFD[id] || {};
  const cmbfd = ChampMBFD[id] || {};
  const baseNs = fd.isNonstandard || p.isNonstandard || '';
  const isMega = Boolean(p.forme && p.forme.includes('Mega'));
  const isChampNewMega = Boolean(isMega && baseNs === 'Future');

  const mdNs = (id in ChampFD) ? (cfd.isNonstandard || '') : baseNs;
  const mdTier = (id in ChampFD) ? (cfd.tier || '') : (fd.tier || '');
  const isChampMDLegal = Boolean(!mdNs && mdTier && mdTier !== 'Illegal' && mdTier !== 'Unreleased' && mdTier !== 'Future');

  const mbNs = (id in ChampMBFD) ? (cmbfd.isNonstandard || '') : mdNs;
  const mbTier = (id in ChampMBFD) ? (cmbfd.tier || '') : mdTier;
  const isChampMBLegal = Boolean(!mbNs && mbTier && mbTier !== 'Illegal' && mbTier !== 'Unreleased' && mbTier !== 'Future');

  if (isChampMDLegal) {
    champMDCount++;
    if (isMega) champMDMegaCount++;
  }
  if (isChampMBLegal) {
    champMBCount++;
    if (isMega) champMBMegaCount++;
  }

  const lsObj = (Learnsets[id] && Learnsets[id].learnset) || (Learnsets[baseId] && Learnsets[baseId].learnset) || {};
  const gen9Moves = Object.entries(lsObj)
    .filter(([_, sources]) => Array.isArray(sources) && sources.some(src => String(src).startsWith('9')))
    .map(([mid]) => mid);
  const allMoves = gen9Moves.length ? gen9Moves : Object.keys(lsObj);

  const champLsObj = (ChampLS[id] && ChampLS[id].learnset) || (ChampLS[baseId] && ChampLS[baseId].learnset) || null;
  const champMoves = champLsObj ? Object.keys(champLsObj) : allMoves;

  const abilitySlots = Object.entries(p.abilities || {}).map(([slot, name]) => ({slot, name}));
  let evoCond = '';
  if (p.evoLevel) evoCond = `Lv.${p.evoLevel}`;
  else if (p.evoItem) evoCond = p.evoItem;
  else if (p.evoCondition) evoCond = p.evoCondition;
  else if (p.evoMove) evoCond = p.evoMove;
  else if (p.evoType) evoCond = p.evoType;

  pokemon.push({
    id,
    num: p.num,
    name: p.name,
    zh_sd: (zhPokedex[id] && zhPokedex[id].name) || '',
    base_zh_sd: (zhPokedex[baseId] && zhPokedex[baseId].name) || '',
    base_species: p.baseSpecies || p.name,
    base_id: baseId,
    forme: p.forme || '',
    sprite_id: spriteId,
    types: p.types || [],
    baseStats: p.baseStats || {hp:80,atk:80,def:80,spa:80,spd:80,spe:80},
    ability_slots: abilitySlots,
    heightm: p.heightm || 0,
    weightkg: p.weightkg || 0,
    color: p.color || '',
    egg_groups: p.eggGroups || [],
    gender: p.gender || '',
    gender_ratio: p.genderRatio || null,
    prevo: p.prevo || '',
    evos: p.evos || [],
    evo_condition: evoCond,
    other_formes: p.otherFormes || [],
    required_items: p.requiredItems || (p.requiredItem ? [p.requiredItem] : []),
    tags: p.tags || [],
    tier: fd.tier || '',
    doubles_tier: fd.doublesTier || '',
    is_nonstandard: baseNs,
    is_mega: isMega,
    is_champions_new_mega: isChampNewMega,
    is_champions_legal: isChampMDLegal,
    is_champions_regmb_legal: isChampMBLegal,
    champions_tier: mdTier || (mdNs || ''),
    gen9_learnset: allMoves,
    champions_learnset: champMoves,
  });
}

const moves = [];
for (const [id, m] of Object.entries(Moves)) {
  if (!m || !m.name || m.isNonstandard === 'CAP' || m.isMax || m.isZ) continue;
  const txt = MovesText[id] || {};
  const zht = zhMoves[id] || {};
  const cm = ChampMoves[id] || {};
  const cNs = ('isNonstandard' in cm) ? (cm.isNonstandard || '') : (m.isNonstandard || '');
  const isChampLegal = !cNs;
  const baseBp = m.basePower || 0;
  const baseAcc = m.accuracy === true ? 100 : (typeof m.accuracy === 'number' ? m.accuracy : 100);
  const basePp = m.pp || 0;
  const champBp = cm.basePower !== undefined ? cm.basePower : baseBp;
  const champAcc = cm.accuracy !== undefined ? (cm.accuracy === true ? 100 : cm.accuracy) : baseAcc;
  const rawChampPp = cm.pp !== undefined ? cm.pp : basePp;
  const champPp = rawChampPp > 20 ? 20 : rawChampPp;
  const unlockedInChamp = (cm.isNonstandard === null && Boolean(m.isNonstandard));

  const diffZh = [], diffEn = [];
  if (unlockedInChamp) { diffZh.push('Champions 回归招式'); diffEn.push('Returning in Champions'); }
  if (cm.basePower !== undefined && cm.basePower !== baseBp) { diffZh.push(`威力 ${baseBp}→${cm.basePower}`); diffEn.push(`BP ${baseBp}->${cm.basePower}`); }
  if (cm.accuracy !== undefined && champAcc !== baseAcc) { diffZh.push(`命中 ${baseAcc}%→${champAcc}%`); diffEn.push(`Acc ${baseAcc}%->${champAcc}%`); }
  if (cm.pp !== undefined && cm.pp !== basePp) { diffZh.push(`PP ${basePp}→${cm.pp}`); diffEn.push(`PP ${basePp}->${cm.pp}`); }
  else if (isChampLegal && basePp > 20) { diffZh.push(`PP上限 ${basePp}→20`); diffEn.push(`PP cap ${basePp}->20`); }
  if (cm.flags && cm.flags.slicing && !(m.flags && m.flags.slicing)) { diffZh.push('新增切割类标签'); diffEn.push('+Slicing flag'); }
  if (cm.secondary !== undefined) { diffZh.push('追加效果概率调整'); diffEn.push('Secondary effect adjusted'); }
  if (cm.condition || cm.onHit || cm.onTryHit || cm.onModifyMove || cm.onDisableMove) { diffZh.push('判定机制调整'); diffEn.push('Mechanics adjusted'); }
  const isChampChanged = Boolean(
    unlockedInChamp ||
    (cm.basePower !== undefined && cm.basePower !== baseBp) ||
    (cm.accuracy !== undefined && champAcc !== baseAcc) ||
    (cm.pp !== undefined && cm.pp !== basePp) ||
    cm.flags || cm.secondary !== undefined || cm.condition || cm.onHit || cm.onTryHit || cm.onModifyMove || cm.onDisableMove
  );

  let flinch = 0;
  if (m.secondary && m.secondary.volatileStatus === 'flinch') flinch = (m.secondary.chance || 100) / 100.0;
  moves.push({
    id,
    num: m.num || 0,
    name: m.name,
    zh_sd: zht.name || '',
    type: m.type || 'Normal',
    category: m.category || 'Status',
    base_power: baseBp,
    accuracy: baseAcc,
    pp: basePp,
    priority: m.priority || 0,
    target: m.target || 'normal',
    crit_ratio: m.critRatio || 1,
    will_crit: Boolean(m.willCrit),
    flinch_chance: flinch,
    short_desc_en: txt.shortDesc || m.shortDesc || '',
    desc_en: txt.desc || m.desc || txt.shortDesc || '',
    is_nonstandard: m.isNonstandard || '',
    is_champions_legal: isChampLegal,
    is_champions_changed: isChampChanged,
    champions_bp: champBp,
    champions_acc: champAcc,
    champions_pp: champPp,
    champions_note_zh: diffZh.join(' · '),
    champions_note_en: diffEn.join(' · '),
  });
}

const items = [];
for (const [id, it] of Object.entries(Items)) {
  if (!it || !it.name || it.isNonstandard === 'CAP' || it.isPokeball) continue;
  const txt = ItemsText[id] || {};
  const zht = zhItems[id] || {};
  const ci = ChampItems[id] || {};
  const cNs = ('isNonstandard' in ci) ? (ci.isNonstandard || '') : (it.isNonstandard || '');
  const isChampLegal = !cNs;
  const isMegaStone = Boolean(it.megaStone);
  const megaPairs = it.megaStone ? Object.entries(it.megaStone) : [];
  items.push({
    id,
    num: it.num || 0,
    name: it.name,
    zh_sd: zht.name || '',
    gen: it.gen || 9,
    is_berry: Boolean(it.isBerry),
    is_choice: Boolean(it.isChoice),
    is_mega_stone: isMegaStone,
    is_champions_legal: isChampLegal,
    mega_pairs: megaPairs,
    fling_power: (it.fling && it.fling.basePower) || 0,
    short_desc_en: txt.shortDesc || it.shortDesc || '',
    desc_en: txt.desc || it.desc || txt.shortDesc || '',
    is_nonstandard: it.isNonstandard || '',
  });
}

const abilities = [];
for (const [id, ab] of Object.entries(Abilities)) {
  if (!ab || !ab.name || ab.isNonstandard === 'CAP') continue;
  const txt = AbilitiesText[id] || {};
  const zht = zhAbilities[id] || {};
  const ca = ChampAbilities[id] || {};
  const cNs = ('isNonstandard' in ca) ? (ca.isNonstandard || '') : (ab.isNonstandard || '');
  const isChampLegal = !cNs;
  const isChampNew = Boolean(ab.isNonstandard === 'Future' || (ca.isNonstandard === null && ab.isNonstandard));
  abilities.push({
    id,
    num: ab.num || 0,
    name: ab.name,
    zh_sd: zht.name || '',
    rating: typeof ab.rating === 'number' ? ab.rating : 2.0,
    short_desc_en: txt.shortDesc || ab.shortDesc || '',
    desc_en: txt.desc || ab.desc || txt.shortDesc || '',
    is_nonstandard: ab.isNonstandard || '',
    is_champions_new: isChampNew,
    is_champions_legal: isChampLegal,
  });
}

const formats = [];
const ALLOW_EXTRA_CHAMP = new Set(['gen9championsbssregmd', 'gen9championsou']);
for (const f of Formats) {
  if (!f || !f.name) continue;
  const fid = toId(f.name);
  if (!fid.startsWith('gen9')) continue;
  const isChamp = fid.includes('champions');
  if (!/(vgc|doubles)/i.test(f.name) && !ALLOW_EXTRA_CHAMP.has(fid)) continue;
  if (/random|hackmons|custom|touhou|mixandmega|godlygift|stabmons|almostany/i.test(fid)) continue;
  formats.push({
    id: fid,
    name: f.name,
    mod: f.mod || 'gen9',
    game_type: f.gameType || 'doubles',
    ruleset: f.ruleset || [],
    banlist: f.banlist || [],
    restricted: f.restricted || [],
    is_champions: isChamp,
  });
}

const typeChart = {};
for (const [defType, info] of Object.entries(TypeChart)) {
  if (info && info.damageTaken) typeChart[defType] = info.damageTaken;
}

process.stdout.write(JSON.stringify({
  pokemon, moves, items, abilities, formats, typeChart,
  championsStats: {
    regmd_legal: champMDCount,
    regmd_megas: champMDMegaCount,
    regmb_legal: champMBCount,
    regmb_megas: champMBMegaCount,
  }
}));
"""
    run_kwargs: dict[str, Any] = {
        "cwd": str(showdown_dir),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "timeout": 45,
    }
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        run_kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    proc = subprocess.run(["node", "-e", node_script], **run_kwargs)
    if proc.returncode != 0:
        raise RuntimeError(f"Showdown extract failed: {proc.stderr.decode('utf-8', errors='replace')}")
    return json.loads(proc.stdout.decode("utf-8"))


def _compute_defensive_matchups(
    types_en: list[str], sd_type_chart: dict[str, dict[str, int]]
) -> dict[str, list[dict[str, str]]]:
    """Compute exact 4x, 2x, 0.5x, 0.25x, 0x defensive type matchups for a Pokemon."""
    # Showdown damageTaken codes: 0=neutral(1x), 1=weak(2x), 2=resist(0.5x), 3=immune(0x)
    code_mult = {0: 1.0, 1: 2.0, 2: 0.5, 3: 0.0}
    buckets: dict[str, list[dict[str, str]]] = {"4x": [], "2x": [], "0.5x": [], "0.25x": [], "0x": []}
    for atk_t in TYPES_18:
        mult = 1.0
        for def_t in types_en:
            dt_info = sd_type_chart.get(def_t.lower(), {})
            code = int(dt_info.get(atk_t, 0))
            mult *= code_mult.get(code, 1.0)
        tz, te = get_type_pair(atk_t)
        item = {"en": te, "zh": tz}
        if mult == 0.0:
            buckets["0x"].append(item)
        elif mult >= 3.9:
            buckets["4x"].append(item)
        elif mult >= 1.9:
            buckets["2x"].append(item)
        elif mult <= 0.26:
            buckets["0.25x"].append(item)
        elif mult <= 0.51:
            buckets["0.5x"].append(item)
    return buckets


def _load_team_dicts() -> list[dict[str, Any]]:
    """Combine core 6 starter teams + expanded multi-regulation teams."""
    all_teams: list[dict[str, Any]] = []

    core_path = PROJECT_ROOT / "data" / "teams" / "vgc_gen9_teams.py"
    spec1 = importlib.util.spec_from_file_location("vgc_gen9_teams", core_path)
    assert spec1 and spec1.loader
    mod1 = importlib.util.module_from_spec(spec1)
    spec1.loader.exec_module(mod1)
    for tid, info in mod1.SAMPLE_VGC_TEAMS.items():
        disp = info["display_name"]
        en_n = disp.split("(")[0].strip() if "(" in disp else disp
        zh_n = disp.split("(")[1].rstrip(")").strip() if "(" in disp else disp
        all_teams.append(
            {
                "team_id": tid,
                "display_name": disp,
                "name_zh": zh_n,
                "name_en": en_n,
                "archetype": info.get("archetype", "balance"),
                "regulation": "Reg G / I (单神)",
                "formats": ["gen9vgc2024regg", "gen9vgc2025regi"],
                "description_zh": f"官方标准单神体系（兼容 Reg G 与 Reg I）：{zh_n}。",
                "description_en": f"Single-Restricted staple (Reg G & Reg I legal): {en_n}.",
                "paste": info["paste"].strip(),
            }
        )

    multi_path = PROJECT_ROOT / "data" / "teams" / "multi_reg_teams.py"
    if multi_path.exists():
        spec2 = importlib.util.spec_from_file_location("multi_reg_teams", multi_path)
        assert spec2 and spec2.loader
        mod2 = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(mod2)
        for tid, info in mod2.MULTI_REGULATION_VGC_TEAMS.items():
            disp = str(info["display_name"])
            en_n = disp.split("(")[0].strip() if "(" in disp else disp
            zh_n = disp.split("(")[1].rstrip(")").strip() if "(" in disp else disp
            all_teams.append(
                {
                    "team_id": tid,
                    "display_name": disp,
                    "name_zh": zh_n,
                    "name_en": en_n,
                    "archetype": str(info.get("archetype", "balance")),
                    "regulation": str(info.get("regulation", "Reg I")),
                    "formats": list(info.get("formats", ["gen9vgc2025regi"])),
                    "description_zh": str(info.get("description_zh", "")),
                    "description_en": str(info.get("description_en", "")),
                    "paste": str(info["paste"]).strip(),
                }
            )
    return all_teams


def _classify_item_category(it: dict[str, Any]) -> str:
    iid = it["id"]
    if it.get("is_mega_stone"):
        return "megastone"
    if it["is_berry"]:
        return "berry"
    if it["is_choice"] or iid in {"choicespecs", "choiceband", "choicescarf"}:
        return "choice"
    if iid in {"focussash", "assaultvest", "covertcloak", "safetygoggles", "clearamulet", "rockyhelmet", "leftovers", "eviolite", "mentalherb", "whiteherb", "psychicseed", "electricseed", "grassyseed", "mistyseed", "abilityshield"}:
        return "defensive"
    if iid in {"lifeorb", "boosterenergy", "weaknesspolicy", "loadeddice", "throatspray", "mysticwater", "charcoal", "miracleseed", "magnet", "fairyfeather", "blackglasses", "rustedsword", "rustedshield", "hearthflamemask", "wellspringmask", "cornerstonemask"}:
        return "offensive"
    return "other"


def _sync_lexicon_overlay(
    species_pairs: dict[str, dict[str, str]],
    move_pairs: dict[str, dict[str, str]],
    item_pairs: dict[str, dict[str, str]],
    ability_pairs: dict[str, dict[str, str]],
) -> None:
    """Merge newly resolved form/move/item/ability zh-en pairs back into offline pokemon_zh_en.json."""
    if not LEXICON_PATH.exists():
        return
    lex = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
    for cat, updates in (
        ("species", species_pairs),
        ("moves", move_pairs),
        ("items", item_pairs),
        ("abilities", ability_pairs),
    ):
        bucket = lex.setdefault(cat, {})
        for k, pair in updates.items():
            prev = bucket.get(k)
            if (
                prev is None
                or prev.get("zh") == prev.get("en")
                or "·" in str(prev.get("zh", ""))
                or (cat == "abilities" and k in CHAMPIONS_NEW_ABILITIES_META)
            ):
                bucket[k] = pair
    lex.setdefault("meta", {})["counts"] = {k: len(v) for k, v in lex.items() if isinstance(v, dict) and k != "meta"}
    LEXICON_PATH.write_text(json.dumps(lex, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def build_database(
    showdown_dir: Path = DEFAULT_SHOWDOWN_DIR,
    output_path: Path = DB_OUTPUT_PATH,
) -> dict[str, int]:
    raw = _extract_showdown_raw_json(showdown_dir)
    pokeapi_desc = (
        json.loads(POKEAPI_DESC_PATH.read_text(encoding="utf-8"))
        if POKEAPI_DESC_PATH.exists()
        else {"species": {}, "moves": {}, "items": {}, "abilities": {}}
    )
    sp_desc_map = pokeapi_desc.get("species", {})
    mv_desc_map = pokeapi_desc.get("moves", {})
    it_desc_map = pokeapi_desc.get("items", {})
    ab_desc_map = pokeapi_desc.get("abilities", {})
    sd_tc = raw.get("typeChart", {})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    conn = sqlite3.connect(str(output_path))
    cur = conn.cursor()

    cur.executescript(
        """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE pokemon (
            id TEXT PRIMARY KEY,
            num INTEGER NOT NULL,
            gen INTEGER NOT NULL,
            name_en TEXT NOT NULL,
            name_zh TEXT NOT NULL,
            base_species TEXT NOT NULL,
            forme TEXT NOT NULL,
            sprite_id TEXT NOT NULL,
            type1_en TEXT NOT NULL,
            type1_zh TEXT NOT NULL,
            type2_en TEXT NOT NULL,
            type2_zh TEXT NOT NULL,
            hp INTEGER NOT NULL,
            atk INTEGER NOT NULL,
            def INTEGER NOT NULL,
            spa INTEGER NOT NULL,
            spd INTEGER NOT NULL,
            spe INTEGER NOT NULL,
            bst INTEGER NOT NULL,
            abilities_json TEXT NOT NULL,
            tier TEXT NOT NULL,
            doubles_tier TEXT NOT NULL,
            is_restricted INTEGER NOT NULL,
            is_paradox INTEGER NOT NULL,
            is_sublegend INTEGER NOT NULL,
            is_nonstandard TEXT NOT NULL,
            is_mega INTEGER NOT NULL,
            is_champions_new_mega INTEGER NOT NULL,
            is_champions_legal INTEGER NOT NULL,
            is_champions_regmb_legal INTEGER NOT NULL,
            champions_tier TEXT NOT NULL,
            heightm REAL NOT NULL,
            weightkg REAL NOT NULL,
            color_en TEXT NOT NULL,
            color_zh TEXT NOT NULL,
            egg_groups_json TEXT NOT NULL,
            gender_ratio_json TEXT NOT NULL,
            prevo_en TEXT NOT NULL,
            prevo_zh TEXT NOT NULL,
            evos_json TEXT NOT NULL,
            evo_condition TEXT NOT NULL,
            other_formes_json TEXT NOT NULL,
            required_items_json TEXT NOT NULL,
            genus_zh TEXT NOT NULL,
            genus_en TEXT NOT NULL,
            flavor_zh TEXT NOT NULL,
            flavor_en TEXT NOT NULL,
            weaknesses_json TEXT NOT NULL,
            speed_tiers_json TEXT NOT NULL,
            champions_speed_tiers_json TEXT NOT NULL,
            gen9_learnset_json TEXT NOT NULL,
            champions_learnset_json TEXT NOT NULL
        );
        CREATE INDEX idx_pokemon_num ON pokemon(num);
        CREATE INDEX idx_pokemon_bst ON pokemon(bst DESC);
        CREATE INDEX idx_pokemon_spe ON pokemon(spe DESC);
        CREATE INDEX idx_pokemon_gen ON pokemon(gen);
        CREATE INDEX idx_pokemon_champ ON pokemon(is_champions_legal, is_champions_new_mega, is_mega);

        CREATE TABLE moves (
            id TEXT PRIMARY KEY,
            num INTEGER NOT NULL,
            name_en TEXT NOT NULL,
            name_zh TEXT NOT NULL,
            type_en TEXT NOT NULL,
            type_zh TEXT NOT NULL,
            category TEXT NOT NULL,
            base_power INTEGER NOT NULL,
            accuracy INTEGER NOT NULL,
            pp INTEGER NOT NULL,
            priority INTEGER NOT NULL,
            target TEXT NOT NULL,
            is_spread INTEGER NOT NULL,
            is_protect INTEGER NOT NULL,
            is_speed_control INTEGER NOT NULL,
            crit_ratio INTEGER NOT NULL,
            will_crit INTEGER NOT NULL,
            flinch_chance REAL NOT NULL,
            vgc_common INTEGER NOT NULL,
            short_desc_en TEXT NOT NULL,
            desc_en TEXT NOT NULL,
            short_desc_zh TEXT NOT NULL,
            desc_zh TEXT NOT NULL,
            is_champions_legal INTEGER NOT NULL,
            is_champions_changed INTEGER NOT NULL,
            champions_bp INTEGER NOT NULL,
            champions_acc INTEGER NOT NULL,
            champions_pp INTEGER NOT NULL,
            champions_note_zh TEXT NOT NULL,
            champions_note_en TEXT NOT NULL
        );
        CREATE INDEX idx_moves_cat ON moves(category);
        CREATE INDEX idx_moves_vgc ON moves(vgc_common DESC, base_power DESC);

        CREATE TABLE items (
            id TEXT PRIMARY KEY,
            num INTEGER NOT NULL,
            name_en TEXT NOT NULL,
            name_zh TEXT NOT NULL,
            gen INTEGER NOT NULL,
            category TEXT NOT NULL,
            is_berry INTEGER NOT NULL,
            is_choice INTEGER NOT NULL,
            is_mega_stone INTEGER NOT NULL,
            is_champions_legal INTEGER NOT NULL,
            mega_target_en TEXT NOT NULL,
            mega_target_zh TEXT NOT NULL,
            fling_power INTEGER NOT NULL,
            vgc_common INTEGER NOT NULL,
            short_desc_en TEXT NOT NULL,
            desc_en TEXT NOT NULL,
            short_desc_zh TEXT NOT NULL,
            desc_zh TEXT NOT NULL
        );
        CREATE INDEX idx_items_vgc ON items(vgc_common DESC, name_en);
        CREATE INDEX idx_items_champ ON items(is_champions_legal, is_mega_stone);

        CREATE TABLE abilities (
            id TEXT PRIMARY KEY,
            num INTEGER NOT NULL,
            name_en TEXT NOT NULL,
            name_zh TEXT NOT NULL,
            rating REAL NOT NULL,
            vgc_common INTEGER NOT NULL,
            is_champions_new INTEGER NOT NULL,
            is_champions_legal INTEGER NOT NULL,
            short_desc_en TEXT NOT NULL,
            desc_en TEXT NOT NULL,
            short_desc_zh TEXT NOT NULL,
            desc_zh TEXT NOT NULL
        );
        CREATE INDEX idx_abilities_rating ON abilities(rating DESC);

        CREATE TABLE natures (
            id TEXT PRIMARY KEY,
            name_en TEXT NOT NULL,
            name_zh TEXT NOT NULL,
            plus_stat TEXT NOT NULL,
            minus_stat TEXT NOT NULL
        );

        CREATE TABLE type_chart (
            atk_type_en TEXT NOT NULL,
            atk_type_zh TEXT NOT NULL,
            def_type_en TEXT NOT NULL,
            def_type_zh TEXT NOT NULL,
            multiplier REAL NOT NULL,
            PRIMARY KEY (atk_type_en, def_type_en)
        );

        CREATE TABLE formats (
            id TEXT PRIMARY KEY,
            name_en TEXT NOT NULL,
            name_zh TEXT NOT NULL,
            mod TEXT NOT NULL,
            game_type TEXT NOT NULL,
            team_size INTEGER NOT NULL,
            picked_size INTEGER NOT NULL,
            level_cap INTEGER NOT NULL,
            restricted_limit INTEGER NOT NULL,
            ots_default INTEGER NOT NULL,
            is_champions INTEGER NOT NULL,
            gimmick TEXT NOT NULL,
            stat_system TEXT NOT NULL,
            legal_pokemon_count INTEGER NOT NULL,
            legal_mega_count INTEGER NOT NULL,
            ruleset_json TEXT NOT NULL,
            banlist_json TEXT NOT NULL,
            restricted_json TEXT NOT NULL,
            summary_zh TEXT NOT NULL,
            summary_en TEXT NOT NULL,
            priority_order INTEGER NOT NULL
        );

        CREATE TABLE teams (
            team_id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            name_zh TEXT NOT NULL,
            name_en TEXT NOT NULL,
            archetype TEXT NOT NULL,
            regulation TEXT NOT NULL,
            formats_json TEXT NOT NULL,
            species_json TEXT NOT NULL,
            description_zh TEXT NOT NULL,
            description_en TEXT NOT NULL,
            paste TEXT NOT NULL
        );
        """
    )

    lex_sp: dict[str, dict[str, str]] = {}
    lex_mv: dict[str, dict[str, str]] = {}
    lex_it: dict[str, dict[str, str]] = {}
    lex_ab: dict[str, dict[str, str]] = {}

    # Pre-index Pokemon zh names so evolution chains & other_formes link cleanly
    poke_zh_by_name: dict[str, str] = {}
    for p in raw["pokemon"]:
        poke_zh_by_name[p["name"]] = _resolve_pokemon_zh(p)

    # 1. Insert Pokemon
    for p in raw["pokemon"]:
        sp_zh = poke_zh_by_name[p["name"]]
        lex_sp[p["id"]] = {"en": p["name"], "zh": sp_zh}
        types = p["types"] or ["Normal"]
        t1_zh, t1_en = get_type_pair(types[0])
        t2_zh, t2_en = get_type_pair(types[1]) if len(types) > 1 else ("", "")
        bs = p["baseStats"]
        hp, atk, dfn, spa, spd, spe = int(bs["hp"]), int(bs["atk"]), int(bs["def"]), int(bs["spa"]), int(bs["spd"]), int(bs["spe"])
        bst = hp + atk + dfn + spa + spd + spe
        tags = set(p.get("tags") or [])
        base_id = p.get("base_id") or to_english_id("species", p["base_species"])
        is_res = 1 if ("Restricted Legendary" in tags or base_id in RESTRICTED_SPECIES_BASES) else 0
        is_para = 1 if "Paradox" in tags else 0
        is_sub = 1 if "Sub-Legendary" in tags else 0
        is_mega = 1 if p.get("is_mega") else 0
        is_champ_new_mega = 1 if p.get("is_champions_new_mega") else 0
        is_champ_legal = 1 if p.get("is_champions_legal") else 0
        is_champ_mb = 1 if p.get("is_champions_regmb_legal") else 0
        champ_tier = str(p.get("champions_tier") or "")
        gen = _dex_num_to_gen(int(p["num"]), p.get("forme", ""), is_champions_new_mega=bool(is_champ_new_mega))

        ab_pairs = []
        for ab_slot in p.get("ability_slots") or []:
            ab_name = ab_slot["name"]
            slot_k = str(ab_slot["slot"])
            ab_id = to_english_id("abilities", ab_name)
            if ab_id in CHAMPIONS_NEW_ABILITIES_META:
                az, ae = CHAMPIONS_NEW_ABILITIES_META[ab_id][0], ab_name
            else:
                az, ae = get_ability_pair(ab_name)
                if az == ae and ab_id in SPECIAL_ABILITY_ZH:
                    az = SPECIAL_ABILITY_ZH[ab_id]
            ab_pairs.append({"en": ae, "zh": az, "id": ab_id, "slot": slot_k, "is_hidden": slot_k == "H"})

        col_en = p.get("color") or ""
        col_zh = COLOR_ZH_MAP.get(col_en, col_en)
        egg_pairs = [{"en": eg, "zh": EGG_GROUP_ZH_MAP.get(eg, eg)} for eg in (p.get("egg_groups") or [])]

        if p.get("gender") == "N":
            g_ratio = {"N": 1.0}
        elif p.get("gender") == "M":
            g_ratio = {"M": 1.0, "F": 0.0}
        elif p.get("gender") == "F":
            g_ratio = {"M": 0.0, "F": 1.0}
        elif p.get("gender_ratio"):
            g_ratio = p["gender_ratio"]
        else:
            g_ratio = {"M": 0.5, "F": 0.5}

        prevo_en = p.get("prevo") or ""
        prevo_zh = poke_zh_by_name.get(prevo_en) or (get_species_pair(prevo_en)[0] if prevo_en else "")
        evos_list = [
            {"en": ev, "zh": poke_zh_by_name.get(ev) or get_species_pair(ev)[0], "id": to_english_id("species", ev)}
            for ev in (p.get("evos") or [])
        ]
        other_formes = [
            {"en": of, "zh": poke_zh_by_name.get(of) or get_species_pair(of)[0], "id": to_english_id("species", of)}
            for of in (p.get("other_formes") or [])
            if of in poke_zh_by_name
        ]
        req_items = [
            {"en": get_item_pair(ri)[1], "zh": get_item_pair(ri)[0], "id": to_english_id("items", ri)}
            for ri in (p.get("required_items") or [])
        ]

        sp_extra = sp_desc_map.get(base_id) or sp_desc_map.get(p["id"]) or {}
        genus_zh = sp_extra.get("genus_zh") or ""
        genus_en = sp_extra.get("genus_en") or ""
        base_flavor_zh = sp_extra.get("flavor_zh") or f"{sp_zh}（全国图鉴 #{int(p['num']):04d}），属性为{t1_zh}{('/' + t2_zh) if t2_zh else ''}，种族值总和 {bst}。"
        base_flavor_en = sp_extra.get("flavor_en") or f"{p['name']} (National Dex #{int(p['num']):04d}), {t1_en}{('/' + t2_en) if t2_en else ''} type, BST {bst}."
        if is_champ_new_mega:
            stone_zh = req_items[0]["zh"] if req_items else "对应进化石"
            stone_en = req_items[0]["en"] if req_items else "Mega Stone"
            ab_zh_lbl = "/".join(a["zh"] for a in ab_pairs) or "-"
            ab_en_lbl = "/".join(a["en"] for a in ab_pairs) or "-"
            reg_zh = "Reg M-B & M-D 可用" if is_champ_mb else ("Reg M-D 新增可用" if is_champ_legal else "传说 Z-A / 后续规则")
            reg_en = "Reg M-B & M-D Legal" if is_champ_mb else ("Reg M-D Expansion" if is_champ_legal else "Legends Z-A / Future")
            flavor_zh = f"【《宝可梦冠军》全新超级进化 · {reg_zh}】携带「{stone_zh}」触发超级进化，属性为{t1_zh}{('/' + t2_zh) if t2_zh else ''}，特性「{ab_zh_lbl}」，种族总和 {bst}。{base_flavor_zh}"
            flavor_en = f"[Pokémon Champions New Mega · {reg_en}] Mega Evolves via {stone_en} into {t1_en}{('/' + t2_en) if t2_en else ''} with {ab_en_lbl} (BST {bst}). {base_flavor_en}"
        else:
            flavor_zh = base_flavor_zh
            flavor_en = base_flavor_en

        weaknesses = _compute_defensive_matchups(types, sd_tc)
        speed_tiers = _calc_lv50_speed_tiers(spe)
        champ_speed_tiers = _calc_champions_sp_speed_tiers(spe)

        cur.execute(
            f"""INSERT OR REPLACE INTO pokemon VALUES ({','.join('?' for _ in range(52))})""",
            (
                p["id"], int(p["num"]), gen, p["name"], sp_zh, p["base_species"], p["forme"], p["sprite_id"],
                t1_en, t1_zh, t2_en, t2_zh, hp, atk, dfn, spa, spd, spe, bst,
                json.dumps(ab_pairs, ensure_ascii=False),
                p["tier"], p["doubles_tier"], is_res, is_para, is_sub, p["is_nonstandard"],
                is_mega, is_champ_new_mega, is_champ_legal, is_champ_mb, champ_tier,
                float(p.get("heightm") or 0.0), float(p.get("weightkg") or 0.0),
                col_en, col_zh,
                json.dumps(egg_pairs, ensure_ascii=False),
                json.dumps(g_ratio, ensure_ascii=False),
                prevo_en, prevo_zh,
                json.dumps(evos_list, ensure_ascii=False),
                str(p.get("evo_condition") or ""),
                json.dumps(other_formes, ensure_ascii=False),
                json.dumps(req_items, ensure_ascii=False),
                genus_zh, genus_en, flavor_zh, flavor_en,
                json.dumps(weaknesses, ensure_ascii=False),
                json.dumps(speed_tiers, ensure_ascii=False),
                json.dumps(champ_speed_tiers, ensure_ascii=False),
                json.dumps(p["gen9_learnset"], ensure_ascii=False),
                json.dumps(p["champions_learnset"], ensure_ascii=False),
            ),
        )

    # 2. Insert Moves
    spread_targets = {"allAdjacentFoes", "allAdjacent", "all"}
    protect_ids = {"protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap", "burningbulwark", "wideguard", "quickguard"}
    speed_ids = {"tailwind", "trickroom", "icywind", "electroweb", "thunderwave", "stringshot", "bulldoze", "scaryface"}
    for m in raw["moves"]:
        mz = _resolve_move_zh(m)
        lex_mv[m["id"]] = {"en": m["name"], "zh": mz}
        tz, te = get_type_pair(m["type"])
        desc_entry = mv_desc_map.get(m["id"]) or (mv_desc_map.get("hiddenpower") if m["id"].startswith("hiddenpower") else None) or {}
        zh_desc = desc_entry.get("zh") or _synthesize_move_desc_zh(m, tz)
        en_short = m["short_desc_en"] or desc_entry.get("en") or m["desc_en"] or ""
        en_full = m["desc_en"] or en_short
        cur.execute(
            f"""INSERT OR REPLACE INTO moves VALUES ({','.join('?' for _ in range(30))})""",
            (
                m["id"], int(m["num"]), m["name"], mz, te, tz, m["category"],
                int(m["base_power"]), int(m["accuracy"]), int(m["pp"]), int(m["priority"]), m["target"],
                1 if m["target"] in spread_targets else 0,
                1 if m["id"] in protect_ids else 0,
                1 if m["id"] in speed_ids else 0,
                int(m["crit_ratio"]), 1 if m["will_crit"] else 0, float(m["flinch_chance"]),
                1 if m["id"] in VGC_COMMON_MOVES else 0,
                en_short, en_full, zh_desc, zh_desc,
                1 if m.get("is_champions_legal") else 0,
                1 if m.get("is_champions_changed") else 0,
                int(m.get("champions_bp", m["base_power"])),
                int(m.get("champions_acc", m["accuracy"])),
                int(m.get("champions_pp", m["pp"])),
                str(m.get("champions_note_zh") or ""),
                str(m.get("champions_note_en") or ""),
            ),
        )

    # 3. Insert Items
    for it in raw["items"]:
        iz = _resolve_item_zh(it)
        lex_it[it["id"]] = {"en": it["name"], "zh": iz}
        cat = _classify_item_category(it)
        is_ms = 1 if it.get("is_mega_stone") else 0
        is_cl = 1 if it.get("is_champions_legal") else 0
        mega_pairs = it.get("mega_pairs") or []
        mega_target_en = ", ".join(tgt for _, tgt in mega_pairs)
        mega_target_zh = ", ".join(poke_zh_by_name.get(tgt, get_species_pair(tgt)[0]) for _, tgt in mega_pairs)
        desc_entry = it_desc_map.get(it["id"]) or {}
        if is_ms and mega_pairs:
            base_zh_list = "/".join(poke_zh_by_name.get(b, get_species_pair(b)[0]) for b, _ in mega_pairs)
            base_en_list = "/".join(b for b, _ in mega_pairs)
            zh_desc = f"《宝可梦冠军》超级石：让 {base_zh_list} 携带后，可在对战中通过全能手环超级进化为「{mega_target_zh}」（不可被拍落或戏法移除）。"
            en_short = it["short_desc_en"] or f"If held by {base_en_list}, allows Mega Evolution into {mega_target_en} (immune to Knock Off/Trick)."
        else:
            zh_desc = desc_entry.get("zh") or _synthesize_item_desc_zh(it, iz)
            en_short = it["short_desc_en"] or desc_entry.get("en") or it["desc_en"] or ""
        en_full = it["desc_en"] or en_short
        vgc_flag = 1 if (it["id"] in VGC_COMMON_ITEMS or (is_ms and is_cl)) else 0
        cur.execute(
            f"""INSERT OR REPLACE INTO items VALUES ({','.join('?' for _ in range(18))})""",
            (
                it["id"], int(it["num"]), it["name"], iz, int(it["gen"]), cat,
                1 if it["is_berry"] else 0, 1 if it["is_choice"] else 0,
                is_ms, is_cl, mega_target_en, mega_target_zh,
                int(it["fling_power"]), vgc_flag,
                en_short, en_full, zh_desc, zh_desc,
            ),
        )

    # 4. Insert Abilities
    for ab in raw["abilities"]:
        az = _resolve_ability_zh(ab)
        lex_ab[ab["id"]] = {"en": ab["name"], "zh": az}
        is_cnew = 1 if (ab.get("is_champions_new") or ab["id"] in CHAMPIONS_NEW_ABILITIES_META) else 0
        is_clegal = 1 if (ab.get("is_champions_legal") or is_cnew) else 0
        vgc_c = 1 if (float(ab["rating"]) >= 3.5 or is_cnew) else 0
        desc_entry = ab_desc_map.get(ab["id"]) or (ab_desc_map.get("asone") if ab["id"].startswith("asone") else None) or (ab_desc_map.get("embodyaspect") if ab["id"].startswith("embodyaspect") else None) or {}
        if ab["id"] in CHAMPIONS_NEW_ABILITIES_META:
            _, zh_desc, en_meta = CHAMPIONS_NEW_ABILITIES_META[ab["id"]]
            en_short = ab["short_desc_en"] or en_meta
            en_full = ab["desc_en"] or en_meta
        else:
            zh_desc = desc_entry.get("zh") or f"{az}：宝可梦特性（竞技评级 {float(ab['rating']):.1f}）。"
            en_short = ab["short_desc_en"] or desc_entry.get("en") or ab["desc_en"] or ""
            en_full = ab["desc_en"] or en_short
        if ab["id"] in CHAMPIONS_ABILITY_TWEAK_NOTES:
            tz_n, te_n = CHAMPIONS_ABILITY_TWEAK_NOTES[ab["id"]]
            zh_desc += tz_n
            en_short += te_n
            en_full += te_n
        cur.execute(
            f"""INSERT OR REPLACE INTO abilities VALUES ({','.join('?' for _ in range(12))})""",
            (
                ab["id"], int(ab["num"]), ab["name"], az, float(ab["rating"]), vgc_c,
                is_cnew, is_clegal,
                en_short, en_full, zh_desc, zh_desc,
            ),
        )

    # 5. Insert 25 Natures
    for nat_en, nat_zh, plus_s, minus_s in NATURE_META:
        cur.execute(
            "INSERT OR REPLACE INTO natures VALUES (?,?,?,?,?)",
            (nat_en.lower(), nat_en, nat_zh, plus_s, minus_s),
        )

    # 6. Insert 18x18 Type Chart
    code_mult = {0: 1.0, 1: 2.0, 2: 0.5, 3: 0.0}
    for atk_t in TYPES_18:
        atz, ate = get_type_pair(atk_t)
        for def_t in TYPES_18:
            dtz, dte = get_type_pair(def_t)
            code = int((sd_tc.get(def_t.lower()) or {}).get(atk_t, 0))
            cur.execute(
                "INSERT OR REPLACE INTO type_chart VALUES (?,?,?,?,?)",
                (ate, atz, dte, dtz, code_mult.get(code, 1.0)),
            )

    # 7. Insert Official Gen 9 VGC & Pokémon Champions Formats
    champ_stats = raw.get("championsStats") or {}
    priority_list = [
        "gen9championsvgc2026regmd",
        "gen9championsvgc2026regmb",
        "gen9vgc2025regi",
        "gen9vgc2024regg",
        "gen9championsvgc2026regmdbo3",
        "gen9championsvgc2026regmbbo3",
        "gen9championsdoublesou",
        "gen9vgc2023regd",
        "gen9vgc2023regc",
        "gen9doublesou",
        "gen9doublesubers",
        "gen9doublesuu",
        "gen9champions4v4doublesuu",
        "gen9champions4v4doublesdraft",
        "gen9championsbssregmd",
        "gen9championsou",
        "gen94v4doublesdraft",
    ]
    for f in raw["formats"]:
        fid = f["id"]
        rs = f["ruleset"] or []
        rs_str = " ".join(rs)
        is_champ = 1 if (f.get("is_champions") or "champions" in fid) else 0
        is_vgc = ("vgc" in fid) or ("4v4" in fid) or ("Flat Rules" in rs and f["game_type"] == "doubles")
        if "bss" in fid:
            picked = 3
        elif is_vgc:
            picked = 4
        elif "2v2" in fid:
            picked = 2
        else:
            picked = 6
        lvl = 50 if (is_champ or is_vgc or "Adjust Level = 50" in rs_str or "Flat Rules" in rs) else 100
        if "Limit Two Restricted" in rs:
            res_lim = 2
        elif "Limit One Restricted" in rs:
            res_lim = 1
        elif "ubers" in fid:
            res_lim = 6
        else:
            res_lim = 0
        ots_def = 1 if ("Open Team Sheets" in rs_str) else 0
        gimmick = "mega" if is_champ else "tera"
        stat_sys = "sp" if is_champ else "ev"
        if is_champ:
            if f.get("mod") == "championsregmb":
                legal_p = int(champ_stats.get("regmb_legal", 310))
                legal_m = int(champ_stats.get("regmb_megas", 76))
            else:
                legal_p = int(champ_stats.get("regmd_legal", 371))
                legal_m = int(champ_stats.get("regmd_megas", 88))
        else:
            legal_p = 876
            legal_m = 0

        if fid in FORMAT_ZH_LABELS:
            zh_lbl, zh_sum, en_sum = FORMAT_ZH_LABELS[fid]
        else:
            zh_lbl = f["name"]
            zh_sum = f"官方 Showdown 赛制（{picked}出战 · Lv.{lvl} · {'超级进化/SP制' if is_champ else '太晶化/EV制'} · 一级神上限 {res_lim}）。"
            en_sum = f"Official Showdown {f['game_type']} format: {picked}-mon active, Lv.{lvl}, {'Mega/SP' if is_champ else 'Tera/EV'}, Restricted Limit={res_lim}."
        prio = priority_list.index(fid) if fid in priority_list else (40 if is_champ else (60 if is_vgc else 100))
        cur.execute(
            f"""INSERT OR REPLACE INTO formats VALUES ({','.join('?' for _ in range(21))})""",
            (
                fid, f["name"], zh_lbl, f["mod"], f["game_type"], 6, picked, lvl, res_lim, ots_def,
                is_champ, gimmick, stat_sys, legal_p, legal_m,
                json.dumps(rs, ensure_ascii=False),
                json.dumps(f["banlist"] or [], ensure_ascii=False),
                json.dumps(f["restricted"] or [], ensure_ascii=False),
                zh_sum, en_sum, prio,
            ),
        )

    # 8. Insert Built-In Multi-Regulation & Pokémon Champions Sample Teams
    all_teams = _load_team_dicts()
    for t in all_teams:
        parsed_mons = Teambuilder.parse_showdown_team(t["paste"])
        sp_entries = []
        for pm in parsed_mons:
            sp_raw = pm.species or pm.nickname or ""
            sz, se = get_species_pair(sp_raw)
            sid = to_english_id("species", se)
            row = cur.execute("SELECT sprite_id, type1_en, type2_en, name_zh FROM pokemon WHERE id = ?", (sid,)).fetchone()
            sprite_id = row[0] if row else sid
            types = [x for x in (row[1], row[2]) if x] if row else []
            if row and row[3]:
                sz = row[3]
            sp_entries.append({"en": se, "zh": sz, "id": sid, "sprite_id": sprite_id, "types": types})
        cur.execute(
            f"""INSERT OR REPLACE INTO teams VALUES ({','.join('?' for _ in range(11))})""",
            (
                t["team_id"], t["display_name"], t["name_zh"], t["name_en"],
                t["archetype"], t["regulation"],
                json.dumps(t["formats"], ensure_ascii=False),
                json.dumps(sp_entries, ensure_ascii=False),
                t["description_zh"], t["description_en"], t["paste"],
            ),
        )

    counts = {
        "pokemon": cur.execute("SELECT COUNT(*) FROM pokemon").fetchone()[0],
        "pokemon_champions_md": cur.execute("SELECT COUNT(*) FROM pokemon WHERE is_champions_legal = 1").fetchone()[0],
        "pokemon_champions_mb": cur.execute("SELECT COUNT(*) FROM pokemon WHERE is_champions_regmb_legal = 1").fetchone()[0],
        "pokemon_megas": cur.execute("SELECT COUNT(*) FROM pokemon WHERE is_mega = 1").fetchone()[0],
        "pokemon_champions_new_megas": cur.execute("SELECT COUNT(*) FROM pokemon WHERE is_champions_new_mega = 1").fetchone()[0],
        "moves": cur.execute("SELECT COUNT(*) FROM moves").fetchone()[0],
        "moves_champions_changed": cur.execute("SELECT COUNT(*) FROM moves WHERE is_champions_changed = 1").fetchone()[0],
        "items": cur.execute("SELECT COUNT(*) FROM items").fetchone()[0],
        "items_megastones": cur.execute("SELECT COUNT(*) FROM items WHERE is_mega_stone = 1").fetchone()[0],
        "abilities": cur.execute("SELECT COUNT(*) FROM abilities").fetchone()[0],
        "abilities_champions_new": cur.execute("SELECT COUNT(*) FROM abilities WHERE is_champions_new = 1").fetchone()[0],
        "natures": cur.execute("SELECT COUNT(*) FROM natures").fetchone()[0],
        "type_chart": cur.execute("SELECT COUNT(*) FROM type_chart").fetchone()[0],
        "formats": cur.execute("SELECT COUNT(*) FROM formats").fetchone()[0],
        "formats_champions": cur.execute("SELECT COUNT(*) FROM formats WHERE is_champions = 1").fetchone()[0],
        "teams": cur.execute("SELECT COUNT(*) FROM teams").fetchone()[0],
    }
    cur.executemany(
        "INSERT OR REPLACE INTO metadata VALUES (?, ?)",
        [
            ("schema_version", "3.0"),
            ("built_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
            ("source_engine", "smogon/pokemon-showdown (Gen 9 + mods/champions + mods/championsregmb)"),
            ("source_i18n", "PokeAPI/pokeapi official zh-Hans + en + Pokémon Champions / Legends Z-A overlay"),
            ("counts_json", json.dumps(counts)),
        ],
    )
    conn.commit()
    conn.close()

    # Sync newly synthesized form/move/item/ability zh-en names into offline i18n lexicon
    _sync_lexicon_overlay(lex_sp, lex_mv, lex_it, lex_ab)
    return counts


if __name__ == "__main__":
    stats = build_database()
    print(f"Built SQLite VGC & Pokémon Champions Database v3.0 -> {DB_OUTPUT_PATH} ({DB_OUTPUT_PATH.stat().st_size / 1024:.1f} KB)")
    for k, v in stats.items():
        print(f"  {k:<28s}: {v}")
