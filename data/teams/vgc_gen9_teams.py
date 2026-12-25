"""Starter pool of 6 authentic, diverse Gen 9 VGC (Reg G / Reg I legal) teams.

Each team uses 1 Restricted Legendary (legal in both gen9vgc2024regg and gen9vgc2025regi),
Item Clause, Species Clause, Level 50, and Scarlet/Violet legal movesets.
"""

from __future__ import annotations

SAMPLE_VGC_TEAMS: dict[str, dict[str, str]] = {
    "miraidon_offense": {
        "display_name": "Miraidon Electric Offense (密勒顿电场地强攻)",
        "archetype": "hyper_offense",
        "paste": """Miraidon @ Choice Specs
Ability: Hadron Engine
Level: 50
Tera Type: Fairy
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
- Electro Drift
- Draco Meteor
- Dazzling Gleam
- Volt Switch

Whimsicott @ Covert Cloak
Ability: Prankster
Level: 50
Tera Type: Dark
EVs: 252 HP / 4 Def / 252 Spe
Timid Nature
IVs: 0 Atk
- Tailwind
- Moonblast
- Encore
- Light Screen

Iron Hands @ Assault Vest
Ability: Quark Drive
Level: 50
Tera Type: Bug
EVs: 76 HP / 180 Atk / 4 Def / 244 SpD / 4 Spe
Adamant Nature
- Fake Out
- Drain Punch
- Wild Charge
- Heavy Slam

Farigiraf @ Electric Seed
Ability: Armor Tail
Level: 50
Tera Type: Water
EVs: 228 HP / 156 Def / 4 SpA / 116 SpD / 4 Spe
Bold Nature
IVs: 0 Atk
- Psychic
- Foul Play
- Helping Hand
- Trick Room

Chi-Yu @ Choice Scarf
Ability: Beads of Ruin
Level: 50
Tera Type: Ghost
EVs: 4 HP / 252 SpA / 252 Spe
Modest Nature
IVs: 0 Atk
- Heat Wave
- Dark Pulse
- Overheat
- Snarl

Urshifu-Rapid-Strike @ Focus Sash
Ability: Unseen Fist
Level: 50
Tera Type: Stellar
EVs: 4 HP / 252 Atk / 252 Spe
Adamant Nature
- Surging Strikes
- Close Combat
- Aqua Jet
- Detect""",
    },
    "calyrex_shadow_balance": {
        "display_name": "Calyrex-Shadow Balance (黑马蕾冠王平衡)",
        "archetype": "balance",
        "paste": """Calyrex-Shadow @ Focus Sash
Ability: As One (Spectrier)
Level: 50
Tera Type: Ghost
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Astral Barrage
- Psychic
- Protect
- Nasty Plot

Incineroar @ Safety Goggles
Ability: Intimidate
Level: 50
Tera Type: Ghost
EVs: 244 HP / 4 Atk / 76 Def / 156 SpD / 28 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Knock Off
- Parting Shot

Rillaboom @ Assault Vest
Ability: Grassy Surge
Level: 50
Tera Type: Fire
EVs: 236 HP / 116 Atk / 4 Def / 148 SpD / 4 Spe
Adamant Nature
- Fake Out
- Grassy Glide
- Wood Hammer
- U-turn

Urshifu-Rapid-Strike @ Choice Scarf
Ability: Unseen Fist
Level: 50
Tera Type: Water
EVs: 4 HP / 252 Atk / 252 Spe
Adamant Nature
- Surging Strikes
- Close Combat
- U-turn
- Aqua Jet

Tornadus @ Covert Cloak
Ability: Prankster
Level: 50
Tera Type: Dark
EVs: 252 HP / 116 Def / 4 SpA / 100 SpD / 36 Spe
Timid Nature
IVs: 0 Atk
- Bleakwind Storm
- Tailwind
- Rain Dance
- Protect

Raging Bolt @ Leftovers
Ability: Protosynthesis
Level: 50
Tera Type: Fairy
EVs: 188 HP / 132 Def / 116 SpA / 68 SpD / 4 Spe
Modest Nature
IVs: 20 Atk
- Thunderclap
- Thunderbolt
- Dragon Pulse
- Protect""",
    },
    "calyrex_ice_trickroom": {
        "display_name": "Calyrex-Ice Trick Room (白马蕾冠王空间)",
        "archetype": "trick_room",
        "paste": """Calyrex-Ice @ Clear Amulet
Ability: As One (Glastrier)
Level: 50
Tera Type: Fire
EVs: 252 HP / 252 Atk / 4 SpD
Brave Nature
IVs: 0 Spe
- Glacial Lance
- High Horsepower
- Trick Room
- Protect

Indeedee-F @ Psychic Seed
Ability: Psychic Surge
Level: 50
Tera Type: Fairy
EVs: 252 HP / 252 Def / 4 SpD
Relaxed Nature
IVs: 0 Atk / 0 Spe
- Follow Me
- Helping Hand
- Trick Room
- Dazzling Gleam

Ursaluna-Bloodmoon @ Life Orb
Ability: Mind's Eye
Level: 50
Tera Type: Normal
EVs: 252 HP / 252 SpA / 4 SpD
Quiet Nature
IVs: 0 Atk / 0 Spe
- Blood Moon
- Earth Power
- Hyper Voice
- Protect

Torkoal @ Charcoal
Ability: Drought
Level: 50
Tera Type: Fire
EVs: 252 HP / 252 SpA / 4 SpD
Quiet Nature
IVs: 0 Atk / 0 Spe
- Eruption
- Heat Wave
- Earth Power
- Protect

Amoonguss @ Rocky Helmet
Ability: Regenerator
Level: 50
Tera Type: Water
EVs: 236 HP / 156 Def / 116 SpD
Sassy Nature
IVs: 0 Atk / 0 Spe
- Spore
- Rage Powder
- Pollen Puff
- Protect

Flutter Mane @ Focus Sash
Ability: Protosynthesis
Level: 50
Tera Type: Fairy
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Moonblast
- Shadow Ball
- Icy Wind
- Protect""",
    },
    "kyogre_rain": {
        "display_name": "Kyogre Rain Offense (盖欧卡雨天强攻)",
        "archetype": "rain",
        "paste": """Kyogre @ Mystic Water
Ability: Drizzle
Level: 50
Tera Type: Grass
EVs: 156 HP / 4 Def / 252 SpA / 4 SpD / 92 Spe
Modest Nature
IVs: 0 Atk
- Water Spout
- Origin Pulse
- Ice Beam
- Protect

Tornadus @ Focus Sash
Ability: Prankster
Level: 50
Tera Type: Ghost
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Bleakwind Storm
- Tailwind
- Rain Dance
- Protect

Archaludon @ Assault Vest
Ability: Stamina
Level: 50
Tera Type: Grass
EVs: 252 HP / 4 Def / 4 SpA / 244 SpD / 4 Spe
Modest Nature
IVs: 0 Atk
- Electro Shot
- Body Press
- Flash Cannon
- Draco Meteor

Urshifu-Rapid-Strike @ Choice Scarf
Ability: Unseen Fist
Level: 50
Tera Type: Water
EVs: 4 HP / 252 Atk / 252 Spe
Adamant Nature
- Surging Strikes
- Close Combat
- U-turn
- Aqua Jet

Amoonguss @ Sitrus Berry
Ability: Regenerator
Level: 50
Tera Type: Water
EVs: 236 HP / 156 Def / 116 SpD
Calm Nature
IVs: 0 Atk
- Spore
- Rage Powder
- Pollen Puff
- Protect

Incineroar @ Safety Goggles
Ability: Intimidate
Level: 50
Tera Type: Ghost
EVs: 244 HP / 4 Atk / 76 Def / 156 SpD / 28 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Knock Off
- Parting Shot""",
    },
    "koraidon_sun": {
        "display_name": "Koraidon Sun Offense (故勒顿晴天强攻)",
        "archetype": "sun",
        "paste": """Koraidon @ Clear Amulet
Ability: Orichalcum Pulse
Level: 50
Tera Type: Fire
EVs: 4 HP / 252 Atk / 252 Spe
Jolly Nature
- Collision Course
- Flare Blitz
- Flame Charge
- Protect

Flutter Mane @ Focus Sash
Ability: Protosynthesis
Level: 50
Tera Type: Fairy
EVs: 4 HP / 252 SpA / 252 Spe
Timid Nature
IVs: 0 Atk
- Moonblast
- Shadow Ball
- Icy Wind
- Protect

Chi-Yu @ Choice Scarf
Ability: Beads of Ruin
Level: 50
Tera Type: Ghost
EVs: 4 HP / 252 SpA / 252 Spe
Modest Nature
IVs: 0 Atk
- Heat Wave
- Dark Pulse
- Overheat
- Snarl

Raging Bolt @ Assault Vest
Ability: Protosynthesis
Level: 50
Tera Type: Electric
EVs: 188 HP / 132 Def / 116 SpA / 68 SpD / 4 Spe
Modest Nature
IVs: 20 Atk
- Thunderclap
- Thunderbolt
- Draco Meteor
- Snarl

Whimsicott @ Covert Cloak
Ability: Prankster
Level: 50
Tera Type: Dark
EVs: 252 HP / 4 Def / 252 Spe
Timid Nature
IVs: 0 Atk
- Tailwind
- Moonblast
- Encore
- Sunny Day

Incineroar @ Safety Goggles
Ability: Intimidate
Level: 50
Tera Type: Water
EVs: 244 HP / 4 Atk / 76 Def / 156 SpD / 28 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Knock Off
- Parting Shot""",
    },
    "terapagos_balance": {
        "display_name": "Terapagos Calm Mind Balance (太乐巴戈斯强化平衡)",
        "archetype": "setup_balance",
        "paste": """Terapagos @ Leftovers
Ability: Tera Shift
Level: 50
Tera Type: Stellar
EVs: 172 HP / 4 Def / 252 SpA / 4 SpD / 76 Spe
Modest Nature
IVs: 15 Atk
- Tera Starstorm
- Earth Power
- Calm Mind
- Protect

Incineroar @ Safety Goggles
Ability: Intimidate
Level: 50
Tera Type: Ghost
EVs: 244 HP / 4 Atk / 76 Def / 156 SpD / 28 Spe
Careful Nature
- Fake Out
- Flare Blitz
- Knock Off
- Parting Shot

Rillaboom @ Assault Vest
Ability: Grassy Surge
Level: 50
Tera Type: Fire
EVs: 236 HP / 116 Atk / 4 Def / 148 SpD / 4 Spe
Adamant Nature
- Fake Out
- Grassy Glide
- Wood Hammer
- U-turn

Amoonguss @ Rocky Helmet
Ability: Regenerator
Level: 50
Tera Type: Water
EVs: 236 HP / 156 Def / 116 SpD
Bold Nature
IVs: 0 Atk
- Spore
- Rage Powder
- Pollen Puff
- Protect

Flutter Mane @ Booster Energy
Ability: Protosynthesis
Level: 50
Tera Type: Fairy
EVs: 116 HP / 140 Def / 116 SpA / 4 SpD / 132 Spe
Timid Nature
IVs: 0 Atk
- Moonblast
- Shadow Ball
- Icy Wind
- Protect

Urshifu-Rapid-Strike @ Focus Sash
Ability: Unseen Fist
Level: 50
Tera Type: Water
EVs: 4 HP / 252 Atk / 252 Spe
Adamant Nature
- Surging Strikes
- Close Combat
- Aqua Jet
- Detect""",
    },
}
