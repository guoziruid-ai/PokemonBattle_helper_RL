"""Regression tests for official Gen 9 VGC mechanics and full Chinese-English i18n coverage."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from poke_env.battle.field import Field
from poke_env.battle.move import Move
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.pokemon_type import PokemonType
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.status import Status
from poke_env.data import GenData
from poke_env.teambuilder import Teambuilder

from vgc_rl.env.vgc_env import VGCDoublesEnv
from vgc_rl.i18n import (
    lexicon_stats,
    to_english_id,
    tr_ability,
    tr_field,
    tr_item,
    tr_move,
    tr_nature,
    tr_side_condition,
    tr_species,
    tr_stat,
    tr_status,
    tr_type,
    tr_weather,
)
from vgc_rl.teams import TeamPool
from vgc_rl.vgc_mechanics import (
    compute_stab_multiplier,
    compute_type_multiplier,
    estimate_vgc_damage_fraction,
    get_defensive_types,
    get_effective_speed,
    get_effective_tera_type,
    get_move_effective_priority,
    is_priority_blocked,
    is_protect_bypassed,
    is_spore_blocked,
)


def _mock_battle(*, fields=None, weather=None, my_sc=None, opp_sc=None, active=None, opp_active=None):
    return SimpleNamespace(
        fields=fields or {},
        weather=weather or {},
        side_conditions=my_sc or {},
        opponent_side_conditions=opp_sc or {},
        active_pokemon=active or [None, None],
        opponent_active_pokemon=opp_active or [None, None],
        _last_request={},
    )


def test_stellar_tera_preserves_defensive_types_and_starstorm_rules():
    tc = GenData.from_gen(9).type_chart
    urshifu = Pokemon(gen=9, species="urshifurapidstrike")
    urshifu.terastallize("stellar")
    # Stellar Tera MUST preserve Fighting/Water defensive types!
    t1, t2 = get_defensive_types(urshifu)
    assert {t1, t2} == {PokemonType.FIGHTING, PokemonType.WATER}
    assert compute_type_multiplier(PokemonType.ELECTRIC, urshifu, tc) == pytest.approx(2.0)
    assert compute_type_multiplier(PokemonType.FIRE, urshifu, tc) == pytest.approx(0.5)
    # Stellar offensive STAB: 2.0x on original types, 1.2x on non-STAB
    assert compute_stab_multiplier(urshifu, PokemonType.WATER) == pytest.approx(2.0)
    assert compute_stab_multiplier(urshifu, PokemonType.ICE) == pytest.approx(1.2)

    # Tera Starstorm while Terapagos-Stellar: 2.0x vs Terastallized foe, 1.0x vs non-Tera
    incin = Pokemon(gen=9, species="incineroar")
    assert compute_type_multiplier(PokemonType.NORMAL, incin, tc, move_id="terastarstorm", attacker_is_stellar=True) == pytest.approx(1.0)
    incin.terastallize("ghost")
    assert compute_type_multiplier(PokemonType.NORMAL, incin, tc, move_id="terastarstorm", attacker_is_stellar=True) == pytest.approx(2.0)


def test_effective_tera_type_fallback_for_own_mon_before_tera():
    mon = Pokemon(gen=9, species="farigiraf")
    assert mon.tera_type is None
    mon._last_request = {"teraType": "Water"}
    assert get_effective_tera_type(mon) == PokemonType.WATER


def test_vgc_4_faint_natural_termination():
    # VGC Bring-6-Pick-4: 4 fainted mons on one side MUST be terminated=True, truncated=False
    own_mons = {f"p1:{i}": SimpleNamespace(fainted=(i < 4)) for i in range(6)}
    opp_mons = {f"p2:{i}": SimpleNamespace(fainted=(i < 2)) for i in range(4)}
    battle = SimpleNamespace(finished=True, won=False, team=own_mons, opponent_team=opp_mons)
    terminated, truncated = VGCDoublesEnv.calc_term_trunc(battle)
    assert terminated is True and truncated is False


def test_gen9_vgc_combat_mechanics():
    tc = GenData.from_gen(9).type_chart

    # 1. Psychic Terrain & Armor Tail block priority moves
    urshifu = Pokemon(gen=9, species="urshifurapidstrike")
    urshifu._ability = "unseenfist"
    farigiraf = Pokemon(gen=9, species="farigiraf")
    farigiraf._ability = "armortail"
    incin = Pokemon(gen=9, species="incineroar")
    aqua_jet = Move("aquajet", gen=9)
    surging = Move("surgingstrikes", gen=9)
    battle_at = _mock_battle(active=[urshifu, None], opp_active=[farigiraf, incin])
    assert is_priority_blocked(aqua_jet, urshifu, incin, battle_at, target_side_active=[farigiraf, incin])
    assert is_protect_bypassed(urshifu, surging)

    # 2. Prankster blocked by Dark-type target
    whims = Pokemon(gen=9, species="whimsicott")
    whims._ability = "prankster"
    encore = Move("encore", gen=9)
    battle_prank = _mock_battle(active=[whims, None], opp_active=[incin, None])
    assert get_move_effective_priority(encore, whims, battle_prank) == 1
    assert is_priority_blocked(encore, whims, incin, battle_prank, target_side_active=[incin, None])

    # 3. Spore blocked by Grass-type, Safety Goggles, and Electric Terrain
    amoonguss = Pokemon(gen=9, species="amoonguss")
    miraidon = Pokemon(gen=9, species="miraidon")
    assert is_spore_blocked(amoonguss, _mock_battle())  # Grass-type
    incin._item = "safetygoggles"
    assert is_spore_blocked(incin, _mock_battle())  # Safety Goggles
    assert is_spore_blocked(miraidon, _mock_battle(fields={Field.ELECTRIC_TERRAIN: 1}))  # Electric Terrain

    # 4. Speed modifiers: Paralysis 0.5x, Choice Scarf 1.5x, Tailwind 2.0x
    miraidon._stats = {"hp": 176, "atk": 95, "def": 120, "spa": 187, "spd": 135, "spe": 205}
    base_spe = get_effective_speed(miraidon, _mock_battle(), is_own=True)
    assert base_spe == pytest.approx(205.0)
    assert get_effective_speed(miraidon, _mock_battle(my_sc={SideCondition.TAILWIND: 1}), is_own=True) == pytest.approx(410.0)
    miraidon._status = Status.PAR
    assert get_effective_speed(miraidon, _mock_battle(), is_own=True) == pytest.approx(102.5)

    # 5. Burn halves physical damage, Focus Sash caps single-hit OHKO at 0.99 (but not Surging Strikes!)
    koraidon = Pokemon(gen=9, species="koraidon")
    koraidon._ability = "orichalcumpulse"
    koraidon._current_hp = 175
    koraidon._max_hp = 175
    flutter = Pokemon(gen=9, species="fluttermane")
    flutter._item = "focussash"
    flutter._current_hp = 131
    flutter._max_hp = 131
    flare = Move("flareblitz", gen=9)
    b_sun = _mock_battle(active=[koraidon, None], opp_active=[flutter, None])
    dmg_normal = estimate_vgc_damage_fraction(koraidon, flutter, flare, b_sun, tc, attacker_is_own=True)
    assert dmg_normal <= 0.99  # Focus Sash cap
    flutter._item = None
    dmg_unburned = estimate_vgc_damage_fraction(koraidon, flutter, flare, b_sun, tc, attacker_is_own=True)
    koraidon._status = Status.BRN
    dmg_burned = estimate_vgc_damage_fraction(koraidon, flutter, flare, b_sun, tc, attacker_is_own=True)
    assert dmg_burned < dmg_unburned * 0.6


def test_bilingual_i18n_complete_coverage_for_all_default_vgc_teams():
    stats = lexicon_stats()
    assert stats["species"] >= 1000
    assert stats["moves"] >= 900
    assert stats["abilities"] >= 300
    assert stats["items"] >= 1000

    pool = TeamPool.load_default()
    for team in pool.teams:
        mons = Teambuilder.parse_showdown_team(team.paste)
        assert len(mons) == 6
        for mon in mons:
            sp_raw = mon.species or mon.nickname or ""
            assert tr_species(sp_raw, "zh") != tr_species(sp_raw, "en"), f"Missing zh species for {sp_raw}"
            if mon.item:
                assert tr_item(mon.item, "zh") != tr_item(mon.item, "en"), f"Missing zh item for {mon.item}"
            if mon.ability:
                assert tr_ability(mon.ability, "zh") != tr_ability(mon.ability, "en"), f"Missing zh ability for {mon.ability}"
            if mon.tera_type:
                assert tr_type(mon.tera_type, "zh") != tr_type(mon.tera_type, "en"), f"Missing zh type for {mon.tera_type}"
            if mon.nature:
                assert tr_nature(mon.nature, "zh") != tr_nature(mon.nature, "en"), f"Missing zh nature for {mon.nature}"
            for mv in mon.moves:
                assert tr_move(mv, "zh") != tr_move(mv, "en"), f"Missing zh move for {mv}"

    # Verify battle environment terms and reverse zh -> en lookup
    assert tr_weather("SUNNYDAY", "bilingual") == "晴朗 (Sun)"
    assert tr_field("TRICK_ROOM", "bilingual") == "戏法空间 (Trick Room)"
    assert tr_side_condition("TAILWIND", "bilingual") == "顺风 (Tailwind)"
    assert tr_status("BRN", "bilingual") == "灼伤 (Burn)"
    assert tr_stat("spa", "bilingual") == "特攻 (SpA)"
    assert to_english_id("species", "密勒顿") == "miraidon"
    assert to_english_id("moves", "闪电猛冲") == "electrodrift"
    assert to_english_id("items", "讲究眼镜") == "choicespecs"
