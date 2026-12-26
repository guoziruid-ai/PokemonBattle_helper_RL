"""Bayesian belief tracker for imperfect information & hidden mechanics in Gen 9 VGC Doubles.

Models the key partially observable (POMDP / POSG) aspects of official VGC battles:
1. Hidden opponent brought 4-of-6 selection (Bayesian posterior summing to 4.0, with exact
   elimination once all 4 opposing Pokemon have been revealed).
2. Hidden EVs / IVs / Natures (always hidden even in Open Team Sheets): maintains per-Pokemon
   effective Speed intervals [min_spe, max_spe] and analytical outspeed probabilities P(faster).
3. Closed Team Sheet (CTS) vs Open Team Sheet (OTS) observability completeness and Bayesian
   threat priors (Protect, Fake Out / Priority, Speed Control, Focus Sash / Choice Scarf).
4. Non-Markovian turn-duration timers for Weather, Terrain, Trick Room, Tailwind, and Screens.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.field import Field
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.weather import Weather

from vgc_rl.vgc_mechanics import (
    PROTECT_MOVES,
    REDIRECTION_MOVES,
    SPEED_CONTROL_MOVES,
    VGC_BROUGHT_TEAM_SIZE,
    compute_outspeed_probability,
    get_effective_tera_type,
    get_merged_opponent_roster,
    get_revealed_opponent_mons,
    get_speed_ev_bounds,
    is_opponent_mon_revealed,
)

# Common VGC species priors for CTS threat estimation when moves/items are hidden
_KNOWN_FAKE_OUT_SPECIES = {
    "incineroar", "rillaboom", "ironhands", "mienshao", "grimmsnarl", "sableye",
    "weavile", "raichu", "pikachu", "persian", "hitmontop", "scrafty", "kangaskhan",
}
_KNOWN_SPEED_CTRL_SPECIES = {
    "whimsicott", "tornadus", "farigiraf", "indeedee", "cresselia", "calyrex",
    "porygon2", "dusclops", "hatterene", "oranguru", "murkrow", "talonflame",
    "roaringmoon", "pelipper", "fluttermane", "regieleki", "lunala", "sinistcha",
}
_KNOWN_PRIORITY_SPECIES = {
    "rillaboom", "urshifu", "dragonite", "chienpao", "ragingbolt", "entei",
    "palafin", "kingambit", "archaludon", "fluttermane", "incineroar", "ironhands",
}


@dataclass
class PokemonBelief:
    base_species: str
    species: str
    revealed: bool
    brought_prob: float
    eliminated: bool
    info_completeness: float
    min_eff_speed: float
    est_eff_speed: float
    max_eff_speed: float
    p_threat_protect: float
    p_threat_priority: float
    p_threat_speed_ctrl: float
    p_threat_sash_scarf: float


@dataclass
class BattleBeliefSnapshot:
    opp_beliefs: dict[str, PokemonBelief]
    opp_roster: list[Pokemon]
    opp_revealed_count: int
    opp_hidden_back_count: int
    opp_leads_bases: list[str]
    avg_opp_info_completeness: float
    is_ots_mode: bool
    field_timers: dict[str, float]
    outspeed_probs_my_vs_opp: np.ndarray  # shape (2, 6)


@dataclass
class _BattleHistoryState:
    last_turn: int = -1
    opp_leads_bases: list[str] = field(default_factory=list)
    opp_revealed_order: list[str] = field(default_factory=list)
    weather_start: dict[str, int] = field(default_factory=dict)
    field_start: dict[str, int] = field(default_factory=dict)
    my_sc_start: dict[str, int] = field(default_factory=dict)
    opp_sc_start: dict[str, int] = field(default_factory=dict)
    opp_speed_low: dict[str, float] = field(default_factory=dict)
    opp_speed_high: dict[str, float] = field(default_factory=dict)


def _normalize_brought_priors(
    unrevealed_weights: dict[str, float],
    remaining_slots: int,
) -> dict[str, float]:
    """Convert positive unrevealed weights into probabilities in [0, 1] summing to remaining_slots."""
    if remaining_slots <= 0 or not unrevealed_weights:
        return {k: 0.0 for k in unrevealed_weights}
    if remaining_slots >= len(unrevealed_weights):
        return {k: 1.0 for k in unrevealed_weights}

    probs = {k: max(float(v), 1e-3) for k, v in unrevealed_weights.items()}
    fixed: dict[str, float] = {}
    rem = float(remaining_slots)

    # Iterative proportional cap so every probability stays cleanly in [0, 1] and sum == rem
    for _ in range(len(probs) + 1):
        free_keys = [k for k in probs if k not in fixed]
        if not free_keys or rem <= 1e-9:
            for k in free_keys:
                fixed[k] = 0.0
            break
        w_sum = sum(probs[k] for k in free_keys)
        if w_sum <= 1e-9:
            eq = rem / len(free_keys)
            for k in free_keys:
                fixed[k] = float(np.clip(eq, 0.0, 1.0))
            break
        capped_any = False
        for k in free_keys:
            scaled = probs[k] * rem / w_sum
            if scaled >= 1.0 - 1e-9:
                fixed[k] = 1.0
                rem = max(0.0, rem - 1.0)
                capped_any = True
        if not capped_any:
            for k in free_keys:
                fixed[k] = float(np.clip(probs[k] * rem / w_sum, 0.0, 1.0))
            break
    return fixed


class VGCBeliefTracker:
    """Maintains per-battle Bayesian beliefs over hidden opponent picks, EVs, threats, and timers."""

    def __init__(self, max_cached_battles: int = 256) -> None:
        self.max_cached_battles = max_cached_battles
        self._states: dict[str, _BattleHistoryState] = {}

    def reset_battle(self, battle_tag: str) -> None:
        self._states.pop(battle_tag, None)

    def clear(self) -> None:
        self._states.clear()

    def _get_state(self, battle: DoubleBattle) -> _BattleHistoryState:
        tag = getattr(battle, "battle_tag", None) or f"battle_{id(battle)}"
        st = self._states.get(tag)
        if st is None:
            if len(self._states) >= self.max_cached_battles:
                oldest = next(iter(self._states))
                self._states.pop(oldest, None)
            st = _BattleHistoryState()
            self._states[tag] = st
        return st

    def observe_speed_order(
        self,
        battle_tag: str,
        opp_base_species: str,
        *,
        faster_than_raw_speed: Optional[float] = None,
        slower_than_raw_speed: Optional[float] = None,
    ) -> None:
        """Tighten hidden opponent raw Speed EV bounds from observed turn-order evidence."""
        st = self._states.get(battle_tag)
        if st is None:
            return
        key = opp_base_species.lower()
        if faster_than_raw_speed is not None:
            prev = st.opp_speed_low.get(key, 0.0)
            st.opp_speed_low[key] = max(prev, float(faster_than_raw_speed))
        if slower_than_raw_speed is not None:
            prev = st.opp_speed_high.get(key, 9999.0)
            st.opp_speed_high[key] = min(prev, float(slower_than_raw_speed))

    def _update_timers(self, battle: DoubleBattle, st: _BattleHistoryState) -> dict[str, float]:
        turn = int(battle.turn)
        if battle.teampreview or turn <= 0:
            return {
                "weather_rem": 0.0,
                "terrain_rem": 0.0,
                "trick_room_rem": 0.0,
                "my_tailwind_rem": 0.0,
                "opp_tailwind_rem": 0.0,
                "my_screen_rem": 0.0,
                "opp_screen_rem": 0.0,
            }

        def _sync_dict(active_names: set[str], store: dict[str, int]) -> None:
            for k in list(store.keys()):
                if k not in active_names:
                    store.pop(k, None)
            for k in active_names:
                if k not in store:
                    store[k] = turn

        w_names = {w.name for w in battle.weather.keys()}
        f_names = {f.name for f in battle.fields.keys()}
        my_sc_names = {s.name for s in battle.side_conditions.keys()}
        opp_sc_names = {s.name for s in battle.opponent_side_conditions.keys()}

        _sync_dict(w_names, st.weather_start)
        _sync_dict(f_names, st.field_start)
        _sync_dict(my_sc_names, st.my_sc_start)
        _sync_dict(opp_sc_names, st.opp_sc_start)

        def _rem_frac(names: set[str], store: dict[str, int], duration: int, filter_set: Optional[set[str]] = None) -> float:
            best = 0.0
            for nm in names:
                if filter_set is not None and nm not in filter_set:
                    continue
                start_t = store.get(nm, turn)
                elapsed = max(0, turn - start_t)
                rem = max(1, duration - elapsed) / float(duration)
                best = max(best, rem)
            return float(np.clip(best, 0.0, 1.0))

        terrain_keys = {
            Field.ELECTRIC_TERRAIN.name,
            Field.GRASSY_TERRAIN.name,
            Field.PSYCHIC_TERRAIN.name,
            Field.MISTY_TERRAIN.name,
        }
        screen_keys = {
            SideCondition.REFLECT.name,
            SideCondition.LIGHT_SCREEN.name,
            SideCondition.AURORA_VEIL.name,
        }
        return {
            "weather_rem": _rem_frac(w_names, st.weather_start, 5),
            "terrain_rem": _rem_frac(f_names, st.field_start, 5, terrain_keys),
            "trick_room_rem": _rem_frac(f_names, st.field_start, 5, {Field.TRICK_ROOM.name}),
            "my_tailwind_rem": _rem_frac(my_sc_names, st.my_sc_start, 4, {SideCondition.TAILWIND.name}),
            "opp_tailwind_rem": _rem_frac(opp_sc_names, st.opp_sc_start, 4, {SideCondition.TAILWIND.name}),
            "my_screen_rem": _rem_frac(my_sc_names, st.my_sc_start, 5, screen_keys),
            "opp_screen_rem": _rem_frac(opp_sc_names, st.opp_sc_start, 5, screen_keys),
        }

    def _compute_prior_brought_weight(
        self,
        mon: Pokemon,
        revealed_mons: list[Pokemon],
        battle: DoubleBattle,
        *,
        hide_unrevealed: bool = False,
    ) -> float:
        """Role-informed VGC prior weight for an unrevealed opponent Pokemon being in the back."""
        bst = sum((mon.base_stats or {}).values())
        # Restricted legendaries (BST >= 660) are brought in >90% of Reg G / Reg I VGC games
        weight = 2.4 if bst >= 660 else (1.35 if bst >= 570 else 1.0)

        if not hide_unrevealed:
            mids = {m.id for m in mon.moves.values()}
            if mids & SPEED_CONTROL_MOVES:
                weight += 0.25
            if "fakeout" in mids or (mids & REDIRECTION_MOVES):
                weight += 0.20

        # Synergy with current field/weather: e.g. slow sweeper if opponent set Trick Room
        base_spe = (mon.base_stats or {}).get("spe", 90)
        if Field.TRICK_ROOM in battle.fields and base_spe <= 65:
            weight += 0.65
        if SideCondition.TAILWIND in battle.opponent_side_conditions and base_spe >= 95:
            weight += 0.35

        # Weather/Terrain abusers synergize with already-revealed setters
        rev_abs = {(m.ability or "").lower() for m in revealed_mons}
        ab = (mon.ability or "").lower()
        if ("hadronengine" in rev_abs and ab == "quarkdrive") or (
            {"drought", "orichalcumpulse"} & rev_abs and ab in {"protosynthesis", "chlorophyll"}
        ):
            weight += 0.55

        return float(weight)

    def _infer_cts_threats(
        self,
        mon: Pokemon,
        battle: DoubleBattle,
        *,
        revealed: bool,
        hide_unrevealed: bool,
    ) -> tuple[float, float, float, float, float]:
        """Compute (info_completeness, p_protect, p_priority, p_speed_ctrl, p_sash_scarf)."""
        masked = hide_unrevealed and not revealed
        known_moves = [] if masked else list(mon.moves.values())[:4]
        known_mids = {m.id for m in known_moves}
        raw_item = None if masked else (None if (mon.item is None or mon.item == "unknown_item") else str(mon.item).lower())
        raw_ab = None if masked else (str(mon.ability).lower() if mon.ability else None)
        raw_tera = None if masked else get_effective_tera_type(mon, battle)

        info_comp = (
            min(len(known_moves), 4) / 4.0
            + (1.0 if raw_item else 0.0)
            + (1.0 if raw_ab else 0.0)
            + (1.0 if raw_tera is not None else 0.0)
        ) / 4.0

        all_moves_known = len(known_moves) >= 4
        b_sp = (mon.base_species or mon.species or "").lower()
        bst = sum((mon.base_stats or {}).values())
        base_hp = (mon.base_stats or {}).get("hp", 80)
        base_def = (mon.base_stats or {}).get("def", 80)
        base_spe = (mon.base_stats or {}).get("spe", 85)

        # Protect threat
        if known_mids & PROTECT_MOVES:
            p_prot = 1.0
        elif all_moves_known or raw_item in {"choicespecs", "choiceband", "choicescarf", "assaultvest"}:
            p_prot = 0.0
        else:
            unknown_slots = max(0, 4 - len(known_moves))
            p_prot = float(np.clip(0.22 * unknown_slots, 0.0, 0.72))

        # Priority / Fake Out threat
        has_known_prio = any((m.priority or 0) > 0 or m.id == "fakeout" for m in known_moves)
        if has_known_prio:
            p_prio = 1.0
        elif all_moves_known:
            p_prio = 0.0
        elif b_sp in _KNOWN_FAKE_OUT_SPECIES or b_sp in _KNOWN_PRIORITY_SPECIES:
            p_prio = 0.65
        else:
            p_prio = 0.12

        # Speed control threat
        if known_mids & SPEED_CONTROL_MOVES:
            p_spd = 1.0
        elif all_moves_known:
            p_spd = 0.0
        elif b_sp in _KNOWN_SPEED_CTRL_SPECIES:
            p_spd = 0.65
        else:
            p_spd = 0.10

        # Focus Sash / Choice Scarf threat (hidden item risk!)
        if raw_item in {"focussash", "choicescarf"}:
            p_ss = 1.0
        elif raw_item is not None:
            p_ss = 0.0
        else:
            fragile_fast = (base_hp + base_def <= 155 and base_spe >= 95) or (bst < 560 and base_spe >= 100)
            p_ss = 0.45 if fragile_fast else 0.18

        return float(info_comp), float(p_prot), float(p_prio), float(p_spd), float(p_ss)

    def infer(
        self,
        battle: DoubleBattle,
        *,
        hide_unrevealed_opp: bool = False,
        ots_mode: Optional[bool] = None,
    ) -> BattleBeliefSnapshot:
        """Update history trackers and compute full Bayesian belief state for ``battle``."""
        if ots_mode is False:
            hide_unrevealed_opp = True
        st = self._get_state(battle)
        turn = int(battle.turn)
        opp_roster = get_merged_opponent_roster(battle)
        revealed_mons = get_revealed_opponent_mons(battle)
        revealed_keys = {(m.base_species or m.species).lower() for m in revealed_mons}

        # Track Turn 1 leads & reveal order
        if not battle.teampreview:
            for act in battle.opponent_active_pokemon:
                if act is None:
                    continue
                key = (act.base_species or act.species).lower()
                if key and key not in st.opp_revealed_order and len(st.opp_revealed_order) < VGC_BROUGHT_TEAM_SIZE:
                    st.opp_revealed_order.append(key)
                if turn == 1 and key and key not in st.opp_leads_bases and len(st.opp_leads_bases) < 2:
                    st.opp_leads_bases.append(key)
            for m in revealed_mons:
                key = (m.base_species or m.species).lower()
                if key and key not in st.opp_revealed_order and len(st.opp_revealed_order) < VGC_BROUGHT_TEAM_SIZE:
                    st.opp_revealed_order.append(key)
        st.last_turn = turn

        # Count revealed (capped at 4) & compute posterior brought probs for unrevealed slots
        num_revealed = min(VGC_BROUGHT_TEAM_SIZE, len(revealed_keys))
        rem_hidden = max(0, VGC_BROUGHT_TEAM_SIZE - num_revealed)

        unrev_weights: dict[str, float] = {}
        for mon in opp_roster:
            key = (mon.base_species or mon.species).lower()
            if key not in revealed_keys:
                unrev_weights[key] = self._compute_prior_brought_weight(
                    mon, revealed_mons, battle, hide_unrevealed=hide_unrevealed_opp
                )
        unrev_probs = _normalize_brought_priors(unrev_weights, rem_hidden)

        # Build per-Pokemon belief records + OTS detection
        opp_beliefs: dict[str, PokemonBelief] = {}
        unrev_has_moves = 0
        unrev_total = 0
        comp_list: list[float] = []

        for mon in opp_roster:
            key = (mon.base_species or mon.species).lower()
            is_rev = key in revealed_keys or is_opponent_mon_revealed(mon, battle)
            if not is_rev:
                unrev_total += 1
                if not hide_unrevealed_opp and len(mon.moves) >= 2:
                    unrev_has_moves += 1

            brought_p = 1.0 if is_rev else float(unrev_probs.get(key, 0.0))
            eliminated = (not is_rev) and (rem_hidden == 0)

            info_comp, p_prot, p_prio, p_spd, p_ss = self._infer_cts_threats(
                mon, battle, revealed=is_rev, hide_unrevealed=hide_unrevealed_opp
            )
            comp_list.append(info_comp)

            low_s, est_s, high_s = get_speed_ev_bounds(
                mon,
                battle,
                is_own=False,
                observed_low=st.opp_speed_low.get(key),
                observed_high=st.opp_speed_high.get(key),
            )
            opp_beliefs[key] = PokemonBelief(
                base_species=key,
                species=mon.species,
                revealed=is_rev,
                brought_prob=brought_p,
                eliminated=eliminated,
                info_completeness=info_comp,
                min_eff_speed=low_s,
                est_eff_speed=est_s,
                max_eff_speed=high_s,
                p_threat_protect=p_prot,
                p_threat_priority=p_prio,
                p_threat_speed_ctrl=p_spd,
                p_threat_sash_scarf=p_ss,
            )

        if ots_mode is not None:
            is_ots = bool(ots_mode)
        else:
            is_ots = (not hide_unrevealed_opp) and (
                (unrev_total > 0 and unrev_has_moves > 0)
                or (unrev_total == 0 and any(len(m.moves) >= 4 for m in opp_roster))
            )
        avg_comp = float(np.mean(comp_list)) if comp_list else 0.0

        # Analytical outspeed probability matrix: my_active[0..1] vs opp_roster[0..5]
        tr_active = Field.TRICK_ROOM in battle.fields
        outspeed_mat = np.full((2, 6), 0.5, dtype=np.float32)
        for i in range(2):
            my_mon = battle.active_pokemon[i] if i < len(battle.active_pokemon) else None
            if my_mon is None or my_mon.fainted:
                continue
            _, my_spe, _ = get_speed_ev_bounds(my_mon, battle, is_own=True)
            for j, opp_mon in enumerate(opp_roster[:6]):
                okey = (opp_mon.base_species or opp_mon.species).lower()
                ob = opp_beliefs.get(okey)
                if ob is not None:
                    outspeed_mat[i, j] = compute_outspeed_probability(
                        my_spe, ob.min_eff_speed, ob.max_eff_speed, trick_room=tr_active
                    )

        timers = self._update_timers(battle, st)
        return BattleBeliefSnapshot(
            opp_beliefs=opp_beliefs,
            opp_roster=opp_roster,
            opp_revealed_count=num_revealed,
            opp_hidden_back_count=rem_hidden,
            opp_leads_bases=list(st.opp_leads_bases),
            avg_opp_info_completeness=avg_comp,
            is_ots_mode=is_ots,
            field_timers=timers,
            outspeed_probs_my_vs_opp=outspeed_mat,
        )
