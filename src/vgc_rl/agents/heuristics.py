"""Tactical Gen 9 VGC Doubles baseline agents (Random and Heuristic).

Both players work seamlessly in standalone poke-env battles AND inside our RL loop via
``select_action(battle) -> np.ndarray([a0, a1])``.
"""

from __future__ import annotations

import random
from typing import Optional

import numpy as np

from poke_env.battle.abstract_battle import AbstractBattle
from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.field import Field
from poke_env.battle.move import Move
from poke_env.battle.move_category import MoveCategory
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.target import Target
from poke_env.data import GenData
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.player.battle_order import BattleOrder
from poke_env.player.player import Player

from vgc_rl.env.action_space import (
    compute_joint_mask_table,
    gimmick_group,
    is_mega_action,
    is_switch_action,
    is_tera_action,
)
from vgc_rl.vgc_mechanics import (
    PROTECT_MOVES,
    REDIRECTION_MOVES,
    SPEED_CONTROL_MOVES,
    SPREAD_TARGETS,
    compute_type_multiplier,
    estimate_vgc_damage_fraction,
    get_defensive_types,
    get_move_effective_priority,
    is_spore_blocked,
    normalize_accuracy,
)


class RandomVGCPlayer(Player):
    """Uniformly random legal VGC 6-pick-4 Doubles player."""

    def __init__(self, seed: Optional[int] = None, **kwargs) -> None:
        super().__init__(**kwargs)
        self._rng = random.Random(seed)

    def teampreview(self, battle: AbstractBattle) -> str:
        n = len(battle.team)
        picks = self._rng.sample(range(1, n + 1), min(4, n))
        return "/team " + "".join(str(i) for i in picks)

    def select_action(self, battle: DoubleBattle) -> np.ndarray:
        table = compute_joint_mask_table(battle)
        a0, a1 = self._rng.choice(table.valid_pairs)
        return np.array([a0, a1], dtype=np.int64)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        assert isinstance(battle, DoubleBattle)
        action = self.select_action(battle)
        return DoublesEnv.action_to_order(action, battle, fake=False, strict=False)


class HeuristicVGCPlayer(Player):
    """Tactical Gen 9 VGC Doubles heuristic baseline.

    Includes:
    - Matchup-aware 6-pick-4 Team Preview scorer (offense/defense + speed control + restricted).
    - Joint 2v2 turn evaluator considering STAB, Gen 9 type chart, spread double-hit value,
      ally safety, Fake Out / Tailwind / Trick Room / Spore / Protect heuristics, and Tera timing.
    """

    def __init__(self, seed: Optional[int] = None, noise_std: float = 0.05, **kwargs) -> None:
        super().__init__(**kwargs)
        self._rng = random.Random(seed)
        self.noise_std = noise_std
        self.type_chart = GenData.from_gen(9).type_chart

    def _type_mult(self, move_type, defender: Optional[Pokemon], battle: Optional[DoubleBattle] = None) -> float:
        return compute_type_multiplier(move_type, defender, self.type_chart, battle=battle)

    def _score_teampreview_mon(self, mon: Pokemon, opp_mons: list[Pokemon]) -> float:
        score = 0.0
        # Reward higher base stat total (naturally prioritizes Restricted Legendaries & strong cores)
        bst = sum((mon.base_stats or {}).values())
        score += bst / 250.0
        # Reward Pokémon Champions Mega-Stone holders (+100 BST + upgraded ability upon Mega Evolution)
        item_id = (mon.item or "").lower()
        if item_id.endswith(("ite", "itex", "itey", "itez")) and item_id != "eviolite":
            score += 0.55

        move_ids = {m.id for m in mon.moves.values()}
        if "fakeout" in move_ids:
            score += 0.45
        if move_ids & SPEED_CONTROL_MOVES:
            score += 0.55
        if move_ids & REDIRECTION_MOVES:
            score += 0.35
        if "spore" in move_ids:
            score += 0.40

        if opp_mons:
            off_scores = []
            def_penalties = []
            for opp in opp_mons:
                best_hit = 1.0
                for mv in mon.moves.values():
                    if mv.category != MoveCategory.STATUS and mv.base_power > 0:
                        best_hit = max(best_hit, self._type_mult(mv.type, opp))
                off_scores.append(best_hit)

                # Defensive risk against opponent's STAB types
                worst_taken = 1.0
                for t in (opp.type_1, opp.type_2):
                    if t is not None:
                        worst_taken = max(worst_taken, self._type_mult(t, mon))
                def_penalties.append(worst_taken)

            score += 0.5 * (sum(off_scores) / len(off_scores))
            score -= 0.35 * (sum(def_penalties) / len(def_penalties))

        return score + self._rng.gauss(0.0, self.noise_std)

    def rank_teampreview(self, battle: DoubleBattle) -> list[int]:
        """Return 1-indexed list of 4 chosen Pokemon [lead1, lead2, back1, back2]."""
        my_mons = list(battle.team.values())
        opp_mons = list(battle.teampreview_opponent_team) or list(battle.opponent_team.values())

        scored = [
            (self._score_teampreview_mon(mon, opp_mons), idx + 1, mon)
            for idx, mon in enumerate(my_mons)
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        top4 = scored[:4]

        # Prefer speed control / Fake Out / redirection mons in the lead pair
        def lead_bonus(entry: tuple[float, int, Pokemon]) -> float:
            s, _, mon = entry
            mids = {m.id for m in mon.moves.values()}
            bonus = 0.0
            if mids & SPEED_CONTROL_MOVES:
                bonus += 0.7
            if "fakeout" in mids:
                bonus += 0.5
            if mids & REDIRECTION_MOVES:
                bonus += 0.4
            return s + bonus

        top4_ordered = sorted(top4, key=lead_bonus, reverse=True)
        return [entry[1] for entry in top4_ordered]

    def teampreview(self, battle: AbstractBattle) -> str:
        assert isinstance(battle, DoubleBattle)
        picks = self.rank_teampreview(battle)
        return "/team " + "".join(str(i) for i in picks)

    def _score_single_slot_action(
        self,
        battle: DoubleBattle,
        action: int,
        pos: int,
    ) -> float:
        if action == 0:
            return -0.2

        if is_switch_action(action):
            team_list = list(battle.team.values())
            mon = team_list[action - 1]
            # Evaluate incoming switch by defensive safety + HP + Fake Out/Intimidate presence
            score = 0.4 * mon.current_hp_fraction
            opp_active = [o for o in battle.opponent_active_pokemon if o is not None and not o.fainted]
            for opp in opp_active:
                for t in (opp.type_1, opp.type_2):
                    if t is not None and self._type_mult(t, mon) >= 2.0:
                        score -= 0.35
            if (mon.ability or "").lower() == "intimidate":
                score += 0.5
            if "fakeout" in {m.id for m in mon.moves.values()}:
                score += 0.3
            # Slightly discourage switching when active mon is healthy and not forced
            active = battle.active_pokemon[pos]
            if not battle.force_switch[pos] and active is not None and active.current_hp_fraction > 0.45:
                score -= 0.45
            return score

        active = battle.active_pokemon[pos]
        if active is None:
            return -1.0

        move_idx = (action - 7) % 20 // 5
        target_code = (action - 7) % 5 - 2
        mega = is_mega_action(action)
        tera = is_tera_action(action)

        avail_ids = [m.id for m in battle.available_moves[pos]]
        known_moves = list(active.moves.values())[:4]
        known_ids = [m.id for m in known_moves]
        mvs = (
            battle.available_moves[pos]
            if len(avail_ids) == 1 and avail_ids[0] not in known_ids
            else known_moves
        )
        if move_idx >= len(mvs):
            return -2.0
        move: Move = mvs[move_idx]
        mid = move.id

        score = 0.0
        opp_active = battle.opponent_active_pokemon

        # Status & tactical utility moves
        if move.category == MoveCategory.STATUS:
            if mid in PROTECT_MOVES:
                if active.protect_counter > 0:
                    score = -1.5
                elif active.current_hp_fraction < 0.45:
                    score = 1.15
                else:
                    score = 0.35
            elif mid == "tailwind":
                score = 2.0 if SideCondition.TAILWIND not in battle.side_conditions else -1.5
            elif mid == "trickroom":
                avg_spe = sum((active.base_stats or {}).get("spe", 80) for active in battle.active_pokemon if active) / max(1, sum(1 for a in battle.active_pokemon if a))
                tr_active = Field.TRICK_ROOM in battle.fields
                if not tr_active and avg_spe <= 75:
                    score = 2.1
                else:
                    score = -1.2
            elif mid == "spore":
                tgt = opp_active[target_code - 1] if target_code in (1, 2) else None
                if tgt is not None and not is_spore_blocked(tgt, battle):
                    score = 1.65
                else:
                    score = -1.2
            elif mid in REDIRECTION_MOVES:
                score = 1.05 if active.current_hp_fraction > 0.4 else 0.2
            elif mid == "helpinghand":
                score = 0.9 if target_code in (-1, -2) else -1.0
            elif mid in {"nastyplot", "calmmind", "swordsdance", "dragondance"}:
                score = 1.25 if active.current_hp_fraction > 0.65 and sum(active.boosts.values()) < 2 else 0.1
            elif mid in {"partingshot", "encore", "snarl", "lightscreen", "reflect"}:
                score = 0.95
            elif mid in {"raindance", "sunnyday"}:
                score = 0.65
            else:
                score = 0.3
            if tera:
                score -= 0.7  # Rarely worth burning Tera on pure status move in heuristic
            if mega:
                score += 0.42  # In Pokémon Champions, Mega Evolution grants permanent +100 BST & Mega ability immediately
            return score

        # Damaging move scoring using official Gen 9 VGC damage & priority mechanics
        acc = normalize_accuracy(move.accuracy)

        # Compute expected target damage score
        if target_code in (1, 2):
            tgt = opp_active[target_code - 1]
            if tgt is None or tgt.fainted:
                return -1.5
            dmg = estimate_vgc_damage_fraction(
                active,
                tgt,
                move,
                battle,
                self.type_chart,
                attacker_tera=tera,
                spread_targets_alive=1,
                attacker_is_own=True,
            ) * acc
            # Fake Out flinch value (only if not blocked by Covert Cloak / Inner Focus / priority blockers)
            if mid == "fakeout" and active.first_turn and dmg > 0:
                if (tgt.item or "").lower() != "covertcloak" and (tgt.ability or "").lower() not in {"innerfocus", "shielddust"}:
                    dmg += 0.55
            # Bonus for picking off weakened opponent
            if dmg >= tgt.current_hp_fraction and dmg > 0.1:
                dmg += 0.55
            score = dmg * 2.1
        elif target_code in (-1, -2):
            # Penalize attacking own ally unless healing with Pollen Puff
            if mid == "pollenpuff":
                ally = battle.active_pokemon[abs(target_code) - 1]
                score = 1.4 if (ally is not None and ally.current_hp_fraction < 0.6) else -0.5
            else:
                score = -2.5
        else:
            # Spread move or self-targeted move
            total_dmg = 0.0
            alive_opps = [o for o in opp_active if o is not None and not o.fainted]
            for opp in alive_opps:
                dmg_i = estimate_vgc_damage_fraction(
                    active,
                    opp,
                    move,
                    battle,
                    self.type_chart,
                    attacker_tera=tera,
                    spread_targets_alive=len(alive_opps),
                    attacker_is_own=True,
                ) * acc
                if dmg_i >= opp.current_hp_fraction and dmg_i > 0.1:
                    dmg_i += 0.45
                total_dmg += dmg_i
            # Penalty for ALL_ADJACENT hitting partner
            if move.target == Target.ALL_ADJACENT:
                ally = battle.active_pokemon[1 - pos]
                if ally is not None and not ally.fainted:
                    total_dmg -= 0.75 * estimate_vgc_damage_fraction(
                        active,
                        ally,
                        move,
                        battle,
                        self.type_chart,
                        attacker_tera=tera,
                        spread_targets_alive=len(alive_opps) + 1,
                        attacker_is_own=True,
                        target_side_active=battle.active_pokemon,
                    )
            score = total_dmg * 1.95

        if get_move_effective_priority(move, active, battle) > 0 and score > 0.35:
            score += 0.25

        # Strategic Terastallization / Pokémon Champions Mega Evolution bonus
        if tera:
            if score >= 1.5 and active.current_hp_fraction >= 0.45:
                score += 0.22
            else:
                score -= 0.35
        if mega:
            # Mega Evolution immediately grants +100 BST and upgraded ability for the rest of the battle
            score += 0.68 if active.current_hp_fraction >= 0.35 else 0.35

        return score

    def select_action(self, battle: DoubleBattle) -> np.ndarray:
        table = compute_joint_mask_table(battle)

        if battle.teampreview:
            picks = self.rank_teampreview(battle)
            selected = {i + 1 for i, p in enumerate(battle.team.values()) if p.selected_in_teampreview}
            remaining = [p for p in picks if p not in selected]
            if len(remaining) >= 2 and (remaining[0], remaining[1]) in table.valid_pairs:
                return np.array([remaining[0], remaining[1]], dtype=np.int64)
            return np.array(table.valid_pairs[0], dtype=np.int64)

        # Cache per-slot scores then score joint pairs (including synergy bonuses)
        s0_cache: dict[int, float] = {}
        s1_cache: dict[int, float] = {}

        best_pair = table.valid_pairs[0]
        best_score = -1e9

        def _move_id_for_action(act: int, pos: int) -> Optional[str]:
            if act < 7:
                return None
            mon = battle.active_pokemon[pos]
            if mon is None:
                return None
            m_idx = (act - 7) % 20 // 5
            mvs = list(mon.moves.values())[:4]
            return mvs[m_idx].id if m_idx < len(mvs) else None

        for a0, a1 in table.valid_pairs:
            if a0 not in s0_cache:
                s0_cache[a0] = self._score_single_slot_action(battle, a0, 0)
            if a1 not in s1_cache:
                s1_cache[a1] = self._score_single_slot_action(battle, a1, 1)

            pair_score = s0_cache[a0] + s1_cache[a1]
            m0 = _move_id_for_action(a0, 0)
            m1 = _move_id_for_action(a1, 1)
            # Penalize double-Protect on the same turn (loses momentum in VGC)
            if m0 in PROTECT_MOVES and m1 in PROTECT_MOVES:
                pair_score -= 0.75
            # Reward classic VGC lead synergy: Fake Out + Tailwind/Trick Room/Setup
            if (m0 == "fakeout" and m1 in (SPEED_CONTROL_MOVES | {"nastyplot", "calmmind"})) or (
                m1 == "fakeout" and m0 in (SPEED_CONTROL_MOVES | {"nastyplot", "calmmind"})
            ):
                pair_score += 0.45
            pair_score += self._rng.gauss(0.0, self.noise_std)
            if pair_score > best_score:
                best_score = pair_score
                best_pair = (a0, a1)

        return np.array(best_pair, dtype=np.int64)

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        assert isinstance(battle, DoubleBattle)
        action = self.select_action(battle)
        return DoublesEnv.action_to_order(action, battle, fake=False, strict=False)
