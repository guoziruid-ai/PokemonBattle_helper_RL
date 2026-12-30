"""Exact Gen 9 VGC Doubles joint action space, hierarchical masking, and human-readable formatting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from poke_env.battle.double_battle import DoubleBattle
from poke_env.battle.move import Move
from poke_env.environment.doubles_env import DoublesEnv
from poke_env.player.battle_order import DoubleBattleOrder, SingleBattleOrder

from vgc_rl.i18n import LangMode, tr_move, tr_species, tr_type
from vgc_rl.vgc_mechanics import (
    get_effective_tera_type,
    has_team_mega_evolved,
    is_champions_format,
)

ACTION_DIM: int = DoublesEnv.get_action_space_size(9)  # 107 for Gen 9

# Action index ranges in poke-env DoublesEnv (Gen 9):
#   0       : Pass
#   1..6    : Switch / Teampreview pick (1-indexed into battle.team.values())
#   7..26   : Normal move (4 moves x 5 targets [-2, -1, 0, +1, +2])
#   27..46  : Mega move
#   47..66  : Z-move
#   67..86  : Dynamax move
#   87..106 : Terastallize move

TARGET_LABELS = {
    -2: "Ally2",
    -1: "Ally1",
    0: "Field/Auto",
    1: "Opp1",
    2: "Opp2",
}


def is_switch_action(action: int) -> bool:
    return 1 <= action <= 6


def is_mega_action(action: int) -> bool:
    return 27 <= action <= 46


def is_tera_action(action: int) -> bool:
    return 87 <= action <= 106


def gimmick_group(action: int) -> int:
    """Returns 0 for non-gimmick, or 1..4 for mega/z/dynamax/tera."""
    if action < 7:
        return 0
    return (action - 7) // 20


@dataclass(frozen=True)
class JointMaskTable:
    """Precomputed exact joint legality structure for a single DoubleBattle turn.

    - ``slot0_mask``: shape ``(107,)`` float32 mask of actions for slot 0 that have >= 1 legal partner.
    - ``slot1_given_0``: dict mapping each valid ``a0`` to a ``(107,)`` float32 mask for slot 1.
    - ``valid_pairs``: list of all valid ``(a0, a1)`` tuples.
    """

    slot0_mask: np.ndarray
    slot1_given_0: dict[int, np.ndarray]
    valid_pairs: list[tuple[int, int]]

    def get_slot1_mask(self, a0: int) -> np.ndarray:
        mask = self.slot1_given_0.get(int(a0))
        if mask is not None and mask.sum() > 0:
            return mask
        # Safe fallback: union of all legal slot1 actions or pass
        fallback = np.zeros(ACTION_DIM, dtype=np.float32)
        for m in self.slot1_given_0.values():
            fallback = np.maximum(fallback, m)
        if fallback.sum() == 0:
            fallback[0] = 1.0
        return fallback


def _fast_pair_compatible(
    a0: int,
    a1: int,
    *,
    is_teampreview: bool,
    single_forced_switch: bool,
) -> bool:
    if is_teampreview:
        return is_switch_action(a0) and is_switch_action(a1) and a0 != a1
    if is_switch_action(a0) and a0 == a1:
        return False
    g0, g1 = gimmick_group(a0), gimmick_group(a1)
    if g0 > 0 and g0 == g1:
        return False
    if single_forced_switch:
        # Exactly one bench Pokemon left while both slots are force_switch:
        # one slot must switch in, the other must pass.
        if (a0 == 0 and a1 == 0) or (is_switch_action(a0) and is_switch_action(a1)):
            return False
    return True


def compute_joint_mask_table(battle: DoubleBattle) -> JointMaskTable:
    """Compute exact joint legal (a0, a1) pairs compatible with poke-env's strict DoublesEnv.

    Also enforces official single-gimmick invariants (at most 1 Mega Evolution per side per battle,
    at most 1 Terastallization per side per battle, and no Terastallization in Pokémon Champions)
    even if a custom scenario or live stream leaves stale gimmick flags.
    """
    raw0 = DoublesEnv.get_action_mask_individual(battle, 0)
    raw1 = DoublesEnv.get_action_mask_individual(battle, 1)

    mega_locked = bool(getattr(battle, "used_mega_evolve", False)) or has_team_mega_evolved(
        battle.team.values()
    )
    tera_locked = (
        bool(getattr(battle, "used_tera", False))
        or is_champions_format(getattr(battle, "format", None))
        or any(bool(getattr(m, "is_terastallized", False)) for m in battle.team.values())
    )

    def _allow_action(a: int) -> bool:
        if mega_locked and is_mega_action(a):
            return False
        if tera_locked and is_tera_action(a):
            return False
        return True

    cand0 = [i for i, v in enumerate(raw0) if v and _allow_action(i)]
    cand1 = [i for i, v in enumerate(raw1) if v and _allow_action(i)]

    slot0_mask = np.zeros(ACTION_DIM, dtype=np.float32)
    slot1_given_0: dict[int, np.ndarray] = {}
    valid_pairs: list[tuple[int, int]] = []

    if battle.teampreview:
        for a0 in cand0:
            m1 = np.zeros(ACTION_DIM, dtype=np.float32)
            for a1 in cand1:
                if _fast_pair_compatible(a0, a1, is_teampreview=True, single_forced_switch=False):
                    m1[a1] = 1.0
                    valid_pairs.append((a0, a1))
            if m1.sum() > 0:
                slot0_mask[a0] = 1.0
                slot1_given_0[a0] = m1
    else:
        single_forced = (
            all(battle.force_switch)
            and len(battle.available_switches[0]) == 1
        )
        # Pre-convert legal individual actions to SingleBattleOrders for exact join verification
        orders0: dict[int, SingleBattleOrder] = {}
        orders1: dict[int, SingleBattleOrder] = {}
        for a0 in cand0:
            try:
                orders0[a0] = DoublesEnv._action_to_order_individual(
                    np.int64(a0), battle, fake=False, pos=0
                )
            except ValueError:
                continue
        for a1 in cand1:
            try:
                orders1[a1] = DoublesEnv._action_to_order_individual(
                    np.int64(a1), battle, fake=False, pos=1
                )
            except ValueError:
                continue

        for a0, o0 in orders0.items():
            m1 = np.zeros(ACTION_DIM, dtype=np.float32)
            for a1, o1 in orders1.items():
                if not _fast_pair_compatible(
                    a0, a1, is_teampreview=False, single_forced_switch=single_forced
                ):
                    continue
                if DoubleBattleOrder.join_orders([o0], [o1]):
                    m1[a1] = 1.0
                    valid_pairs.append((a0, a1))
            if m1.sum() > 0:
                slot0_mask[a0] = 1.0
                slot1_given_0[a0] = m1

    # Ultra-safe fallback (e.g., waiting turns or unexpected protocol edge cases)
    if not valid_pairs:
        a0 = cand0[0] if cand0 else 0
        a1 = cand1[0] if cand1 else 0
        slot0_mask[a0] = 1.0
        m1 = np.zeros(ACTION_DIM, dtype=np.float32)
        m1[a1] = 1.0
        slot1_given_0[a0] = m1
        valid_pairs.append((a0, a1))

    return JointMaskTable(
        slot0_mask=slot0_mask,
        slot1_given_0=slot1_given_0,
        valid_pairs=valid_pairs,
    )


def decode_move_from_action(
    battle: DoubleBattle, action: int, pos: int
) -> tuple[Optional[Move], int, int]:
    """Canonical decoder for a move action (>= 7): returns (Move | None, target_code, gimmick_group)."""
    active_mon = battle.active_pokemon[pos]
    if active_mon is None or action < 7:
        return None, 0, 0
    move_idx = (action - 7) % 20 // 5
    target_code = (action - 7) % 5 - 2
    gimmick = gimmick_group(action)

    avail_ids = [m.id for m in battle.available_moves[pos]]
    known_moves = list(active_mon.moves.values())[:4]
    known_ids = [m.id for m in known_moves]
    mvs = (
        battle.available_moves[pos]
        if len(avail_ids) == 1 and avail_ids[0] not in known_ids
        else known_moves
    )
    mv = mvs[move_idx] if move_idx < len(mvs) else None
    return mv, target_code, gimmick


def describe_slot_action(
    battle: DoubleBattle,
    action: int,
    pos: int,
    lang: LangMode = "bilingual",
) -> str:
    """Format a single slot's discrete action into a readable VGC decision string (zh/en/bilingual)."""
    if action == 0:
        return "跳过" if lang == "zh" else ("Pass" if lang == "en" else "跳过(Pass)")
    team_list = list(battle.team.values())
    if is_switch_action(action):
        idx = action - 1
        mon_name = tr_species(team_list[idx].species, lang) if idx < len(team_list) else f"Mon#{action}"
        if battle.teampreview:
            return f"选出 {mon_name}" if lang == "zh" else (f"Pick {mon_name}" if lang == "en" else f"选出 {mon_name}")
        return f"换入 {mon_name}" if lang == "zh" else (f"Switch -> {mon_name}" if lang == "en" else f"换入 {mon_name}")

    active_mon = battle.active_pokemon[pos]
    if active_mon is None:
        return f"Action({action})"

    mv, target_code, gimmick = decode_move_from_action(battle, action, pos)
    move_name = tr_move(mv.id, lang) if mv is not None else f"move{(action - 7) % 20 // 5}"
    target_label = TARGET_LABELS.get(target_code, str(target_code))

    # Enhance target label with localized active species name
    if target_code in (1, 2):
        opp = battle.opponent_active_pokemon[target_code - 1]
        if opp is not None:
            sp_lbl = tr_species(opp.species, lang)
            prefix = f"敌{target_code}" if lang == "zh" else f"Opp{target_code}"
            target_label = f"{prefix}({sp_lbl})"
    elif target_code in (-1, -2):
        ally = battle.active_pokemon[abs(target_code) - 1]
        if ally is not None:
            sp_lbl = tr_species(ally.species, lang)
            prefix = f"友{abs(target_code)}" if lang == "zh" else f"Ally{abs(target_code)}"
            target_label = f"{prefix}({sp_lbl})"

    suffix = ""
    if gimmick == 4:
        tera_t = get_effective_tera_type(active_mon, battle)
        if tera_t is not None:
            t_lbl = tr_type(tera_t.name, lang)
            suffix = f" [太晶:{t_lbl}]" if lang != "en" else f" [Tera:{t_lbl}]"
        else:
            suffix = " [太晶]" if lang != "en" else " [Tera]"
    elif gimmick == 1:
        suffix = " [超级进化]" if lang == "zh" else (" [Mega]" if lang == "en" else " [超级进化/Mega]")

    if target_code == 0:
        return f"{move_name}{suffix}"
    return f"{move_name} -> {target_label}{suffix}"


def describe_action(
    battle: DoubleBattle,
    action: tuple[int, int] | np.ndarray,
    lang: LangMode = "bilingual",
) -> str:
    """Format a joint (slot0, slot1) doubles action into human-readable text (zh/en/bilingual)."""
    a0, a1 = int(action[0]), int(action[1])
    if battle.teampreview:
        s0 = describe_slot_action(battle, a0, 0, lang=lang)
        s1 = describe_slot_action(battle, a1, 1, lang=lang)
        selected_count = sum(1 for p in battle.team.values() if p.selected_in_teampreview)
        if lang == "zh":
            phase = "首发" if selected_count == 0 else "后排"
            return f"选出[{phase}]: ({s0}, {s1})"
        if lang == "en":
            phase = "Leads" if selected_count == 0 else "Back"
            return f"TeamPreview[{phase}]: ({s0}, {s1})"
        phase = "首发/Leads" if selected_count == 0 else "后排/Back"
        return f"选出[{phase}]: ({s0}, {s1})"

    mon0 = tr_species(battle.active_pokemon[0].species, lang) if battle.active_pokemon[0] else ("空位" if lang == "zh" else "Empty")
    mon1 = tr_species(battle.active_pokemon[1].species, lang) if battle.active_pokemon[1] else ("空位" if lang == "zh" else "Empty")
    d0 = describe_slot_action(battle, a0, 0, lang=lang)
    d1 = describe_slot_action(battle, a1, 1, lang=lang)
    if lang == "zh":
        return f"左位({mon0}): {d0} | 右位({mon1}): {d1}"
    return f"Slot0({mon0}): {d0} | Slot1({mon1}): {d1}"
