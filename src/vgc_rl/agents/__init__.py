"""VGC Doubles agents: neural autoregressive policy, RL player wrapper, and tactical heuristics."""

from vgc_rl.agents.heuristics import HeuristicVGCPlayer, RandomVGCPlayer
from vgc_rl.agents.network import ActionRecommendation, VGCAutoregressivePolicy
from vgc_rl.agents.rl_player import RLVGCPlayer

__all__ = [
    "ActionRecommendation",
    "HeuristicVGCPlayer",
    "RLVGCPlayer",
    "RandomVGCPlayer",
    "VGCAutoregressivePolicy",
]
