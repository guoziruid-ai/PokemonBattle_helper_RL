"""Configuration dataclasses for VGC RL training, simulation, and meta analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SHOWDOWN_DIR = PROJECT_ROOT / "external" / "pokemon-showdown"


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@dataclass
class ShowdownConfig:
    host: str = "127.0.0.1"
    port: int = 8000
    showdown_dir: str = str(DEFAULT_SHOWDOWN_DIR)
    auto_start: bool = False
    startup_timeout: float = 20.0

    @property
    def websocket_url(self) -> str:
        return f"ws://{self.host}:{self.port}/showdown/websocket"


@dataclass
class EnvConfig:
    battle_format: str = "gen9vgc2025regi"
    accept_open_team_sheet: bool = True
    choose_on_teampreview: bool = True
    hp_reward_weight: float = 0.25
    faint_reward_weight: float = 0.50
    win_reward: float = 2.0
    strict_actions: bool = True


@dataclass
class ModelConfig:
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    ff_dim: int = 256
    dropout: float = 0.0
    action_embed_dim: int = 32
    use_recurrent_belief: bool = True
    num_quantiles: int = 11
    use_aux_belief_head: bool = True


@dataclass
class PPOConfig:
    episodes: int = 100
    mode: str = "heuristic"  # "heuristic" | "selfplay" | "random"
    device: str = "auto"
    seed: int = 42
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    value_coef: float = 0.5
    quantile_loss_coef: float = 0.5
    belief_loss_coef: float = 0.20
    cts_dropout_prob: float = 0.25
    entropy_coef: float = 0.015
    max_grad_norm: float = 0.5
    update_every_episodes: int = 4
    ppo_epochs: int = 4
    minibatch_size: int = 64
    snapshot_interval: int = 20
    max_snapshots: int = 8
    heuristic_mix_prob: float = 0.25
    checkpoint_dir: str = str(PROJECT_ROOT / "outputs" / "checkpoints")


@dataclass
class MetaConfig:
    battle_format: str = "gen9vgc2025regi"
    games_per_pair: int = 2
    accept_open_team_sheet: bool = True
    output_dir: str = str(PROJECT_ROOT / "outputs" / "meta")


@dataclass
class AppConfig:
    showdown: ShowdownConfig = field(default_factory=ShowdownConfig)
    env: EnvConfig = field(default_factory=EnvConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    meta: MetaConfig = field(default_factory=MetaConfig)

    def to_yaml(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AppConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw: dict[str, Any] = yaml.safe_load(f) or {}
        return cls(
            showdown=ShowdownConfig(**raw.get("showdown", {})),
            env=EnvConfig(**raw.get("env", {})),
            model=ModelConfig(**raw.get("model", {})),
            ppo=PPOConfig(**raw.get("ppo", {})),
            meta=MetaConfig(**raw.get("meta", {})),
        )
