from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    dynamic_features: int
    static_features: int
    temporal_channels: int = 32
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    dropout: float = 0.1
    fusion_hidden: int = 64
    latent_dim: int = 32
    mixture_components: int = 4
    minimum_velocity: float = 0.2
    minimum_shape: float = 0.45
    log_scale_min: float = -2.5
    log_scale_max: float = 4.2
    scale_min: float = 0.05
    scale_max: float = 80.0

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], dynamic_features: int, static_features: int
    ) -> "ModelConfig":
        values = dict(data)
        values["dynamic_features"] = dynamic_features
        values["static_features"] = static_features
        values["dilations"] = tuple(values.get("dilations", (1, 2, 4, 8)))
        return cls(**values)
