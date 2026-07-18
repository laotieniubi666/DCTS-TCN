from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


@dataclass
class SurvivalParameters:
    mixture_weights: torch.Tensor
    velocity: torch.Tensor
    scales: torch.Tensor
    shapes: torch.Tensor
    latent: torch.Tensor


class CausalConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.left_padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (self.left_padding, 0))
        return self.conv(x)


class ResidualCausalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation)
        self.dropout = nn.Dropout(dropout)
        self.activation = nn.GELU()
        self.projection = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.batch_norm = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.projection(x)
        out = self.dropout(self.activation(self.conv1(x)))
        out = self.dropout(self.activation(self.conv2(out)))
        return self.batch_norm(residual + out)


class TemporalEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        in_channels = config.dynamic_features
        for dilation in config.dilations:
            blocks.append(
                ResidualCausalBlock(
                    in_channels=in_channels,
                    out_channels=config.temporal_channels,
                    kernel_size=config.kernel_size,
                    dilation=dilation,
                    dropout=config.dropout,
                )
            )
            in_channels = config.temporal_channels
        self.network = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, time, features]
        encoded = self.network(x.transpose(1, 2))
        return encoded[:, :, -1]


class DCTSTCN(nn.Module):
    """Degradation-clock TCN with a continuous mixture-Weibull survival field."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.temporal_encoder = TemporalEncoder(config)
        self.fusion = nn.Sequential(
            nn.Linear(config.temporal_channels + config.static_features, config.fusion_hidden),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.fusion_hidden, config.latent_dim),
            nn.GELU(),
        )
        self.velocity_head = nn.Linear(config.latent_dim, 1)
        self.mixture_head = nn.Linear(config.latent_dim, config.mixture_components)
        self.base_log_scale_head = nn.Linear(config.latent_dim, 1)

        initial_offsets = torch.linspace(-0.9, 0.9, config.mixture_components)
        initial_shapes = torch.linspace(0.8, 2.0, config.mixture_components)
        inverse_softplus = torch.log(torch.expm1(initial_shapes - config.minimum_shape))
        self.component_offsets = nn.Parameter(initial_offsets)
        self.raw_shapes = nn.Parameter(inverse_softplus)

    @property
    def receptive_field(self) -> int:
        return 1 + 2 * (self.config.kernel_size - 1) * sum(self.config.dilations)

    def forward(self, dynamic: torch.Tensor, static: torch.Tensor) -> SurvivalParameters:
        history_state = self.temporal_encoder(dynamic)
        latent = self.fusion(torch.cat([history_state, static], dim=-1))

        velocity = F.softplus(self.velocity_head(latent).squeeze(-1))
        velocity = velocity + self.config.minimum_velocity
        mixture_weights = F.softmax(self.mixture_head(latent), dim=-1)
        base_log_scale = self.base_log_scale_head(latent).squeeze(-1)
        base_log_scale = torch.clamp(
            base_log_scale,
            min=self.config.log_scale_min,
            max=self.config.log_scale_max,
        )
        scales = torch.exp(base_log_scale[:, None] + self.component_offsets[None, :])
        scales = torch.clamp(
            scales,
            min=self.config.scale_min,
            max=self.config.scale_max,
        )
        shapes = F.softplus(self.raw_shapes) + self.config.minimum_shape
        return SurvivalParameters(
            mixture_weights=mixture_weights,
            velocity=velocity,
            scales=scales,
            shapes=shapes,
            latent=latent,
        )

    def log_survival_from_params(
        self, params: SurvivalParameters, times: torch.Tensor
    ) -> torch.Tensor:
        times_2d = _align_times(times, params.velocity)
        scaled = params.velocity[:, None, None] * times_2d[:, :, None]
        scaled = scaled / params.scales[:, None, :]
        power = torch.pow(torch.clamp(scaled, min=0.0), params.shapes[None, None, :])
        log_components = torch.log(params.mixture_weights.clamp_min(1e-12))[:, None, :] - power
        return torch.logsumexp(log_components, dim=-1)

    def survival_from_params(
        self, params: SurvivalParameters, times: torch.Tensor
    ) -> torch.Tensor:
        survival = torch.exp(self.log_survival_from_params(params, times))
        return torch.clamp(survival, min=0.0, max=1.0)

    def log_density_from_params(
        self, params: SurvivalParameters, times: torch.Tensor
    ) -> torch.Tensor:
        times_2d = _align_times(times, params.velocity)
        time_eps = torch.clamp(times_2d, min=1e-8)
        velocity = params.velocity[:, None, None]
        scales = params.scales[:, None, :]
        shapes = params.shapes[None, None, :]
        scaled = velocity * time_eps[:, :, None] / scales
        scaled = scaled.clamp_min(1e-12)
        power = torch.pow(scaled, shapes)
        log_component_density = (
            torch.log(params.mixture_weights.clamp_min(1e-12))[:, None, :]
            + torch.log(velocity)
            + torch.log(shapes)
            - torch.log(scales)
            + (shapes - 1.0) * torch.log(scaled)
            - power
        )
        return torch.logsumexp(log_component_density, dim=-1)

    def restricted_mean_from_params(
        self,
        params: SurvivalParameters,
        horizon_years: float = 30.0,
        step_years: float = 0.5,
    ) -> torch.Tensor:
        grid = torch.arange(
            0.0,
            horizon_years + step_years * 0.5,
            step_years,
            device=params.velocity.device,
            dtype=params.velocity.dtype,
        )
        survival = self.survival_from_params(params, grid)
        return torch.trapz(survival, grid, dim=1)

    def survival(
        self, dynamic: torch.Tensor, static: torch.Tensor, times: torch.Tensor
    ) -> torch.Tensor:
        return self.survival_from_params(self(dynamic, static), times)

    def restricted_mean(
        self,
        dynamic: torch.Tensor,
        static: torch.Tensor,
        horizon_years: float = 30.0,
        step_years: float = 0.5,
    ) -> torch.Tensor:
        params = self(dynamic, static)
        return self.restricted_mean_from_params(params, horizon_years, step_years)


def _align_times(times: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    times = times.to(device=reference.device, dtype=reference.dtype)
    if times.ndim == 0:
        return times.expand(reference.shape[0], 1)
    if times.ndim == 1:
        if times.shape[0] == reference.shape[0]:
            return times[:, None]
        return times[None, :].expand(reference.shape[0], -1)
    if times.ndim == 2:
        if times.shape[0] == 1:
            return times.expand(reference.shape[0], -1)
        if times.shape[0] != reference.shape[0]:
            raise ValueError("The first dimension of times must match the batch size.")
        return times
    raise ValueError("times must be a scalar, vector, or matrix")


def survival_nll(
    model: DCTSTCN,
    params: SurvivalParameters,
    durations: torch.Tensor,
    events: torch.Tensor,
) -> torch.Tensor:
    log_density = model.log_density_from_params(params, durations).squeeze(-1)
    log_survival = model.log_survival_from_params(params, durations).squeeze(-1)
    events = events.to(dtype=log_density.dtype)
    log_likelihood = events * log_density + (1.0 - events) * log_survival
    return -torch.mean(log_likelihood)
