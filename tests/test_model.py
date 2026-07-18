from __future__ import annotations

import torch

from dcts_tcn.config import ModelConfig
from dcts_tcn.model import DCTSTCN, survival_nll


def make_model() -> DCTSTCN:
    return DCTSTCN(
        ModelConfig(
            dynamic_features=12,
            static_features=12,
            temporal_channels=8,
            fusion_hidden=16,
            latent_dim=8,
            mixture_components=4,
            dropout=0.0,
        )
    )


def test_survival_is_valid_and_monotone() -> None:
    torch.manual_seed(7)
    model = make_model().eval()
    dynamic = torch.randn(6, 32, 12)
    static = torch.randn(6, 12)
    times = torch.tensor([0.0, 0.5, 1.0, 2.0, 5.0])
    with torch.no_grad():
        params = model(dynamic, static)
        survival = model.survival_from_params(params, times)
        rmst = model.restricted_mean_from_params(params, 10.0, 0.25)
    assert survival.shape == (6, 5)
    assert torch.allclose(survival[:, 0], torch.ones(6), atol=1e-6)
    assert torch.all((survival >= 0.0) & (survival <= 1.0))
    assert torch.all(survival[:, 1:] <= survival[:, :-1] + 1e-7)
    assert torch.all((rmst >= 0.0) & (rmst <= 10.0 + 1e-5))
    assert torch.all(params.velocity > 0.2)
    assert torch.allclose(params.mixture_weights.sum(dim=1), torch.ones(6), atol=1e-6)


def test_censoring_aware_loss_is_finite_and_differentiable() -> None:
    torch.manual_seed(11)
    model = make_model().train()
    dynamic = torch.randn(8, 32, 12)
    static = torch.randn(8, 12)
    durations = torch.linspace(0.2, 8.0, 8)
    events = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0], dtype=torch.float32)
    loss = survival_nll(model, model(dynamic, static), durations, events)
    assert torch.isfinite(loss)
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.requires_grad]
    assert any(gradient is not None and torch.isfinite(gradient).all() for gradient in gradients)


def test_receptive_field_covers_full_history() -> None:
    model = make_model()
    assert model.receptive_field == 61
    assert model.receptive_field > 32
