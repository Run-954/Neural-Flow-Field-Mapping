import math
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.func import jvp

from src.hopf_phs_bridge import (
    PHS_DIRS, AnchoredHopfPHSDform, ReadoutRadWrapper, SceneEffectiveField,
    load_frozen_v050_hopf, load_phs_field, phs_velocity, rollout_phs_from_emg_ic,
)
from src.unified_model import UnifiedHopfFlow


@pytest.fixture(scope="module")
def hopf() -> UnifiedHopfFlow:
    return load_frozen_v050_hopf()


@pytest.fixture(scope="module", params=PHS_DIRS.values(), ids=PHS_DIRS.keys())
def phs(request: pytest.FixtureRequest) -> tuple[nn.Module, Tensor]:
    phs_dir: Path = request.param
    return load_phs_field(phs_dir)


def test_frozen_fields(hopf: UnifiedHopfFlow, phs: tuple[nn.Module, Tensor]) -> None:
    shaper, center = phs
    points = torch.tensor([[0.12, 0.20], [0.25, -0.10]], requires_grad=True)
    velocity = phs_velocity(shaper, points)
    reference = shaper(0.0, torch.cat((points, points), dim=-1))[..., :2]
    torch.testing.assert_close(velocity, reference)
    assert torch.isfinite(velocity).all()
    assert torch.isfinite(torch.autograd.grad(velocity.sum(), points)[0]).all()
    assert torch.isfinite(hopf.autonomous_drift(points)).all()
    assert center.shape == (2,) and torch.isfinite(center).all()
    for model in (hopf, shaper):
        assert not model.training
        assert all(not parameter.requires_grad for parameter in model.parameters())


def test_effective_field_and_mapping_roundtrips(hopf: UnifiedHopfFlow) -> None:
    phase = torch.arange(64) * (2 * math.pi / 64)
    z = torch.stack((phase.cos(), phase.sin()), dim=-1)
    u = torch.stack((0.2 + phase.cos(), (2 * phase).sin(), (4 * phase).cos()), dim=-1)
    effective = SceneEffectiveField(hopf, z, u)
    assert effective.coef.shape == (9, 3)
    torch.testing.assert_close(effective(z), hopf.autonomous_drift(z) + hopf.control_drift(z, u))

    # Check the value and tangent at the atan2 branch cut as approached from both sides.
    edge = torch.tensor([[-1.0, -1e-6], [-1.0, 1e-6]])
    tangent = torch.tensor([[0.0, 1.0]]).expand_as(edge)
    values, derivatives = jvp(effective, (edge,), (tangent,))
    torch.testing.assert_close(values[0], values[1], atol=1e-4, rtol=0)
    torch.testing.assert_close(derivatives[0], derivatives[1], atol=1e-4, rtol=0)

    native = ReadoutRadWrapper(hopf, torch.tensor([10.0, -30.0]),
                               torch.tensor([20.0, 25.0]), torch.tensor([0.2, -0.5]))
    dform = AnchoredHopfPHSDform()
    q = z @ torch.tensor([[0.2, 0.1], [0.08, -0.4]]) + torch.tensor([0.1, -0.2])
    dform.init_from_pairs(z, q)
    torch.testing.assert_close(dform(z), q)
    with torch.no_grad():
        dform.ode_net[-1].weight.fill_(0.02)
    for mapping in (native, dform):
        assert (mapping.inverse(mapping(z)) - z).norm(dim=-1).max() < 1e-4


@torch.no_grad()
def test_phs_rollout_starts_at_next_frame(phs: tuple[nn.Module, Tensor]) -> None:
    shaper, _ = phs
    mapping = AnchoredHopfPHSDform()
    z0 = torch.tensor([0.12, -0.10])
    mapping.speed_net[-1].bias.add_(1.0)
    warped = rollout_phs_from_emg_ic(shaper, mapping, z0, 50)
    unwarped = rollout_phs_from_emg_ic(shaper, mapping, z0, 50, use_speed_warp=False)
    for path in (warped, unwarped):
        assert path.shape == (50, 2)
        assert torch.isfinite(path).all()
        assert not torch.allclose(path[0], mapping(z0))
    half_frames = rollout_phs_from_emg_ic(shaper, mapping, z0, 2, dt=0.005)
    torch.testing.assert_close(warped[0], half_frames[-1], atol=1e-6, rtol=0)
    assert not torch.allclose(warped, unwarped)
