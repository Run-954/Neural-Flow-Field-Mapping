"""Deterministic CPU checks for the v0.8.2 topology comparison."""
import pytest
import torch

from src.topology_variants import (
    VARIANTS,
    CausalTopologyHopfFlow,
    Diffeo3DReadout,
    run_topology_ukf,
)


@pytest.fixture(autouse=True)
def deterministic_cpu():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        yield
    torch.set_num_threads(previous_threads)


@torch.no_grad()
def test_all_variants_are_strictly_causal():
    emg = torch.randn(2, 12, 12)
    cutoff = 7
    perturbed = emg.clone()
    perturbed[:, cutoff:] += 10 * torch.randn_like(perturbed[:, cutoff:])
    for variant in VARIANTS:
        model = CausalTopologyHopfFlow(variant).eval()
        first = model(emg, torch.tensor([12, 10]), sample_u=False)
        second = model(perturbed, torch.tensor([10, 12]), sample_u=False)
        prefix = model(emg[:, :cutoff], torch.tensor([cutoff, cutoff]), sample_u=False)
        torch.testing.assert_close(first["z0"], second["z0"])
        for key in ("u_mean", "z_ctrl", "z_auto", "read_ctrl"):
            torch.testing.assert_close(first[key][:, :cutoff - 1], second[key][:, :cutoff - 1])
            torch.testing.assert_close(first[key][:, :cutoff - 1], prefix[key])


@torch.no_grad()
def test_3d_diffeomorphism_roundtrip_with_nontrivial_field():
    readout = Diffeo3DReadout()
    torch.testing.assert_close(readout.A, torch.eye(3))
    readout.affine_log.normal_(std=0.25)
    readout.b.normal_()
    readout.ode_net[-1].weight.normal_(std=0.25)
    readout.ode_net[-1].bias.normal_(std=0.4)
    z = 3 * torch.randn(64, 3)
    y = readout(z)
    assert (y - (z @ readout.A.T + readout.b)).abs().max() > 0.01
    assert (readout.inverse(y) - z).norm(dim=-1).max() < 1e-4


@torch.no_grad()
def test_cylindrical_hopf_lyapunov_and_vertical_decay():
    model = CausalTopologyHopfFlow("a2_cylindrical3d").double()
    z = torch.tensor([[0.2, 0.3, 2.0], [1.8, 0.1, -1.0]], dtype=torch.float64)
    u = torch.zeros_like(z)
    gamma3 = torch.nn.functional.softplus(model.raw_gamma3) + 0.5
    h = gamma3 * model.dt

    def energy(state):
        radius_sq = state[..., :2].square().sum(-1)
        return (radius_sq - 1).square() / 4 + state[..., 2].square() / 2

    for _ in range(50):
        after = model.step(z, u)
        torch.testing.assert_close(after[..., 2], (1 - h + h.square() / 2) * z[..., 2])
        assert torch.all(energy(after) < energy(z))
        z = after


@torch.no_grad()
def test_predicted_and_oracle_contact_change_gated_readout():
    model = CausalTopologyHopfFlow("a3_contact_gate")
    z = torch.tensor([[0.3, -0.5], [-0.4, 0.1]])
    oracle = torch.ones_like(z)
    torch.testing.assert_close(model.decode(z), model.decode(z, oracle))
    delta = model.diffeo_readout.delta_net
    delta[0].weight.zero_()
    delta[0].bias.zero_()
    delta[0].weight[0, 2] = 1.0
    delta[-1].weight[:, 0] = 1.0
    predicted = model.predict_contact_logits(z)[..., 0, :].sigmoid()
    torch.testing.assert_close(model.decode(z), model.decode(z, predicted))
    assert (model.decode(z, oracle) - model.decode(z)).abs().min() > 0.03


@torch.no_grad()
def test_5d_and_6d_ukf_are_finite_and_prefix_causal():
    emg = torch.randn(2, 14, 12)
    for variant in VARIANTS:
        model = CausalTopologyHopfFlow(variant).double().eval()
        output = model(emg.double(), torch.tensor([14, 14]), sample_u=False)
        z0, controls = output["z0"], output["u_mean"]
        hip = output["read_ctrl"][..., 0] + 0.1
        q_diag = torch.full((model.latent_dim + 3,), 0.005)
        override = None
        if variant == "a3_contact_gate":
            model.diffeo_readout.delta_net[-1].weight.normal_(std=0.3)
            override = (torch.rand(2, 13, 2) > 0.5).double()
        z, slow = run_topology_ukf(model, z0, controls, hip, q_diag, 0.02, contact_override=override)
        assert z.shape == (2, 13, model.latent_dim)
        assert slow.shape == (2, 13, 3)
        assert z.dtype == slow.dtype == torch.float64
        assert torch.isfinite(z).all() and torch.isfinite(slow).all()
        prefix = None if override is None else override[0, :7]
        single, single_slow = run_topology_ukf(
            model, z0[0], controls[0, :7], hip[0, :7], q_diag, 0.02, contact_override=prefix,
        )
        torch.testing.assert_close(single, z[0, :7])
        torch.testing.assert_close(single_slow, slow[0, :7])
        if override is not None:
            predicted, _ = run_topology_ukf(model, z0, controls, hip, q_diag, 0.02)
            assert not torch.allclose(predicted, z)
