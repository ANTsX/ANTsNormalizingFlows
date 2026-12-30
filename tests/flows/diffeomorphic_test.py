import math
import unittest

import torch
import torch.nn as nn
from torch.func import jacrev, vmap
from torch.testing import assert_close

from antsnormflows import ConditionalNormalizingFlow, NormalizingFlow
from antsnormflows.distributions.base import DiagGaussian
from antsnormflows.flows import (
    DiffeomorphicFlow,
    NonStationaryDiffeomorphicFlow,
    SmoothVelocityMLP,
)
from antsnormflows.utils import (
    BijectiveDiffeomorphicFlow,
    contour_traversal,
    diffeomorphic_diagnostics,
    factorize_pullback_metric,
    geodesic_energy,
    inverse_consistency_penalty,
    optimize_pullback_geodesic,
    pullback_metric,
    riemannian_pcf_diagnostics,
    riemannian_pcf_penalty,
)
from tests.flows.flow_test import FlowTest


class _LinearVelocity(nn.Module):
    """Exact linear velocity field v(z) = z @ A.T for analytical verification."""

    def __init__(self, matrix: torch.Tensor):
        super().__init__()
        self.A = nn.Parameter(matrix.clone())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.A.T


class _ToySmoothDecoder(nn.Module):
    """Smooth nonlinear injective map R^d -> R^D (D > d)."""

    def __init__(self, d: int = 4, D: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 16),
            nn.SiLU(),
            nn.Linear(16, D),
        )

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        return self.net(u)


class DiffeomorphicFlowTest(FlowTest):
    def setUp(self):
        torch.manual_seed(42)

    def test_smooth_velocity_mlp_shapes_and_activations(self):
        for act in ("tanh", "silu", "gelu", "softplus"):
            net = SmoothVelocityMLP(dim=4, hidden_dims=(16, 16), activation=act, init_zeros=True)
            x_batched = torch.randn(5, 4)
            x_single = torch.randn(4)
            assert_close(net(x_batched), torch.zeros_like(x_batched))
            assert_close(net(x_single), torch.zeros_like(x_single))

        # Context conditioning and broadcasting
        cnet = SmoothVelocityMLP(dim=3, hidden_dims=(12,), context_dim=2, init_zeros=False)
        z = torch.randn(6, 3)
        c = torch.randn(6, 2)
        c_bcast = torch.randn(1, 2)
        assert cnet(z, c).shape == (6, 3)
        assert cnet(z, c_bcast).shape == (6, 3)
        assert cnet(z[0], c[0]).shape == (3,)

        with self.assertRaises(ValueError):
            cnet(z)
        with self.assertRaises(ValueError):
            SmoothVelocityMLP(dim=3, context_dim=0)(z, c)

    def test_rk4_and_midpoint_invertibility_and_float64_precision(self):
        for integrator in ("rk4", "midpoint"):
            with self.subTest(integrator=integrator):
                net = SmoothVelocityMLP(
                    dim=4, hidden_dims=(24, 24), activation="tanh", init_zeros=False, init_scale=0.15
                )
                flow = DiffeomorphicFlow(net, num_steps=8, integrator=integrator)
                x = torch.randn(6, 4)
                tol = 1e-4 if integrator == "rk4" else 5e-3
                self.checkForwardInverse(flow, x, atol=tol, rtol=tol)

                # Verify float64 precision preservation (stable_fp_dtype)
                flow64 = flow.double()
                x64 = x.double()
                y64, ld64 = flow64(x64)
                x64_rec, ld64_inv = flow64.inverse(y64)
                assert y64.dtype == torch.float64
                assert ld64.dtype == torch.float64
                if integrator == "rk4":
                    assert_close(x64_rec, x64, atol=1e-6, rtol=1e-6)
                    assert_close(ld64 + ld64_inv, torch.zeros_like(ld64), atol=1e-6, rtol=1e-6)

    def test_exact_log_det_matches_bruteforce_jacobian(self):
        # 1. Euler + exact slogdet matches discrete Jacobian to float64 machine precision
        net = SmoothVelocityMLP(
            dim=3, hidden_dims=(16, 16), activation="tanh", init_zeros=False, init_scale=0.15
        ).double()
        flow_euler = DiffeomorphicFlow(net, num_steps=5, integrator="euler", log_det_method="exact")
        x = torch.randn(4, 3, dtype=torch.float64)
        _, ld_euler = flow_euler(x)
        for i in range(4):
            J = torch.autograd.functional.jacobian(
                lambda xi: flow_euler(xi.unsqueeze(0))[0].squeeze(0), x[i]
            )
            ld_brute = torch.linalg.slogdet(J)[1]
            assert_close(ld_euler[i], ld_brute, atol=1e-10, rtol=1e-10)

        # 2. RK4 + exact continuous trace matches brute-force Jacobian to O(dt^4)
        flow_rk4 = DiffeomorphicFlow(net, num_steps=10, integrator="rk4", log_det_method="exact")
        _, ld_rk4 = flow_rk4(x)
        for i in range(4):
            J = torch.autograd.functional.jacobian(
                lambda xi: flow_rk4(xi.unsqueeze(0))[0].squeeze(0), x[i]
            )
            ld_brute = torch.linalg.slogdet(J)[1]
            assert_close(ld_rk4[i], ld_brute, atol=1e-6, rtol=1e-6)

    def test_corrected_taylor2_sign_on_rotational_velocity(self):
        # Pure rotation: A = [[0, -omega], [omega, 0]], Tr(A) = 0, Tr(A^2) = -2*omega^2
        # Exact single Euler step: det(I + h A) = 1 + h^2 omega^2 > 1
        # Mercator expansion: log(1 + h^2 omega^2) = +h^2 omega^2 + O(h^4) > 0
        # (Salman et al. Appendix D's -0.5 h^2 Tr(J^T J) erroneously gave -h^2 omega^2 < 0)
        omega = 0.2
        A = torch.tensor([[0.0, -omega], [omega, 0.0]], dtype=torch.float64)
        vel = _LinearVelocity(A)
        flow = DiffeomorphicFlow(vel, num_steps=4, integrator="euler", log_det_method="taylor2")
        x = torch.randn(5, 2, dtype=torch.float64)
        _, ld_t2 = flow(x)

        h = 1.0 / 4.0
        expected_step = -0.5 * (h ** 2) * (-2.0 * omega ** 2)  # +h^2 * omega^2 > 0
        expected_total = torch.full((5,), 4.0 * expected_step, dtype=torch.float64)
        assert (ld_t2 > 0).all()
        assert_close(ld_t2, expected_total, atol=1e-12, rtol=1e-12)

    def test_round_trip_error_decreases_with_num_steps(self):
        net = SmoothVelocityMLP(
            dim=3, hidden_dims=(16, 16), activation="tanh", init_zeros=False, init_scale=0.25
        ).double()
        x = torch.randn(16, 3, dtype=torch.float64)
        errors = []
        for steps in (1, 2, 4, 8):
            flow = DiffeomorphicFlow(net, num_steps=steps, integrator="euler", log_det_method="exact")
            with torch.no_grad():
                y, _ = flow(x)
                x_rec, _ = flow.inverse(y)
                errors.append((x - x_rec).norm(dim=-1).mean().item())
        assert errors[0] > errors[1] > errors[2] > errors[3]

    def test_hutchinson_unbiased_and_differentiable(self):
        net = SmoothVelocityMLP(
            dim=6, hidden_dims=(16, 16), activation="silu", init_zeros=False, init_scale=0.1
        )
        flow_exact = DiffeomorphicFlow(net, num_steps=4, integrator="rk4", log_det_method="exact")
        flow_hutch = DiffeomorphicFlow(
            net, num_steps=4, integrator="rk4", log_det_method="hutchinson", num_probes=64
        )
        x = torch.randn(4, 6)
        _, ld_exact = flow_exact(x)
        _, ld_hutch = flow_hutch(x)
        assert torch.isfinite(ld_hutch).all()
        assert_close(ld_hutch, ld_exact, atol=0.15, rtol=0.15)

        # Gradients flow through Hutchinson log_det
        net.zero_grad()
        loss = ld_hutch.mean()
        loss.backward()
        grads = [p.grad for p in net.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)

        # Auto mode switches to Hutchinson when d > exact_max_dim
        flow_auto = DiffeomorphicFlow(net, num_steps=2, integrator="rk4", log_det_method="auto", exact_max_dim=4)
        y_auto, ld_auto = flow_auto(x)
        assert y_auto.shape == x.shape
        assert ld_auto.shape == (4,)

    def test_non_stationary_and_core_models(self):
        # 1. NormalizingFlow with NonStationaryDiffeomorphicFlow
        q0 = DiagGaussian(3)
        ns_flow = NonStationaryDiffeomorphicFlow(
            dim=3, num_blocks=3, hidden_dims=(16, 16), num_steps=4, integrator="rk4", init_zeros=False
        )
        model = NormalizingFlow(q0, [ns_flow])
        x = torch.randn(8, 3)
        loss = model.forward_kld(x)
        assert torch.isfinite(loss)
        loss.backward()
        samples, log_p = model.sample(5)
        assert samples.shape == (5, 3)
        assert log_p.shape == (5,)
        assert torch.isfinite(model.log_prob(x)).all()

        # 2. ConditionalNormalizingFlow (DDNF + context)
        cond_blocks = [
            DiffeomorphicFlow(
                SmoothVelocityMLP(dim=3, hidden_dims=(16,), context_dim=2, init_zeros=False, init_scale=0.1),
                num_steps=4,
                integrator="rk4",
            )
            for _ in range(2)
        ]
        cond_model = ConditionalNormalizingFlow(DiagGaussian(3), cond_blocks)
        ctx = torch.randn(8, 2)
        y, ld = cond_model.forward_and_log_det(x, context=ctx)
        x_rec, ld_inv = cond_model.inverse_and_log_det(y, context=ctx)
        assert_close(x_rec, x, atol=1e-4, rtol=1e-4)
        assert_close(ld + ld_inv, torch.zeros_like(ld), atol=1e-4, rtol=1e-4)

        cond_loss = cond_model.forward_kld(x, context=ctx)
        assert torch.isfinite(cond_loss)
        cond_loss.backward()

    def test_geodesic_energy_analytical_and_regularizers(self):
        # Analytical check for v(z) = a * z (scalar contraction/expansion):
        # phi(t, z) = exp(a * t) * z, v(phi(t, z)) = a * exp(a * t) * z
        # integral_0^1 ||v||^2 dt = a^2 ||z||^2 * (exp(2a) - 1) / (2a)
        # integral_0^1 ||J_v||_F^2 dt = d * a^2
        a = 0.25
        d = 3
        A = a * torch.eye(d, dtype=torch.float64)
        flow = DiffeomorphicFlow(_LinearVelocity(A), num_steps=16, integrator="rk4")
        z = torch.randn(5, d, dtype=torch.float64)

        e_l2 = geodesic_energy(flow, z, direction="forward", jacobian_weight=0.0)
        expected_l2 = (a * a) * (z * z).sum(dim=-1) * ((math.exp(2.0 * a) - 1.0) / (2.0 * a))
        assert_close(e_l2, expected_l2, atol=1e-7, rtol=1e-7)

        beta = 0.5
        e_h1 = geodesic_energy(flow, z, direction="forward", jacobian_weight=beta)
        expected_h1 = expected_l2 + beta * (d * a * a)
        assert_close(e_h1, expected_h1, atol=1e-7, rtol=1e-7)
        assert (e_h1 > e_l2).all()

        # Check regularizers + diagnostics + backward on a NormalizingFlow
        net = SmoothVelocityMLP(dim=3, hidden_dims=(16,), init_zeros=False, init_scale=0.15)
        model = NormalizingFlow(DiagGaussian(3), [DiffeomorphicFlow(net, num_steps=4, integrator="rk4")])
        x = torch.randn(6, 3)
        loss = (
            model.forward_kld(x)
            + 0.1 * geodesic_energy(model, x, direction="inverse", jacobian_weight=0.05).mean()
            + 0.1 * inverse_consistency_penalty(model, x, direction="inverse_forward").mean()
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.parameters())

        diag = diffeomorphic_diagnostics(model, x, jacobian_weight=0.05)
        assert diag["round_trip_l2_max"] < 1e-3
        assert diag["geodesic_energy_mean"] > 0.0

    def test_bijective_diffeomorphic_flow_with_riemannian_pcf_and_dca(self):
        d, D = 4, 20
        dec = _ToySmoothDecoder(d=d, D=D).eval()
        flow = BijectiveDiffeomorphicFlow(
            dim=d,
            num_blocks=2,
            hidden_dims=(16, 16),
            num_steps=6,
            integrator="rk4",
            activation="tanh",
            use_actnorm=True,
            init_zeros=False,
        )
        # Scale down output weights so the randomly initialized flow is well-conditioned
        with torch.no_grad():
            for m in flow.modules():
                if isinstance(m, SmoothVelocityMLP):
                    m.net[-1].weight.mul_(0.15)

        u = torch.randn(6, d)
        flow.init_actnorm(u)
        flow.eval()

        # 1. Verify fast vmap(jacrev) works directly via inverse_only + slogdet
        z_only = flow.inverse_only(u)
        z_full, ld_full = flow.inverse_and_log_det(u)
        assert_close(z_only, z_full, atol=1e-6, rtol=1e-6)
        u_only = flow.forward_only(z_only)
        u_full, _ = flow.forward_and_log_det(z_only)
        assert_close(u_only, u_full, atol=1e-6, rtol=1e-6)

        def single_enc(ui):
            zi = flow.inverse_only(ui)
            return zi, zi

        G_h, z_vmap = vmap(jacrev(single_enc, has_aux=True))(u)
        _, ld_slogdet = torch.linalg.slogdet(G_h)
        assert G_h.shape == (6, d, d)
        assert z_vmap.shape == (6, d)
        assert_close(ld_slogdet, ld_full, atol=1e-4, rtol=1e-4)

        # 2. Verify riemannian_pcf_penalty & diagnostics match brute-force ambient Jacobian
        M = pullback_metric(dec, u, batch_size=6)
        A, A_inv, logdet_M, cond = factorize_pullback_metric(M, dtype=torch.float32)
        assert (cond >= 1.0).all()

        lp_M, neg_I_hat = riemannian_pcf_penalty(flow, u, A_inv, logdet_M)
        diag = riemannian_pcf_diagnostics(flow, u, A, A_inv, logdet_M)
        assert (neg_I_hat >= -1e-4).all()
        assert diag["I_P"] >= -1e-4

        for i in range(4):
            zi = torch.tensor(diag["z"][i], dtype=torch.float32)
            J_F = torch.autograd.functional.jacobian(
                lambda z_: dec(flow.forward_and_log_det(z_.unsqueeze(0))[0]).squeeze(0), zi
            ).double()
            col_norms = J_F.norm(dim=0)
            gram = J_F.T @ J_F
            ld_gram = torch.linalg.slogdet(gram)[1]
            lp_brute = flow.log_prob_z(zi).double() - 0.5 * ld_gram
            assert_close(torch.tensor(diag["log_pM"][i], dtype=torch.float64), lp_brute, rtol=1e-3, atol=1e-3)
            assert_close(torch.tensor(diag["stretches"][i], dtype=torch.float64), col_norms, rtol=1e-3, atol=1e-3)

        # 3. Verify end-to-end training step combining iPCF + geodesic energy + IC
        flow.train()
        lp_M_tr, neg_I_hat_tr = riemannian_pcf_penalty(flow, u, A_inv, logdet_M)
        geo = geodesic_energy(flow, u, direction="inverse", jacobian_weight=0.1)
        ic = inverse_consistency_penalty(flow, u, direction="inverse_forward", squared=True)
        total_loss = ((-lp_M_tr + 0.1 * neg_I_hat_tr).mean() / d) + 0.05 * geo.mean() + 0.05 * ic.mean()
        assert torch.isfinite(total_loss)
        total_loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in flow.parameters())

        # 4. Verify compatibility with riemannian_dca (geodesics with density_weight + contour traversal)
        flow.eval()
        geo_res = optimize_pullback_geodesic(
            dec, u[0], u[1], num_steps=4, num_iters=5, lr=1e-2, flow=flow, density_weight=0.1
        )
        assert geo_res["u_path"].shape == (5, d)
        assert math.isfinite(float(geo_res["geodesic_length"].item()))

        trav = contour_traversal(
            dec, flow, z_anchor=torch.zeros(d), dim_indices=[0, 1], values=[-1.0, 0.0, 1.0]
        )
        assert trav[0].shape == (3, D)
        assert trav[1].shape == (3, D)


if __name__ == "__main__":
    unittest.main()
