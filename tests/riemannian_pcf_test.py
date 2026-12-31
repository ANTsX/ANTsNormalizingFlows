import unittest

import numpy as np
import torch
import torch.nn as nn
from torch.testing import assert_close

from antsnormflows import NormalizingFlow
from antsnormflows.distributions.base import DiagGaussian
from antsnormflows.flows import MaskedAffineFlow
from antsnormflows.nets import MLP
from antsnormflows.utils import (
    BijectiveDiffeomorphicFlow,
    BijectiveSplineFlow,
    factorize_pullback_metric,
    fit_block_copula_correlation,
    fit_multiview_copula_stage2,
    joint_gaussian_copula_log_prob,
    pullback_metric,
    riemannian_pcf_diagnostics,
    riemannian_pcf_penalty,
)


class _ToySmoothDecoder(nn.Module):
    """Smooth nonlinear injective map R^d -> R^D (D > d)."""
    def __init__(self, d=4, D=20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 16),
            nn.SiLU(),
            nn.Linear(16, D),
        )

    def forward(self, u):
        return self.net(u)


class RiemannianPCFTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_pullback_metric_matches_bruteforce_jacobian(self):
        dec = _ToySmoothDecoder(d=4, D=18).eval()
        u = torch.randn(5, 4)
        M = pullback_metric(dec, u, batch_size=2)
        assert M.shape == (5, 4, 4)
        for i in range(5):
            J = torch.autograd.functional.jacobian(lambda ui: dec(ui.unsqueeze(0)).squeeze(0), u[i]).double()
            assert_close(M[i], J.T @ J, rtol=1e-5, atol=1e-5)

    def test_riemannian_penalty_matches_full_ambient_jacobian(self):
        d, D = 4, 24
        dec = _ToySmoothDecoder(d=d, D=D).eval()
        flow = BijectiveSplineFlow(dim=d, num_layers=3, hidden=16, num_bins=4, seed=1)
        u = torch.randn(4, d)
        flow.init_actnorm(u)
        flow.eval()

        M = pullback_metric(dec, u, batch_size=4)
        A, A_inv, logdet_M, cond = factorize_pullback_metric(M, dtype=torch.float32)
        assert (cond >= 1.0).all()

        lp_M, neg_I_hat = riemannian_pcf_penalty(flow, u, A_inv, logdet_M)
        diag = riemannian_pcf_diagnostics(flow, u, A, A_inv, logdet_M)
        assert (neg_I_hat >= -1e-5).all()
        assert diag["I_P"] >= -1e-5

        # Brute-force check against composed ambient map F(z) = dec(flow.forward(z))
        for i in range(4):
            zi = torch.tensor(diag["z"][i], dtype=torch.float32)
            J_F = torch.autograd.functional.jacobian(
                lambda z_: dec(flow.forward_and_log_det(z_.unsqueeze(0))[0]).squeeze(0), zi
            ).double()  # (D, d)
            col_norms = J_F.norm(dim=0)
            gram = J_F.T @ J_F
            ld_gram = torch.linalg.slogdet(gram)[1]
            I_P_brute = col_norms.log().sum() - 0.5 * ld_gram
            lp_brute = flow.log_prob_z(zi).double() - 0.5 * ld_gram
            assert_close(torch.tensor(diag["log_pM"][i], dtype=torch.float64), lp_brute, rtol=1e-4, atol=1e-4)
            assert_close(torch.tensor(diag["stretches"][i], dtype=torch.float64), col_norms, rtol=1e-4, atol=1e-4)
            # Check Hadamard inequality & zero-equivalence on exact decoder I_P
            assert I_P_brute.item() >= -1e-6

        # Check mean I_P matches brute-force average
        ip_brutes = []
        for i in range(4):
            zi = torch.tensor(diag["z"][i], dtype=torch.float32)
            J_F = torch.autograd.functional.jacobian(
                lambda z_: dec(flow.forward_and_log_det(z_.unsqueeze(0))[0]).squeeze(0), zi
            ).double()
            ip_brutes.append((J_F.norm(dim=0).log().sum() - 0.5 * torch.linalg.slogdet(J_F.T @ J_F)[1]).item())
        assert abs(diag["I_P"] - float(np.mean(ip_brutes))) < 1e-4

    def test_zero_penalty_and_identity_fig6a_for_orthogonal_ambient_map(self):
        # Construct an exact isometric ambient decoder f(u) = Q diag(s) u with distinct stretches s
        d, D = 4, 16
        Q, _ = torch.linalg.qr(torch.randn(D, d))
        scales = torch.tensor([4.0, 3.0, 2.0, 1.0])
        W = Q * scales.unsqueeze(0)  # columns are orthogonal with distinct norms 4,3,2,1!
        dec = lambda u: u @ W.T

        # Identity flow on R^d -> F(z) = W z has orthogonal columns in R^D!
        class _IdentityFlow(nn.Module):
            def inverse_and_log_det(self, u):
                return u, torch.zeros(u.shape[:-1], dtype=u.dtype, device=u.device)

            def forward_and_log_det(self, z):
                return z, torch.zeros(z.shape[:-1], dtype=z.dtype, device=z.device)

        flow = _IdentityFlow()
        u = torch.randn(6, d)
        M = pullback_metric(dec, u, batch_size=6)
        A, A_inv, logdet_M, _ = factorize_pullback_metric(M)
        _, neg_I_hat = riemannian_pcf_penalty(flow, u, A_inv, logdet_M)
        diag = riemannian_pcf_diagnostics(flow, u, A, A_inv, logdet_M)

        assert_close(neg_I_hat, torch.zeros(6), rtol=0, atol=1e-5)
        assert abs(diag["I_P"]) < 1e-5
        assert abs(diag["fig6a_diag"] - 1.0) < 1e-5

    def test_spline_flow_exact_invertibility_and_gradients(self):
        d = 6
        flow = BijectiveSplineFlow(dim=d, num_layers=4, hidden=16, num_bins=4, seed=2)
        u = torch.randn(8, d)
        flow.init_actnorm(u)
        z, ld_f = flow.inverse_and_log_det(u)
        u_rec, ld_b = flow.forward_and_log_det(z)
        assert_close(u_rec, u, rtol=1e-4, atol=1e-4)
        assert_close(ld_f + ld_b, torch.zeros(8), rtol=1e-4, atol=1e-4)

        # Differentiable Riemannian PCF loss
        B = torch.randn(8, d, d)
        M = torch.bmm(B.transpose(1, 2), B) + 0.5 * torch.eye(d).unsqueeze(0)
        _, A_inv, logdet_M, _ = factorize_pullback_metric(M)
        lp, ni = riemannian_pcf_penalty(flow, u, A_inv, logdet_M)
        loss = (-lp.mean() + 5.0 * ni.mean()) / d
        loss.backward()
        grads = [p.grad for p in flow.parameters() if p.grad is not None]
        assert len(grads) > 0
        assert all(torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)

    def test_compatible_with_generic_normalizing_flow(self):
        d = 4
        layers = []
        for i in range(3):
            b = torch.tensor([float(j % 2 == i % 2) for j in range(d)])
            layers.append(MaskedAffineFlow(b, MLP([d, 12, d], init_zeros=False), MLP([d, 12, d], init_zeros=False)))
        nf = NormalizingFlow(DiagGaussian(d), layers)
        u = torch.randn(4, d)
        lp, ni = riemannian_pcf_penalty(nf, u)
        assert lp.shape == (4,) and ni.shape == (4,)
        assert (ni >= -1e-5).all()
        loss = (-lp + 2.0 * ni).mean()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nf.parameters())

    def test_block_copula_correlation_2view_and_3view_properties(self):
        rng = np.random.default_rng(7)
        shared = rng.standard_normal((200, 3))
        z1 = np.hstack([shared, rng.standard_normal((200, 1))])              # d1 = 4
        z2 = np.hstack([0.8 * shared + 0.3 * rng.standard_normal((200, 3)),
                        rng.standard_normal((200, 2))])                     # d2 = 5
        z3 = 0.6 * shared + 0.5 * rng.standard_normal((200, 3))             # d3 = 3

        C, C_inv, ld_C, rho = fit_block_copula_correlation([z1, z2, z3], gamma=0.9)
        assert C.shape == (12, 12) and C_inv.shape == (12, 12)
        assert 0.0 <= rho <= 1.0
        # Exact identity diagonal blocks
        assert_close(torch.from_numpy(C[:4, :4]), torch.eye(4), rtol=1e-4, atol=1e-4)
        assert_close(torch.from_numpy(C[4:9, 4:9]), torch.eye(5), rtol=1e-4, atol=1e-4)
        assert_close(torch.from_numpy(C[9:, 9:]), torch.eye(3), rtol=1e-4, atol=1e-4)
        # Strict SPD with eigenvalue floor >= 1 - gamma (up to float32 tol)
        eigvals = np.linalg.eigvalsh(C)
        assert eigvals.min() >= 0.095
        # Inverse and logdet consistency
        assert_close(torch.from_numpy(C @ C_inv), torch.eye(12), rtol=1e-3, atol=1e-3)
        assert abs(ld_C - float(np.linalg.slogdet(C)[1])) < 1e-3

        # Masked single-view evaluation reduces identically to N(0, I_{d_v})
        zt = [torch.from_numpy(z1[:6]).float(), torch.from_numpy(z2[:6]).float(), torch.from_numpy(z3[:6]).float()]
        Ct = torch.from_numpy(C)
        mask = torch.tensor([
            [True, False, False],
            [False, True, False],
            [False, False, True],
            [True, True, True],
            [True, False, True],
            [True, True, False],
        ])
        lp_masked = joint_gaussian_copula_log_prob(zt, Ct, mask=mask)
        lp_full = joint_gaussian_copula_log_prob(zt, Ct)
        assert_close(lp_masked[3], lp_full[3], rtol=1e-4, atol=1e-4)
        # Check exact single-view standard normal marginal for row 0 (view 0 only)
        lp_v0_expected = -0.5 * (zt[0][0].pow(2) + np.log(2.0 * np.pi)).sum()
        assert_close(lp_masked[0], lp_v0_expected, rtol=1e-4, atol=1e-4)

    def test_fit_multiview_copula_stage2_3view_and_partial_mask(self):
        dims = [3, 4, 3]
        N_tr, N_va = 32, 12
        flows = [BijectiveSplineFlow(dim=d, num_layers=2, hidden=12, num_bins=4, seed=10 + i) for i, d in enumerate(dims)]
        base = torch.randn(N_tr, 3)
        u_tr = [base + 0.2 * torch.randn(N_tr, 3),
                torch.cat([base, torch.randn(N_tr, 1)], dim=1) + 0.2 * torch.randn(N_tr, 4),
                -0.7 * base + 0.3 * torch.randn(N_tr, 3)]
        base_va = torch.randn(N_va, 3)
        u_va = [base_va + 0.2 * torch.randn(N_va, 3),
                torch.cat([base_va, torch.randn(N_va, 1)], dim=1) + 0.2 * torch.randn(N_va, 4),
                -0.7 * base_va + 0.3 * torch.randn(N_va, 3)]
        Ainv_tr = [torch.eye(d).unsqueeze(0).expand(N_tr, d, d).contiguous() for d in dims]
        Ainv_va = [torch.eye(d).unsqueeze(0).expand(N_va, d, d).contiguous() for d in dims]
        ldM_tr = [torch.zeros(N_tr) for _ in dims]
        ldM_va = [torch.zeros(N_va) for _ in dims]
        # Partially paired mask (last 4 training rows missing one view)
        tr_mask = torch.ones(N_tr, 3, dtype=torch.bool)
        tr_mask[-4:-2, 1] = False
        tr_mask[-2:, 2] = False

        res = fit_multiview_copula_stage2(
            flows, u_tr, Ainv_tr, ldM_tr, u_va, Ainv_va, ldM_va,
            alpha=2.0, gamma=0.9, epochs=8, batch_size=16, lr=1e-3,
            warmup_epochs=3, copula_start_epoch=2, copula_update_every=2,
            train_mask=tr_mask, device="cpu", verbose=False,
        )
        assert res["C_joint"].shape == (10, 10)
        assert np.isfinite(res["val_joint_log_pM_per_dim"])
        assert res["val_neg_I_hat_per_dim"] >= -1e-5
        assert res["best_ep"] >= 3

    def test_fit_multiview_copula_stage2_diffeomorphic_with_geo_energy_and_mask(self):
        dims = [3, 4]
        N_tr, N_va = 24, 10
        flows = [
            BijectiveDiffeomorphicFlow(
                dim=d, num_blocks=2, hidden_dims=(16, 16), num_steps=2,
                integrator="midpoint", activation="silu",
            )
            for d in dims
        ]
        base = torch.randn(N_tr, 3)
        u_tr = [
            base + 0.2 * torch.randn(N_tr, 3),
            torch.cat([base, torch.randn(N_tr, 1)], dim=1) + 0.2 * torch.randn(N_tr, 4),
        ]
        base_va = torch.randn(N_va, 3)
        u_va = [
            base_va + 0.2 * torch.randn(N_va, 3),
            torch.cat([base_va, torch.randn(N_va, 1)], dim=1) + 0.2 * torch.randn(N_va, 4),
        ]
        Ainv_tr = [torch.eye(d).unsqueeze(0).expand(N_tr, d, d).contiguous() for d in dims]
        Ainv_va = [torch.eye(d).unsqueeze(0).expand(N_va, d, d).contiguous() for d in dims]
        ldM_tr = [torch.zeros(N_tr) for _ in dims]
        ldM_va = [torch.zeros(N_va) for _ in dims]
        tr_mask = torch.ones(N_tr, 2, dtype=torch.bool)
        tr_mask[-4:, 1] = False

        res = fit_multiview_copula_stage2(
            flows, u_tr, Ainv_tr, ldM_tr, u_va, Ainv_va, ldM_va,
            alpha=2.0, gamma=0.9, epochs=6, batch_size=12, lr=1e-3,
            warmup_epochs=2, copula_start_epoch=2, copula_update_every=2,
            train_mask=tr_mask, geo_weight=1e-2, geo_jac_weight=0.1,
            device="cpu", verbose=False,
        )
        assert res["C_joint"].shape == (7, 7)
        assert np.isfinite(res["val_joint_log_pM_per_dim"])
        assert res["val_neg_I_hat_per_dim"] >= -1e-5
        assert res["best_ep"] >= 2


if __name__ == "__main__":
    unittest.main()
