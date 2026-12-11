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
    BijectiveSplineFlow,
    factorize_pullback_metric,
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


if __name__ == "__main__":
    unittest.main()
