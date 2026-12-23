import math
import unittest

import numpy as np
import torch

from antsnormflows.utils import riemannian_dca as rdca
from antsnormflows.utils import riemannian_pcf as rpcf


class _CurvedSurfaceDecoder:
    """Smooth analytic immersion g: R^2 -> R^4 with non-flat curved metric.

    Maps (u1, u2) -> (u1, u2, 2.0 * sin(u1), 0.5 * u1^2 + 0.5 * u2^2) so that
    pullback geodesics strictly shorten curved paths vs straight Lerp.
    """

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        u1 = u[..., 0:1]
        u2 = u[..., 1:2]
        return torch.cat([u1, u2, 2.0 * torch.sin(u1), 0.5 * (u1 * u1 + u2 * u2)], dim=-1)


class _WarpedValleyDecoder:
    """Curved valley where bypassing a tall peak strictly shortens ambient path."""

    def __call__(self, u: torch.Tensor) -> torch.Tensor:
        u1 = u[..., 0:1]
        u2 = u[..., 1:2]
        bump = 3.0 * torch.exp(-0.5 * (u1 * u1 + u2 * u2) / 0.25)
        return torch.cat([u1, u2, bump], dim=-1)


class RiemannianDCATest(unittest.TestCase):
    def test_exact_conditional_gaussian_multiview(self):
        torch.manual_seed(0)
        N = 400
        # Strongly correlated 3-view latents: v1 (4D), v2 (4D), v3 (2D) + age (1D)
        base = torch.randn(N, 4)
        v1 = base + 0.05 * torch.randn(N, 4)
        v2 = 2.0 * base - 0.5 + 0.05 * torch.randn(N, 4)
        v3 = torch.stack([base[:, 0] + base[:, 1], base[:, 2] - base[:, 3]], dim=-1) + 0.05 * torch.randn(N, 2)
        age = 50.0 + 10.0 * base[:, 0:1] + 0.2 * torch.randn(N, 1)

        gm = rdca.ExactConditionalGaussian.fit(
            {"T1": v1, "FLAIR": v2, "FA": v3, "age": age},
            estimator="oas",
        )
        self.assertEqual(gm.dim, 11)

        # Impute FLAIR and FA from T1
        means, cov_cond, target_slices = gm.condition_views(
            {"T1": v1[:10]}, target_views=["FLAIR", "FA"]
        )
        self.assertEqual(means["FLAIR"].shape, (10, 4))
        self.assertEqual(means["FA"].shape, (10, 2))
        self.assertEqual(cov_cond.shape, (6, 6))
        self.assertLess((means["FLAIR"] - v2[:10]).abs().mean().item(), 0.2)
        self.assertLess((means["FA"] - v3[:10]).abs().mean().item(), 0.2)

        # Conditional age template (age = 70 -> base[:,0] ~ +2.0)
        age_means, _, _ = gm.condition_views(
            {"age": torch.tensor([70.0])}, target_views=["T1", "FLAIR", "FA"]
        )
        self.assertGreater(age_means["T1"][0].item(), 1.5)

        # Posterior sampling matches conditional mean
        samples, mu_c, _ = gm.sample_conditional(
            v1[:3], observed_idx=list(range(4)), unobserved_idx=list(range(4, 10)),
            num_samples=512, temperature=1.0,
        )
        self.assertEqual(samples.shape, (3, 512, 6))
        self.assertLess((samples.mean(dim=1) - mu_c).abs().max().item(), 0.15)

        # Round-trip serialization
        blob = gm.to_dict()
        gm2 = rdca.ExactConditionalGaussian.from_dict(blob)
        z_joint = torch.cat([v1[:5], v2[:5], v3[:5], age[:5]], dim=-1)
        self.assertTrue(torch.allclose(gm.mahalanobis_distance(z_joint), gm2.mahalanobis_distance(z_joint), atol=1e-5))
        self.assertTrue(torch.allclose(gm.log_prob(z_joint), gm2.log_prob(z_joint), atol=1e-5))

    def test_optimize_pullback_geodesic_shortens_bump_path(self):
        decoder = _WarpedValleyDecoder()
        # Path across a tall central bump: going around the bump is strictly shorter
        u0 = torch.tensor([-1.5, 0.05], dtype=torch.float32)
        u1 = torch.tensor([1.5, 0.05], dtype=torch.float32)
        res = rdca.optimize_pullback_geodesic(
            decoder, u0, u1, num_steps=16, num_iters=150, lr=0.05
        )
        self.assertEqual(res["u_path"].shape, (17, 2))
        self.assertTrue(torch.allclose(res["u_path"][0], u0))
        self.assertTrue(torch.allclose(res["u_path"][-1], u1))
        self.assertLess(res["geodesic_energy"].item(), res["lerp_energy"].item())
        self.assertLess(res["geodesic_length"].item(), res["lerp_length"].item())

    def test_riemannian_frechet_mean_ambient_and_geodesic(self):
        decoder = _CurvedSurfaceDecoder()
        torch.manual_seed(1)
        u_samples = 0.5 * torch.randn(16, 2)

        res_amb = rdca.riemannian_frechet_mean(
            decoder, u_samples, mode="ambient", num_iters=60, lr=0.05
        )
        self.assertEqual(res_amb["u_frechet"].shape, (2,))
        self.assertEqual(res_amb["x_frechet"].shape, (4,))
        self.assertLess(res_amb["objective_history"][-1].item(), res_amb["objective_history"][0].item() + 1e-4)

        res_geo = rdca.riemannian_frechet_mean(
            _WarpedValleyDecoder(), u_samples[:8], mode="geodesic", num_iters=60, lr=0.02, num_geodesic_steps=4
        )
        self.assertEqual(res_geo["u_frechet"].shape, (2,))
        self.assertLessEqual(res_geo["objective_history"].min().item(), res_geo["objective_history"][0].item())
        self.assertLess(res_geo["objective_history"][-1].item(), res_geo["objective_history"][0].item())

    def test_contours_traversals_sensitivity_and_distances(self):
        torch.manual_seed(2)
        decoder = _CurvedSurfaceDecoder()
        u = torch.randn(32, 2)
        flow = rpcf.BijectiveSplineFlow(dim=2, num_layers=2, hidden=16, num_bins=4, seed=2)
        flow.init_actnorm(u)
        M = rpcf.pullback_metric(decoder, u)
        A, A_inv, logdet_M, _ = rpcf.factorize_pullback_metric(M)

        info = rdca.contour_order_and_stretches(flow, u, A, A_inv, logdet_M)
        self.assertEqual(info["order"].shape, (2,))
        self.assertGreaterEqual(info["mean_stretches"][info["order"][0]], info["mean_stretches"][info["order"][1]])

        z0 = torch.zeros(2)
        trav = rdca.contour_traversal(decoder, flow, z0, dim_indices=[0, 1], values=[-1.0, 0.0, 1.0])
        self.assertEqual(trav[0].shape, (3, 4))
        self.assertEqual(trav[1].shape, (3, 4))

        maps_jvp, norms_jvp = rdca.contour_sensitivity_maps(decoder, flow, z0, dim_indices=[0, 1])
        maps_fd, norms_fd = rdca.contour_sensitivity_maps(decoder, flow, z0, dim_indices=[0, 1], force_fd=True)
        self.assertEqual(maps_jvp.shape, (2, 4))
        self.assertTrue(torch.allclose(maps_jvp, maps_fd, atol=1e-2))
        self.assertTrue(torch.allclose(norms_jvp, norms_fd, atol=1e-2))

        z_t = torch.from_numpy(info["z"]).float()
        s_t = torch.from_numpy(info["mean_stretches"]).float()
        d_stretch, per_dim = rdca.ipcf_pairwise_distances(
            z_t[:8], z_t[8:16], metric="stretch", stretches=s_t, return_per_dim=True
        )
        self.assertTrue(torch.allclose(d_stretch, torch.linalg.norm(per_dim, dim=-1), atol=1e-5))

        d_pb = rdca.ipcf_pairwise_distances(
            z_t[:4], z_t[4:8], metric="pullback_lerp", u1=u[:4], u2=u[4:8], decoder=decoder, num_substeps=8
        )
        self.assertEqual(d_pb.shape, (4,))
        self.assertTrue(torch.all(d_pb >= 0.0))

    def test_off_manifold_residual(self):
        x = torch.ones(4, 1, 8, 8, 8)
        x_hat = 0.9 * torch.ones(4, 1, 8, 8, 8)
        mask = torch.zeros(4, 1, 8, 8, 8)
        mask[:, :, 2:6, 2:6, 2:6] = 1.0
        res = rdca.off_manifold_residual(x, x_hat, mask=mask)
        self.assertTrue(torch.allclose(res["rmse"], torch.full((4,), 0.1), atol=1e-5))
        self.assertTrue(torch.allclose(res["rel_l2"], torch.full((4,), 0.1), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
