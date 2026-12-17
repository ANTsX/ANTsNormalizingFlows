import math
import unittest

import torch
import torch.nn as nn
from torch.testing import assert_close

from antsnormflows import (
    CausalTCNEncoder,
    LatentTransitionFlow,
    combined_world_model_loss,
    create_ema_copy,
    jepa_predictive_loss,
    predictive_manifold_log_prob,
    predictive_surprise,
    pullback_path_length,
    stretch_weighted_path_length,
    trajectory_straightness,
    update_ema,
)
from antsnormflows.utils import (
    BijectiveSplineFlow,
    factorize_pullback_metric,
    pullback_metric,
)


class _ToySmoothDecoder(nn.Module):
    def __init__(self, d=4, D=18):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 16),
            nn.SiLU(),
            nn.Linear(16, D),
        )

    def forward(self, u):
        return self.net(u)


class DynamicsTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_causal_tcn_strict_causality(self):
        tcn = CausalTCNEncoder(in_dim=4, hidden_dim=12, dilations=(1, 2, 4), kernel_size=3).eval()
        x1 = torch.randn(3, 10, 4)
        x2 = x1.clone()
        x2[:, 5:, :] = torch.randn(3, 5, 4)  # alter strictly future frames
        y1 = tcn(x1)
        y2 = tcn(x2)
        assert y1.shape == (3, 10, 12)
        assert_close(y1[:, :5, :], y2[:, :5, :], rtol=0, atol=1e-6)
        assert not torch.allclose(y1[:, 5:, :], y2[:, 5:, :])

    def test_transition_flow_sample_log_prob_and_identity_init(self):
        B, d, act_dim = 5, 4, 2
        for hist_enc in ("last", "mlp", "gru", "tcn"):
            for predict_delta in (True, False):
                with self.subTest(hist_enc=hist_enc, predict_delta=predict_delta):
                    model = LatentTransitionFlow(
                        latent_dim=d,
                        context_dim=16,
                        action_dim=act_dim,
                        use_dt=True,
                        history_encoder=hist_enc,
                        history_len=3,
                        num_flow_layers=2,
                        flow_hidden=16,
                        num_bins=4,
                        predict_delta=predict_delta,
                    ).eval()
                    z_hist = torch.randn(B, 3, d) if hist_enc != "last" else torch.randn(B, d)
                    dt = torch.rand(B) + 0.1
                    act = torch.randn(B, act_dim)

                    # Identity init check for predict_delta=True
                    z_mode = model.predict_mode(z_hist, dt=dt, action=act)
                    assert z_mode.shape == (B, d)
                    if predict_delta:
                        z_last = z_hist[:, -1, :] if z_hist.ndim == 3 else z_hist
                        assert_close(z_mode, z_last, rtol=1e-4, atol=1e-4)

                    # Exact sample <-> log_prob agreement (num_samples=1)
                    z_samp, lp_samp = model.sample(z_hist, dt=dt, action=act, num_samples=1)
                    assert z_samp.shape == (B, d)
                    assert lp_samp.shape == (B,)
                    lp_eval = model.log_prob(z_samp, z_hist, dt=dt, action=act)
                    assert_close(lp_samp, lp_eval, rtol=1e-4, atol=1e-4)

                    # Multi-sample consistency
                    z_ms, lp_ms = model.sample(z_hist, dt=dt, action=act, num_samples=3)
                    assert z_ms.shape == (B, 3, d)
                    assert lp_ms.shape == (B, 3)
                    for s in range(3):
                        lp_s = model.log_prob(z_ms[:, s, :], z_hist, dt=dt, action=act)
                        assert_close(lp_ms[:, s], lp_s, rtol=1e-4, atol=1e-4)

                    # Round-trip config_dict
                    cfg = model.config_dict()
                    rebuilt = LatentTransitionFlow(**cfg)
                    rebuilt.load_state_dict(model.state_dict())
                    rebuilt.eval()
                    assert_close(
                        rebuilt.log_prob(z_samp, z_hist, dt=dt, action=act),
                        lp_eval,
                        rtol=1e-5,
                        atol=1e-5,
                    )

    def test_transition_flow_1d_and_autoregressive(self):
        model = LatentTransitionFlow(
            latent_dim=1,
            context_dim=8,
            action_dim=0,
            use_dt=False,
            num_flow_layers=2,
            flow_hidden=8,
            num_bins=4,
        ).eval()
        assert model.flow_type == "autoregressive_rqs"
        z_hist = torch.randn(4, 1)
        z_samp, lp_samp = model.sample(z_hist)
        lp_eval = model.log_prob(z_samp, z_hist)
        assert_close(lp_samp, lp_eval, rtol=1e-4, atol=1e-4)

    def test_sequence_log_prob_matches_stepwise(self):
        B, T, d, act_dim = 3, 6, 4, 2
        z_seq = torch.randn(B, T, d)
        dt_seq = torch.rand(B, T - 1) + 0.05
        act_seq = torch.randn(B, T - 1, act_dim)

        for hist_enc in ("last", "mlp", "gru", "tcn"):
            with self.subTest(hist_enc=hist_enc):
                model = LatentTransitionFlow(
                    latent_dim=d,
                    context_dim=16,
                    action_dim=act_dim,
                    use_dt=True,
                    history_encoder=hist_enc,
                    history_len=3,
                    tcn_dilations=(1, 2),
                    num_flow_layers=2,
                    flow_hidden=16,
                    num_bins=4,
                ).eval()
                lp_seq, ctx = model.sequence_log_prob(
                    z_seq, dt_seq=dt_seq, action_seq=act_seq, return_context=True
                )
                pred_seq = model.sequence_predict_mode(z_seq, dt_seq=dt_seq, action_seq=act_seq)
                assert lp_seq.shape == (B, T - 1)
                assert ctx.shape == (B, T - 1, 16)
                assert pred_seq.shape == (B, T - 1, d)

                for t in range(T - 1):
                    lp_t = model.log_prob(
                        z_seq[:, t + 1, :], z_seq[:, : t + 1, :], dt=dt_seq[:, t], action=act_seq[:, t]
                    )
                    pred_t = model.predict_mode(
                        z_seq[:, : t + 1, :], dt=dt_seq[:, t], action=act_seq[:, t]
                    )
                    assert_close(lp_seq[:, t], lp_t, rtol=1e-4, atol=1e-4)
                    assert_close(pred_seq[:, t], pred_t, rtol=1e-4, atol=1e-4)

    def test_rollout_and_trait_locking(self):
        B, d, steps = 4, 6, 5
        model = LatentTransitionFlow(
            latent_dim=d,
            context_dim=16,
            action_dim=2,
            use_dt=True,
            history_encoder="gru",
            num_flow_layers=2,
            flow_hidden=16,
            num_bins=4,
        )
        # Perturb base head so predicted delta is non-zero
        with torch.no_grad():
            model.base.context_encoder.bias[:d].fill_(0.25)
        model.eval()

        z0 = torch.randn(B, d)
        act_const = torch.randn(B, 2)
        lock_dims = [0, 3]

        traj_det, lps_det = model.rollout(
            z0,
            steps=steps,
            dt=0.5,
            actions=act_const,
            mode="deterministic",
            lock_dims=lock_dims,
            return_log_probs=True,
        )
        assert traj_det.shape == (B, steps, d)
        assert lps_det.shape == (B, steps)
        assert torch.isfinite(lps_det).all()
        for dim_idx in lock_dims:
            assert_close(traj_det[:, :, dim_idx], z0[:, dim_idx : dim_idx + 1].expand(B, steps))
        # Unlocked dims must evolve
        assert not torch.allclose(traj_det[:, -1, 1], z0[:, 1])

        # Stochastic rollout with time-varying actions
        act_seq = torch.randn(B, steps, 2)
        traj_sto = model.rollout(
            z0,
            steps=steps,
            dt=torch.linspace(0.2, 1.0, steps),
            actions=act_seq,
            mode="stochastic",
            temperature=0.5,
            lock_dims=lock_dims,
        )
        assert traj_sto.shape == (B, steps, d)
        for dim_idx in lock_dims:
            assert_close(traj_sto[:, :, dim_idx], z0[:, dim_idx : dim_idx + 1].expand(B, steps))

    def test_jepa_loss_ema_and_training_step(self):
        torch.manual_seed(7)
        B, d = 32, 4
        model = LatentTransitionFlow(
            latent_dim=d,
            context_dim=16,
            action_dim=1,
            use_dt=True,
            num_flow_layers=2,
            flow_hidden=16,
            num_bins=4,
        )

        # Synthetic drift z_{t+dt} = z_t + dt * a_t * v + noise
        v = torch.tensor([0.5, -0.3, 0.2, 0.0])
        z0 = torch.randn(B, d)
        dt = torch.rand(B, 1) + 0.5
        act = torch.randn(B, 1)
        z1 = z0 + dt * act * v + 0.05 * torch.randn(B, d)

        # Verify detach_target behavior
        z_pred_req = torch.randn(4, d, requires_grad=True)
        z_tgt_req = torch.randn(4, d, requires_grad=True)
        for ltype in ("smooth_l1", "l2", "l1", "cosine"):
            loss_j = jepa_predictive_loss(
                z_pred_req, z_tgt_req, loss_type=ltype, weights=torch.tensor([4.0, 3.0, 2.0, 1.0])
            )
            assert loss_j.ndim == 0 and torch.isfinite(loss_j)
        loss_det = jepa_predictive_loss(z_pred_req, z_tgt_req, detach_target=True)
        loss_det.backward()
        assert z_pred_req.grad is not None and z_tgt_req.grad is None

        # Combined loss optimization reduces both NLL and JEPA error
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        out0 = combined_world_model_loss(model, z1, z0, dt=dt, action=act)
        init_loss = float(out0["loss"].item())
        for _ in range(25):
            opt.zero_grad()
            out = combined_world_model_loss(model, z1, z0, dt=dt, action=act)
            out["loss"].backward()
            opt.step()
        final_loss = float(combined_world_model_loss(model, z1, z0, dt=dt, action=act)["loss"].item())
        assert final_loss < init_loss

        # EMA copy and update
        ema = create_ema_copy(model)
        assert all(not p.requires_grad for p in ema.parameters())
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
        p_ema_before = next(ema.parameters()).clone()
        p_src = next(model.parameters()).clone()
        update_ema(ema, model, decay=0.9)
        p_ema_after = next(ema.parameters())
        assert_close(p_ema_after, 0.9 * p_ema_before + 0.1 * p_src)

    def test_predictive_surprise_matches_exact_ambient_change_of_variables(self):
        d, D = 4, 20
        dec = _ToySmoothDecoder(d=d, D=D).eval()
        ipcf = BijectiveSplineFlow(dim=d, num_layers=2, hidden=16, num_bins=4, seed=3)
        u_init = torch.randn(8, d)
        ipcf.init_actnorm(u_init)
        ipcf.eval()

        trans = LatentTransitionFlow(
            latent_dim=d, context_dim=16, use_dt=True, num_flow_layers=2, flow_hidden=16, num_bins=4
        ).eval()

        u0 = torch.randn(4, d)
        u1 = u0 + 0.2 * torch.randn(4, d)
        z0, _ = ipcf.inverse_and_log_det(u0)
        z1, ld1 = ipcf.inverse_and_log_det(u1)

        M1 = pullback_metric(dec, u1, batch_size=4)
        _, _, logdet_M1, _ = factorize_pullback_metric(M1, dtype=torch.float32)

        dt = torch.full((4,), 1.0)
        res = predictive_surprise(
            trans, z1, z0, dt=dt, log_det_flow=ld1, logdet_M=logdet_M1, per_dim=True
        )
        # Brute-force check against composed ambient map F(z) = dec(ipcf.forward(z))
        for i in range(4):
            J_F = torch.autograd.functional.jacobian(
                lambda z_: dec(ipcf.forward_and_log_det(z_.unsqueeze(0))[0]).squeeze(0), z1[i]
            ).double()
            ld_gram = torch.linalg.slogdet(J_F.T @ J_F)[1]
            expected_log_pM_cond = res["log_p_z_cond"][i].double() - 0.5 * ld_gram
            assert_close(res["log_p_M_cond"][i].double(), expected_log_pM_cond, rtol=1e-4, atol=1e-4)

        # Manifold volume term cancels identically in information gain
        expected_gain = (res["log_p_z_cond"] - res["log_p_z_static"]) / d
        assert_close(res["information_gain"], expected_gain, rtol=1e-5, atol=1e-5)

        # Helper consistency
        assert_close(
            predictive_manifold_log_prob(res["log_p_z_cond"], ld1, logdet_M1),
            res["log_p_M_cond"],
        )

    def test_riemannian_trajectory_biomarkers(self):
        # 1. Stretch-weighted length on straight line
        d = 4
        stretches = torch.tensor([4.0, 3.0, 2.0, 1.0])
        t = torch.linspace(0.0, 1.0, 6).unsqueeze(-1)  # (6, 1)
        direction = torch.tensor([1.0, -1.0, 0.5, 2.0])
        z_traj = t * direction.unsqueeze(0)  # (6, 4)

        total, steps, per_dim = stretch_weighted_path_length(
            z_traj, stretches, return_steps=True, return_per_dim=True
        )
        expected = torch.linalg.norm(stretches * direction)
        assert_close(total, expected, rtol=1e-5, atol=1e-5)
        assert steps.shape == (5,)
        assert_close(per_dim, (stretches * direction).abs(), rtol=1e-5, atol=1e-5)

        # Batched with time-varying stretches
        z_batch = torch.stack([z_traj, 2.0 * z_traj], dim=0)  # (2, 6, 4)
        s_batch = stretches.view(1, 1, d).expand(2, 6, d)
        tot_b = stretch_weighted_path_length(z_batch, s_batch)
        assert_close(tot_b, torch.stack([expected, 2.0 * expected]), rtol=1e-5, atol=1e-5)

        # 2. Exact pullback path length: linear map g(u) = W u -> M_traj == decoder JVP == decoder FD
        W = torch.randn(12, d)
        lin_dec = lambda u: u @ W.T
        M_const = (W.T @ W).double().view(1, 1, d, d).expand(2, 6, d, d)
        u_batch = z_batch
        L_M, s_M = pullback_path_length(u_batch, M_traj=M_const, return_steps=True)
        L_jvp, s_jvp = pullback_path_length(u_batch, decoder=lin_dec, num_substeps=2, return_steps=True)
        L_fd = pullback_path_length(u_batch, decoder=lin_dec, num_substeps=2, force_fd=True)
        expected_ambient = torch.linalg.norm(lin_dec(direction.unsqueeze(0)))
        assert_close(L_M, torch.stack([expected_ambient, 2.0 * expected_ambient]), rtol=1e-4, atol=1e-4)
        assert_close(L_jvp, L_M, rtol=1e-4, atol=1e-4)
        assert_close(L_fd, L_M, rtol=1e-3, atol=1e-3)
        assert_close(s_jvp, s_M, rtol=1e-4, atol=1e-4)

        # 3. Nonlinear curve: unit circle immersion g(theta) = (cos theta, sin theta), exact length = pi
        def circle_dec(theta):
            return torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1)

        theta_traj = torch.linspace(0.0, math.pi, 9).unsqueeze(-1)  # (9, 1)
        L_circle = pullback_path_length(theta_traj, decoder=circle_dec, num_substeps=8)
        assert_close(L_circle, torch.tensor(math.pi), rtol=1e-4, atol=1e-4)

        # 4. Straightness / tortuosity
        chord_circle = torch.tensor(2.0)  # diameter of unit circle
        st = trajectory_straightness(L_circle, chord_circle)
        assert_close(st["straightness"], torch.tensor(2.0 / math.pi), rtol=1e-4, atol=1e-4)
        assert_close(st["tortuosity"], torch.tensor(math.pi / 2.0), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
