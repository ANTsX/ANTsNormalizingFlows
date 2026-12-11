"""Exact Riemannian Principal Component Flow (iPCF) utilities on learned manifolds.

Implements the two-stage injective PCF formulation of Cunningham, Cobb and Jha
("Principal Component Flows", ICML 2022, Sec. 3.2, 5.3, Appendix D.3 & E) via
the exact pullback metric of a frozen smooth decoder f: R^d -> R^D:

    M(u) = J_f(u)^T J_f(u)  in R^{d x d},     M(u) = A(u)^T A(u).

For a bijective flow h: u -> z on R^d with inverse u = h^{-1}(z) and fixed unit
Gaussian prior p_Z = N(0, I_d), the composed generative map F(z) = f(h^{-1}(z))
has exact ambient-space Gram matrix J_F^T J_F = J_{h^{-1}}^T M(u) J_{h^{-1}},
yielding exact ambient-space manifold log-likelihood and orthogonality penalties
with zero Monte Carlo variance:

    log p_M(x)       = log p_Z(z) + log|det G_h(u)| - 0.5 * log|M(u)|,
    -I_hat_M(x)      = sum_k log ||(G_h(u) A(u)^{-1})_{k,:}||_2
                       - log|det G_h(u)| + 0.5 * log|M(u)|   >= 0,
    I_P_M(x)         = sum_k log ||(A(u) J_{h^{-1}}(z))_{:,k}||_2
                       - log|det J_{h^{-1}}(z)| - 0.5 * log|M(u)| >= 0.

By Hadamard's inequality and Claim 16 of Cunningham et al. (2022),
-I_hat_M(x) = 0  <=>  I_P_M(x) = 0  <=>  the decoded contours of F(z) intersect
orthogonally in the full ambient data space R^D.
"""
import math
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacrev, jvp as func_jvp, vmap


# ---------------------------------------------------------------------------
# 1. Exact pullback metric M(u) = J_f(u)^T J_f(u) and SPD factorization
# ---------------------------------------------------------------------------

@torch.no_grad()
def pullback_metric(
    decoder: Callable[[torch.Tensor], torch.Tensor],
    u: torch.Tensor,
    batch_size: int = 8,
    fd_eps: float = 1e-3,
    force_fd: bool = False,
) -> torch.Tensor:
    """Compute the exact pullback metric M_i = J_f(u_i)^T J_f(u_i) for each u_i.

    Args:
      decoder: Smooth map R^{B x d} -> R^{B x ...} (must treat batch samples independently).
      u: Latent bottleneck coordinates of shape (N, d).
      batch_size: Mini-batch size for decoder forward-mode JVP passes.
      fd_eps: Step size if falling back to central finite differences.
      force_fd: Force central finite differences instead of torch.func.jvp.

    Returns:
      Tensor of shape (N, d, d) in float64 (on CPU) containing SPD Gram matrices M_i.
    """
    if u.ndim != 2:
        raise ValueError(f"pullback_metric expects u of shape (N, d), got {tuple(u.shape)}.")
    N, d = u.shape
    device = u.device
    use_jvp = not force_fd
    if use_jvp:
        try:
            u0 = u[:1]
            t0 = torch.zeros_like(u0)
            t0[0, 0] = 1.0
            _, j0 = func_jvp(decoder, (u0,), (t0,))
            if not torch.isfinite(j0).all():
                use_jvp = False
        except Exception:
            use_jvp = False

    M_out = torch.empty((N, d, d), dtype=torch.float64, device="cpu")
    for i0 in range(0, N, batch_size):
        ub = u[i0:i0 + batch_size]
        b = ub.shape[0]
        cols = []
        for k in range(d):
            ek = torch.zeros_like(ub)
            ek[:, k] = 1.0
            if use_jvp:
                _, jk = func_jvp(decoder, (ub,), (ek,))
            else:
                jk = (decoder(ub + fd_eps * ek) - decoder(ub - fd_eps * ek)) / (2.0 * fd_eps)
            cols.append(jk.reshape(b, -1).float())
        J_b = torch.stack(cols, dim=1)                    # (b, d, D)
        M_b = torch.bmm(J_b, J_b.transpose(1, 2))         # (b, d, d)
        M_out[i0:i0 + b] = M_b.detach().cpu().double()
    return M_out


def factorize_pullback_metric(
    M: torch.Tensor,
    eps_rel: float = 1e-6,
    eps_abs: float = 1e-10,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Factorize symmetric positive-definite metrics M_i = A_i^T A_i.

    Args:
      M: Tensor of shape (N, d, d) (or numpy array).
      eps_rel: Relative eigenvalue floor (fraction of max eigenvalue per sample).
      eps_abs: Absolute eigenvalue floor.
      dtype: Output dtype for A, A_inv, logdet_M.

    Returns:
      (A, A_inv, logdet_M, cond):
        A        : (N, d, d) such that A^T A = M (up to eigenvalue floor)
        A_inv    : (N, d, d) inverse of A
        logdet_M : (N,) log|det M|
        cond     : (N,) float64 condition numbers lambda_max / lambda_min
    """
    M_t = torch.as_tensor(M, dtype=torch.float64)
    if M_t.ndim != 3 or M_t.shape[1] != M_t.shape[2]:
        raise ValueError(f"Expected M of shape (N, d, d), got {tuple(M_t.shape)}.")
    Ms = 0.5 * (M_t + M_t.transpose(1, 2))
    eigvals, Q = torch.linalg.eigh(Ms)                     # ascending eigenvalues
    floors = torch.clamp(eigvals[:, -1:] * eps_rel, min=eps_abs)
    ev = torch.maximum(eigvals, floors)
    sq = torch.sqrt(ev)
    # A = diag(sq) @ Q^T -> A^T A = Q diag(ev) Q^T = M
    A = sq.unsqueeze(-1) * Q.transpose(1, 2)
    # A_inv = Q @ diag(1 / sq)
    A_inv = Q / sq.unsqueeze(1)
    logdet_M = torch.log(ev).sum(dim=-1)
    cond = ev[:, -1] / ev[:, 0]
    return A.to(dtype), A_inv.to(dtype), logdet_M.to(dtype), cond


# ---------------------------------------------------------------------------
# 2. vmap-compatible Rational Quadratic Spline Flow with fixed N(0, I) prior
# ---------------------------------------------------------------------------

def _rqs_transform_vmap(
    inputs: torch.Tensor,
    unnorm_w: torch.Tensor,
    unnorm_h: torch.Tensor,
    unnorm_d: torch.Tensor,
    inverse: bool = False,
    tail_bound: float = 6.0,
    min_bin_w: float = 1e-3,
    min_bin_h: float = 1e-3,
    min_deriv: float = 1e-3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Branchless, vmap/jacrev-safe rational-quadratic spline (Durkan et al., 2019)."""
    inside = (inputs >= -tail_bound) & (inputs <= tail_bound)
    K = unnorm_w.shape[-1]

    widths = F.softmax(unnorm_w, dim=-1)
    widths = min_bin_w + (1.0 - min_bin_w * K) * widths
    cumwidths = F.pad(torch.cumsum(widths, dim=-1), (1, 0), value=0.0)
    cumwidths = (2.0 * tail_bound) * cumwidths - tail_bound
    cumwidths[..., 0] = -tail_bound
    cumwidths[..., -1] = tail_bound
    widths = cumwidths[..., 1:] - cumwidths[..., :-1]

    heights = F.softmax(unnorm_h, dim=-1)
    heights = min_bin_h + (1.0 - min_bin_h * K) * heights
    cumheights = F.pad(torch.cumsum(heights, dim=-1), (1, 0), value=0.0)
    cumheights = (2.0 * tail_bound) * cumheights - tail_bound
    cumheights[..., 0] = -tail_bound
    cumheights[..., -1] = tail_bound
    heights = cumheights[..., 1:] - cumheights[..., :-1]

    derivs = F.pad(min_deriv + F.softplus(unnorm_d), (1, 1), value=1.0)

    x_safe = inputs.clamp(-tail_bound + 1e-6, tail_bound - 1e-6)
    edges = cumheights if inverse else cumwidths
    bin_idx = ((x_safe.unsqueeze(-1) >= edges[..., :-1]).sum(dim=-1) - 1).clamp(0, K - 1).unsqueeze(-1)

    xk = cumwidths.gather(-1, bin_idx).squeeze(-1)
    wk = widths.gather(-1, bin_idx).squeeze(-1)
    yk = cumheights.gather(-1, bin_idx).squeeze(-1)
    hk = heights.gather(-1, bin_idx).squeeze(-1)
    dk = derivs.gather(-1, bin_idx).squeeze(-1)
    dk1 = derivs.gather(-1, bin_idx + 1).squeeze(-1)
    sk = hk / wk

    if inverse:
        y_rel = x_safe - yk
        a = hk * (sk - dk) + y_rel * (dk1 + dk - 2.0 * sk)
        b = hk * dk - y_rel * (dk1 + dk - 2.0 * sk)
        c = -sk * y_rel
        disc = (b * b - 4.0 * a * c).clamp_min(1e-12)
        theta = ((2.0 * c) / (-b - torch.sqrt(disc))).clamp(0.0, 1.0)
        out_in = xk + theta * wk
        t1 = theta * (1.0 - theta)
        denom = sk + (dk1 + dk - 2.0 * sk) * t1
        num = (sk * sk) * (dk1 * theta * theta + 2.0 * sk * t1 + dk * (1.0 - theta) ** 2)
        lad_in = -(torch.log(num.clamp_min(1e-12)) - 2.0 * torch.log(denom.clamp_min(1e-12)))
    else:
        theta = ((x_safe - xk) / wk).clamp(0.0, 1.0)
        t1 = theta * (1.0 - theta)
        denom = sk + (dk1 + dk - 2.0 * sk) * t1
        out_in = yk + (hk * (sk * theta * theta + dk * t1)) / denom
        num = (sk * sk) * (dk1 * theta * theta + 2.0 * sk * t1 + dk * (1.0 - theta) ** 2)
        lad_in = torch.log(num.clamp_min(1e-12)) - 2.0 * torch.log(denom.clamp_min(1e-12))

    return torch.where(inside, out_in, inputs), torch.where(inside, lad_in, torch.zeros_like(inputs))


class _ActNorm1d(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.loc = nn.Parameter(torch.zeros(dim))
        self.log_scale = nn.Parameter(torch.zeros(dim))

    @torch.no_grad()
    def init_from_data(self, x: torch.Tensor):
        self.loc.copy_(-x.mean(dim=0))
        self.log_scale.copy_(-torch.log(x.std(dim=0).clamp_min(1e-3)))

    def inverse(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return (x + self.loc) * torch.exp(self.log_scale), self.log_scale.sum().expand(x.shape[:-1])

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return z * torch.exp(-self.log_scale) - self.loc, (-self.log_scale.sum()).expand(z.shape[:-1])


class _LULinear1d(nn.Module):
    def __init__(self, dim: int, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        Q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=gen))
        P, L, U = torch.linalg.lu(Q)
        s = torch.diag(U)
        sign_s = torch.where(s == 0, torch.ones_like(s), torch.sign(s))
        self.register_buffer("P", P)
        self.register_buffer("sign_s", sign_s)
        self.register_buffer("L_mask", torch.tril(torch.ones(dim, dim), -1))
        self.register_buffer("U_mask", torch.triu(torch.ones(dim, dim), 1))
        self.register_buffer("eye", torch.eye(dim))
        self.L_raw = nn.Parameter(L * self.L_mask)
        self.U_raw = nn.Parameter(U * self.U_mask)
        self.log_s = nn.Parameter(torch.log(torch.abs(s).clamp_min(1e-6)))

    def _weight(self) -> torch.Tensor:
        L = self.L_raw * self.L_mask + self.eye
        U = self.U_raw * self.U_mask + torch.diag(self.sign_s * torch.exp(self.log_s))
        return self.P @ L @ U

    def inverse(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return x @ self._weight().T, self.log_s.sum().expand(x.shape[:-1])

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return z @ torch.linalg.inv(self._weight()).T, (-self.log_s.sum()).expand(z.shape[:-1])


class _RQSCoupling1d(nn.Module):
    def __init__(self, dim: int, hidden: int = 48, num_bins: int = 8, flip: bool = False, tail_bound: float = 6.0):
        super().__init__()
        self.d1 = dim // 2
        self.d2 = dim - self.d1
        self.K = num_bins
        self.flip = flip
        self.tail_bound = tail_bound
        in_d = self.d2 if flip else self.d1
        out_d = self.d1 if flip else self.d2
        self.n_params = 3 * num_bins + 1
        self.net = nn.Sequential(
            nn.Linear(in_d, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_d * self.n_params),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            b = self.net[-1].bias.view(out_d, self.n_params)
            b[:, 2 * num_bins:3 * num_bins - 1] = math.log(math.e - 1.0)

    def _split(self, x: torch.Tensor):
        return (x[..., self.d1:], x[..., :self.d1]) if self.flip else (x[..., :self.d1], x[..., self.d1:])

    def _merge(self, xa: torch.Tensor, xb: torch.Tensor):
        return torch.cat([xb, xa], dim=-1) if self.flip else torch.cat([xa, xb], dim=-1)

    def _params(self, xa: torch.Tensor, out_d: int):
        raw = self.net(xa).view(*xa.shape[:-1], out_d, self.n_params)
        w = raw[..., :self.K]
        h = raw[..., self.K:2 * self.K]
        d = raw[..., 2 * self.K:3 * self.K - 1]
        aff_s = 1.5 * torch.tanh(raw[..., 3 * self.K - 1])
        aff_t = raw[..., 3 * self.K]
        return w, h, d, aff_s, aff_t

    def inverse(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xa, xb = self._split(x)
        w, h, d, aff_s, aff_t = self._params(xa, xb.shape[-1])
        yb, lad_sp = _rqs_transform_vmap(xb, w, h, d, inverse=False, tail_bound=self.tail_bound)
        yb = yb * torch.exp(aff_s) + aff_t
        return self._merge(xa, yb), (lad_sp + aff_s).sum(dim=-1)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        za, zb = self._split(z)
        w, h, d, aff_s, aff_t = self._params(za, zb.shape[-1])
        xb = (zb - aff_t) * torch.exp(-aff_s)
        xb, lad_sp = _rqs_transform_vmap(xb, w, h, d, inverse=True, tail_bound=self.tail_bound)
        return self._merge(za, xb), (lad_sp - aff_s).sum(dim=-1)


class BijectiveSplineFlow(nn.Module):
    """Exact bijective Rational Quadratic Neural Spline Flow on R^d with fixed N(0, I_d) prior.

    Follows antsnormflows conventions:
      - ``inverse_and_log_det(u)`` maps data/bottleneck u -> latent z and log|det dz/du|
      - ``forward_and_log_det(z)`` maps latent z -> u and log|det du/dz|
      - ``log_prob(u)`` returns log p_U(u) under the fixed unit Gaussian prior N(0, I_d)
    Fully compatible with ``torch.func.vmap(torch.func.jacrev(...))`` for exact zero-variance
    PCF and Riemannian iPCF training.
    """

    def __init__(
        self,
        dim: int,
        num_layers: int = 8,
        hidden: int = 48,
        num_bins: int = 8,
        tail_bound: float = 6.0,
        seed: int = 0,
    ):
        super().__init__()
        self.dim = dim
        layers = []
        for i in range(num_layers):
            layers.append(_ActNorm1d(dim))
            layers.append(_LULinear1d(dim, seed=seed * 100 + i))
            layers.append(_RQSCoupling1d(dim, hidden=hidden, num_bins=num_bins,
                                         flip=(i % 2 == 1), tail_bound=tail_bound))
        layers.append(_ActNorm1d(dim))
        self.layers = nn.ModuleList(layers)

    @torch.no_grad()
    def init_actnorm(self, u_train: torch.Tensor) -> None:
        """Data-dependent ActNorm initialization from a batch of training codes."""
        h = u_train
        for layer in self.layers:
            if isinstance(layer, _ActNorm1d):
                layer.init_from_data(h)
            h, _ = layer.inverse(h)

    def inverse_and_log_det(self, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode u -> (z, log|det dz/du|)."""
        h = u
        total_ld = torch.zeros(u.shape[:-1], dtype=u.dtype, device=u.device)
        for layer in self.layers:
            h, ld = layer.inverse(h)
            total_ld = total_ld + ld
        return h, total_ld

    def forward_and_log_det(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decode z -> (u, log|det du/dz|)."""
        h = z
        total_ld = torch.zeros(z.shape[:-1], dtype=z.dtype, device=z.device)
        for layer in reversed(self.layers):
            h, ld = layer.forward(h)
            total_ld = total_ld + ld
        return h, total_ld

    def log_prob_z(self, z: torch.Tensor) -> torch.Tensor:
        return -0.5 * (z * z + math.log(2.0 * math.pi)).sum(dim=-1)

    def log_prob(self, u: torch.Tensor) -> torch.Tensor:
        z, ld = self.inverse_and_log_det(u)
        return self.log_prob_z(z) + ld


# ---------------------------------------------------------------------------
# 3. Exact Riemannian PCF penalty and diagnostics (Table 1 & Fig. 6a)
# ---------------------------------------------------------------------------

def _encoder_jacobian_batched(flow: nn.Module, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (G_h, z, log_det) where G_h[i] = dz_i/du_i has shape (B, d, d).

    Uses fast vmap(jacrev) when supported by the flow; falls back cleanly to
    exact per-row autograd.grad for arbitrary NormalizingFlow modules.
    """
    try:
        def single_enc(ui):
            zi, ldi = flow.inverse_and_log_det(ui)
            return zi, (zi, ldi)
        G_h, (z, ld) = vmap(jacrev(single_enc, has_aux=True))(u)
        return G_h, z, ld
    except Exception:
        u_req = u.detach().requires_grad_(True)
        z, ld = flow.inverse_and_log_det(u_req)
        B, d = z.shape
        rows = []
        for k in range(d):
            sel = torch.zeros_like(z)
            sel[:, k] = 1.0
            gk = torch.autograd.grad(z, u_req, grad_outputs=sel, create_graph=flow.training, retain_graph=True)[0]
            rows.append(gk)
        G_h = torch.stack(rows, dim=1)
        return G_h, z, ld


def riemannian_pcf_penalty(
    flow: nn.Module,
    u: torch.Tensor,
    A_inv: Optional[torch.Tensor] = None,
    logdet_M: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact manifold log-likelihood and Riemannian PCF penalty -I_hat_M >= 0.

    When ``A_inv`` and ``logdet_M`` are omitted, defaults to Euclidean metric
    (A_inv = I, logdet_M = 0), reducing to exact bijective PCF (Eq. 15).

    Args:
      flow: Bijective flow on R^d providing ``inverse_and_log_det(u)`` and fixed N(0, I) prior
        (or ``q0.log_prob(z)`` / ``log_prob_z(z)``).
      u: Batch of bottleneck coordinates, shape (B, d).
      A_inv: Optional (B, d, d) inverse metric factors from ``factorize_pullback_metric``.
      logdet_M: Optional (B,) log|det M| from ``factorize_pullback_metric``.

    Returns:
      (log_pM, neg_I_hat_M): Each of shape (B,). Minimize ``(-log_pM + alpha * neg_I_hat_M).mean() / d``.
    """
    G_h, z, ld_h = _encoder_jacobian_batched(flow, u)
    if A_inv is not None:
        G_tilde = torch.bmm(G_h, A_inv)
    else:
        G_tilde = G_h
    half_ldM = 0.5 * logdet_M if logdet_M is not None else torch.zeros_like(ld_h)
    row_norms = torch.linalg.norm(G_tilde, dim=-1).clamp_min(1e-12)
    neg_I_hat = torch.log(row_norms).sum(dim=-1) - ld_h + half_ldM
    if hasattr(flow, "log_prob_z"):
        lp_z = flow.log_prob_z(z)
    elif hasattr(flow, "q0"):
        lp_z = flow.q0.log_prob(z)
    else:
        lp_z = -0.5 * (z * z + math.log(2.0 * math.pi)).sum(dim=-1)
    log_pM = lp_z + ld_h - half_ldM
    return log_pM, neg_I_hat


@torch.no_grad()
def riemannian_pcf_diagnostics(
    flow: nn.Module,
    u: torch.Tensor,
    A: Optional[torch.Tensor] = None,
    A_inv: Optional[torch.Tensor] = None,
    logdet_M: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    """Full exact Riemannian PCF diagnostics on a batch (Table 1 & Fig. 6a).

    Computes exact ambient-space manifold log-likelihood ``log_pM``, encoder
    orthogonality ``neg_I_hat``, decoder orthogonality ``I_P``, per-sample
    ambient contour stretches ``s_k = ||J_{F,:,k}||_2``, and the exact Fig. 6a
    cosine-similarity matrix between sorted contour tangents and eigenvectors
    of J_F J_F^T.
    """
    was_training = flow.training
    flow.eval()
    try:
        B, d = u.shape
        G_h, z, ld_h = _encoder_jacobian_batched(flow, u)
        G_tilde = torch.bmm(G_h, A_inv) if A_inv is not None else G_h
        half_ldM = 0.5 * logdet_M if logdet_M is not None else torch.zeros_like(ld_h)
        neg_I_hat = torch.log(torch.linalg.norm(G_tilde, dim=-1).clamp_min(1e-12)).sum(-1) - ld_h + half_ldM

        if hasattr(flow, "log_prob_z"):
            lp_z = flow.log_prob_z(z)
        elif hasattr(flow, "q0"):
            lp_z = flow.q0.log_prob(z)
        else:
            lp_z = -0.5 * (z * z + math.log(2.0 * math.pi)).sum(dim=-1)
        log_pM = lp_z + ld_h - half_ldM

        # Decoder Jacobian J_{h^{-1}} = G_h^{-1} (exact because h is bijective on R^d)
        J_hinv = torch.linalg.inv(G_h)
        ld_dec = -ld_h
        J_tilde = torch.bmm(A, J_hinv) if A is not None else J_hinv
        col_norms = torch.linalg.norm(J_tilde, dim=-2).clamp_min(1e-12)
        I_P = torch.log(col_norms).sum(-1) - ld_dec - half_ldM

        J_np = J_tilde.cpu().numpy()
        cn_np = col_norms.cpu().numpy()
        sim_mat = np.zeros((d, d), dtype=np.float64)
        for i in range(B):
            Ji = J_np[i]
            U_c = Ji / np.maximum(cn_np[i][None, :], 1e-12)
            U_c = U_c[:, np.argsort(-cn_np[i])]
            ev, W = np.linalg.eigh(Ji @ Ji.T)
            W = W[:, np.argsort(-ev)]
            sim_mat += np.abs(U_c.T @ W)
        sim_mat /= B

        return {
            "log_pM_per_dim": float(log_pM.mean().item() / d),
            "I_P": float(I_P.mean().item()),
            "I_P_per_dim": float(I_P.mean().item() / d),
            "neg_I_hat": float(neg_I_hat.mean().item()),
            "neg_I_hat_per_dim": float(neg_I_hat.mean().item() / d),
            "fig6a_diag": float(np.mean(np.diag(sim_mat))),
            "fig6a_top5": float(np.mean(np.diag(sim_mat)[:min(5, d)])),
            "fig6a_mat": sim_mat,
            "z": z.cpu().numpy(),
            "stretches": cn_np,
            "log_pM": log_pM.cpu().numpy(),
        }
    finally:
        if was_training:
            flow.train()
