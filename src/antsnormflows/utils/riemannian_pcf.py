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
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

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


class BijectiveDiffeomorphicFlow(nn.Module):
    """Smooth C^infinity diffeomorphic flow on R^d with fixed N(0, I_d) prior.

    Drop-in alternative to :class:`BijectiveSplineFlow` for exact Riemannian
    iPCF and Deep Computational Anatomy (``riemannian_pcf``, ``riemannian_dca``):
      - ``inverse_and_log_det(u)`` maps bottleneck ``u -> (z, log|det dz/du|)``
      - ``forward_and_log_det(z)`` maps latent ``z -> (u, log|det du/dz|)``
      - ``log_prob(u)`` returns ``log p_U(u)`` under the fixed unit Gaussian prior
      - ``init_actnorm(u_train)`` initializes ActNorm layers from training codes

    Unlike rational-quadratic splines (which are C^1 at knot boundaries), this
    flow composes smooth ODE velocity blocks (``DiffeomorphicFlow``) with
    ``tanh`` / ``silu`` / ``gelu`` / ``softplus`` nonlinearities, yielding a
    globally C^infinity map that is fully compatible with
    ``torch.func.vmap(torch.func.jacrev(...))``.

    Args:
      dim: Bottleneck / latent dimensionality ``d``.
      num_blocks: Number of non-stationary diffeomorphic velocity blocks ``K``
        (default ``4``).
      hidden_dims: Hidden layer widths of each :class:`SmoothVelocityMLP`
        (default ``(48, 48)``).
      num_steps: Fixed ODE integration steps ``T`` per block (default ``4``).
      integrator: ODE solver: ``"rk4"`` (default), ``"midpoint"``, or ``"euler"``.
      activation: Smooth activation name: ``"tanh"`` (default), ``"silu"``,
        ``"gelu"``, or ``"softplus"``.
      use_actnorm: Interleave data-initializable 1-D ActNorm layers (default ``True``).
      log_det_method: Passed to :class:`DiffeomorphicFlow` (default ``"auto"``).
      num_probes: Hutchinson probes when ``d > exact_max_dim`` (default ``1``).
      exact_max_dim: Feature dimension cutoff for exact trace/slogdet (default ``32``).
      init_zeros: Initialize each velocity block at the identity (default ``True``).
    """

    def __init__(
        self,
        dim: int,
        num_blocks: int = 4,
        hidden_dims: Sequence[int] = (48, 48),
        num_steps: int = 4,
        integrator: str = "rk4",
        activation: str = "tanh",
        use_actnorm: bool = True,
        log_det_method: str = "auto",
        num_probes: int = 1,
        exact_max_dim: int = 32,
        init_zeros: bool = True,
    ):
        super().__init__()
        if num_blocks < 1:
            raise ValueError(f"BijectiveDiffeomorphicFlow: num_blocks must be >= 1, got {num_blocks}.")
        from ..flows.diffeomorphic import DiffeomorphicFlow, SmoothVelocityMLP

        self.dim = int(dim)
        self.num_blocks = int(num_blocks)
        layers: List[nn.Module] = []
        for _ in range(num_blocks):
            if use_actnorm:
                layers.append(_ActNorm1d(self.dim))
            vel_net = SmoothVelocityMLP(
                dim=self.dim,
                hidden_dims=hidden_dims,
                context_dim=0,
                activation=activation,
                init_zeros=init_zeros,
            )
            layers.append(
                DiffeomorphicFlow(
                    velocity_net=vel_net,
                    num_steps=num_steps,
                    integrator=integrator,
                    log_det_method=log_det_method,
                    num_probes=num_probes,
                    exact_max_dim=exact_max_dim,
                )
            )
        if use_actnorm:
            layers.append(_ActNorm1d(self.dim))
        self.layers = nn.ModuleList(layers)

    @torch.no_grad()
    def init_actnorm(self, u_train: torch.Tensor) -> None:
        """Data-dependent ActNorm initialization from a batch of training codes."""
        h = u_train
        for layer in self.layers:
            if isinstance(layer, _ActNorm1d):
                layer.init_from_data(h)
            if hasattr(layer, "inverse_only"):
                h = layer.inverse_only(h)
            else:
                h, _ = layer.inverse(h)

    def inverse_only(self, u: torch.Tensor) -> torch.Tensor:
        """Encode ``u -> z`` without per-step Jacobian trace computation.

        Used by :func:`riemannian_pcf_penalty` and :func:`riemannian_pcf_diagnostics`
        so that ``vmap(jacrev(inverse_only))`` computes the exact Jacobian ``G_h``
        and ``slogdet(G_h)`` in a single pass instead of running nested ``jacrev``
        inside every ODE substep.
        """
        h = u
        for layer in self.layers:
            if hasattr(layer, "inverse_only"):
                h = layer.inverse_only(h)
            else:
                h, _ = layer.inverse(h)
        return h

    def forward_only(self, z: torch.Tensor) -> torch.Tensor:
        """Decode ``z -> u`` without per-step Jacobian trace computation."""
        h = z
        for layer in reversed(self.layers):
            if hasattr(layer, "forward_only"):
                h = layer.forward_only(h)
            else:
                h, _ = layer.forward(h)
        return h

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

    When the flow exposes ``inverse_only`` (e.g. :class:`BijectiveDiffeomorphicFlow`),
    computes ``G_h = jacrev(inverse_only)`` directly and derives the exact
    ``log|det G_h|`` via ``torch.linalg.slogdet(G_h)`` — avoiding redundant
    nested ``jacrev`` trace evaluations inside every ODE substep while giving
    machine-exact consistency between ``G_h`` and ``log_det``.
    """
    from ..flows.base import stable_fp_dtype

    if hasattr(flow, "inverse_only"):
        try:
            def single_enc_only(ui):
                zi = flow.inverse_only(ui)
                return zi, zi
            G_h, z = vmap(jacrev(single_enc_only, has_aux=True))(u)
            _, ld = torch.linalg.slogdet(G_h.to(stable_fp_dtype(G_h)))
            return G_h, z, ld.to(u.dtype)
        except Exception:
            pass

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


# ---------------------------------------------------------------------------
# 4. Exact V-view Gaussian Copula Multiview Stage-2 iPCF
# ---------------------------------------------------------------------------

def _oas_shrinkage_cov(X: np.ndarray, ridge: float = 1e-6) -> Tuple[np.ndarray, float]:
    """Oracle Approximating Shrinkage covariance (Chen et al., 2010), pure NumPy."""
    Xc = np.asarray(X, dtype=np.float64)
    Xc = Xc - Xc.mean(axis=0, keepdims=True)
    n, p = Xc.shape
    emp = (Xc.T @ Xc) / max(n, 1)
    tr_s = float(np.trace(emp))
    mu = tr_s / p
    tr_s2 = float(np.sum(emp * emp))
    num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    den = (n + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
    rho = 1.0 if den <= 1e-18 else float(np.clip(num / den, 0.0, 1.0))
    cov = (1.0 - rho) * emp + rho * mu * np.eye(p, dtype=np.float64)
    cov = 0.5 * (cov + cov.T) + ridge * np.eye(p, dtype=np.float64)
    return cov, rho


def fit_block_copula_correlation(
    z_views: Sequence[Union[torch.Tensor, np.ndarray]],
    gamma: float = 0.95,
    ridge: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Fit an OAS-regularized V-view block-whitened Gaussian copula prior C_joint in SPD(sum d_v).

    Given V view embeddings ``z_views[v]`` of shape ``(N, d_v)``, forms the
    block-diagonal whitening matrix ``W = blockdiag(S_11^{-1/2}, ..., S_VV^{-1/2})``
    from the joint OAS covariance ``S``, yielding the block-correlation matrix
    ``R_blk = W S W`` whose diagonal blocks are identically ``I_{d_v}``. Damping
    via ``C_joint = (1 - gamma) I + gamma R_blk`` guarantees:
      1. Strict positive-definiteness (lambda_min >= 1 - gamma > 0) for any V >= 2.
      2. Exact N(0, I_{d_v}) per-view marginals (zero scale drift & native missing-view support).
      3. Exact reduction to decoupled independent priors at gamma = 0.

    Returns:
      (C, C_inv, logdet_C, rho_oas): float32 arrays of shape (D_tot, D_tot), float, float.
    """
    if len(z_views) < 2:
        raise ValueError(f"Expected at least 2 views, got {len(z_views)}.")
    if not (0.0 <= gamma < 1.0):
        raise ValueError(f"gamma must be in [0, 1), got {gamma}.")

    arrs = [
        z.detach().cpu().numpy().astype(np.float64) if isinstance(z, torch.Tensor) else np.asarray(z, dtype=np.float64)
        for z in z_views
    ]
    dims = [a.shape[1] for a in arrs]
    d_tot = sum(dims)
    if gamma == 0.0:
        eye = np.eye(d_tot, dtype=np.float32)
        return eye, eye.copy(), 0.0, 0.0

    Z = np.concatenate(arrs, axis=1)
    S, rho_oas = _oas_shrinkage_cov(Z, ridge=ridge)

    # Block-diagonal inverse square root W = blockdiag(S_vv^{-1/2})
    W = np.zeros((d_tot, d_tot), dtype=np.float64)
    off = 0
    for dv in dims:
        sl = slice(off, off + dv)
        Svv = 0.5 * (S[sl, sl] + S[sl, sl].T)
        ev, Q = np.linalg.eigh(Svv)
        ev = np.maximum(ev, 1e-6 * max(float(ev[-1]), 1e-12))
        W[sl, sl] = (Q * (1.0 / np.sqrt(ev))[None, :]) @ Q.T
        off += dv

    R_blk = W @ S @ W
    R_blk = 0.5 * (R_blk + R_blk.T)
    # Enforce exact identity diagonal blocks up to floating-point precision
    off = 0
    for dv in dims:
        sl = slice(off, off + dv)
        R_blk[sl, sl] = np.eye(dv, dtype=np.float64)
        off += dv

    C = (1.0 - gamma) * np.eye(d_tot, dtype=np.float64) + gamma * R_blk
    C = 0.5 * (C + C.T)
    ev_c, Q_c = np.linalg.eigh(C)
    ev_c = np.maximum(ev_c, max(1e-5, 0.5 * (1.0 - gamma)))
    C = (Q_c * ev_c[None, :]) @ Q_c.T
    C_inv = (Q_c * (1.0 / ev_c)[None, :]) @ Q_c.T
    logdet_C = float(np.log(ev_c).sum())
    return C.astype(np.float32), C_inv.astype(np.float32), logdet_C, float(rho_oas)


def joint_gaussian_copula_log_prob(
    z_views: Sequence[torch.Tensor],
    C: torch.Tensor,
    C_inv: Optional[torch.Tensor] = None,
    logdet_C: Optional[float] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact log N(z_O; 0, C_OO) under the V-view block-copula correlation matrix C.

    When ``mask`` is None, evaluates the full joint density over all V views.
    When ``mask`` of shape ``(B, V)`` (bool) is supplied, groups samples by their
    observed-view pattern and evaluates the exact marginal density over observed
    views ``O`` (reducing to exact N(0, I_{d_v}) when only one view is observed).
    """
    dims = [z.shape[-1] for z in z_views]
    d_tot = sum(dims)
    B = z_views[0].shape[0]
    device = z_views[0].device
    dtype = z_views[0].dtype

    if mask is None or bool(mask.all()):
        z_cat = torch.cat(list(z_views), dim=-1)
        if C_inv is None or logdet_C is None:
            C64 = C.to(device=device, dtype=torch.float64)
            L = torch.linalg.cholesky(0.5 * (C64 + C64.T))
            sol = torch.linalg.solve_triangular(L, z_cat.to(torch.float64).T, upper=False)
            quad = (sol * sol).sum(dim=0).to(dtype)
            ld_c = float(2.0 * torch.log(torch.diag(L)).sum().item())
        else:
            quad = ((z_cat @ C_inv.to(device=device, dtype=dtype)) * z_cat).sum(dim=-1)
            ld_c = float(logdet_C)
        return -0.5 * (d_tot * math.log(2.0 * math.pi) + ld_c + quad)

    # Exact marginal log-density grouped by observed-view bitmask
    mask_bool = mask.to(device=device, dtype=torch.bool)
    offsets = np.cumsum([0] + dims)
    out = torch.zeros(B, device=device, dtype=dtype)
    patterns = mask_bool.cpu().numpy()
    uniq_pats, inv_idx = np.unique(patterns, axis=0, return_inverse=True)
    C_dev = C.to(device=device, dtype=torch.float64)

    for p_idx, pat in enumerate(uniq_pats):
        obs_views = [v for v, flag in enumerate(pat) if flag]
        if not obs_views:
            continue
        sample_idx = torch.as_tensor(np.flatnonzero(inv_idx == p_idx), device=device, dtype=torch.long)
        if len(obs_views) == 1:
            # Diagonal block of C is identically I_{d_v}
            v = obs_views[0]
            zv = z_views[v].index_select(0, sample_idx)
            lp = -0.5 * (zv * zv + math.log(2.0 * math.pi)).sum(dim=-1)
            out.index_copy_(0, sample_idx, lp)
        else:
            col_idx = []
            for v in obs_views:
                col_idx.extend(range(int(offsets[v]), int(offsets[v + 1])))
            col_t = torch.as_tensor(col_idx, device=device, dtype=torch.long)
            C_oo = C_dev.index_select(0, col_t).index_select(1, col_t)
            L_oo = torch.linalg.cholesky(0.5 * (C_oo + C_oo.T))
            ld_oo = float(2.0 * torch.log(torch.diag(L_oo)).sum().item())
            z_obs = torch.cat([z_views[v].index_select(0, sample_idx) for v in obs_views], dim=-1)
            sol = torch.linalg.solve_triangular(L_oo, z_obs.to(torch.float64).T, upper=False)
            quad = (sol * sol).sum(dim=0).to(dtype)
            lp = -0.5 * (len(col_idx) * math.log(2.0 * math.pi) + ld_oo + quad)
            out.index_copy_(0, sample_idx, lp)
    return out


def _resolve_device(device: Union[str, torch.device]) -> torch.device:
    if isinstance(device, torch.device):
        return device
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device)


def fit_multiview_copula_stage2(
    flows: Sequence[nn.Module],
    u_train: Sequence[torch.Tensor],
    A_inv_train: Sequence[Optional[torch.Tensor]],
    logdet_M_train: Sequence[Optional[torch.Tensor]],
    u_val: Sequence[torch.Tensor],
    A_inv_val: Sequence[Optional[torch.Tensor]],
    logdet_M_val: Sequence[Optional[torch.Tensor]],
    alpha: float = 5.0,
    gamma: float = 0.95,
    epochs: int = 120,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    warmup_epochs: int = 25,
    copula_start_epoch: int = 10,
    copula_update_every: int = 5,
    train_mask: Optional[torch.Tensor] = None,
    val_mask: Optional[torch.Tensor] = None,
    geo_weight: float = 0.0,
    geo_jac_weight: float = 0.0,
    device: Union[str, torch.device] = "auto",
    verbose: bool = True,
) -> Dict[str, object]:
    """Jointly train V Stage-2 flows (spline or diffeomorphic) under the exact V-view Gaussian copula prior C_joint.

    Maximizes the exact joint manifold log-likelihood on M_1 x ... x M_V regularized
    by the exact zero-variance per-view ambient orthogonality penalty (-I_hat_{M_v})
    and optional L2/H1 geodesic kinetic energy (``geo_weight``, ``geo_jac_weight``)
    for diffeomorphic flow views.
    At ``gamma = 0.0``, reduces identically to independent per-view Stage-2 iPCF.
    Supports partially paired cohorts via optional boolean ``train_mask`` / ``val_mask``
    of shape ``(N, V)`` (copula correlation C_joint is estimated on complete rows).
    """
    V = len(flows)
    if V < 2:
        raise ValueError(f"Expected at least 2 views, got {V}.")
    dev = _resolve_device(device)
    dims = [int(u.shape[1]) for u in u_train]
    d_tot = sum(dims)
    n_tr = int(u_train[0].shape[0])

    # Move models and data to target device
    for fl in flows:
        fl.to(dev)
    Utr = [u.detach().to(dev, dtype=torch.float32) for u in u_train]
    Uva = [u.detach().to(dev, dtype=torch.float32) for u in u_val]
    Ainv_tr = [None if a is None else a.detach().to(dev, dtype=torch.float32) for a in A_inv_train]
    Ainv_va = [None if a is None else a.detach().to(dev, dtype=torch.float32) for a in A_inv_val]
    ldM_tr = [
        torch.zeros(n_tr, device=dev, dtype=torch.float32) if l is None else l.detach().to(dev, dtype=torch.float32)
        for l in logdet_M_train
    ]
    n_va = int(u_val[0].shape[0])
    ldM_va = [
        torch.zeros(n_va, device=dev, dtype=torch.float32) if l is None else l.detach().to(dev, dtype=torch.float32)
        for l in logdet_M_val
    ]
    tr_mask_d = None if train_mask is None else train_mask.to(dev, dtype=torch.bool)
    va_mask_d = None if val_mask is None else val_mask.to(dev, dtype=torch.bool)

    complete_tr_idx = (
        None if tr_mask_d is None
        else torch.nonzero(tr_mask_d.all(dim=1), as_tuple=False).squeeze(-1)
    )

    for v, fl in enumerate(flows):
        if hasattr(fl, "init_actnorm"):
            if tr_mask_d is not None:
                obs_v = torch.nonzero(tr_mask_d[:, v], as_tuple=False).squeeze(-1)
                fl.init_actnorm(Utr[v].index_select(0, obs_v) if len(obs_v) > 0 else Utr[v])
            else:
                fl.init_actnorm(Utr[v])

    params = [p for fl in flows for p in fl.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=min(1e-4, lr))

    C_np = np.eye(d_tot, dtype=np.float32)
    C_inv_np = np.eye(d_tot, dtype=np.float32)
    logdet_C = 0.0
    C_t = torch.from_numpy(C_np).to(dev)
    C_inv_t = torch.from_numpy(C_inv_np).to(dev)

    warmup = warmup_epochs if (alpha > 0 or gamma > 0) else 0
    best_score = float("inf")
    best_ep = 0
    best_sds: Optional[List[dict]] = None
    best_copula = (C_np.copy(), C_inv_np.copy(), 0.0)
    best_val_nll = float("nan")
    best_val_ni = float("nan")

    def _per_view_ortho(fl, u_b, ainv_b, ldm_b, need_ortho: bool):
        if need_ortho:
            G_h, z_b, ld_b = _encoder_jacobian_batched(fl, u_b)
            G_tilde = torch.bmm(G_h, ainv_b) if ainv_b is not None else G_h
            row_norms = torch.linalg.norm(G_tilde, dim=-1).clamp_min(1e-12)
            ni_b = torch.log(row_norms).sum(dim=-1) - ld_b + 0.5 * ldm_b
            return z_b, ld_b, ni_b
        z_b, ld_b = fl.inverse_and_log_det(u_b)
        return z_b, ld_b, torch.zeros_like(ld_b)

    from ..flows.diffeomorphic import DiffeomorphicFlow
    from .diffeomorphic import geodesic_energy

    view_has_diffeo = [
        any(isinstance(m, DiffeomorphicFlow) for m in fl.modules())
        for fl in flows
    ]

    for ep in range(1, epochs + 1):
        # M-step: refresh exact block-copula correlation C_joint on complete training pairs
        if gamma > 0.0 and ep >= copula_start_epoch and (ep == copula_start_epoch or ep % copula_update_every == 0):
            for fl in flows:
                fl.eval()
            with torch.no_grad():
                z_tr_list = []
                for v, fl in enumerate(flows):
                    uv = Utr[v] if complete_tr_idx is None else Utr[v].index_select(0, complete_tr_idx)
                    zv, _ = fl.inverse_and_log_det(uv)
                    z_tr_list.append(zv.cpu().numpy())
                ramp_g = gamma * min(1.0, max(0.0, (ep - copula_start_epoch + copula_update_every) / float(max(1, warmup_epochs))))
                C_np, C_inv_np, logdet_C, _ = fit_block_copula_correlation(z_tr_list, gamma=ramp_g)
                C_t = torch.from_numpy(C_np).to(dev)
                C_inv_t = torch.from_numpy(C_inv_np).to(dev)

        for fl in flows:
            fl.train()
        perm = torch.randperm(n_tr, device=dev)
        w_a = alpha * min(1.0, ep / float(max(1, warmup))) if alpha > 0 else 0.0

        for i0 in range(0, n_tr, batch_size):
            ix = perm[i0:i0 + batch_size]
            opt.zero_grad()
            mb = None if tr_mask_d is None else tr_mask_d.index_select(0, ix)

            zs, lds, nis, geos = [], [], [], []
            for v, fl in enumerate(flows):
                u_bv = Utr[v].index_select(0, ix)
                zv, ldv, niv = _per_view_ortho(
                    fl,
                    u_bv,
                    None if Ainv_tr[v] is None else Ainv_tr[v].index_select(0, ix),
                    ldM_tr[v].index_select(0, ix),
                    need_ortho=(w_a > 0.0),
                )
                zs.append(zv)
                lds.append(ldv)
                nis.append(niv)
                if geo_weight > 0.0 and view_has_diffeo[v]:
                    geos.append(
                        geodesic_energy(
                            fl, u_bv, direction="inverse", jacobian_weight=geo_jac_weight
                        )
                    )
                else:
                    geos.append(torch.zeros_like(ldv))

            lp_z = joint_gaussian_copula_log_prob(zs, C_t, C_inv=C_inv_t, logdet_C=logdet_C, mask=mb)
            if mb is None:
                ld_sum = sum(lds[v] - 0.5 * ldM_tr[v].index_select(0, ix) for v in range(V))
                ni_sum = sum(nis)
                geo_sum = sum(geos)
                denom = float(d_tot)
            else:
                mf = mb.to(dtype=lp_z.dtype)
                ld_sum = sum(mf[:, v] * (lds[v] - 0.5 * ldM_tr[v].index_select(0, ix)) for v in range(V))
                ni_sum = sum(mf[:, v] * nis[v] for v in range(V))
                geo_sum = sum(mf[:, v] * geos[v] for v in range(V))
                obs_dims = sum(mf[:, v] * float(dims[v]) for v in range(V)).clamp_min(1.0)
                denom = obs_dims

            lp_joint = lp_z + ld_sum
            loss = ((-lp_joint + w_a * ni_sum + geo_weight * geo_sum) / denom).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        sched.step()

        if (alpha == 0.0) or (ep % 5 == 0) or (ep == epochs):
            for fl in flows:
                fl.eval()
            with torch.no_grad():
                zvs, ldvs, nivs = [], [], []
                for v, fl in enumerate(flows):
                    zv, ldv, niv = _per_view_ortho(fl, Uva[v], Ainv_va[v], ldM_va[v], need_ortho=True)
                    zvs.append(zv); ldvs.append(ldv); nivs.append(niv)
                lp_zv = joint_gaussian_copula_log_prob(zvs, C_t, C_inv=C_inv_t, logdet_C=logdet_C, mask=va_mask_d)
                if va_mask_d is None:
                    ld_sv = sum(ldvs[v] - 0.5 * ldM_va[v] for v in range(V))
                    ni_sv = sum(nivs)
                    den_v = float(d_tot)
                else:
                    mfv = va_mask_d.to(dtype=lp_zv.dtype)
                    ld_sv = sum(mfv[:, v] * (ldvs[v] - 0.5 * ldM_va[v]) for v in range(V))
                    ni_sv = sum(mfv[:, v] * nivs[v] for v in range(V))
                    den_v = sum(mfv[:, v] * float(dims[v]) for v in range(V)).clamp_min(1.0)
                vnll = float((-(lp_zv + ld_sv) / den_v).mean().item())
                vni = float((ni_sv / den_v).mean().item())
                sc = vnll + alpha * vni
                if ep >= warmup and sc < best_score:
                    best_score = sc
                    best_ep = ep
                    best_val_nll = vnll
                    best_val_ni = vni
                    best_sds = [{k: val.detach().cpu().clone() for k, val in fl.state_dict().items()} for fl in flows]
                    best_copula = (C_np.copy(), C_inv_np.copy(), float(logdet_C))
            if verbose and (ep % 20 == 0 or ep == epochs):
                print(
                    f"  [Multiview Copula iPCF V={V} D={d_tot} a={alpha:g} g={gamma:g}] "
                    f"ep={ep:3d}/{epochs} | val_joint_nll/d={vnll:.4f} | val_-Ihat/d={vni:.4f} | best={best_ep}",
                    flush=True,
                )

    if best_sds is not None:
        for fl, sd in zip(flows, best_sds):
            fl.load_state_dict(sd)
    for fl in flows:
        fl.cpu().eval()

    return {
        "C_joint": best_copula[0],
        "C_inv": best_copula[1],
        "logdet_C": best_copula[2],
        "best_ep": int(best_ep),
        "best_val_score": float(best_score),
        "val_joint_log_pM_per_dim": float(-best_val_nll),
        "val_neg_I_hat_per_dim": float(best_val_ni),
        "dims": dims,
    }
