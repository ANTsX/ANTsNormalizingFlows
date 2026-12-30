"""Deep Computational Anatomy (DCA) primitives on exact Riemannian iPCF manifolds.

Extends ``antsnormflows.utils.riemannian_pcf`` with domain-agnostic geometric
and statistical operations for injective Principal Component Flows
``F(z) = g(R^T h^{-1}(z)) : R^d -> M subset R^D``:

  1. ``ExactConditionalGaussian``: Full-rank / OAS / Ledoit-Wolf joint Gaussian
     over low-dimensional multiview latents (and optional continuous covariates),
     with exact Cholesky conditioning, posterior sampling, and Mahalanobis
     distances — eliminating the low-rank Woodbury approximation required for
     high-dimensional bijective flows.
  2. ``optimize_pullback_geodesic``: Discrete Riemannian pullback geodesics on
     ``(M, M(u))`` minimizing ambient curve energy (with optional manifold
     density regularization ``-beta * log p_M``).
  3. ``riemannian_frechet_mean``: Manifold Fréchet mean templates on ``M``
     (ambient-projected or intrinsic geodesic) directly comparable to the
     latent origin ``F(0)`` and cohort mean ``F(z_bar)``.
  4. ``contour_order_and_stretches``, ``contour_traversal``, and
     ``contour_sensitivity_maps``: Principal contour ordering by ambient
     stretch, 1-D morphometric traversals, and voxel/pixel Jacobian sensitivity
     maps ``j_k = dF/dz_k``.
  5. ``ipcf_pairwise_distances`` and ``off_manifold_residual``: Stretch-weighted
     (with per-contour attribution), Mahalanobis, Euclidean, and pullback Lerp
     distances paired with explicit off-manifold residual biomarkers.
"""
from __future__ import annotations

import math
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.func import jvp as func_jvp

from . import riemannian_pcf as rpcf


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _decode_from_z(
    decoder: Callable[[torch.Tensor], torch.Tensor],
    flow: nn.Module,
    z: torch.Tensor,
    R: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode latent coordinates ``z`` through ``g(R^T h^{-1}(z))``."""
    if hasattr(flow, "forward_only"):
        u_rot = flow.forward_only(z)
    else:
        u_rot, _ = flow.forward_and_log_det(z)
    if R is not None:
        u = u_rot @ R.to(device=z.device, dtype=z.dtype)
    else:
        u = u_rot
    return decoder(u)


def _cholesky_with_jitter(mat: torch.Tensor, min_jitter: float = 1e-6) -> torch.Tensor:
    """Compute lower-triangular Cholesky factor with adaptive diagonal jitter."""
    sym = 0.5 * (mat + mat.transpose(-1, -2))
    d = sym.shape[-1]
    eye = torch.eye(d, dtype=sym.dtype, device=sym.device)
    jitter = min_jitter
    for _ in range(8):
        try:
            return torch.linalg.cholesky(sym + jitter * eye)
        except RuntimeError:
            jitter *= 10.0
    # Eigenvalue-clamped fallback
    eigvals, eigvecs = torch.linalg.eigh(sym)
    eigvals = eigvals.clamp_min(min_jitter)
    repaired = (eigvecs * eigvals.unsqueeze(-2)) @ eigvecs.transpose(-1, -2)
    return torch.linalg.cholesky(0.5 * (repaired + repaired.transpose(-1, -2)))


def _oas_shrinkage_covariance(X_centered: np.ndarray, ridge: float = 1e-6) -> Tuple[np.ndarray, float]:
    """Oracle Approximating Shrinkage (Chen et al., 2010) toward scaled identity."""
    n, p = X_centered.shape
    emp = (X_centered.T @ X_centered) / max(n, 1)
    tr_s = float(np.trace(emp))
    mu = tr_s / p
    tr_s2 = float(np.sum(emp * emp))
    num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    den = (n + 1.0 - 2.0 / p) * (tr_s2 - (tr_s * tr_s) / p)
    rho = 1.0 if den <= 1e-18 else float(np.clip(num / den, 0.0, 1.0))
    cov = (1.0 - rho) * emp + rho * mu * np.eye(p, dtype=np.float64)
    cov = 0.5 * (cov + cov.T) + ridge * np.eye(p, dtype=np.float64)
    return cov, rho


# ---------------------------------------------------------------------------
# 1. Exact multiview conditional Gaussian in low-dimensional iPCF latent space
# ---------------------------------------------------------------------------

class ExactConditionalGaussian:
    """Exact multivariate Gaussian over concatenated low-dimensional iPCF latents.

    Suitable for joint multiview latents (and optional continuous covariates
    such as age) with total dimension ``d_tot`` up to a few thousand, where
    exact Cholesky factorization is fast and numerically stable.
    """

    def __init__(
        self,
        mean: torch.Tensor,
        cov: torch.Tensor,
        view_slices: Optional[Mapping[str, slice]] = None,
        shrinkage: float = 0.0,
        estimator: str = "oas",
    ):
        self.mean = torch.as_tensor(mean, dtype=torch.float64).reshape(-1)
        self.cov = torch.as_tensor(cov, dtype=torch.float64)
        if self.cov.ndim != 2 or self.cov.shape[0] != self.cov.shape[1] or self.cov.shape[0] != self.mean.shape[0]:
            raise ValueError(
                f"Incompatible mean {tuple(self.mean.shape)} and cov {tuple(self.cov.shape)}."
            )
        self.dim = int(self.mean.shape[0])
        self.view_slices: Dict[str, slice] = dict(view_slices) if view_slices is not None else {}
        self.shrinkage = float(shrinkage)
        self.estimator = str(estimator)
        self._chol = _cholesky_with_jitter(self.cov)

    @classmethod
    def fit(
        cls,
        data: Union[torch.Tensor, np.ndarray, Mapping[str, Union[torch.Tensor, np.ndarray]]],
        estimator: str = "oas",
        ridge: float = 1e-6,
    ) -> "ExactConditionalGaussian":
        """Fit a joint Gaussian model to a matrix ``(N, d_tot)`` or named view dict."""
        if isinstance(data, Mapping):
            if not data:
                raise ValueError("data mapping must contain at least one view.")
            blocks = []
            view_slices: Dict[str, slice] = {}
            offset = 0
            n_ref = None
            for name, arr in data.items():
                a = arr.detach().cpu().numpy() if torch.is_tensor(arr) else np.asarray(arr)
                if a.ndim == 1:
                    a = a[:, None]
                if a.ndim != 2:
                    raise ValueError(f"View {name!r} must be 1D or 2D, got {a.shape}.")
                if n_ref is None:
                    n_ref = a.shape[0]
                elif a.shape[0] != n_ref:
                    raise ValueError(f"View {name!r} has {a.shape[0]} rows, expected {n_ref}.")
                blocks.append(a.astype(np.float64))
                view_slices[name] = slice(offset, offset + a.shape[1])
                offset += a.shape[1]
            X = np.concatenate(blocks, axis=1)
        else:
            X = data.detach().cpu().numpy() if torch.is_tensor(data) else np.asarray(data)
            X = np.asarray(X, dtype=np.float64)
            if X.ndim != 2:
                raise ValueError(f"Expected 2D array (N, d), got {X.shape}.")
            view_slices = {}

        if X.shape[0] < 2:
            raise ValueError(f"Need at least 2 samples to fit covariance, got {X.shape[0]}.")

        mean = X.mean(axis=0)
        Xc = X - mean
        est = estimator.lower()
        if est == "oas":
            cov, rho = _oas_shrinkage_covariance(Xc, ridge=ridge)
        elif est in ("empirical", "full"):
            cov = (Xc.T @ Xc) / max(X.shape[0] - 1, 1)
            cov = 0.5 * (cov + cov.T) + ridge * np.eye(X.shape[1], dtype=np.float64)
            rho = 0.0
        elif est == "diag":
            var = np.var(Xc, axis=0, ddof=1) + ridge
            cov = np.diag(var)
            rho = 1.0
        else:
            raise ValueError(f"Unknown estimator {estimator!r}; expected 'oas', 'empirical', or 'diag'.")

        return cls(
            mean=torch.from_numpy(mean),
            cov=torch.from_numpy(cov),
            view_slices=view_slices,
            shrinkage=rho,
            estimator=est,
        )

    def _indices_for_views(self, names: Sequence[str]) -> np.ndarray:
        idx = []
        for name in names:
            if name not in self.view_slices:
                raise KeyError(f"Unknown view {name!r}; known views: {sorted(self.view_slices)}.")
            sl = self.view_slices[name]
            idx.extend(range(sl.start, sl.stop))
        return np.asarray(idx, dtype=np.int64)

    def mahalanobis_distance(self, z: torch.Tensor) -> torch.Tensor:
        """Exact Mahalanobis distance ``sqrt((z - mu)^T Sigma^{-1} (z - mu))``."""
        z64 = z.to(dtype=torch.float64, device=self.mean.device)
        unbatched = z64.ndim == 1
        if unbatched:
            z64 = z64.unsqueeze(0)
        diff = (z64 - self.mean.unsqueeze(0)).T  # (d, B)
        sol = torch.linalg.solve_triangular(self._chol, diff, upper=False)
        dist = torch.linalg.norm(sol, dim=0).to(dtype=z.dtype, device=z.device)
        return dist.squeeze(0) if unbatched else dist

    def log_prob(self, z: torch.Tensor) -> torch.Tensor:
        """Exact multivariate Gaussian log-density."""
        z64 = z.to(dtype=torch.float64, device=self.mean.device)
        unbatched = z64.ndim == 1
        if unbatched:
            z64 = z64.unsqueeze(0)
        diff = (z64 - self.mean.unsqueeze(0)).T
        sol = torch.linalg.solve_triangular(self._chol, diff, upper=False)
        quad = (sol * sol).sum(dim=0)
        logdet = 2.0 * torch.log(torch.diag(self._chol)).sum()
        lp = -0.5 * (self.dim * math.log(2.0 * math.pi) + logdet + quad)
        lp = lp.to(dtype=z.dtype, device=z.device)
        return lp.squeeze(0) if unbatched else lp

    def condition(
        self,
        z_obs: torch.Tensor,
        observed_idx: Sequence[int],
        unobserved_idx: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact Gaussian posterior ``p(z_U | z_O)`` via Cholesky triangular solves.

        Args:
          z_obs: Observed coordinates of shape ``(B, |O|)`` or ``(|O|,)``.
          observed_idx: Indices of observed coordinates ``O``.
          unobserved_idx: Indices of unobserved coordinates ``U``.

        Returns:
          ``(mu_cond, cov_cond)`` with shapes ``(B, |U|)`` (or ``(|U|,)``) and ``(|U|, |U|)``.
        """
        obs_t = torch.as_tensor(observed_idx, dtype=torch.long)
        unobs_t = torch.as_tensor(unobserved_idx, dtype=torch.long)
        z_in = z_obs.to(dtype=torch.float64, device=self.mean.device)
        unbatched = z_in.ndim == 1
        if unbatched:
            z_in = z_in.unsqueeze(0)
        if z_in.shape[-1] != len(obs_t):
            raise ValueError(f"z_obs last dim {z_in.shape[-1]} != len(observed_idx) {len(obs_t)}.")

        mu_o = self.mean[obs_t]
        mu_u = self.mean[unobs_t]
        S_oo = self.cov[obs_t][:, obs_t]
        S_uo = self.cov[unobs_t][:, obs_t]
        S_uu = self.cov[unobs_t][:, unobs_t]

        L_oo = _cholesky_with_jitter(S_oo)
        # Solve S_oo^{-1} (z_o - mu_o)^T via Cholesky
        rhs = (z_in - mu_o.unsqueeze(0)).T  # (|O|, B)
        alpha = torch.cholesky_solve(rhs, L_oo, upper=False)  # (|O|, B)
        mu_cond = mu_u.unsqueeze(0) + (S_uo @ alpha).T  # (B, |U|)

        # Solve L_oo^{-1} S_ou -> cov_cond = S_uu - V^T V
        V = torch.linalg.solve_triangular(L_oo, S_uo.T, upper=False)  # (|O|, |U|)
        cov_cond = S_uu - V.T @ V
        cov_cond = 0.5 * (cov_cond + cov_cond.T)

        mu_out = mu_cond.to(dtype=z_obs.dtype, device=z_obs.device)
        cov_out = cov_cond.to(dtype=z_obs.dtype, device=z_obs.device)
        return (mu_out.squeeze(0), cov_out) if unbatched else (mu_out, cov_out)

    def condition_views(
        self,
        observed_views: Mapping[str, torch.Tensor],
        target_views: Optional[Sequence[str]] = None,
    ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, Dict[str, slice]]:
        """Condition on named observed views and return per-target posterior means."""
        obs_names = list(observed_views.keys())
        if target_views is None:
            target_names = [k for k in self.view_slices if k not in observed_views]
        else:
            target_names = list(target_views)
        if not target_names:
            raise ValueError("No target views specified or remaining.")

        obs_idx = self._indices_for_views(obs_names)
        unobs_idx = self._indices_for_views(target_names)

        ref_t = next(iter(observed_views.values()))
        unbatched = ref_t.ndim == 1
        obs_tensors = []
        for name in obs_names:
            t = observed_views[name]
            if unbatched and t.ndim == 1:
                t = t.unsqueeze(0)
            elif t.ndim == 1:
                t = t.unsqueeze(-1)
            obs_tensors.append(t)
        z_obs = torch.cat(obs_tensors, dim=-1)

        mu_cond, cov_cond = self.condition(z_obs, obs_idx, unobs_idx)
        out_means: Dict[str, torch.Tensor] = {}
        target_slices: Dict[str, slice] = {}
        offset = 0
        for name in target_names:
            d_v = self.view_slices[name].stop - self.view_slices[name].start
            sl = slice(offset, offset + d_v)
            target_slices[name] = sl
            chunk = mu_cond[:, sl]
            out_means[name] = chunk.squeeze(0) if unbatched else chunk
            offset += d_v
        return out_means, cov_cond, target_slices

    def sample_conditional(
        self,
        z_obs: torch.Tensor,
        observed_idx: Sequence[int],
        unobserved_idx: Sequence[int],
        num_samples: int = 32,
        temperature: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw posterior samples from ``p(z_U | z_O)``.

        Returns ``(samples, mu_cond, cov_cond)`` where ``samples`` has shape
        ``(B, num_samples, |U|)`` (or ``(num_samples, |U|)`` if ``z_obs`` is 1D).
        """
        unbatched = z_obs.ndim == 1
        mu_cond, cov_cond = self.condition(z_obs, observed_idx, unobserved_idx)
        L_cond = _cholesky_with_jitter(cov_cond.to(torch.float64)).to(
            dtype=mu_cond.dtype, device=mu_cond.device
        )
        u_dim = cov_cond.shape[0]
        if unbatched:
            eps = torch.randn((num_samples, u_dim), dtype=mu_cond.dtype, device=mu_cond.device, generator=generator)
            samples = mu_cond.unsqueeze(0) + float(temperature) * (eps @ L_cond.T)
        else:
            B = mu_cond.shape[0]
            eps = torch.randn((B, num_samples, u_dim), dtype=mu_cond.dtype, device=mu_cond.device, generator=generator)
            samples = mu_cond.unsqueeze(1) + float(temperature) * torch.einsum("bsj,ij->bsi", eps, L_cond)
        return samples, mu_cond, cov_cond

    def to_dict(self) -> Dict[str, object]:
        return {
            "mean": self.mean.detach().cpu().numpy(),
            "cov": self.cov.detach().cpu().numpy(),
            "view_slices": {k: (v.start, v.stop) for k, v in self.view_slices.items()},
            "shrinkage": self.shrinkage,
            "estimator": self.estimator,
        }

    @classmethod
    def from_dict(cls, blob: Mapping[str, object]) -> "ExactConditionalGaussian":
        raw_slices = blob.get("view_slices", {})
        view_slices = {k: slice(int(v[0]), int(v[1])) for k, v in raw_slices.items()}
        return cls(
            mean=torch.as_tensor(blob["mean"], dtype=torch.float64),
            cov=torch.as_tensor(blob["cov"], dtype=torch.float64),
            view_slices=view_slices,
            shrinkage=float(blob.get("shrinkage", 0.0)),
            estimator=str(blob.get("estimator", "oas")),
        )


# ---------------------------------------------------------------------------
# 2. Exact discrete Riemannian pullback geodesics on M = g(R^d)
# ---------------------------------------------------------------------------

def optimize_pullback_geodesic(
    decoder: Callable[[torch.Tensor], torch.Tensor],
    u0: torch.Tensor,
    u1: torch.Tensor,
    num_steps: int = 16,
    num_iters: int = 120,
    lr: float = 5e-2,
    flow: Optional[nn.Module] = None,
    R: Optional[torch.Tensor] = None,
    density_weight: float = 0.0,
    decode_batch_size: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """Compute a discrete pullback geodesic connecting ``u0`` and ``u1`` on ``M = g(R^d)``.

    Minimizes the discrete ambient Riemannian curve energy over ``num_steps - 1``
    interior bottleneck nodes ``u_1, ..., u_{K-1}``:

        E[gamma] = K * sum_{k=0}^{K-1} ||g(u_{k+1}) - g(u_k)||_2^2
                   + density_weight * mean_{k=1}^{K-1} (-log p_Z(h(R u_k)) - log|det G_h(R u_k)|).

    Using discrete ambient chord energy requires only standard first-order
    autograd through ``decoder`` (no second-order JVP backprop), works on CPU,
    MPS, and CUDA, and scales as ``O(K)`` independent of ``d``.

    Args:
      decoder: Frozen smooth decoder ``g : (B, d) -> (B, ...)``.
      u0: Start bottleneck point of shape ``(d,)`` or ``(1, d)``.
      u1: End bottleneck point of shape ``(d,)`` or ``(1, d)``.
      num_steps: Number of curve segments ``K >= 2``.
      num_iters: Adam optimization steps for the interior nodes.
      lr: Learning rate for interior node optimization.
      flow: Optional bijective flow ``h`` used when ``density_weight > 0``.
      R: Optional orthogonal rotation buffer ``(d, d)`` mapping ``u -> u_rot = u @ R.T``.
      density_weight: Optional weight ``beta >= 0`` on negative latent density along the path.
      decode_batch_size: Optional chunk size when decoding path nodes (for large 3D volumes).

    Returns:
      Dictionary with:
        - ``u_path``: ``(K + 1, d)`` optimized bottleneck geodesic
        - ``u_lerp``: ``(K + 1, d)`` linear baseline path
        - ``lerp_length``: scalar ambient length of linear path
        - ``geodesic_length``: scalar ambient length of optimized geodesic
        - ``lerp_energy``: scalar discrete curve energy of linear path
        - ``geodesic_energy``: scalar discrete curve energy of optimized geodesic
        - ``energy_history``: ``(num_iters,)`` energy trace
    """
    if num_steps < 2:
        raise ValueError(f"num_steps must be >= 2, got {num_steps}.")
    u_start = u0.detach().reshape(-1)
    u_end = u1.detach().reshape(-1)
    if u_start.shape != u_end.shape:
        raise ValueError(f"u0 shape {tuple(u_start.shape)} != u1 shape {tuple(u_end.shape)}.")
    if density_weight > 0.0 and flow is None:
        raise ValueError("flow must be provided when density_weight > 0.")

    device, dtype = u_start.device, u_start.dtype
    ts = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype).unsqueeze(-1)
    u_lerp = (1.0 - ts) * u_start.unsqueeze(0) + ts * u_end.unsqueeze(0)  # (K+1, d)

    def _decode_nodes_nograd(u_nodes: torch.Tensor) -> torch.Tensor:
        bs = u_nodes.shape[0] if (decode_batch_size is None or decode_batch_size >= u_nodes.shape[0]) else int(decode_batch_size)
        flat_chunks = [
            decoder(u_nodes[i0:i0 + bs]).reshape(min(bs, u_nodes.shape[0] - i0), -1)
            for i0 in range(0, u_nodes.shape[0], bs)
        ]
        return torch.cat(flat_chunks, dim=0)

    def _curve_stats_from_x(x_nodes: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        diffs = x_nodes[1:] - x_nodes[:-1]
        seg_sq = (diffs * diffs).sum(dim=-1)
        energy = float(num_steps) * seg_sq.sum()
        length = torch.sqrt(seg_sq.clamp_min(1e-18)).sum()
        return energy, length

    with torch.no_grad():
        x_lerp = _decode_nodes_nograd(u_lerp)
        lerp_energy, lerp_length = _curve_stats_from_x(x_lerp)
        x_start = x_lerp[:1]
        x_end = x_lerp[-1:]

    interior = nn.Parameter(u_lerp[1:-1].clone())
    opt = torch.optim.Adam([interior], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, num_iters), eta_min=lr * 0.05)
    R_dev = R.to(device=device, dtype=dtype) if R is not None else None
    n_int = interior.shape[0]
    bs_int = n_int if (decode_batch_size is None or decode_batch_size >= n_int) else max(1, int(decode_batch_size))

    best_energy = float(lerp_energy.item())
    best_u = u_lerp.clone()
    history = []

    for _ in range(num_iters):
        opt.zero_grad()

        # Memory-efficient exact gradient accumulation:
        # E = K * sum_{j=0}^{K-1} ||x_{j+1} - x_j||^2  ==>  dE/dx_i = 2K * (2 x_i - x_{i-1} - x_{i+1})
        # Accumulating VJP chunk-by-chunk over interior nodes keeps only bs_int decoder graphs alive at once.
        with torch.no_grad():
            x_int = _decode_nodes_nograd(interior)
            x_nodes = torch.cat([x_start, x_int, x_end], dim=0)
            energy, _ = _curve_stats_from_x(x_nodes)
            grad_x_int = (2.0 * float(num_steps)) * (2.0 * x_nodes[1:-1] - x_nodes[:-2] - x_nodes[2:])

        cur_e = float(energy.item())
        history.append(cur_e)
        if cur_e < best_energy:
            best_energy = cur_e
            best_u = torch.cat([u_start.unsqueeze(0), interior.detach().clone(), u_end.unsqueeze(0)], dim=0)

        for i0 in range(0, n_int, bs_int):
            i1 = min(i0 + bs_int, n_int)
            x_chunk = decoder(interior[i0:i1]).reshape(i1 - i0, -1)
            x_chunk.backward(grad_x_int[i0:i1])

        if density_weight > 0.0 and flow is not None:
            u_int = interior @ R_dev.T if R_dev is not None else interior
            lp = flow.log_prob(u_int)
            loss_dens = float(density_weight) * (-lp.mean())
            loss_dens.backward()

        opt.step()
        sched.step()

    with torch.no_grad():
        final_u = torch.cat([u_start.unsqueeze(0), interior.detach().clone(), u_end.unsqueeze(0)], dim=0)
        final_e, _ = _curve_stats_from_x(_decode_nodes_nograd(final_u))
        if float(final_e.item()) < best_energy:
            best_u = final_u
        geo_energy, geo_length = _curve_stats_from_x(_decode_nodes_nograd(best_u))

    return {
        "u_path": best_u,
        "u_lerp": u_lerp,
        "lerp_length": lerp_length.detach(),
        "geodesic_length": geo_length.detach(),
        "lerp_energy": lerp_energy.detach(),
        "geodesic_energy": geo_energy.detach(),
        "energy_history": torch.tensor(history, dtype=torch.float32),
    }


# ---------------------------------------------------------------------------
# 3. Manifold Fréchet mean templates on (M, M(u))
# ---------------------------------------------------------------------------

def riemannian_frechet_mean(
    decoder: Callable[[torch.Tensor], torch.Tensor],
    u_samples: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    mode: str = "ambient",
    num_iters: int = 80,
    lr: float = 5e-2,
    num_geodesic_steps: int = 4,
    decode_batch_size: int = 32,
) -> Dict[str, torch.Tensor]:
    """Compute a manifold Fréchet mean template on ``M = g(R^d)``.

    Supports two modes:
      - ``mode="ambient"``: exact extrinsic Fréchet mean constrained to ``M``,
        ``u* = argmin_u sum_i w_i ||g(u) - g(u_i)||_2^2`` (equivalently
        ``argmin_u ||g(u) - x_bar||_2^2`` where ``x_bar = sum_i w_i g(u_i)``).
        Requires only ONE forward/backward pass of ``decoder(u)`` per iteration,
        making it fast even for high-resolution 3D volumes!
      - ``mode="geodesic"``: intrinsic discrete Riemannian Fréchet mean
        ``u* = argmin_u sum_i w_i min_{gamma_i} E[gamma_i : u -> u_i]`` jointly
        optimizing ``u`` and ``K``-segment curves to every sample.

    Returns:
      Dictionary with ``u_frechet``, ``x_frechet``, ``u_euclidean_mean``,
      ``objective_history``, and ``mode``.
    """
    if u_samples.ndim != 2 or u_samples.shape[0] < 1:
        raise ValueError(f"Expected u_samples of shape (N, d), got {tuple(u_samples.shape)}.")
    N, d = u_samples.shape
    device, dtype = u_samples.device, u_samples.dtype

    if weights is None:
        w = torch.full((N,), 1.0 / N, device=device, dtype=dtype)
    else:
        w = torch.as_tensor(weights, device=device, dtype=dtype).reshape(-1)
        if w.shape[0] != N:
            raise ValueError(f"weights length {w.shape[0]} != N ({N}).")
        w = w / w.sum().clamp_min(1e-12)

    u_euc = (w.unsqueeze(-1) * u_samples).sum(dim=0)  # (d,)
    mode_l = mode.lower()
    history = []

    if mode_l == "ambient":
        # By bias-variance decomposition, argmin_u sum_i w_i ||g(u) - g(u_i)||^2
        # == argmin_u ||g(u) - sum_i w_i g(u_i)||^2!
        with torch.no_grad():
            x_bar = None
            for i0 in range(0, N, decode_batch_size):
                xb = decoder(u_samples[i0:i0 + decode_batch_size])
                wb = w[i0:i0 + decode_batch_size].view(-1, *([1] * (xb.ndim - 1)))
                part = (wb * xb).sum(dim=0)
                x_bar = part if x_bar is None else (x_bar + part)
            assert x_bar is not None

        u_param = nn.Parameter(u_euc.clone())
        opt = torch.optim.Adam([u_param], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, num_iters), eta_min=lr * 0.05)
        best_loss = float("inf")
        best_u = u_euc.clone()
        for _ in range(num_iters):
            opt.zero_grad()
            x_cur = decoder(u_param.unsqueeze(0)).squeeze(0)
            loss = ((x_cur - x_bar) ** 2).mean()
            loss.backward()
            opt.step()
            sched.step()
            lv = float(loss.detach().item())
            history.append(lv)
            if lv < best_loss:
                best_loss = lv
                best_u = u_param.detach().clone()

    elif mode_l == "geodesic":
        K = int(num_geodesic_steps)
        if K < 2:
            raise ValueError(f"num_geodesic_steps must be >= 2, got {K}.")
        u_param = nn.Parameter(u_euc.clone())
        # Interior nodes for all N geodesics: (N, K - 1, d)
        ts = torch.linspace(0.0, 1.0, K + 1, device=device, dtype=dtype)[1:-1]  # (K-1,)
        init_int = (1.0 - ts.view(1, K - 1, 1)) * u_euc.view(1, 1, d) + ts.view(1, K - 1, 1) * u_samples.unsqueeze(1)
        inter = nn.Parameter(init_int.clone())
        opt = torch.optim.Adam([u_param, inter], lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, num_iters), eta_min=lr * 0.05)

        with torch.no_grad():
            x_targets = torch.cat(
                [
                    decoder(u_samples[i0:i0 + decode_batch_size]).reshape(
                        min(decode_batch_size, N - i0), -1
                    )
                    for i0 in range(0, N, decode_batch_size)
                ],
                dim=0,
            )  # (N, D)

        best_loss = float("inf")
        best_u = u_euc.clone()
        for _ in range(num_iters):
            opt.zero_grad()
            x_center = decoder(u_param.unsqueeze(0)).reshape(1, -1).expand(N, -1)  # (N, D)
            # Decode all interior nodes in chunks
            inter_flat = inter.reshape(N * (K - 1), d)
            x_inter_chunks = [
                decoder(inter_flat[i0:i0 + decode_batch_size]).reshape(
                    min(decode_batch_size, inter_flat.shape[0] - i0), -1
                )
                for i0 in range(0, inter_flat.shape[0], decode_batch_size)
            ]
            x_inter = torch.cat(x_inter_chunks, dim=0).view(N, K - 1, -1)
            x_all = torch.cat([x_center.unsqueeze(1), x_inter, x_targets.unsqueeze(1)], dim=1)  # (N, K+1, D)
            diffs = x_all[:, 1:, :] - x_all[:, :-1, :]
            energies = float(K) * (diffs * diffs).sum(dim=(1, 2))  # (N,)
            loss = (w * energies).sum()
            loss.backward()
            opt.step()
            sched.step()
            lv = float(loss.detach().item())
            history.append(lv)
            if lv < best_loss:
                best_loss = lv
                best_u = u_param.detach().clone()
    else:
        raise ValueError(f"mode must be 'ambient' or 'geodesic', got {mode!r}.")

    with torch.no_grad():
        x_frechet = decoder(best_u.unsqueeze(0)).squeeze(0)

    return {
        "u_frechet": best_u,
        "x_frechet": x_frechet,
        "u_euclidean_mean": u_euc.detach(),
        "objective_history": torch.tensor(history, dtype=torch.float32),
        "mode": mode_l,
    }


# ---------------------------------------------------------------------------
# 4. Principal contour ordering, traversals, and Jacobian sensitivity maps
# ---------------------------------------------------------------------------

@torch.no_grad()
def contour_order_and_stretches(
    flow: nn.Module,
    u_rot: torch.Tensor,
    A_rot: Optional[torch.Tensor] = None,
    A_inv_rot: Optional[torch.Tensor] = None,
    logdet_M: Optional[torch.Tensor] = None,
) -> Dict[str, np.ndarray]:
    """Order iPCF latent coordinates descending by mean ambient contour stretch."""
    diag = rpcf.riemannian_pcf_diagnostics(flow, u_rot, A_rot, A_inv_rot, logdet_M)
    stretches = np.asarray(diag["stretches"], dtype=np.float64)  # (N, d)
    mean_stretches = stretches.mean(axis=0)
    order = np.argsort(-mean_stretches)
    return {
        "order": order,
        "mean_stretches": mean_stretches,
        "stretches": stretches,
        "z": np.asarray(diag["z"], dtype=np.float64),
        "log_pM": np.asarray(diag["log_pM"], dtype=np.float64),
        "I_P_per_dim": float(diag["I_P_per_dim"]),
        "fig6a_diag": float(diag["fig6a_diag"]),
        "fig6a_top5": float(diag["fig6a_top5"]),
    }


@torch.no_grad()
def contour_traversal(
    decoder: Callable[[torch.Tensor], torch.Tensor],
    flow: nn.Module,
    z_anchor: torch.Tensor,
    dim_indices: Sequence[int],
    values: Sequence[float] = (-2.0, -1.0, 0.0, 1.0, 2.0),
    R: Optional[torch.Tensor] = None,
    decode_batch_size: Optional[int] = None,
) -> Dict[int, torch.Tensor]:
    """Decode 1-D morphometric traversals along selected principal contours.

    Args:
      decoder: Frozen smooth decoder ``g : (B, d) -> (B, ...)``.
      flow: Trained bijective spline flow ``h``.
      z_anchor: Anchor latent vector of shape ``(d,)`` (e.g., ``zeros`` or cohort mean).
      dim_indices: Latent coordinate indices to traverse.
      values: Offsets added to ``z_anchor[k]``.
      R: Optional orthogonal rotation buffer ``(d, d)``.
      decode_batch_size: Optional chunk size for decoding large 3D volumes.

    Returns:
      Dict mapping each ``k in dim_indices`` to a decoded tensor of shape
      ``(len(values), *ambient_shape)``.
    """
    z0 = z_anchor.detach().reshape(-1)
    vals = [float(v) for v in values]
    out: Dict[int, torch.Tensor] = {}
    for k in dim_indices:
        k_int = int(k)
        zs = z0.unsqueeze(0).repeat(len(vals), 1)
        zs[:, k_int] = z0[k_int] + torch.tensor(vals, device=z0.device, dtype=z0.dtype)
        if decode_batch_size is None or decode_batch_size >= len(vals):
            decoded = _decode_from_z(decoder, flow, zs, R=R)
        else:
            decoded = torch.cat(
                [
                    _decode_from_z(decoder, flow, zs[i0:i0 + decode_batch_size], R=R)
                    for i0 in range(0, len(vals), decode_batch_size)
                ],
                dim=0,
            )
        out[k_int] = decoded
    return out


@torch.no_grad()
def contour_sensitivity_maps(
    decoder: Callable[[torch.Tensor], torch.Tensor],
    flow: nn.Module,
    z_anchor: torch.Tensor,
    dim_indices: Optional[Sequence[int]] = None,
    R: Optional[torch.Tensor] = None,
    fd_eps: float = 1e-3,
    force_fd: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ambient Jacobian sensitivity maps ``j_k = dF(z)/dz_k``.

    Shows voxel-by-voxel (or pixel-by-pixel) how moving along each principal
    contour ``k`` deforms the decoded anatomy at ``z_anchor``.

    Returns:
      ``(maps, norms)`` where ``maps`` has shape ``(len(dim_indices), *ambient_shape)``
      and ``norms`` has shape ``(len(dim_indices),)`` giving exact local stretches
      ``||dF/dz_k||_2``.
    """
    z0 = z_anchor.detach().reshape(1, -1)
    d = z0.shape[1]
    dims = list(range(d)) if dim_indices is None else [int(k) for k in dim_indices]

    def _F(z_in: torch.Tensor) -> torch.Tensor:
        return _decode_from_z(decoder, flow, z_in, R=R)

    use_jvp = not force_fd
    if use_jvp:
        try:
            t0 = torch.zeros_like(z0)
            t0[0, dims[0]] = 1.0
            _, j0 = func_jvp(_F, (z0,), (t0,))
            if not torch.isfinite(j0).all():
                use_jvp = False
        except Exception:
            use_jvp = False

    maps = []
    norms = []
    for k in dims:
        ek = torch.zeros_like(z0)
        ek[0, k] = 1.0
        if use_jvp:
            _, jk = func_jvp(_F, (z0,), (ek,))
        else:
            jk = (_F(z0 + fd_eps * ek) - _F(z0 - fd_eps * ek)) / (2.0 * fd_eps)
        jk_s = jk.squeeze(0)
        maps.append(jk_s)
        norms.append(torch.linalg.norm(jk_s.reshape(-1).float()))
    return torch.stack(maps, dim=0), torch.stack(norms, dim=0)


# ---------------------------------------------------------------------------
# 5. Pairwise distances and off-manifold residual biomarker
# ---------------------------------------------------------------------------

@torch.no_grad()
def ipcf_pairwise_distances(
    z1: torch.Tensor,
    z2: torch.Tensor,
    metric: str = "stretch",
    stretches: Optional[torch.Tensor] = None,
    cov: Optional[torch.Tensor] = None,
    u1: Optional[torch.Tensor] = None,
    u2: Optional[torch.Tensor] = None,
    decoder: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    num_substeps: int = 8,
    return_per_dim: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Compute anatomical distances between paired iPCF points ``z1`` and ``z2``.

    Args:
      z1, z2: Paired latent vectors of shape ``(B, d)`` or ``(d,)``.
      metric: One of ``"euclidean"``, ``"stretch"``, ``"mahalanobis"``, or
        ``"pullback_lerp"``.
      stretches: Ambient stretches of shape ``(d,)`` or ``(B, d)`` for ``"stretch"``.
      cov: Full covariance matrix ``(d, d)`` for ``"mahalanobis"``.
      u1, u2, decoder: Bottleneck endpoints and smooth decoder for ``"pullback_lerp"``.
      num_substeps: Number of segments for ``"pullback_lerp"``.
      return_per_dim: For ``"euclidean"`` and ``"stretch"``, also return per-contour
        absolute contributions ``(B, d)`` whose squared sum equals ``dist^2``.
    """
    unbatched = z1.ndim == 1
    a = z1.unsqueeze(0) if unbatched else z1
    b = z2.unsqueeze(0) if unbatched else z2
    if a.shape != b.shape:
        raise ValueError(f"z1 shape {tuple(a.shape)} != z2 shape {tuple(b.shape)}.")

    dz = a - b
    m = metric.lower()
    if m == "euclidean":
        per_dim = dz.abs()
        dist = torch.linalg.norm(dz, dim=-1)
    elif m == "stretch":
        if stretches is None:
            raise ValueError("stretches is required for metric='stretch'.")
        s = stretches.to(device=a.device, dtype=a.dtype)
        if s.ndim == 1:
            s = s.unsqueeze(0)
        weighted = s * dz
        per_dim = weighted.abs()
        dist = torch.linalg.norm(weighted, dim=-1)
    elif m == "mahalanobis":
        if cov is None:
            raise ValueError("cov is required for metric='mahalanobis'.")
        L = _cholesky_with_jitter(cov.to(dtype=torch.float64, device=a.device))
        sol = torch.linalg.solve_triangular(L, dz.to(torch.float64).T, upper=False)
        dist = torch.linalg.norm(sol, dim=0).to(dtype=a.dtype)
        per_dim = sol.T.abs().to(dtype=a.dtype)
    elif m == "pullback_lerp":
        if u1 is None or u2 is None or decoder is None:
            raise ValueError("u1, u2, and decoder are required for metric='pullback_lerp'.")
        ua = u1.unsqueeze(0) if u1.ndim == 1 else u1
        ub = u2.unsqueeze(0) if u2.ndim == 1 else u2
        B = ua.shape[0]
        ts = torch.linspace(0.0, 1.0, num_substeps + 1, device=ua.device, dtype=ua.dtype)
        prev = decoder(ua).reshape(B, -1).float()
        dist = torch.zeros(B, device=ua.device, dtype=torch.float32)
        for t_val in ts[1:]:
            u_t = (1.0 - t_val) * ua + t_val * ub
            cur = decoder(u_t).reshape(B, -1).float()
            dist = dist + torch.linalg.norm(cur - prev, dim=-1)
            prev = cur
        dist = dist.to(dtype=a.dtype)
        per_dim = None
    else:
        raise ValueError(
            f"Unknown metric {metric!r}; expected 'euclidean', 'stretch', 'mahalanobis', or 'pullback_lerp'."
        )

    if unbatched:
        dist = dist.squeeze(0)
        if per_dim is not None:
            per_dim = per_dim.squeeze(0)
    if return_per_dim:
        if per_dim is None:
            raise ValueError("return_per_dim=True is not supported for metric='pullback_lerp'.")
        return dist, per_dim
    return dist


@torch.no_grad()
def off_manifold_residual(
    x: torch.Tensor,
    x_recon: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Quantify orthogonal off-manifold residual ``r_perp(x) = ||x - g(e(x))||_2``.

    Separates out-of-distribution anomalies or focal pathology not captured by
    the ``d``-dimensional manifold from on-manifold anatomical variation.
    """
    if x.shape != x_recon.shape:
        raise ValueError(f"x shape {tuple(x.shape)} != x_recon shape {tuple(x_recon.shape)}.")
    diff = (x - x_recon).float()
    if mask is not None:
        m = mask.to(device=x.device, dtype=torch.float32)
        diff = diff * m
        x_eval = x.float() * m
        counts = m.reshape(x.shape[0], -1).sum(dim=-1).clamp_min(1.0)
    else:
        x_eval = x.float()
        counts = torch.full((x.shape[0],), float(x[0].numel()), device=x.device, dtype=torch.float32)

    diff_flat = diff.reshape(x.shape[0], -1)
    x_flat = x_eval.reshape(x.shape[0], -1)
    l2 = torch.linalg.norm(diff_flat, dim=-1)
    x_norm = torch.linalg.norm(x_flat, dim=-1).clamp_min(eps)
    rel_l2 = l2 / x_norm
    rmse = torch.sqrt((diff_flat * diff_flat).sum(dim=-1) / counts)
    return {
        "l2": l2,
        "rel_l2": rel_l2,
        "rmse": rmse,
        "abs_map": diff.abs(),
    }
