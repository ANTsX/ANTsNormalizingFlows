"""Regularization and diagnostics for Deep Diffeomorphic Normalizing Flows.

Provides decoupled geometric regularizers from Salman et al. (2018),
"Deep Diffeomorphic Normalizing Flows" (Section 3.3), extended with H1
Jacobian-Frobenius smoothness regularization (equivalent to the first-order
Laplacian operator via integration by parts without requiring 3rd-order AD):

  - ``geodesic_energy``: ``integral_0^1 (||v||_2^2 + beta ||J_v||_F^2) dt``
  - ``inverse_consistency_penalty``: ``||z - phi^{-1}(phi(z))||_2`` (or squared)
  - ``diffeomorphic_diagnostics``: summary metrics for round-trip invertibility
    and velocity energy
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..flows.base import Composite, stable_fp_dtype
from ..flows.diffeomorphic import DiffeomorphicFlow


def _call_layer_step(
    layer: nn.Module,
    z: torch.Tensor,
    reverse: bool,
    context: Optional[torch.Tensor],
) -> torch.Tensor:
    if reverse:
        out = layer.inverse(z) if context is None else layer.inverse(z, context=context)
    else:
        out = layer(z) if context is None else layer(z, context=context)
    return out[0] if isinstance(out, tuple) else out


def _walk_layers_for_energy(
    module: nn.Module,
    z: torch.Tensor,
    direction: str,
    context: Optional[torch.Tensor],
    jacobian_weight: float,
    num_probes: Optional[int],
    accum_dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Recursively traverse flow containers, accumulating energy on DiffeomorphicFlow blocks."""
    batch_shape = () if z.ndim == 1 else (z.shape[0],)
    total_energy = torch.zeros(batch_shape, dtype=accum_dtype, device=z.device)
    n_blocks = 0

    if isinstance(module, DiffeomorphicFlow):
        z_out, e = module.trajectory_energy(
            z,
            context=context,
            reverse=(direction == "inverse"),
            jacobian_weight=jacobian_weight,
            num_probes=num_probes,
        )
        return z_out, e.to(accum_dtype), 1

    # Composite / NonStationaryDiffeomorphicFlow: forward uses _flows, inverse uses reversed(_flows)
    if isinstance(module, Composite):
        layers = list(reversed(module._flows)) if direction == "inverse" else list(module._flows)
        state = z
        for layer in layers:
            state, e, c = _walk_layers_for_energy(
                layer, state, direction, context, jacobian_weight, num_probes, accum_dtype
            )
            total_energy = total_energy + e
            n_blocks += c
        return state, total_energy, n_blocks

    # NormalizingFlow / ConditionalNormalizingFlow: forward uses flows, inverse uses reversed(flows)
    if hasattr(module, "flows") and isinstance(module.flows, nn.ModuleList):
        layers = list(reversed(module.flows)) if direction == "inverse" else list(module.flows)
        state = z
        for layer in layers:
            state, e, c = _walk_layers_for_energy(
                layer, state, direction, context, jacobian_weight, num_probes, accum_dtype
            )
            total_energy = total_energy + e
            n_blocks += c
        return state, total_energy, n_blocks

    # BijectiveDiffeomorphicFlow / BijectiveSplineFlow convention:
    # inverse_and_log_det iterates self.layers forward; forward_and_log_det iterates reversed(self.layers)
    if hasattr(module, "layers") and isinstance(module.layers, nn.ModuleList):
        layers = list(module.layers) if direction == "inverse" else list(reversed(module.layers))
        state = z
        for layer in layers:
            state, e, c = _walk_layers_for_energy(
                layer, state, direction, context, jacobian_weight, num_probes, accum_dtype
            )
            total_energy = total_energy + e
            n_blocks += c
        return state, total_energy, n_blocks

    # Non-diffeomorphic leaf flow layer (e.g. ActNorm, _ActNorm1d, LULinear): propagate state only
    state = _call_layer_step(module, z, reverse=(direction == "inverse"), context=context)
    return state, total_energy, 0


def geodesic_energy(
    model: nn.Module,
    z: torch.Tensor,
    context: Optional[torch.Tensor] = None,
    direction: str = "inverse",
    jacobian_weight: float = 0.0,
    num_probes: Optional[int] = None,
) -> torch.Tensor:
    """Geodesic kinetic energy (L2 / H1) regularizer across all diffeomorphic blocks.

    Sums ``integral_0^1 (||v(t, phi(t, z))||_2^2 + jacobian_weight * ||J_v||_F^2) dt``
    over every :class:`~antsnormflows.flows.DiffeomorphicFlow` contained in
    ``model`` (supports ``DiffeomorphicFlow``, ``NonStationaryDiffeomorphicFlow``,
    ``NormalizingFlow``, ``ConditionalNormalizingFlow``, and
    ``BijectiveDiffeomorphicFlow``).

    Setting ``jacobian_weight > 0`` adds an H1 Sobolev smoothness term that is
    mathematically equivalent (via integration by parts) to the first-order
    Laplacian penalty ``<v, -Delta_z v>`` in Appendix E of Salman et al. (2018),
    while requiring only first-order Jacobians instead of Hessian-vector products.

    Args:
      model: Flow layer or full flow model containing at least one
        :class:`DiffeomorphicFlow`.
      z: Input batch (data ``x`` when ``direction="inverse"``; latent ``z0``
        when ``direction="forward"``).
      context: Optional conditioning tensor.
      direction: Traversal direction: ``"inverse"`` (default, matches likelihood
        training ``x -> z``) or ``"forward"`` (matches sampling / VI ``z -> x``).
      jacobian_weight: Non-negative weight ``beta`` on ``||J_v||_F^2``
        (default ``0.0`` for pure L2 velocity energy).
      num_probes: Optional override for Hutchinson probe count when ``d > exact_max_dim``.

    Returns:
      Per-sample geodesic energy tensor of shape ``(B,)`` (or ``()`` for 1-D input).
    """
    if direction not in ("inverse", "forward"):
        raise ValueError(
            f"geodesic_energy: direction must be 'inverse' or 'forward', got {direction!r}."
        )
    if jacobian_weight < 0.0:
        raise ValueError(
            f"geodesic_energy: jacobian_weight must be >= 0, got {jacobian_weight}."
        )

    accum_dtype = stable_fp_dtype(z)
    _, total_energy, n_blocks = _walk_layers_for_energy(
        model,
        z,
        direction=direction,
        context=context,
        jacobian_weight=jacobian_weight,
        num_probes=num_probes,
        accum_dtype=accum_dtype,
    )
    if n_blocks == 0:
        raise ValueError(
            "geodesic_energy: no DiffeomorphicFlow blocks found in the provided model."
        )
    return total_energy.to(z.dtype)


def _apply_encode(
    model: nn.Module, x: torch.Tensor, context: Optional[torch.Tensor]
) -> torch.Tensor:
    if hasattr(model, "inverse_only"):
        return model.inverse_only(x) if context is None else model.inverse_only(x, context=context)
    if hasattr(model, "flows") and isinstance(model.flows, nn.ModuleList):
        state = x
        for flow in reversed(model.flows):
            if hasattr(flow, "inverse_only"):
                state = flow.inverse_only(state) if context is None else flow.inverse_only(state, context=context)
            else:
                out = flow.inverse(state) if context is None else flow.inverse(state, context=context)
                state = out[0] if isinstance(out, tuple) else out
        return state
    if hasattr(model, "inverse_and_log_det"):
        out = (
            model.inverse_and_log_det(x)
            if context is None
            else model.inverse_and_log_det(x, context=context)
        )
        return out[0]
    out = model.inverse(x) if context is None else model.inverse(x, context=context)
    return out[0] if isinstance(out, tuple) else out


def _apply_decode(
    model: nn.Module, z: torch.Tensor, context: Optional[torch.Tensor]
) -> torch.Tensor:
    if hasattr(model, "forward_only"):
        return model.forward_only(z) if context is None else model.forward_only(z, context=context)
    if hasattr(model, "flows") and isinstance(model.flows, nn.ModuleList):
        state = z
        for flow in model.flows:
            if hasattr(flow, "forward_only"):
                state = flow.forward_only(state) if context is None else flow.forward_only(state, context=context)
            else:
                out = flow(state) if context is None else flow(state, context=context)
                state = out[0] if isinstance(out, tuple) else out
        return state
    if hasattr(model, "forward_and_log_det"):
        out = (
            model.forward_and_log_det(z)
            if context is None
            else model.forward_and_log_det(z, context=context)
        )
        return out[0]
    out = model(z) if context is None else model(z, context=context)
    return out[0] if isinstance(out, tuple) else out


def inverse_consistency_penalty(
    model: nn.Module,
    z: torch.Tensor,
    context: Optional[torch.Tensor] = None,
    direction: str = "inverse_forward",
    squared: bool = False,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Inverse consistency regularizer (Eq. 11 of Salman et al., 2018).

    Measures round-trip reconstruction error through the flow and its inverse:
      - ``direction="inverse_forward"`` (default, for data ``x``):
        ``||x - phi(phi^{-1}(x))||_2``
      - ``direction="forward_inverse"`` (for latent ``z0``):
        ``||z0 - phi^{-1}(phi(z0))||_2``

    Works for ``DiffeomorphicFlow``, ``NonStationaryDiffeomorphicFlow``,
    ``NormalizingFlow``, ``ConditionalNormalizingFlow``, and
    ``BijectiveDiffeomorphicFlow``.

    Args:
      model: Invertible flow layer or model.
      z: Input tensor of shape ``(B, *feat)`` or ``(d,)``.
      context: Optional conditioning tensor.
      direction: ``"inverse_forward"`` or ``"forward_inverse"``.
      squared: If True, return squared L2 norm ``||diff||_2^2`` (smooth at 0).
      eps: Small epsilon inside ``sqrt`` when ``squared=False`` for safe gradients.

    Returns:
      Per-sample inverse consistency error of shape ``(B,)`` (or ``()`` for 1-D input).
    """
    if direction == "inverse_forward":
        lat = _apply_encode(model, z, context)
        rec = _apply_decode(model, lat, context)
    elif direction == "forward_inverse":
        gen = _apply_decode(model, z, context)
        rec = _apply_encode(model, gen, context)
    else:
        raise ValueError(
            "inverse_consistency_penalty: direction must be 'inverse_forward' "
            f"or 'forward_inverse', got {direction!r}."
        )

    diff = z - rec
    sum_dims = tuple(range(z.ndim)) if z.ndim == 1 else tuple(range(1, z.ndim))
    sq_norm = (diff * diff).sum(dim=sum_dims)
    if squared:
        return sq_norm
    return torch.sqrt(sq_norm + eps)


@torch.no_grad()
def diffeomorphic_diagnostics(
    model: nn.Module,
    x: torch.Tensor,
    context: Optional[torch.Tensor] = None,
    jacobian_weight: float = 0.0,
) -> Dict[str, float]:
    """Compute summary invertibility and energy diagnostics on a batch ``x``.

    Returns:
      Dictionary with:
        - ``round_trip_l2_mean``: mean ``||x - phi(phi^{-1}(x))||_2``
        - ``round_trip_l2_max``: max ``||x - phi(phi^{-1}(x))||_2``
        - ``geodesic_energy_mean``: mean L2 (or H1) geodesic energy
        - ``geodesic_energy_max``: max L2 (or H1) geodesic energy
    """
    ic = inverse_consistency_penalty(
        model, x, context=context, direction="inverse_forward", squared=False, eps=0.0
    )
    geo = geodesic_energy(
        model, x, context=context, direction="inverse", jacobian_weight=jacobian_weight
    )
    return {
        "round_trip_l2_mean": float(ic.mean().item()),
        "round_trip_l2_max": float(ic.max().item()),
        "geodesic_energy_mean": float(geo.mean().item()),
        "geodesic_energy_max": float(geo.max().item()),
    }
