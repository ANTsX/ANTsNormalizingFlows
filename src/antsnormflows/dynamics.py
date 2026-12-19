"""Latent predictive dynamics, JEPA objectives, and Riemannian trajectory readouts.

Provides domain-agnostic building blocks for Invertible Riemannian World Models:

  1. ``LatentTransitionFlow``: A conditional normalizing flow built on
     ``ConditionalNormalizingFlow`` and ``ConditionalDiagGaussian`` modeling
     conditioned latent transitions

         p_psi(z_{t+dt} | z_{t-k:t}, dt, a_t)

     with optional residual (delta) parameterization, causal temporal history
     encoders (last-state, MLP window, GRU, causal dilated TCN), parallel
     teacher-forced sequence likelihoods, and multi-step (optionally
     trait-locked) counterfactual rollouts.

  2. JEPA-style latent predictive losses and EMA target encoder helpers
     (``jepa_predictive_loss``, ``combined_world_model_loss``,
     ``create_ema_copy``, ``update_ema``).

  3. Exact Riemannian manifold predictive density, predictive normative
     surprise, and trajectory biomarkers (``predictive_manifold_log_prob``,
     ``predictive_surprise``, ``stretch_weighted_path_length``,
     ``pullback_path_length``, ``trajectory_straightness``).
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jvp as func_jvp

from .core import ConditionalNormalizingFlow
from .distributions.base import ConditionalDiagGaussian
from .flows.mixing import LULinearPermute, Permute
from .flows.neural_spline.wrapper import (
    AutoregressiveRationalQuadraticSpline,
    CoupledRationalQuadraticSpline,
)


# ---------------------------------------------------------------------------
# 1. Causal temporal & conditioning encoders
# ---------------------------------------------------------------------------

class CausalTCNEncoder(nn.Module):
    """Causal dilated 1D temporal convolutional encoder.

    Maps sequences ``(B, T, in_dim)`` to ``(B, T, hidden_dim)`` such that
    output position ``t`` depends strictly on inputs ``0 .. t`` (left-only
    padding, per-sample independent — no BatchNorm).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        dilations: Sequence[int] = (1, 2, 4),
        kernel_size: int = 3,
    ):
        super().__init__()
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}.")
        if len(dilations) < 1:
            raise ValueError("dilations must contain at least one integer.")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.dilations = tuple(int(d) for d in dilations)
        self.kernel_size = int(kernel_size)

        self.in_proj = nn.Conv1d(self.in_dim, self.hidden_dim, kernel_size=1)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    self.hidden_dim,
                    self.hidden_dim,
                    kernel_size=self.kernel_size,
                    dilation=d,
                )
                for d in self.dilations
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``x`` of shape ``(B, T, in_dim)`` -> ``(B, T, hidden_dim)``."""
        if x.ndim != 3:
            raise ValueError(f"CausalTCNEncoder expects (B, T, D), got {tuple(x.shape)}.")
        h = self.in_proj(x.transpose(1, 2))  # (B, H, T)
        for conv, d in zip(self.convs, self.dilations):
            pad_left = d * (self.kernel_size - 1)
            h_pad = F.pad(h, (pad_left, 0))
            h = h + F.silu(conv(h_pad))
        return h.transpose(1, 2)


def _encode_dt_features(dt: torch.Tensor) -> torch.Tensor:
    """Smooth two-channel time-step encoding ``[dt, sign(dt) * log(1 + |dt|)]``."""
    return torch.cat([dt, torch.sign(dt) * torch.log1p(torch.abs(dt))], dim=-1)


def _format_dt_step(
    dt: Optional[Union[float, int, torch.Tensor]],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dt is None:
        raise ValueError("dt must be provided when use_dt=True.")
    if not torch.is_tensor(dt):
        return torch.full((batch_size, 1), float(dt), device=device, dtype=dtype)
    dt_t = dt.to(device=device, dtype=dtype)
    if dt_t.ndim == 0:
        return dt_t.view(1, 1).expand(batch_size, 1)
    if dt_t.ndim == 1:
        if dt_t.shape[0] == 1 and batch_size > 1:
            dt_t = dt_t.expand(batch_size)
        if dt_t.shape[0] != batch_size:
            raise ValueError(f"Expected dt batch size {batch_size}, got {tuple(dt_t.shape)}.")
        return dt_t.unsqueeze(-1)
    if dt_t.ndim == 2 and dt_t.shape[1] == 1:
        if dt_t.shape[0] == 1 and batch_size > 1:
            dt_t = dt_t.expand(batch_size, 1)
        if dt_t.shape[0] != batch_size:
            raise ValueError(f"Expected dt batch size {batch_size}, got {tuple(dt_t.shape)}.")
        return dt_t
    raise ValueError(f"Expected dt of shape (), (B,), or (B, 1), got {tuple(dt_t.shape)}.")


def _format_dt_seq(
    dt_seq: Optional[Union[float, int, torch.Tensor]],
    batch_size: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if dt_seq is None:
        raise ValueError("dt_seq must be provided when use_dt=True.")
    if not torch.is_tensor(dt_seq):
        return torch.full((batch_size, seq_len, 1), float(dt_seq), device=device, dtype=dtype)
    dt_t = dt_seq.to(device=device, dtype=dtype)
    if dt_t.ndim == 0:
        return dt_t.view(1, 1, 1).expand(batch_size, seq_len, 1)
    if dt_t.ndim == 1:
        if dt_t.shape[0] == seq_len:
            return dt_t.view(1, seq_len, 1).expand(batch_size, seq_len, 1)
        if dt_t.shape[0] == batch_size:
            return dt_t.view(batch_size, 1, 1).expand(batch_size, seq_len, 1)
        raise ValueError(
            f"1D dt_seq of length {dt_t.shape[0]} matches neither B={batch_size} nor T={seq_len}."
        )
    if dt_t.ndim == 2:
        if dt_t.shape == (batch_size, seq_len):
            return dt_t.unsqueeze(-1)
        if dt_t.shape == (batch_size, 1):
            return dt_t.unsqueeze(-1).expand(batch_size, seq_len, 1)
        raise ValueError(f"Expected 2D dt_seq of shape ({batch_size}, {seq_len}), got {tuple(dt_t.shape)}.")
    if dt_t.ndim == 3 and dt_t.shape == (batch_size, seq_len, 1):
        return dt_t
    raise ValueError(
        f"Expected dt_seq of shape (), (B,), (T,), (B, T), or (B, T, 1), got {tuple(dt_t.shape)}."
    )


class TransitionContextEncoder(nn.Module):
    """Encodes latent history ``z_{t-k:t}``, elapsed time ``dt``, and action/covariates ``a_t``.

    Supports four history encoders:
      * ``"last"``: Markov order-1 state ``z_t`` (ideal for longitudinal irregular visits).
      * ``"mlp"``: Fixed-window flattened history of length ``history_len``.
      * ``"gru"``: Variable-length recurrent history encoder.
      * ``"tcn"``: Causal dilated 1D convolution (parallel over full sequences).
    """

    def __init__(
        self,
        latent_dim: int,
        context_dim: int = 64,
        action_dim: int = 0,
        use_dt: bool = True,
        history_encoder: str = "last",
        history_len: int = 1,
        history_hidden: Optional[int] = None,
        tcn_dilations: Sequence[int] = (1, 2, 4),
        tcn_kernel_size: int = 3,
    ):
        super().__init__()
        if history_encoder not in ("last", "mlp", "gru", "tcn"):
            raise ValueError(
                f"history_encoder must be 'last', 'mlp', 'gru', or 'tcn', got {history_encoder!r}."
            )
        if history_len < 1:
            raise ValueError(f"history_len must be >= 1, got {history_len}.")

        self.latent_dim = int(latent_dim)
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.use_dt = bool(use_dt)
        self.history_encoder = history_encoder
        self.history_len = int(history_len)
        self.history_hidden = int(history_hidden if history_hidden is not None else context_dim)
        self.tcn_dilations = tuple(int(d) for d in tcn_dilations)
        self.tcn_kernel_size = int(tcn_kernel_size)

        if history_encoder == "last":
            hist_out_dim = self.latent_dim
            self.hist_net: Optional[nn.Module] = None
        elif history_encoder == "mlp":
            hist_out_dim = self.history_hidden
            self.hist_net = nn.Sequential(
                nn.Linear(self.latent_dim * self.history_len, self.history_hidden),
                nn.SiLU(),
                nn.Linear(self.history_hidden, self.history_hidden),
                nn.SiLU(),
            )
        elif history_encoder == "gru":
            hist_out_dim = self.history_hidden
            self.hist_net = nn.GRU(
                input_size=self.latent_dim,
                hidden_size=self.history_hidden,
                num_layers=1,
                batch_first=True,
            )
        else:  # "tcn"
            hist_out_dim = self.history_hidden
            self.hist_net = CausalTCNEncoder(
                in_dim=self.latent_dim,
                hidden_dim=self.history_hidden,
                dilations=self.tcn_dilations,
                kernel_size=self.tcn_kernel_size,
            )

        dt_dim = 2 if self.use_dt else 0
        fuse_in_dim = hist_out_dim + dt_dim + self.action_dim
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in_dim, self.context_dim),
            nn.SiLU(),
            nn.Linear(self.context_dim, self.context_dim),
        )

    def _pad_or_trim_window(self, z_hist: torch.Tensor) -> torch.Tensor:
        """Normalize ``(B, d)`` or ``(B, K, d)`` to exact window ``(B, history_len, d)``."""
        if z_hist.ndim == 2:
            z_hist = z_hist.unsqueeze(1)
        K = z_hist.shape[1]
        if K == self.history_len:
            return z_hist
        if K > self.history_len:
            return z_hist[:, -self.history_len:, :]
        pad = z_hist[:, :1, :].expand(-1, self.history_len - K, -1)
        return torch.cat([pad, z_hist], dim=1)

    def _encode_history_step(self, z_hist: torch.Tensor) -> torch.Tensor:
        if z_hist.ndim == 2:
            if self.history_encoder == "last":
                return z_hist
            z_seq = z_hist.unsqueeze(1)
        elif z_hist.ndim == 3:
            if self.history_encoder == "last":
                return z_hist[:, -1, :]
            z_seq = z_hist
        else:
            raise ValueError(
                f"Expected z_hist of shape (B, d) or (B, K, d), got {tuple(z_hist.shape)}."
            )

        if self.history_encoder == "mlp":
            win = self._pad_or_trim_window(z_seq)
            return self.hist_net(win.reshape(win.shape[0], -1))
        if self.history_encoder == "gru":
            _, h_n = self.hist_net(z_seq)
            return h_n[-1]
        # "tcn"
        return self.hist_net(z_seq)[:, -1, :]

    def forward(
        self,
        z_hist: torch.Tensor,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode single-step conditioning context ``(B, context_dim)``."""
        h = self._encode_history_step(z_hist)
        B = h.shape[0]
        parts = [h]
        if self.use_dt:
            dt_t = _format_dt_step(dt, B, h.device, h.dtype)
            parts.append(_encode_dt_features(dt_t))
        if self.action_dim > 0:
            if action is None:
                raise ValueError(f"action must be provided when action_dim={self.action_dim}.")
            act = action.to(device=h.device, dtype=h.dtype)
            if act.ndim == 1 and self.action_dim == 1:
                act = act.unsqueeze(-1)
            if act.shape != (B, self.action_dim):
                raise ValueError(
                    f"Expected action shape ({B}, {self.action_dim}), got {tuple(act.shape)}."
                )
            parts.append(act)
        return self.fuse(torch.cat(parts, dim=-1))

    def encode_sequence(
        self,
        z_seq: torch.Tensor,
        dt_seq: Optional[Union[float, int, torch.Tensor]] = None,
        action_seq: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode causal contexts for every step of ``z_seq: (B, T, d)`` -> ``(B, T, context_dim)``."""
        if z_seq.ndim != 3:
            raise ValueError(f"encode_sequence expects z_seq of shape (B, T, d), got {tuple(z_seq.shape)}.")
        B, T, d = z_seq.shape
        if self.history_encoder == "last":
            h = z_seq
        elif self.history_encoder == "mlp":
            if self.history_len == 1:
                h = self.hist_net(z_seq)
            else:
                # Left-pad by repeating initial state so every t has a window of length history_len
                pad = z_seq[:, :1, :].expand(-1, self.history_len - 1, -1)
                padded = torch.cat([pad, z_seq], dim=1)  # (B, T + K - 1, d)
                # Build sliding windows: (B, T, K, d)
                wins = padded.unfold(dimension=1, size=self.history_len, step=1)  # (B, T, d, K)
                wins = wins.transpose(2, 3).contiguous().view(B, T, self.history_len * d)
                h = self.hist_net(wins)
        elif self.history_encoder == "gru":
            h, _ = self.hist_net(z_seq)
        else:  # "tcn"
            h = self.hist_net(z_seq)

        parts = [h]
        if self.use_dt:
            dt_t = _format_dt_seq(dt_seq, B, T, z_seq.device, z_seq.dtype)
            parts.append(_encode_dt_features(dt_t))
        if self.action_dim > 0:
            if action_seq is None:
                raise ValueError(f"action_seq must be provided when action_dim={self.action_dim}.")
            act = action_seq.to(device=z_seq.device, dtype=z_seq.dtype)
            if act.ndim == 2:
                if act.shape == (B, self.action_dim):
                    act = act.unsqueeze(1).expand(B, T, self.action_dim)
                elif self.action_dim == 1 and act.shape == (B, T):
                    act = act.unsqueeze(-1)
                else:
                    raise ValueError(
                        f"Expected action_seq shape ({B}, {T}, {self.action_dim}) or ({B}, {self.action_dim}), "
                        f"got {tuple(act.shape)}."
                    )
            elif act.ndim == 3 and act.shape == (B, T, self.action_dim):
                pass
            else:
                raise ValueError(
                    f"Expected action_seq shape ({B}, {T}, {self.action_dim}), got {tuple(act.shape)}."
                )
            parts.append(act)

        return self.fuse(torch.cat(parts, dim=-1))


# ---------------------------------------------------------------------------
# 2. LatentTransitionFlow (JEPA-style conditional predictive normalizing flow)
# ---------------------------------------------------------------------------

class LatentTransitionFlow(nn.Module):
    """Conditional normalizing flow for predictive latent dynamics.

    Models the exact conditional transition density

        p_psi(z_{t+dt} | z_{t-k:t}, dt, a_t)

    on top of an orthogonal/Riemannian latent manifold using
    ``ConditionalNormalizingFlow`` and ``ConditionalDiagGaussian``.

    When ``predict_delta=True`` (default), the conditional flow models the
    state increment ``dz = z_{t+dt} - z_t`` (unit Jacobian shift, so the
    change-of-variables log-density is exact), giving identity-centered
    dynamics at initialization.
    """

    def __init__(
        self,
        latent_dim: int,
        context_dim: int = 64,
        action_dim: int = 0,
        use_dt: bool = True,
        history_encoder: str = "last",
        history_len: int = 1,
        history_hidden: Optional[int] = None,
        tcn_dilations: Sequence[int] = (1, 2, 4),
        tcn_kernel_size: int = 3,
        num_flow_layers: int = 4,
        flow_hidden: int = 64,
        flow_num_blocks: int = 2,
        num_bins: int = 8,
        tail_bound: float = 5.0,
        flow_type: str = "coupled_rqs",
        mixing: str = "lu",
        predict_delta: bool = True,
        min_log_scale: float = -5.0,
        max_log_scale: float = 5.0,
    ):
        super().__init__()
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}.")
        if flow_type not in ("coupled_rqs", "autoregressive_rqs"):
            raise ValueError(
                f"flow_type must be 'coupled_rqs' or 'autoregressive_rqs', got {flow_type!r}."
            )
        if mixing not in ("lu", "permute", "none"):
            raise ValueError(f"mixing must be 'lu', 'permute', or 'none', got {mixing!r}.")

        effective_flow_type = "autoregressive_rqs" if latent_dim == 1 else flow_type
        effective_mixing = "none" if latent_dim == 1 else mixing

        self.latent_dim = int(latent_dim)
        self.context_dim = int(context_dim)
        self.action_dim = int(action_dim)
        self.use_dt = bool(use_dt)
        self.history_encoder = history_encoder
        self.history_len = int(history_len)
        self.history_hidden = int(history_hidden if history_hidden is not None else context_dim)
        self.tcn_dilations = tuple(int(d) for d in tcn_dilations)
        self.tcn_kernel_size = int(tcn_kernel_size)
        self.num_flow_layers = int(num_flow_layers)
        self.flow_hidden = int(flow_hidden)
        self.flow_num_blocks = int(flow_num_blocks)
        self.num_bins = int(num_bins)
        self.tail_bound = float(tail_bound)
        self.flow_type = effective_flow_type
        self.mixing = effective_mixing
        self.predict_delta = bool(predict_delta)
        self.min_log_scale = float(min_log_scale)
        self.max_log_scale = float(max_log_scale)

        self.context_encoder = TransitionContextEncoder(
            latent_dim=self.latent_dim,
            context_dim=self.context_dim,
            action_dim=self.action_dim,
            use_dt=self.use_dt,
            history_encoder=self.history_encoder,
            history_len=self.history_len,
            history_hidden=self.history_hidden,
            tcn_dilations=self.tcn_dilations,
            tcn_kernel_size=self.tcn_kernel_size,
        )

        # Conditional Gaussian base initialized to N(0, I)
        base_head = nn.Linear(self.context_dim, 2 * self.latent_dim)
        nn.init.zeros_(base_head.weight)
        nn.init.zeros_(base_head.bias)
        self.base = ConditionalDiagGaussian(
            shape=self.latent_dim,
            context_encoder=base_head,
            min_log=self.min_log_scale,
            max_log=self.max_log_scale,
        )

        layers = []
        for k in range(self.num_flow_layers):
            if self.flow_type == "coupled_rqs":
                layers.append(
                    CoupledRationalQuadraticSpline(
                        num_input_channels=self.latent_dim,
                        num_blocks=self.flow_num_blocks,
                        num_hidden_channels=self.flow_hidden,
                        num_context_channels=self.context_dim,
                        num_bins=self.num_bins,
                        tail_bound=self.tail_bound,
                        reverse_mask=bool(k % 2),
                        init_identity=True,
                    )
                )
            else:
                layers.append(
                    AutoregressiveRationalQuadraticSpline(
                        num_input_channels=self.latent_dim,
                        num_blocks=self.flow_num_blocks,
                        num_hidden_channels=self.flow_hidden,
                        num_context_channels=self.context_dim,
                        num_bins=self.num_bins,
                        tail_bound=self.tail_bound,
                        permute_mask=bool(k % 2),
                        init_identity=True,
                    )
                )
            if self.mixing == "lu":
                layers.append(LULinearPermute(self.latent_dim, identity_init=True))
            elif self.mixing == "permute":
                layers.append(Permute(self.latent_dim, mode="shuffle"))

        self.flow = ConditionalNormalizingFlow(self.base, layers)

    def config_dict(self) -> Dict[str, object]:
        return {
            "latent_dim": self.latent_dim,
            "context_dim": self.context_dim,
            "action_dim": self.action_dim,
            "use_dt": self.use_dt,
            "history_encoder": self.history_encoder,
            "history_len": self.history_len,
            "history_hidden": self.history_hidden,
            "tcn_dilations": list(self.tcn_dilations),
            "tcn_kernel_size": self.tcn_kernel_size,
            "num_flow_layers": self.num_flow_layers,
            "flow_hidden": self.flow_hidden,
            "flow_num_blocks": self.flow_num_blocks,
            "num_bins": self.num_bins,
            "tail_bound": self.tail_bound,
            "flow_type": self.flow_type,
            "mixing": self.mixing,
            "predict_delta": self.predict_delta,
            "min_log_scale": self.min_log_scale,
            "max_log_scale": self.max_log_scale,
        }

    @staticmethod
    def _extract_last(z_hist: torch.Tensor) -> torch.Tensor:
        if z_hist.ndim == 2:
            return z_hist
        if z_hist.ndim == 3:
            return z_hist[:, -1, :]
        raise ValueError(
            f"Expected z_hist of shape (B, d) or (B, K, d), got {tuple(z_hist.shape)}."
        )

    def _base_mean_log_scale(self, context: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.base.context_encoder(context)
        mean = enc[..., : self.latent_dim]
        log_scale = torch.clamp(
            enc[..., self.latent_dim :], self.base.min_log, self.base.max_log
        )
        return mean, log_scale

    def encode_context(
        self,
        z_hist: torch.Tensor,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute conditioning context vector ``(B, context_dim)``."""
        return self.context_encoder(z_hist, dt=dt, action=action)

    def log_prob(
        self,
        z_next: torch.Tensor,
        z_hist: torch.Tensor,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact conditional log-density ``log p_psi(z_next | z_hist, dt, action)`` of shape ``(B,)``."""
        z_last = self._extract_last(z_hist)
        context = self.context_encoder(z_hist, dt=dt, action=action)
        target = (z_next - z_last) if self.predict_delta else z_next
        return self.flow.log_prob(target, context=context)

    def nll(
        self,
        z_next: torch.Tensor,
        z_hist: torch.Tensor,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
        per_dim: bool = True,
    ) -> torch.Tensor:
        """Mean negative conditional log-likelihood (nats per dim if ``per_dim=True``)."""
        lp = self.log_prob(z_next, z_hist, dt=dt, action=action)
        val = -lp.mean()
        return val / float(self.latent_dim) if per_dim else val

    def predict_mode(
        self,
        z_hist: torch.Tensor,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Deterministic latent prediction obtained by mapping base mean ``eps=0`` through the flow."""
        z_last = self._extract_last(z_hist)
        context = self.context_encoder(z_hist, dt=dt, action=action)
        mean, _ = self._base_mean_log_scale(context)
        y = self.flow.forward(mean, context=context)
        return (z_last + y) if self.predict_delta else y

    def forward(
        self,
        z_hist: torch.Tensor,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Alias for ``predict_mode(z_hist, dt=dt, action=action)``."""
        return self.predict_mode(z_hist, dt=dt, action=action)

    def sample(
        self,
        z_hist: torch.Tensor,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        action: Optional[torch.Tensor] = None,
        num_samples: int = 1,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Draw stochastic future latent state(s) and their exact model log-densities.

        Returns:
          ``(z_next, log_prob)`` with shapes ``(B, d)`` and ``(B,)`` when
          ``num_samples == 1``, or ``(B, num_samples, d)`` and ``(B, num_samples)``
          when ``num_samples > 1``.
        """
        if num_samples < 1:
            raise ValueError(f"num_samples must be >= 1, got {num_samples}.")
        z_last = self._extract_last(z_hist)
        B = z_last.shape[0]
        context = self.context_encoder(z_hist, dt=dt, action=action)

        if num_samples > 1:
            ctx_rep = context.repeat_interleave(num_samples, dim=0)
            z_last_rep = z_last.repeat_interleave(num_samples, dim=0)
        else:
            ctx_rep = context
            z_last_rep = z_last

        mean, log_scale = self._base_mean_log_scale(ctx_rep)
        eps = torch.randn_like(mean) * float(temperature)
        base_z = mean + torch.exp(log_scale) * eps
        log_q_base = self.base.log_prob(base_z, context=ctx_rep)
        y, log_det = self.flow.forward_and_log_det(base_z, context=ctx_rep)
        log_p = log_q_base - log_det
        z_next = (z_last_rep + y) if self.predict_delta else y

        if num_samples > 1:
            return z_next.view(B, num_samples, self.latent_dim), log_p.view(B, num_samples)
        return z_next, log_p

    def sequence_log_prob(
        self,
        z_seq: torch.Tensor,
        dt_seq: Optional[Union[float, int, torch.Tensor]] = None,
        action_seq: Optional[torch.Tensor] = None,
        return_context: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Parallel teacher-forced conditional log-densities on ``z_seq: (B, T, d)``.

        Scores each one-step transition ``t -> t + 1`` for ``t = 0 .. T - 2``,
        returning ``log_probs`` of shape ``(B, T - 1)`` (and optionally
        ``contexts`` of shape ``(B, T - 1, context_dim)``).
        """
        if z_seq.ndim != 3 or z_seq.shape[1] < 2:
            raise ValueError(
                f"sequence_log_prob expects z_seq of shape (B, T>=2, d), got {tuple(z_seq.shape)}."
            )
        B, T, d = z_seq.shape
        T1 = T - 1
        z_in = z_seq[:, :-1, :]
        z_tgt = z_seq[:, 1:, :]

        act_in = action_seq
        if act_in is not None and act_in.ndim == 3 and act_in.shape[1] == T:
            act_in = act_in[:, :-1, :]
        dt_in = dt_seq
        if torch.is_tensor(dt_in) and dt_in.ndim >= 2 and dt_in.shape[1] == T:
            dt_in = dt_in[:, :-1]

        ctx = self.context_encoder.encode_sequence(z_in, dt_seq=dt_in, action_seq=act_in)
        target = (z_tgt - z_in) if self.predict_delta else z_tgt
        lp_flat = self.flow.log_prob(
            target.reshape(B * T1, d),
            context=ctx.reshape(B * T1, self.context_dim),
        )
        lp = lp_flat.view(B, T1)
        return (lp, ctx) if return_context else lp

    def sequence_predict_mode(
        self,
        z_seq: torch.Tensor,
        dt_seq: Optional[Union[float, int, torch.Tensor]] = None,
        action_seq: Optional[torch.Tensor] = None,
        return_context: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Parallel teacher-forced deterministic one-step predictions on ``z_seq: (B, T, d)``.

        Returns predicted ``z_{t+1}`` of shape ``(B, T - 1, d)`` (and optionally
        contexts ``(B, T - 1, context_dim)``).
        """
        if z_seq.ndim != 3 or z_seq.shape[1] < 2:
            raise ValueError(
                f"sequence_predict_mode expects z_seq of shape (B, T>=2, d), got {tuple(z_seq.shape)}."
            )
        B, T, d = z_seq.shape
        T1 = T - 1
        z_in = z_seq[:, :-1, :]

        act_in = action_seq
        if act_in is not None and act_in.ndim == 3 and act_in.shape[1] == T:
            act_in = act_in[:, :-1, :]
        dt_in = dt_seq
        if torch.is_tensor(dt_in) and dt_in.ndim >= 2 and dt_in.shape[1] == T:
            dt_in = dt_in[:, :-1]

        ctx = self.context_encoder.encode_sequence(z_in, dt_seq=dt_in, action_seq=act_in)
        ctx_flat = ctx.reshape(B * T1, self.context_dim)
        mean, _ = self._base_mean_log_scale(ctx_flat)
        y = self.flow.forward(mean, context=ctx_flat).view(B, T1, d)
        z_pred = (z_in + y) if self.predict_delta else y
        return (z_pred, ctx) if return_context else z_pred

    def rollout(
        self,
        z_init: torch.Tensor,
        steps: int,
        dt: Optional[Union[float, int, torch.Tensor]] = None,
        actions: Optional[torch.Tensor] = None,
        mode: str = "deterministic",
        temperature: float = 1.0,
        lock_dims: Optional[Sequence[int]] = None,
        return_log_probs: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Autoregressive multi-step latent rollout.

        Args:
          z_init: Initial latent state ``(B, d)`` or history buffer ``(B, K, d)``.
          steps: Number of future steps to roll out.
          dt: Step duration — scalar float, ``(B,)``, ``(steps,)``, or ``(B, steps)``.
          actions: Optional control/covariate tensor of shape ``(B, action_dim)``
            (constant across steps) or ``(B, steps, action_dim)``.
          mode: ``"deterministic"`` (base mean mapped through flow) or ``"stochastic"``.
          temperature: Sampling temperature when ``mode="stochastic"``.
          lock_dims: Optional latent coordinate indices (e.g. static morphological
            traits) clamped to their initial value ``z_init[..., lock_dims]`` at
            every rollout step for individualized counterfactual trajectories.
          return_log_probs: If True, also return per-step conditional log-densities
            of shape ``(B, steps)``.

        Returns:
          ``z_traj`` of shape ``(B, steps, d)``, or ``(z_traj, log_probs)``.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}.")
        if mode not in ("deterministic", "stochastic"):
            raise ValueError(f"mode must be 'deterministic' or 'stochastic', got {mode!r}.")

        if z_init.ndim == 2:
            buf = z_init.unsqueeze(1)
            z_ref = z_init
        elif z_init.ndim == 3:
            buf = z_init
            z_ref = z_init[:, -1, :]
        else:
            raise ValueError(
                f"Expected z_init of shape (B, d) or (B, K, d), got {tuple(z_init.shape)}."
            )
        B = z_ref.shape[0]

        lock_mask: Optional[torch.Tensor] = None
        if lock_dims is not None and len(lock_dims) > 0:
            lock_mask = torch.zeros(self.latent_dim, dtype=torch.bool, device=z_ref.device)
            lock_mask[list(lock_dims)] = True

        dt_seq = (
            _format_dt_seq(dt, B, steps, z_ref.device, z_ref.dtype)
            if self.use_dt
            else None
        )

        act_seq: Optional[torch.Tensor] = None
        if self.action_dim > 0:
            if actions is None:
                raise ValueError(f"actions must be provided when action_dim={self.action_dim}.")
            act_t = actions.to(device=z_ref.device, dtype=z_ref.dtype)
            if act_t.ndim == 2 and act_t.shape == (B, self.action_dim):
                act_seq = act_t.unsqueeze(1).expand(B, steps, self.action_dim)
            elif act_t.ndim == 3 and act_t.shape == (B, steps, self.action_dim):
                act_seq = act_t
            else:
                raise ValueError(
                    f"Expected actions shape ({B}, {self.action_dim}) or "
                    f"({B}, {steps}, {self.action_dim}), got {tuple(act_t.shape)}."
                )

        traj = []
        lps = []
        for s in range(steps):
            dt_s = dt_seq[:, s, :] if dt_seq is not None else None
            act_s = act_seq[:, s, :] if act_seq is not None else None
            if mode == "deterministic":
                z_next = self.predict_mode(buf, dt=dt_s, action=act_s)
                if lock_mask is not None:
                    z_next = torch.where(lock_mask.unsqueeze(0), z_ref, z_next)
                if return_log_probs:
                    lp_s = self.log_prob(z_next, buf, dt=dt_s, action=act_s)
                    lps.append(lp_s)
            else:
                z_next, lp_s = self.sample(
                    buf, dt=dt_s, action=act_s, num_samples=1, temperature=temperature
                )
                if lock_mask is not None:
                    z_next = torch.where(lock_mask.unsqueeze(0), z_ref, z_next)
                    if return_log_probs:
                        lp_s = self.log_prob(z_next, buf, dt=dt_s, action=act_s)
                if return_log_probs:
                    lps.append(lp_s)

            traj.append(z_next)
            if self.history_encoder == "last":
                buf = z_next.unsqueeze(1)
            elif self.history_encoder == "mlp":
                buf = torch.cat([buf, z_next.unsqueeze(1)], dim=1)[:, -self.history_len :, :]
            else:
                buf = torch.cat([buf, z_next.unsqueeze(1)], dim=1)

        z_traj = torch.stack(traj, dim=1)
        if return_log_probs:
            return z_traj, torch.stack(lps, dim=1)
        return z_traj


# ---------------------------------------------------------------------------
# 3. JEPA latent predictive objective & EMA target encoder utilities
# ---------------------------------------------------------------------------

def jepa_predictive_loss(
    z_pred: torch.Tensor,
    z_target: torch.Tensor,
    loss_type: str = "smooth_l1",
    beta: float = 1.0,
    normalize: bool = False,
    weights: Optional[torch.Tensor] = None,
    detach_target: bool = True,
) -> torch.Tensor:
    """JEPA-style latent prediction loss between predicted and target latents.

    Args:
      z_pred: Predicted latent tensor of shape ``(..., d)``.
      z_target: Target encoded latent tensor of shape ``(..., d)``.
      loss_type: ``"smooth_l1"`` (default, I-JEPA/V-JEPA), ``"l2"`` / ``"mse"``,
        ``"l1"``, or ``"cosine"``.
      beta: Huber transition threshold when ``loss_type="smooth_l1"``.
      normalize: L2-normalize vectors along the last dimension before scoring.
      weights: Optional non-negative per-dimension weights of shape ``(d,)`` or
        broadcastable to ``z_pred.shape`` (e.g. iPCF ambient contour stretches).
      detach_target: Stop gradients through ``z_target`` (standard JEPA).

    Returns:
      Scalar loss tensor.
    """
    tgt = z_target.detach() if detach_target else z_target
    pred = z_pred

    if normalize:
        pred = F.normalize(pred, dim=-1, eps=1e-6)
        tgt = F.normalize(tgt, dim=-1, eps=1e-6)

    if loss_type == "cosine":
        cos = F.cosine_similarity(pred, tgt, dim=-1, eps=1e-6)
        return (1.0 - cos).mean()

    if loss_type == "smooth_l1":
        elem = F.smooth_l1_loss(pred, tgt, reduction="none", beta=beta)
    elif loss_type in ("l2", "mse"):
        elem = (pred - tgt).pow(2)
    elif loss_type == "l1":
        elem = (pred - tgt).abs()
    else:
        raise ValueError(
            f"loss_type must be 'smooth_l1', 'l2', 'mse', 'l1', or 'cosine', got {loss_type!r}."
        )

    if weights is not None:
        w = weights.to(device=elem.device, dtype=elem.dtype)
        elem = elem * w
        return elem.sum() / (w.expand_as(elem).sum().clamp_min(1e-12))
    return elem.mean()


def combined_world_model_loss(
    transition_flow: LatentTransitionFlow,
    z_next: torch.Tensor,
    z_hist: torch.Tensor,
    dt: Optional[Union[float, int, torch.Tensor]] = None,
    action: Optional[torch.Tensor] = None,
    z_target: Optional[torch.Tensor] = None,
    nll_weight: float = 1.0,
    jepa_weight: float = 1.0,
    jepa_loss_type: str = "smooth_l1",
    jepa_beta: float = 1.0,
    jepa_normalize: bool = False,
    dim_weights: Optional[torch.Tensor] = None,
    detach_target: bool = True,
) -> Dict[str, torch.Tensor]:
    """Combined exact conditional NLL + JEPA latent predictive objective.

    Args:
      transition_flow: ``LatentTransitionFlow`` instance.
      z_next: Observed future latent state ``(B, d)`` for exact density scoring.
      z_hist: Conditioning latent history ``(B, d)`` or ``(B, K, d)``.
      dt: Elapsed time.
      action: Optional control/covariate vector ``(B, action_dim)``.
      z_target: Optional EMA target encoder latent ``(B, d)``; defaults to ``z_next``.
      nll_weight: Weight on conditional NLL (per-dimension nats).
      jepa_weight: Weight on JEPA predictive loss.
      jepa_loss_type: Loss type passed to ``jepa_predictive_loss``.
      jepa_beta: Beta for ``smooth_l1``.
      jepa_normalize: L2-normalize latents in JEPA loss.
      dim_weights: Optional per-dimension weights (e.g. ambient contour stretches).
      detach_target: Stop gradients through ``z_target``.

    Returns:
      Dictionary ``{"loss", "nll", "jepa", "z_pred"}``.
    """
    nll = transition_flow.nll(z_next, z_hist, dt=dt, action=action, per_dim=True)
    z_pred = transition_flow.predict_mode(z_hist, dt=dt, action=action)
    tgt = z_next if z_target is None else z_target
    jepa = jepa_predictive_loss(
        z_pred,
        tgt,
        loss_type=jepa_loss_type,
        beta=jepa_beta,
        normalize=jepa_normalize,
        weights=dim_weights,
        detach_target=detach_target,
    )
    loss = float(nll_weight) * nll + float(jepa_weight) * jepa
    return {"loss": loss, "nll": nll, "jepa": jepa, "z_pred": z_pred}


def create_ema_copy(module: nn.Module) -> nn.Module:
    """Create a frozen deep copy of ``module`` for use as a JEPA EMA target encoder."""
    ema = copy.deepcopy(module)
    for p in ema.parameters():
        p.requires_grad_(False)
    ema.eval()
    return ema


@torch.no_grad()
def update_ema(target: nn.Module, source: nn.Module, decay: float = 0.996) -> None:
    """Exponential moving average update: ``target <- decay * target + (1 - decay) * source``."""
    if not (0.0 <= decay <= 1.0):
        raise ValueError(f"decay must be in [0, 1], got {decay}.")
    for p_tgt, p_src in zip(target.parameters(), source.parameters()):
        p_tgt.data.mul_(decay).add_(p_src.data, alpha=1.0 - decay)
    for b_tgt, b_src in zip(target.buffers(), source.buffers()):
        if b_tgt.is_floating_point():
            b_tgt.data.mul_(decay).add_(b_src.data, alpha=1.0 - decay)
        else:
            b_tgt.data.copy_(b_src.data)


# ---------------------------------------------------------------------------
# 4. Exact predictive manifold surprise & Riemannian trajectory biomarkers
# ---------------------------------------------------------------------------

def predictive_manifold_log_prob(
    log_p_z_cond: torch.Tensor,
    log_det_flow: Optional[torch.Tensor] = None,
    logdet_M: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact conditional ambient-manifold log-density via change of variables.

    For a smooth immersion ``g: R^d -> X`` with pullback metric
    ``M(u) = J_g(u)^T J_g(u)`` and bijective flow ``h: u_rot -> z`` with
    ``log_det_flow = log|det dz/du_rot|``, the exact conditional density on
    ``M = g(R^d)`` induced by ``p_psi(z_{t+dt} | c_t)`` is

        log p_M(x_{t+dt} | c_t) = log p_psi(z_{t+dt} | c_t)
                                  + log|det G_h(u_{rot, t+dt})|
                                  - 0.5 * log det M(u_{t+dt}).
    """
    out = log_p_z_cond
    if log_det_flow is not None:
        out = out + log_det_flow.to(device=out.device, dtype=out.dtype)
    if logdet_M is not None:
        out = out - 0.5 * logdet_M.to(device=out.device, dtype=out.dtype)
    return out


def predictive_surprise(
    transition_flow: LatentTransitionFlow,
    z_next: torch.Tensor,
    z_hist: torch.Tensor,
    dt: Optional[Union[float, int, torch.Tensor]] = None,
    action: Optional[torch.Tensor] = None,
    log_det_flow: Optional[torch.Tensor] = None,
    logdet_M: Optional[torch.Tensor] = None,
    prior_log_prob_z: Optional[torch.Tensor] = None,
    per_dim: bool = True,
) -> Dict[str, torch.Tensor]:
    """Compute exact predictive normative surprise and information gain.

    Compares the individualized conditional predictive density
    ``p_M(x_{t+dt} | z_{t-k:t}, dt, a_t)`` against the static cross-sectional
    manifold density ``p_M(x_{t+dt})`` (under the standard unit Gaussian
    iPCF prior ``N(0, I_d)`` unless ``prior_log_prob_z`` is supplied).

    Returns a dictionary of per-sample tensors of shape ``(B,)``:
      * ``"log_p_z_cond"``: ``log p_psi(z_next | z_hist, dt, action)``
      * ``"log_p_z_static"``: ``log p_Z(z_next)``
      * ``"log_p_M_cond"``: exact conditional manifold log-density
      * ``"log_p_M_static"``: exact static manifold log-density
      * ``"predictive_surprise"``: ``-log p_M(x_next | ...)`` (per dim if ``per_dim``)
      * ``"static_surprise"``: ``-log p_M(x_next)`` (per dim if ``per_dim``)
      * ``"information_gain"``: ``log p_M_cond - log p_M_static`` (per dim if ``per_dim``)
    """
    d = float(z_next.shape[-1])
    log_p_z_cond = transition_flow.log_prob(z_next, z_hist, dt=dt, action=action)
    if prior_log_prob_z is None:
        log_p_z_static = -0.5 * (z_next * z_next + math.log(2.0 * math.pi)).sum(dim=-1)
    else:
        log_p_z_static = prior_log_prob_z.to(device=z_next.device, dtype=z_next.dtype)

    log_p_M_cond = predictive_manifold_log_prob(log_p_z_cond, log_det_flow, logdet_M)
    log_p_M_static = predictive_manifold_log_prob(log_p_z_static, log_det_flow, logdet_M)

    scale = d if per_dim else 1.0
    return {
        "log_p_z_cond": log_p_z_cond,
        "log_p_z_static": log_p_z_static,
        "log_p_M_cond": log_p_M_cond,
        "log_p_M_static": log_p_M_static,
        "predictive_surprise": -log_p_M_cond / scale,
        "static_surprise": -log_p_M_static / scale,
        "information_gain": (log_p_M_cond - log_p_M_static) / scale,
    }


def stretch_weighted_path_length(
    z_traj: torch.Tensor,
    stretches: torch.Tensor,
    return_steps: bool = False,
    return_per_dim: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """Closed-form stretch-weighted Riemannian path length on an orthogonal PCF manifold.

    On an orthogonal iPCF manifold (``J_F^T J_F ≈ diag(s_1^2, ..., s_d^2)``),
    the ambient arc length of a discrete latent trajectory ``z_0, ..., z_{T-1}``
    is approximated in closed form by

        l_t = || s_bar_t * (z_{t+1} - z_t) ||_2,      L = sum_{t=0}^{T-2} l_t.

    Args:
      z_traj: Latent trajectory of shape ``(B, T, d)`` or ``(T, d)``.
      stretches: Ambient contour stretches ``s_k = ||J_{F,:,k}||_2`` of shape
        ``(d,)`` (global), ``(B, d)`` (per-subject), ``(T, d)``, or ``(B, T, d)``.
      return_steps: Also return per-step lengths of shape ``(B, T - 1)`` or ``(T - 1,)``.
      return_per_dim: Also return per-contour path lengths ``sum_t s_bar_{t,k} |dz_{t,k}|``
        of shape ``(B, d)`` or ``(d,)``.
    """
    unbatched = z_traj.ndim == 2
    if unbatched:
        z = z_traj.unsqueeze(0)
    elif z_traj.ndim == 3:
        z = z_traj
    else:
        raise ValueError(f"Expected z_traj of shape (T, d) or (B, T, d), got {tuple(z_traj.shape)}.")

    B, T, d = z.shape
    if T < 2:
        raise ValueError(f"Trajectory must have at least 2 time points, got T={T}.")

    s = stretches.to(device=z.device, dtype=z.dtype)
    if s.ndim == 1 and s.shape[0] == d:
        s_mid = s.view(1, 1, d).expand(B, T - 1, d)
    elif s.ndim == 2:
        if not unbatched and s.shape == (B, d):
            s_mid = s.unsqueeze(1).expand(B, T - 1, d)
        elif unbatched and s.shape == (T, d):
            s_mid = 0.5 * (s[:-1] + s[1:]).unsqueeze(0)
        elif s.shape == (1, d):
            s_mid = s.unsqueeze(1).expand(B, T - 1, d)
        else:
            raise ValueError(
                f"Incompatible 2D stretches shape {tuple(s.shape)} for z_traj {tuple(z_traj.shape)}."
            )
    elif s.ndim == 3 and s.shape == (B, T, d):
        s_mid = 0.5 * (s[:, :-1, :] + s[:, 1:, :])
    else:
        raise ValueError(
            f"Incompatible stretches shape {tuple(s.shape)} for z_traj {tuple(z_traj.shape)}."
        )

    dz = z[:, 1:, :] - z[:, :-1, :]  # (B, T-1, d)
    weighted_dz = s_mid * dz
    step_lengths = torch.linalg.norm(weighted_dz, dim=-1)  # (B, T-1)
    total_length = step_lengths.sum(dim=-1)  # (B,)
    per_dim_length = weighted_dz.abs().sum(dim=1)  # (B, d)

    if unbatched:
        total_length = total_length.squeeze(0)
        step_lengths = step_lengths.squeeze(0)
        per_dim_length = per_dim_length.squeeze(0)

    if not return_steps and not return_per_dim:
        return total_length
    out = [total_length]
    if return_steps:
        out.append(step_lengths)
    if return_per_dim:
        out.append(per_dim_length)
    return tuple(out)


@torch.no_grad()
def pullback_path_length(
    u_traj: torch.Tensor,
    M_traj: Optional[torch.Tensor] = None,
    decoder: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    num_substeps: int = 1,
    fd_eps: float = 1e-3,
    force_fd: bool = False,
    return_steps: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Exact Riemannian pullback trajectory length along ``u_0, ..., u_{T-1}``.

    Exactly one of ``M_traj`` or ``decoder`` must be provided:
      * With ``M_traj`` (shape ``(B, T, d, d)`` or ``(T, d, d)``): evaluates
        trapezoidal/midpoint Riemannian step lengths
        ``l_t = sqrt(du_t^T ((M_t + M_{t+1}) / 2) du_t)``.
      * With ``decoder`` (smooth map ``R^{N x d} -> R^{N x ...}``): integrates
        the exact ambient speed ``||J_g(u(s)) du_t||_2`` via midpoint quadrature
        with ``num_substeps`` sub-intervals per segment using a single forward-mode
        JVP per substep (with central finite-difference fallback).

    Args:
      u_traj: Bottleneck trajectory of shape ``(B, T, d)`` or ``(T, d)``.
      M_traj: Optional precomputed pullback metrics ``M(u_t) = J_g(u_t)^T J_g(u_t)``.
      decoder: Optional smooth decoder callable.
      num_substeps: Midpoint quadrature substeps per segment when using ``decoder``.
      fd_eps: Central finite-difference step size if JVP fallback is triggered.
      force_fd: Force central finite differences instead of ``torch.func.jvp``.
      return_steps: If True, return ``(total_length, step_lengths)``.
    """
    if (M_traj is None) == (decoder is None):
        raise ValueError("Provide exactly one of M_traj or decoder to pullback_path_length.")
    if num_substeps < 1:
        raise ValueError(f"num_substeps must be >= 1, got {num_substeps}.")

    unbatched = u_traj.ndim == 2
    if unbatched:
        u = u_traj.unsqueeze(0)
    elif u_traj.ndim == 3:
        u = u_traj
    else:
        raise ValueError(f"Expected u_traj of shape (T, d) or (B, T, d), got {tuple(u_traj.shape)}.")

    B, T, d = u.shape
    if T < 2:
        raise ValueError(f"Trajectory must have at least 2 time points, got T={T}.")

    du = u[:, 1:, :] - u[:, :-1, :]  # (B, T-1, d)

    if M_traj is not None:
        M = M_traj.to(device=u.device, dtype=torch.float64)
        if unbatched and M.ndim == 3:
            M = M.unsqueeze(0)
        if M.shape != (B, T, d, d):
            raise ValueError(f"Expected M_traj shape ({B}, {T}, {d}, {d}), got {tuple(M.shape)}.")
        M_mid = 0.5 * (M[:, :-1] + M[:, 1:])  # (B, T-1, d, d)
        du64 = du.to(torch.float64)
        sq = torch.einsum("bti,btij,btj->bt", du64, M_mid, du64).clamp_min(0.0)
        step_lengths = torch.sqrt(sq).to(u.dtype)
    else:
        assert decoder is not None
        use_jvp = not force_fd
        if use_jvp:
            try:
                u0 = u[:1, 0, :]
                v0 = du[:1, 0, :]
                _, j0 = func_jvp(decoder, (u0,), (v0,))
                if not torch.isfinite(j0).all():
                    use_jvp = False
            except Exception:
                use_jvp = False

        # Midpoint quadrature nodes in (0, 1)
        mids = (torch.arange(num_substeps, device=u.device, dtype=u.dtype) + 0.5) / float(num_substeps)
        step_lengths = torch.zeros((B, T - 1), device=u.device, dtype=u.dtype)
        du_flat = du.reshape(B * (T - 1), d)
        u0_flat = u[:, :-1, :].reshape(B * (T - 1), d)

        for s_val in mids:
            u_mid = u0_flat + s_val * du_flat
            if use_jvp:
                _, vel = func_jvp(decoder, (u_mid,), (du_flat,))
            else:
                vel = (decoder(u_mid + fd_eps * du_flat) - decoder(u_mid - fd_eps * du_flat)) / (2.0 * fd_eps)
            speed = torch.linalg.norm(vel.reshape(B * (T - 1), -1).float(), dim=-1).view(B, T - 1)
            step_lengths = step_lengths + speed.to(u.dtype) / float(num_substeps)

    total_length = step_lengths.sum(dim=-1)
    if unbatched:
        total_length = total_length.squeeze(0)
        step_lengths = step_lengths.squeeze(0)
    return (total_length, step_lengths) if return_steps else total_length


def trajectory_straightness(
    path_length: torch.Tensor,
    chord_length: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, torch.Tensor]:
    """Compute dimensionless straightness ``chord / path`` in ``[0, 1]`` and tortuosity ``path / chord``."""
    straightness = (chord_length / path_length.clamp_min(eps)).clamp(0.0, 1.0)
    tortuosity = path_length / chord_length.clamp_min(eps)
    return {"straightness": straightness, "tortuosity": tortuosity}
