import warnings

from ._version import __version__  # light import

# Avoid importing torch-consuming modules at build time (e.g. when torch is
# not installed, such as during packaging/metadata introspection). Any other
# failure is unexpected, so warn rather than silently returning None for
# every class - otherwise a real bug in core.py just becomes a confusing
# "NoneType is not callable" later.
try:
    from .core import (
        NormalizingFlow,
        MultiscaleFlow,
        ClassCondFlow,
        NormalizingFlowVAE,
        ConditionalNormalizingFlow,
        ConvFlow1d,
    )
    from .dynamics import (
        CausalTCNEncoder,
        LatentTransitionFlow,
        TransitionContextEncoder,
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
except Exception as exc:
    warnings.warn(
        f"antsnormflows.core failed to import ({exc!r}); NormalizingFlow, "
        "MultiscaleFlow, ClassCondFlow, NormalizingFlowVAE, "
        "ConditionalNormalizingFlow, ConvFlow1d and LatentTransitionFlow will be unavailable (set to None)."
    )
    NormalizingFlow = None
    MultiscaleFlow = None
    ClassCondFlow = None
    NormalizingFlowVAE = None
    ConditionalNormalizingFlow = None
    ConvFlow1d = None
    CausalTCNEncoder = None
    LatentTransitionFlow = None
    TransitionContextEncoder = None
    combined_world_model_loss = None
    create_ema_copy = None
    jepa_predictive_loss = None
    predictive_manifold_log_prob = None
    predictive_surprise = None
    pullback_path_length = None
    stretch_weighted_path_length = None
    trajectory_straightness = None
    update_ema = None


from . import distributions, dynamics, flows, nets, sampling, utils  # optional; guard similarly if needed

__all__ = [
    "NormalizingFlow",
    "MultiscaleFlow",
    "ClassCondFlow",
    "NormalizingFlowVAE",
    "ConditionalNormalizingFlow",
    "ConvFlow1d",
    "CausalTCNEncoder",
    "TransitionContextEncoder",
    "LatentTransitionFlow",
    "jepa_predictive_loss",
    "combined_world_model_loss",
    "create_ema_copy",
    "update_ema",
    "predictive_manifold_log_prob",
    "predictive_surprise",
    "stretch_weighted_path_length",
    "pullback_path_length",
    "trajectory_straightness",
    "dynamics",
    "flows",
    "distributions",
    "nets",
    "sampling",
    "utils",
    "__version__",
]
