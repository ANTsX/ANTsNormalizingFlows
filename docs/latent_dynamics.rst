Latent dynamics
===============

The :mod:`antsnormflows.dynamics` module models how latent states change
over time, for example, the latent codes of longitudinal scans of the same
subject or of the frames of a motion sequence. A flow, ideally trained as a
:doc:`principal component flow <principal_component_flows>`, encodes each
observation; the dynamics model then learns a density over the next latent
state given the past.

The module provides:

* ``LatentTransitionFlow``, a conditional flow for transition densities;
* JEPA-style objectives and helpers for an exponential-moving-average (EMA)
  target encoder;
* predictive surprise and trajectory measures computed from a trained
  model.

All of these are also exported at the package level, for example
``nf.LatentTransitionFlow``.

Transition model
----------------

``LatentTransitionFlow`` models the exact conditional density

.. math::

   p_\psi\left(z_{t+\Delta t} \mid z_{t-k:t},\, \Delta t,\, a_t\right)

with a ``ConditionalNormalizingFlow`` of rational-quadratic spline layers
over a conditional diagonal Gaussian. The context combines three inputs:

* **History.** ``history_encoder`` selects how the past states are summarized:

  .. list-table::
     :header-rows: 0
     :widths: 15 85

     * - ``"last"``
       - The current state only (first-order Markov). Suited to sparse,
         irregular visits.
     * - ``"mlp"``
       - A fixed window of ``history_len`` states, flattened.
     * - ``"gru"``
       - A recurrent encoder over a variable-length history.
     * - ``"tcn"``
       - A causal dilated temporal convolution (``CausalTCNEncoder``) that
         processes whole sequences in parallel.

* **Time step.** With ``use_dt=True`` (default), the elapsed time
  :math:`\Delta t` is part of the context, so visits do not need to be
  evenly spaced. ``dt`` may be a scalar or a tensor per observation and per
  step.
* **Actions or covariates.** Set ``action_dim`` and pass ``action=`` (one
  step) or ``action_seq=`` (sequences), for example, treatment or age.

With ``predict_delta=True`` (default), the flow models the increment
:math:`z_{t+\Delta t} - z_t`. This shift has a unit Jacobian, so the
log-density remains exact, and an untrained model predicts that the state
stays where it is.

Training
--------

For sequences of shape ``(batch, time, latent_dim)``,
``sequence_log_prob`` scores every one-step transition in parallel with
teacher forcing and returns log-densities of shape ``(batch, time - 1)``:

.. code-block:: python

   import torch
   import antsnormflows as nf

   d = 8
   transition = nf.LatentTransitionFlow(
       latent_dim=d, history_encoder="tcn", history_len=4
   )
   optimizer = torch.optim.Adam(transition.parameters(), lr=1e-3)

   # Latent trajectories, e.g. z = flow.inverse(x) for each time point.
   z_seq = torch.cumsum(0.1 * torch.randn(32, 12, d), dim=1)

   transition.train()
   for step in range(200):
       optimizer.zero_grad(set_to_none=True)
       log_p = transition.sequence_log_prob(z_seq, dt_seq=1.0)
       loss = -log_p.mean() / d  # nats per latent dimension
       loss.backward()
       optimizer.step()

For individual transitions, ``log_prob(z_next, z_hist, dt=..., action=...)``
returns one log-density per observation and ``nll(...)`` returns the mean
negative log-likelihood, per dimension by default. ``z_hist`` has shape
``(batch, latent_dim)`` or ``(batch, history, latent_dim)``.

JEPA-style objectives
~~~~~~~~~~~~~~~~~~~~~

A joint-embedding predictive (JEPA) loss compares the model's deterministic
prediction with a target latent, rather than scoring a density.
``combined_world_model_loss`` adds such a loss to the conditional negative
log-likelihood and returns a dictionary with ``"loss"``, ``"nll"``,
``"jepa"``, and ``"z_pred"``:

.. code-block:: python

   target_encoder = nf.create_ema_copy(encoder)

   out = nf.combined_world_model_loss(
       transition, z_next, z_hist, dt=dt,
       z_target=target_encoder(x_next),
       nll_weight=1.0, jepa_weight=0.5,
   )
   out["loss"].backward()
   optimizer.step()
   nf.update_ema(target_encoder, encoder, decay=0.996)

Here ``encoder`` is the trainable model that produces ``z_hist`` and
``z_next``. ``jepa_predictive_loss`` supports smooth L1 (default), L2, L1,
and cosine losses, and accepts per-dimension weights such as the ambient
contour stretches of a PCF. The target is detached by default.

Prediction and rollouts
-----------------------

.. code-block:: python

   transition.eval()
   with torch.no_grad():
       z_hist = z_seq[:, :4]
       z_mode = transition.predict_mode(z_hist, dt=1.0)
       z_draws, log_q = transition.sample(z_hist, dt=1.0, num_samples=10)
       future = transition.rollout(z_hist, steps=8, dt=1.0, lock_dims=[0, 1])

* ``predict_mode`` maps the mean of the conditional base distribution
  through the flow and gives a deterministic one-step prediction.
  ``sequence_predict_mode`` does the same for every step of a sequence.
* ``sample`` draws future states with their log-densities; ``temperature``
  scales the base distribution.
* ``rollout`` predicts several steps autoregressively, in ``"deterministic"``
  or ``"stochastic"`` mode, and returns a trajectory of shape
  ``(batch, steps, latent_dim)``. ``lock_dims`` holds the listed coordinates
  at their initial values at every step. When those coordinates encode
  static traits, the rollout is an individualized counterfactual
  trajectory. Set ``return_log_probs=True`` to also obtain the per-step
  log-densities.

Use ``config_dict()`` to record the constructor arguments alongside a
checkpoint.

Predictive surprise
-------------------

``predictive_surprise`` measures how unexpected an observed state is for an
individual, compared with the population:

.. code-block:: python

   s = nf.predictive_surprise(transition, z_next, z_hist, dt=1.0)
   s["predictive_surprise"], s["static_surprise"], s["information_gain"]

* ``predictive_surprise`` is the negative log-density of ``z_next`` under the
  transition model, given that subject's history.
* ``static_surprise`` is its negative log-density under the population
  prior, a standard Gaussian unless ``prior_log_prob_z`` is supplied.
* ``information_gain`` is their difference: how much the history improves
  the prediction.

Values are per latent dimension by default (``per_dim=True``). By default
they are computed in latent space. To express them as densities on the
data manifold, pass ``log_det_flow`` (the flow's ``log|det dz/du|``) and
``logdet_M`` (the pullback metric's log-determinant, from
:doc:`principal_component_flows`); ``predictive_manifold_log_prob`` applies
the same change of variables to any conditional log-density.

Trajectory measures
-------------------

Distances in latent space do not correspond to distances in data space. The
following functions measure trajectories with the geometry induced by the
decoder:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Function
     - Measure
   * - ``stretch_weighted_path_length``
     - Approximate ambient path length on an orthogonal (PCF) latent space,
       weighting each latent step by per-coordinate stretches of shape
       ``(d,)``, ``(batch, d)``, ``(time, d)``, or ``(batch, time, d)``.
       Optionally returns per-step and per-coordinate lengths.
   * - ``pullback_path_length``
     - Path length along bottleneck coordinates ``u``, from precomputed
       pullback metrics ``M_traj`` or by integrating the speed through a
       ``decoder`` (midpoint rule with ``num_substeps`` per segment).
   * - ``trajectory_straightness``
     - From a path length and the corresponding chord length, returns
       ``straightness`` (chord / path, in [0, 1]) and ``tortuosity``
       (path / chord).

.. code-block:: python

   stretches = torch.ones(d)  # e.g. mean stretches from latent_stretch
   path = nf.stretch_weighted_path_length(future, stretches)
   chord = nf.stretch_weighted_path_length(future[:, [0, -1]], stretches)
   shape = nf.trajectory_straightness(path, chord)

Computing the chord with the same weighting, from the first and last
states, keeps the two lengths comparable.
