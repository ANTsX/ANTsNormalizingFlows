Principal component flows
=========================

The latent coordinates of a normalizing flow are not identifiable. Any
volume-preserving transformation of the latent space, such as a rotation,
gives another flow with the same density, so an individual latent
coordinate has no particular meaning. *Principal component flows* (PCFs)
address this by adding a regularizer that makes the flow's contours follow
the principal manifolds of the data (`Cunningham, Cobb & Jha, ICML 2022
<https://proceedings.mlr.press/v162/cunningham22a.html>`_).

ANTsNormalizingFlows provides two forms of the regularizer:

* a stochastic penalty for any bijective flow on the data space, in
  :mod:`antsnormflows.utils.pcf`;
* an exact penalty for a bijective flow on the bottleneck of a frozen
  decoder, for data on a lower-dimensional manifold, in
  :mod:`antsnormflows.utils.riemannian_pcf`.

The PCF penalty
---------------

Let ``z = h(x)`` be the encoder of the flow and ``g_k = dz_k/dx`` the rows of
its Jacobian. With each latent coordinate as its own partition, the PCF
surrogate is

.. math::

   \hat{I}(x) = \log \left|\det \frac{\partial z}{\partial x}\right|
              - \sum_k \log \lVert g_k \rVert \le 0 .

By Hadamard's inequality, :math:`\hat{I}(x) = 0` exactly when the rows
:math:`g_k` are orthogonal. ``pcf_penalty``
returns the non-negative penalty :math:`-\hat{I}(x)` for each observation,
and training minimizes

.. math::

   -\log p(x) + \alpha \, \bigl(-\hat{I}(x)\bigr).

The following continues the model from :doc:`getting_started`:

.. code-block:: python

   alpha = 0.1  # weight of the orthogonality penalty

   model.train()
   for step in range(200):
       x = draw_data(256)
       optimizer.zero_grad(set_to_none=True)
       nll = model.forward_kld(x)
       pcf = nf.utils.pcf_penalty(model, x, num_dims=2).mean()
       loss = nll + alpha * pcf
       loss.backward()
       optimizer.step()

Choose ``alpha`` by monitoring both terms on held-out data. A large weight
makes the contours more orthogonal at the cost of likelihood.

Supported models
~~~~~~~~~~~~~~~~

``pcf_penalty`` works with any model whose ``inverse_and_log_det(x)`` maps
data to latents and returns ``(z, log|det dz/dx|)``:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Model
     - Notes
   * - ``NormalizingFlow``
     - Vector latents.
   * - ``ConditionalNormalizingFlow``
     - Pass ``context=``. The Jacobian is taken with respect to ``x`` at
       fixed context.
   * - ``MultiscaleFlow``
     - Latents are a list of levels, sampled level by level.
       ``model.pcf_regularizer(x)`` is a shortcut for the same penalty.
   * - ``ConvFlow1d``
     - Channels-first signals.

Cost and variance
~~~~~~~~~~~~~~~~~

Each row :math:`g_k` costs one vector-Jacobian product through the encoder,
and an image or volume has far too many latent coordinates to compute them
all. The sum over coordinates is therefore estimated without bias by
stratified sampling:

* ``num_dims`` coordinates are drawn within each level, independently for
  each observation, and the level's contribution is scaled by
  ``level size / num_dims``. When ``num_dims`` is at least the size of a
  level, that level is computed exactly, with no variance. In the example
  above, ``num_dims=2`` makes the two-dimensional penalty exact.
* ``num_levels`` draws a random subset of multiscale levels per call,
  weighting them to keep the estimate unbiased. Fewer levels use less memory
  and time.
* ``create_graph`` keeps the graph of the vector-Jacobian products so that
  the penalty can be differentiated with respect to the parameters. It
  defaults to ``model.training``; leave it off when you only evaluate the
  penalty.

When the training step already computes ``z, log_det =
model.inverse_and_log_det(x)`` with ``x.requires_grad_(True)``, use
``pcf_penalty_from_latents`` to reuse that
encoding for the likelihood and the penalty. This also keeps the penalty
inside the forward pass of a ``DistributedDataParallel`` model, so that
gradient synchronization covers it.

Batch independence
~~~~~~~~~~~~~~~~~~

A single vector-Jacobian product serves the whole batch, which is valid
only if the flow processes each observation independently. Layers that use
batch statistics in training mode, such as ``BatchNorm``, couple the
observations and are rejected with a ``ValueError``. Use ``ActNorm``, put
those layers in evaluation mode, or use the flow ``BatchNorm`` with
``detach_stats=True``.

Ordering latent coordinates
---------------------------

After training, latent coordinates are close to unit variance, so their
variances carry no ordering. The image-space stretch of each coordinate
does. ``latent_stretch`` estimates all row
norms :math:`\lVert g_k \rVert` at once with Rademacher (Hutchinson) probes,
one Jacobian-vector product per probe, and returns the stretch
:math:`1 / \lVert g_k \rVert` of every coordinate:

.. code-block:: python

   model.eval()
   x = draw_data(1024)
   z, stretch = nf.utils.latent_stretch(model, x, num_probes=64)
   order = stretch[0].mean(dim=0).argsort(descending=True)

``z`` and ``stretch`` are lists with one tensor per level; a
``NormalizingFlow`` has a single level. The relative error of each estimate
is about :math:`\sqrt{2 / \text{num\_probes}}`. When the rows are orthogonal,
the stretch equals the norm of the decoder column :math:`dx/dz_k`, so
ranking coordinates by their mean stretch over a population gives the
flow's principal ordering. Without the PCF penalty, the stretch only
approximates the column norm.

Injective (Riemannian) PCF
--------------------------

For data on a manifold of dimension ``d`` embedded in a space of dimension
``D``, the injective PCF of Cunningham et al. is trained in two stages. A
smooth decoder :math:`f: \mathbb{R}^d \to \mathbb{R}^D`, for example the
decoder of an autoencoder, is trained first and then frozen. A bijective
flow :math:`h` is then trained on the bottleneck coordinates
:math:`u \in \mathbb{R}^d`, using the pullback metric of the decoder,

.. math::

   M(u) = J_f(u)^\top J_f(u) = A(u)^\top A(u),

so that the density and the orthogonality penalty refer to the ambient
space rather than to the bottleneck. Because ``d`` is small, these
quantities are computed exactly, without Monte Carlo variance.

.. code-block:: python

   # decoder: frozen map R^d -> R^D; u: (N, d) bottleneck coordinates
   d = u.shape[1]
   flow = nf.utils.BijectiveSplineFlow(dim=d)
   optimizer = torch.optim.Adam(flow.parameters(), lr=1e-3)

   M = nf.utils.pullback_metric(decoder, u)
   A, A_inv, logdet_M, cond = nf.utils.factorize_pullback_metric(M)

   for step in range(500):
       optimizer.zero_grad(set_to_none=True)
       log_pM, neg_I_hat = nf.utils.riemannian_pcf_penalty(flow, u, A_inv, logdet_M)
       loss = (-log_pM + 0.1 * neg_I_hat).mean() / d
       loss.backward()
       optimizer.step()

   diagnostics = nf.utils.riemannian_pcf_diagnostics(
       flow, u, A=A, A_inv=A_inv, logdet_M=logdet_M
   )

.. list-table:: Functions in ``antsnormflows.utils``
   :header-rows: 1
   :widths: 35 65

   * - Function
     - Purpose
   * - ``pullback_metric``
     - Computes :math:`M(u)` for each observation with forward-mode
       Jacobian-vector products, or central finite differences. Returns
       float64 tensors of shape ``(N, d, d)`` on the CPU. The decoder must
       process observations independently.
   * - ``factorize_pullback_metric``
     - Returns ``A``, ``A_inv``, ``logdet_M``, and the condition number of
       each metric. Small eigenvalues are floored for stability.
   * - ``BijectiveSplineFlow``
     - Rational-quadratic spline flow on :math:`\mathbb{R}^d` with a fixed
       standard Gaussian prior, compatible with ``torch.func.vmap`` and
       ``jacrev``.
   * - ``riemannian_pcf_penalty``
     - Returns the ambient manifold log-density ``log_pM`` and the penalty
       ``neg_I_hat``, each of shape ``(N,)``. Without ``A_inv`` and
       ``logdet_M``, it reduces to the exact Euclidean PCF penalty.
   * - ``riemannian_pcf_diagnostics``
     - Reports the encoder and decoder orthogonality measures, the ambient
       contour stretches, and the alignment between contour tangents and
       principal directions.

The metric depends only on the frozen decoder, so compute ``M`` and its
factors once for the training set. The diagnostics return ``stretches`` as a
NumPy array of shape ``(N, d)``; averaged over observations, they can serve as
per-coordinate weights in :doc:`latent_dynamics`.
