<div align="center">

<img src="docs/figures/antsnormalizingflows-banner.png" alt="ANTsNormalizingFlows — conceptual illustration of a Gaussian point cloud, deformation mesh, tabular data, a time series, a brain, a heart, and lungs" width="100%" />

<!-- AI-generated conceptual artwork; not an ANTsNormalizingFlows inference result. -->

# ANTsNormalizingFlows

### Normalizing flows with PyTorch, powered by ANTsX

Density estimation · Generative modeling · Conditional flows · 1-D, 2-D & 3-D Glow · Diffeomorphic flows · Principal component flows · Latent dynamics

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0%20%26%20MIT-blue.svg)](LICENSE)
[![Test coverage](https://raw.githubusercontent.com/ANTsX/ANTsNormalizingFlows/coverage-badge/coverage.svg)](https://github.com/ANTsX/ANTsNormalizingFlows/actions/workflows/pytest.yaml)

[Documentation](https://antsnormalizingflows.readthedocs.io/en/latest/) · [Examples](examples/README.md) · [API guide](https://antsnormalizingflows.readthedocs.io/en/latest/api.html) · [Citation](#citation)

</div>

---

**ANTsNormalizingFlows provides PyTorch building blocks for density estimation and generative modeling.** Compose transformations, fit probability densities to observations, and generate samples from learned models, from feature vectors to volumetric data.

The package builds on [normflows](https://github.com/VincentStimper/normalizing-flows) by Vincent Stimper and collaborators, extending it with convolutional flows for signals, images, and volumes. It is part of the [ANTsX](https://github.com/ANTsX) ecosystem and supplies flow components used by [ANTsTorch](https://github.com/ANTsX/ANTsTorch/). The Python package and import name is **`antsnormflows`**.

## What you can do

| Area | Capabilities | Start here |
| --- | --- | --- |
| **Vector density models** | Real NVP, affine autoregressive flows, neural spline flows, planar, radial, residual, and diffeomorphic transformations | [Training tutorial](https://antsnormalizingflows.readthedocs.io/en/latest/getting_started.html) |
| **Diffeomorphic flows** | Smooth ODE-based stationary and non-stationary velocity blocks (`rk4`, `midpoint`, `euler`), exact or Hutchinson `log_det`, L2/H1 geodesic energy and inverse-consistency regularizers, `BijectiveDiffeomorphicFlow` | [Diffeomorphic flows](#diffeomorphic-flows) |
| **Signals & periodic data** | 1-D coupling and Glow blocks, circular padding, circular spline flows | [1-D convolutional example](examples/conv_flow_1d.ipynb) |
| **Images & volumes** | 2-D and 3-D Glow blocks, multiscale models, per-axis squeezing, spatial/temporal kernels | [3-D Glow](examples/glow_3d.ipynb) · [Factorized 3-D Glow](examples/factorized_glow_3d.ipynb) |
| **Conditional modeling** | Context-conditioned affine and spline models, class-conditional multiscale flows | [Example guide](examples/README.md) |
| **Principal component flows** | Orthogonality (PCF) penalty for any bijective flow, per-coordinate stretch estimates for ordering latent axes, exact Riemannian (injective) PCF on a learned decoder manifold | [Principal component flows](#principal-component-flows) |
| **Latent dynamics** | Conditional transition flows over latent trajectories, causal history encoders, JEPA-style objectives, counterfactual rollouts, predictive surprise, trajectory length and straightness | [Latent dynamics](#latent-dynamics) |
| **Training & evaluation** | Likelihood and divergence objectives, sampling, latent transforms, checkpoint saving and loading | [Training conventions](https://antsnormalizingflows.readthedocs.io/en/latest/training.html) |

Layer support varies by direction and objective. For example, radial flows do not implement an inverse, and planar flows support an inverse only for the leaky-ReLU variant. Use compatible layers for likelihood training and density evaluation.

## Installation

Requires **Python 3.10+**, **NumPy**, and **PyTorch**. A GPU is optional. From a terminal:

```bash
git clone https://github.com/ANTsX/ANTsNormalizingFlows.git
cd ANTsNormalizingFlows
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows, activate the environment with `.venv\Scripts\activate` in Command Prompt. For a particular accelerator configuration, install the appropriate PyTorch build before installing this package.

For a direct installation without a working checkout:

```bash
python -m pip install git+https://github.com/ANTsX/ANTsNormalizingFlows.git
```

See the [installation guide](https://antsnormalizingflows.readthedocs.io/en/latest/installation.html) for optional dependencies and environment checks.

## Quick start

Train a small Real NVP model on a synthetic two-dimensional Gaussian mixture, then evaluate densities and draw samples. This example runs on CPU and requires no external data or pretrained weights.

```python
import torch
import antsnormflows as nf

torch.manual_seed(42)
base = nf.distributions.base.DiagGaussian(2)
flows = []
for _ in range(4):
    conditioner = nf.nets.MLP([1, 64, 64, 2], init_zeros=True)
    flows.append(nf.flows.AffineCouplingBlock(conditioner))
    flows.append(nf.flows.Permute(2, mode="swap"))

model = nf.NormalizingFlow(base, flows)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
centers = torch.tensor([[-2.0, 0.0], [2.0, 0.0]])

model.train()
for step in range(100):
    labels = torch.randint(2, (128,))
    x = centers[labels] + 0.5 * torch.randn(128, 2)
    optimizer.zero_grad(set_to_none=True)
    loss = model.forward_kld(x)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite training loss")
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    samples, sample_log_prob = model.sample(256)
    log_prob = model.log_prob(samples)
    reconstructed = model(model.inverse(samples))

print("Sample shape:", tuple(samples.shape))  # (256, 2)
print("Log-density shape:", tuple(log_prob.shape))  # (256,)
print("Round-trip error:", (samples - reconstructed).abs().max().item())
```

`forward_kld(x)` returns the mean negative log-likelihood for observations. `sample(n)` returns samples and their log densities; `log_prob(x)` evaluates one log density per observation. This short training run illustrates the API; it does not establish convergence.

For `NormalizingFlow`, `model(z)` maps latent coordinates to data and `model.inverse(x)` maps data to latent coordinates. `MultiscaleFlow` has a different calling convention: `model(x)` returns per-observation negative log-likelihoods. See the [complete tutorial](https://antsnormalizingflows.readthedocs.io/en/latest/getting_started.html) for validation and checkpoint examples.

## Run the examples

From the repository root:

```bash
python -m pip install -e '.[examples]'
python -m jupyterlab examples
```

The [example guide](examples/README.md) describes the notebooks, data requirements, and command-line VAE scripts. Start with the synthetic [1-D convolutional](examples/conv_flow_1d.ipynb), [3-D Glow](examples/glow_3d.ipynb), or [factorized 3-D Glow](examples/factorized_glow_3d.ipynb) notebooks for short CPU-compatible training and reconstruction checks. The legacy Glow and VAE examples download CIFAR-10 and MNIST, respectively.

Convolutional tensors use channels-first layouts: `(batch, channels, length)`, `(batch, channels, height, width)`, or `(batch, channels, depth, height, width)`. Before sampling from a `MultiscaleFlow`, call `inverse_and_log_det` on a representative batch to populate its shape cache, including after loading a checkpoint. See the [example API notes](examples/README.md#current-api-details) for further conventions.

## Principal component flows

A flow's latent coordinates are not identifiable: any volume-preserving rotation of the latent space yields the same density. *Principal component flows* (PCFs; [Cunningham, Cobb & Jha, ICML 2022](https://proceedings.mlr.press/v162/cunningham22a.html)) remove this ambiguity by encouraging the rows of the encoder Jacobian `dz/dx` to be orthogonal, so that each latent coordinate follows a principal manifold of the data. `nf.utils.pcf_penalty` returns the non-negative penalty `-I_hat(x)` for each observation; it is zero exactly when the rows are orthogonal.

Continuing the quick start model:

```python
alpha = 0.1  # weight of the orthogonality penalty

model.train()
for step in range(100):
    x = centers[torch.randint(2, (128,))] + 0.5 * torch.randn(128, 2)
    optimizer.zero_grad(set_to_none=True)
    nll = model.forward_kld(x)
    pcf = nf.utils.pcf_penalty(model, x, num_dims=2).mean()  # exact for 2-D latents
    loss = nll + alpha * pcf
    loss.backward()
    optimizer.step()

model.eval()
z, stretch = nf.utils.latent_stretch(model, x, num_probes=64)
order = stretch[0].mean(dim=0).argsort(descending=True)  # principal ordering of latent axes
```

- **Any bijective flow.** `pcf_penalty` works with `NormalizingFlow`, `ConditionalNormalizingFlow` (pass `context`), `MultiscaleFlow`, and `ConvFlow1d`. `MultiscaleFlow.pcf_regularizer(x)` is a shortcut for the same penalty.
- **Cost control.** For high-dimensional latents, the sum over coordinates is estimated without bias by sampling `num_dims` coordinates per level, at one vector-Jacobian product each; `num_levels` samples a subset of multiscale levels. When the encoding has already been computed (for example, inside a `DistributedDataParallel` forward pass), use `pcf_penalty_from_latents(x, z, log_det)` to share it with the likelihood.
- **Ordering latent axes.** Latent variances are close to 1 after training and carry no ordering. `latent_stretch` estimates the image-space stretch of every latent coordinate with Rademacher (Hutchinson) probes, and ranking coordinates by their mean stretch gives the flow's principal ordering.
- **Batch independence.** The estimators assume that samples are processed independently, so layers that use batch statistics in training mode (`BatchNorm`) are rejected. Use `ActNorm` or put those layers in evaluation mode.

**Injective (Riemannian) PCF.** For data on a lower-dimensional manifold learned by a frozen, smooth decoder `f: R^d -> R^D`, `nf.utils` provides the exact two-stage injective formulation. `pullback_metric` computes `M(u) = J_f(u)^T J_f(u)`, `factorize_pullback_metric` factors it, and `riemannian_pcf_penalty` returns the exact manifold log-likelihood and orthogonality penalty for a bijective flow on the bottleneck coordinates `u`, without Monte Carlo variance. `BijectiveSplineFlow` (rational-quadratic splines) and `BijectiveDiffeomorphicFlow` (globally smooth C∞ diffeomorphic ODE blocks) are both compatible with the `torch.func` transforms these functions use.

```python
# decoder: frozen map R^d -> R^D; u: (N, d) bottleneck coordinates
d = u.shape[1]
flow = nf.utils.BijectiveSplineFlow(dim=d)
M = nf.utils.pullback_metric(decoder, u)         # (N, d, d)
A, A_inv, logdet_M, cond = nf.utils.factorize_pullback_metric(M)

log_pM, neg_I_hat = nf.utils.riemannian_pcf_penalty(flow, u, A_inv, logdet_M)
loss = (-log_pM + 0.1 * neg_I_hat).mean() / d
```

`riemannian_pcf_diagnostics` reports the encoder and decoder orthogonality measures and the ambient contour stretches of a trained flow.

## Diffeomorphic flows

Inspired by Deep Diffeomorphic Normalizing Flows ([Salman et al., 2018](https://arxiv.org/abs/1810.03256)) and LDDMM, `DiffeomorphicFlow` parameterizes an invertible transformation as the exponential map `Exp(v)` of a smooth neural velocity field integrated over `t in [0, 1]`, with inversion given by integrating `-v`. `NonStationaryDiffeomorphicFlow` composes `K` independent velocity blocks, and `SmoothVelocityMLP` provides C∞ (`tanh`, `silu`, `gelu`, `softplus`) unconditional or context-conditioned velocity fields initialized at the identity.

```python
import torch
import antsnormflows as nf

base = nf.distributions.base.DiagGaussian(4)
flow_block = nf.flows.NonStationaryDiffeomorphicFlow(
    dim=4, num_blocks=4, hidden_dims=(32, 32), num_steps=8, integrator="rk4"
)
model = nf.NormalizingFlow(base, [flow_block])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

x = torch.randn(64, 4)
optimizer.zero_grad(set_to_none=True)
nll = model.forward_kld(x)
geo = nf.utils.geodesic_energy(model, x, jacobian_weight=0.05).mean()
ic = nf.utils.inverse_consistency_penalty(model, x, squared=True).mean()
loss = nll + 0.01 * geo + 0.01 * ic
loss.backward()
optimizer.step()
```

- **Integrators and `log_det`.** `DiffeomorphicFlow` defaults to 4th-order Runge-Kutta (`rk4`) and also supports `midpoint` and `euler`. With `log_det_method="auto"`, it computes exact `torch.func` Jacobians/traces for `d <= 32` (`exact_max_dim`) and switches to Hutchinson trace estimation for higher dimensions; `taylor1` and the corrected second-order Mercator expansion `taylor2` are also available for `euler`.
- **Geometric regularizers.** `nf.utils.geodesic_energy` penalizes L2 velocity kinetic energy along the flow trajectory and optionally adds an H1 Jacobian-Frobenius smoothness term (`jacobian_weight > 0`). `nf.utils.inverse_consistency_penalty` penalizes round-trip error, and `nf.utils.diffeomorphic_diagnostics` summarizes both.
- **Riemannian PCF & DCA drop-in.** `nf.utils.BijectiveDiffeomorphicFlow` implements the same `inverse_and_log_det` / `forward_and_log_det` / `init_actnorm` interface as `BijectiveSplineFlow` with global C∞ smoothness for `riemannian_pcf_penalty`, `riemannian_pcf_diagnostics`, and `riemannian_dca` operations such as `optimize_pullback_geodesic`.

## Latent dynamics

The `antsnormflows.dynamics` module models how latent states evolve over time, for example, longitudinal scans or motion sequences encoded by a flow. `LatentTransitionFlow` is a conditional spline flow for the exact transition density `p(z[t+dt] | z[t-k..t], dt, a[t])`. It conditions on a latent history (last state, MLP window, GRU, or causal dilated TCN), the time step, and optional actions or covariates. By default, it models the increment `z[t+dt] - z[t]`, so an untrained model predicts that the state stays where it is.

```python
d = 8
transition = nf.LatentTransitionFlow(latent_dim=d, history_encoder="tcn", history_len=4)
optimizer = torch.optim.Adam(transition.parameters(), lr=1e-3)

z_seq = torch.cumsum(0.1 * torch.randn(32, 12, d), dim=1)  # (batch, time, latent_dim)
for step in range(50):
    optimizer.zero_grad(set_to_none=True)
    log_p = transition.sequence_log_prob(z_seq, dt_seq=1.0)  # (batch, time - 1)
    loss = -log_p.mean() / d
    loss.backward()
    optimizer.step()

transition.eval()
with torch.no_grad():
    future = transition.rollout(z_seq[:, :4], steps=8, dt=1.0, lock_dims=[0, 1])
    surprise = nf.predictive_surprise(transition, z_seq[:, 4], z_seq[:, :4], dt=1.0)
```

- **Rollouts.** `rollout` generates deterministic or stochastic multi-step trajectories. `lock_dims` holds selected coordinates (for example, static traits) at their initial values to produce individualized counterfactual trajectories.
- **JEPA-style training.** `jepa_predictive_loss` and `combined_world_model_loss` add a latent prediction loss to the conditional likelihood. `create_ema_copy` and `update_ema` maintain an exponential-moving-average target encoder.
- **Surprise.** `predictive_surprise` compares the individualized predictive density with the static population density and returns predictive surprise, static surprise, and information gain. Pass `log_det_flow` and `logdet_M` to express these on the data manifold rather than in latent space.
- **Trajectory measures.** `stretch_weighted_path_length` approximates ambient path length on an orthogonal (PCF) latent space from per-coordinate stretches. `pullback_path_length` integrates the exact pullback metric or a decoder along the path, and `trajectory_straightness` returns straightness and tortuosity.

## Documentation & development

- **[Documentation](https://antsnormalizingflows.readthedocs.io/en/latest/)** — installation, training, examples, and API reference.
- **[Training conventions](https://antsnormalizingflows.readthedocs.io/en/latest/training.html)** — objectives, tensor shapes, numerical considerations, and resumable checkpoints.
- **[Contributing](CONTRIBUTING.md)** — contribution and licensing guidelines.
- **[GitHub Issues](https://github.com/ANTsX/ANTsNormalizingFlows/issues)** — questions and bug reports; include a minimal example and package versions.

Install the relevant extras to run the tests or build the documentation:

```bash
python -m pip install -e '.[test,docs]'
python -m pytest
python -m sphinx -b html docs /tmp/antsnormflows-docs
```

## License & acknowledgments

ANTsX contributions are licensed under Apache 2.0. Original code inherited from `normflows` retains its MIT license; see [LICENSE](LICENSE) for details. We acknowledge Vincent Stimper and the `normflows` contributors for the original implementation.

## Citation

If you use `antsnormflows`, please cite the corresponding papers:

* Stimper et al. (2023). *normflows: A PyTorch Package for Normalizing Flows*.
  Journal of Open Source Software, 8(86), 5361,
  [JOSS](https://doi.org/10.21105/joss.05361).

    <details>
    <summary>BibTeX</summary>

    ```bibtex
    @article{Stimper2023,
      author = {Stimper, Vincent and Liu, David and Campbell, Andrew and Berenz, Vincent and Ryll, Lukas and Schölkopf, Bernhard and Hernández-Lobato, José Miguel},
      title = {normflows: A PyTorch Package for Normalizing Flows},
      journal = {Journal of Open Source Software},
      volume = {8},
      number = {86},
      pages = {5361},
      publisher = {The Open Journal},
      doi = {10.21105/joss.05361},
      url = {https://doi.org/10.21105/joss.05361},
      year = {2023}
    }
    ```

    </details>

* Tustison et al. (2026). *Deep Computational Anatomy via Latent-Aligned Multiview
  Normalizing Flows*. [bioRxiv](https://www.biorxiv.org/content/10.64898/2026.05.05.723039v1).

  <details>
  <summary>BibTeX</summary>

  ```bibtex
  @article{Tustison2026.05.05.723039,
    author = {Tustison, Nicholas James and Avants, Brian B. and Cook, Philip A. and Gee, James C. and Stone, James R.},
    title = {Deep Computational Anatomy via Latent-Aligned Multiview Normalizing Flows},
    elocation-id = {2026.05.05.723039},
    year = {2026},
    doi = {10.64898/2026.05.05.723039},
    publisher = {Cold Spring Harbor Laboratory},
    url = {https://www.biorxiv.org/content/early/2026/05/10/2026.05.05.723039},
    eprint = {https://www.biorxiv.org/content/early/2026/05/10/2026.05.05.723039.full.pdf},
    journal = {bioRxiv}
  }
  ```
  </details>

