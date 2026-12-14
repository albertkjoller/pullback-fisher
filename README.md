<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pullfish-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/pullfish-logo.svg">
    <img alt="pullfish" src="docs/pullfish-logo.svg" width="520">
  </picture>
</p>

# pullfish

![tests](https://github.com/albertkjoller/pullback-fisher/actions/workflows/tests.yml/badge.svg)

`pullfish` gives you the geometry that a model's predictions induce on the spaces they depend on, such as the model's
parameters or its internal representations. The current version implements it for the parameters: moving them,
$\boldsymbol{\theta}$, by a small step $\mathbf{v}$ changes the predictive distributions on the data by

$$\sum_n \mathrm{KL}\bigl(p(y \mid \mathbf{x}_n, \boldsymbol{\theta}) \,\|\, p(y \mid \mathbf{x}_n, \boldsymbol{\theta} + \mathbf{v})\bigr) \approx \tfrac{1}{2}\, \mathbf{v}^\top \mathbf{J}^\top \mathcal{I} \mathbf{J}\, \mathbf{v},$$

with $\mathbf{J}$ the model's Jacobian and $\mathcal{I}$ the Fisher information matrix on the output space of the
parametric model. This pullback Fisher metric (the generalized Gauss–Newton matrix) tells you which directions change the
predictions, and which leave them unchanged. `pullfish` computes with it, plus a prior term,
$\mathbf{G} = \mathbf{J}^\top \mathcal{I} \mathbf{J} + \alpha \mathbb{I}_K$ on the $K$ parameters. It provides
ready-made methods, such as posterior approximations for uncertainty quantification, and the geometry itself as a
building block: products with $\mathbf{G}$, its inverse and square root, its log-determinant, and projections onto
the directions that do or do not change the predictions. These are the ingredients of much more, such as
natural-gradient and Gauss–Newton optimization, sensitivity analysis, pruning and compression, or fine-tuning that
keeps chosen predictions fixed.

- **Any JAX model:** `apply_fn(params, X)` with a pytree of parameters, and a likelihood for its outputs (binary,
  categorical or Gaussian).
- **Scales to neural networks:** matrix-free, so no matrix the size of $\mathbf{J}$ or $\mathbf{G}$ needs to be formed
  (see [How it works](#how-it-works)).
- **A familiar interface:** estimators with `fit`, `sample` and `predict`, and everything jittable and vmappable.

## Installation

    pip install git+https://github.com/albertkjoller/pullback-fisher

or `uv add git+https://github.com/albertkjoller/pullback-fisher`. Requires Python 3.12 or newer; for a GPU, install
the matching JAX build ([JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Quickstart

Every method is an estimator: build it from a model, a likelihood and a prior, `fit` it at the trained parameters,
then sample or predict.

```python
import pullfish as pf

# mlp(params, X) -> logits, with params a pytree trained to the MAP; any estimator from Methods works the same way
estimator = pf.KernelDiffusion(mlp, "classification", prior_precision=1.0, num_steps=100).fit(params, X_train)

draws = estimator.sample(key, num_samples=100)          # a pytree like params, with a leading axis of 100
probs = estimator.predict_proba(X_test, samples=draws)  # (M, C) predictive class probabilities
probs = estimator.predict_proba(X_test, key, num_samples=100)  # or let the prediction draw them
```

The full script, with training, is [`examples/quickstart.py`](examples/quickstart.py):
`uv run --extra examples examples/quickstart.py`.

## Methods

| Estimator | Method | Adds |
|---|---|---|
| `LaplaceApproximation` | The Laplace approximation with the pullback Fisher metric | `log_prob`, `entropy` |
| `KernelDiffusion` | Diffusion on the kernel of the Jacobian (Roy et al., 2024) | `sample_paths`; options `step_size`, `num_steps`, `solver`, `differentiable` |
| `Wrapped` | Wraps a tangent estimator onto the manifold with an approximate exponential map; `Wrapped(LaplaceApproximation(...))` is the wrapped Laplace approximation (Hartmann et al., 2026) | `log_prob`, `entropy` (estimated from draws); option `solver_settings` |

All estimators share `fit`, `sample`, `predict`, `predict_proba` and `posterior_predictive`, and the options
`apply_fn`, `likelihood`, `prior_precision`, then by keyword `subspace`, `decomposition`, `rank`, `link` and
`geometry_options`, except `Wrapped`, which takes another estimator. The docstrings describe each option.

## Good to know

- **Likelihoods:** `"binary"`, `"classification"`, `"regression"`, `"heteroscedastic_regression"`, or an object such
  as `pf.GaussianLikelihoodKnownVariance(sigma=0.1)`. The model should output raw logits: no final sigmoid or softmax.
- **Pytrees or flat vectors:** draws come shaped like `params`, and `sample(..., flat=True)` gives a `(num_samples, K)`
  matrix in the order of `jax.flatten_util.ravel_pytree`. Computing `log_prob` and the predictions accept either form.
- **Part of the parameters:** `subspace=` approximates only some parameters (e.g. the last layer) and keeps the rest
  fixed.
- **Compilation and memory:** calls compile once per `num_samples`. Pass `chunk_size` to draw and predict in chunks of
  a fixed size: compiled once, and all draws are never held in memory at once.

## How it works

The methods use $\mathbf{G}$ only through a few quantities: the products $\mathbf{G}\mathbf{v}$ and
$\mathbf{G}^{-1}\mathbf{v}$, $\mathbf{G}^{-1/2}\mathbf{v}$ (to sample), $\log\lvert \mathbf{G} \rvert$ (for densities),
and projections onto the parameter directions that do or do not change the predictions. These come from
Jacobian-vector and vector-Jacobian products, which automatic differentiation computes without forming $\mathbf{J}$,
and from a decomposition of the whitened Jacobian, chosen with `decomposition=`: `"svd"` and `"eigh"` form a matrix of
the size of the Jacobian or of the smaller Gram matrix, while the low-rank `"lanczos"` (with `rank=`) forms no matrix
the size of $\mathbf{J}$ or $\mathbf{G}$, so it scales to large neural networks.

## Building on pullfish

The geometry is available directly, on flat parameter vectors. `PullbackManifold` combines a model, a likelihood and a
prior; its `get_local_geometry(theta, X)` gives the matrix-free operations at `theta`:

```python
from pullfish.linalg import project_to_kernel

geo = pf.PullbackManifold(predict_fn, pf.CategoricalLikelihood(3), prior_precision=1.0).get_local_geometry(theta, X)

geo.metric_v(v)                     # G v
geo.metric_power_v(v, power=-1.0)   # G^{-1} v, e.g. a natural-gradient step
geo.log_det_metric()                # log|G|
geo.J_pinv_v(r)                     # the Gauss–Newton step that changes the predictions by r
project_to_kernel(geo, v)           # the part of v that leaves the predictions unchanged
```

Here `predict_fn(theta, X)` returns the likelihood's natural parameters (e.g. logits). A new method that places a
distribution at the trained parameters should subclass `TangentEstimator`, and a new likelihood should subclass `ExponentialFamilyLikelihood`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Examples

[`examples/quickstart.py`](examples/quickstart.py), and one folder per method:
[`examples/laplace/`](examples/laplace/) and [`examples/kernel_diffusion/`](examples/kernel_diffusion/). They need the
`examples` extra: `uv sync --extra examples`.

## Citing

The methods implement published work. If you use one, cite its paper: each method's folder in
[`examples/`](examples/) gives the BibTeX entry.

## Contributing and license

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute. Changes are listed in [CHANGELOG.md](CHANGELOG.md). MIT licensed, see [LICENCE.txt](LICENCE.txt).