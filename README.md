<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pullfish-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/pullfish-logo.svg">
    <img alt="pullfish" src="docs/pullfish-logo.svg" width="520">
  </picture>
</p>

# pullfish

![tests](https://github.com/albertkjoller/pullback-fisher/actions/workflows/tests.yml/badge.svg)

`pullfish` is a JAX library for the geometry that a likelihood induces on the parameters of a differentiable model.
It pulls the Fisher information of the likelihood back through the model, giving the pullback Fisher (generalized
Gauss–Newton) metric on parameter space, and uses this geometry for uncertainty quantification.

(Almost) everything is matrix-free: the metric is never formed. It is used through Jacobian-vector products and a
decomposition of the whitened Jacobian (SVD, eigendecomposition, or low-rank Lanczos), so it scales to neural
networks. It works with any model written as `apply_fn(params, X)` with a pytree of parameters, and everything is
jittable and vmappable. Gradients through the samplers are opt-in where they cost extra (see each method's options).

## Installation

`pullfish` is not on PyPI yet; until then, install it from GitHub:

    pip install git+https://github.com/albertkjoller/pullback-fisher

or with uv:

    uv add git+https://github.com/albertkjoller/pullback-fisher

Python 3.12 or newer. For a GPU, install the matching JAX build (see the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Quickstart

Every method in `pullfish` is an estimator with the same interface: build it from a model, a likelihood and a prior,
`fit` it around the trained parameters, then draw parameters from it or predict with it.

```python
import pullfish as pf

# any model: apply_fn(params, X) -> logits, with params a pytree, trained to the MAP
estimator = pf.KernelDiffusion(mlp, "classification", prior_precision=1.0, num_steps=100)  # any estimator, see Methods
estimator = estimator.fit(params, X_train)  # fit returns the fitted estimator

draws = estimator.sample(key, num_samples=100)  # a pytree like params, with a leading axis of 100
probs = estimator.predict_proba(X_test, samples=draws)  # (M, C) predictive class probabilities

# or, when the draws themselves are not needed, let the prediction draw them:
probs = estimator.predict_proba(X_test, key, num_samples=100)
```

The full script, including training, is [`examples/quickstart.py`](examples/quickstart.py) and can be run by `uv run --extra examples examples/quickstart.py`.

### The shared interface

Every estimator has:

- `fit(params, X)`: returns the fitted estimator (a new object; estimators are immutable).
- `sample(key, num_samples)`: parameter draws, as a pytree like `params` with a leading axis.
- `posterior_predictive(X, samples=draws)`: predictive mean and variance, averaged over the draws, for every
  likelihood. `predict` gives the most likely class (classification) or the predictive mean (regression), and
  `predict_proba` the class probabilities (classification only). Pass draws from `sample` to reuse them across
  inputs, or a `key` and `num_samples` to draw them through `sample` on the fly. Both give the same result for the
  same key.

and takes the same options: `apply_fn`, `likelihood` and `prior_precision` (positional), then, by keyword,
`subspace` (approximate only some of the parameters), `decomposition` and `rank` (how the whitened Jacobian is
decomposed), `link` and `geometry_options`. Each method adds its own options after these, also by keyword.

**Draws as pytrees or flat vectors.** `sample` returns draws shaped like `params`, with a leading axis of
`num_samples` on every array; `sample(..., flat=True)` returns one `(num_samples, K)` matrix instead. To convert
between the two, use JAX's `ravel_pytree`, which orders the parameters the same way:

```python
from jax.flatten_util import ravel_pytree

flat, unravel = ravel_pytree(params)                        # pytree -> (K,) vector, and the way back
draws_tree = jax.vmap(unravel)(draws_flat)                  # (num_samples, K) -> pytree of draws
draws_flat = jax.vmap(lambda p: ravel_pytree(p)[0])(draws)  # pytree of draws -> (num_samples, K)
```

The predictions accept draws in either form (using the argument `samples=`).

Likelihoods: `"binary"` (one logit), `"classification"` (C logits), `"regression"` (the mean),
`"heteroscedastic_regression"` (the mean and a raw noise level), or a likelihood object such as
`pf.GaussianLikelihoodKnownVariance(sigma=0.1)`. Logits are raw scores: the model must not apply a final sigmoid or
softmax, since probabilities would be taken as logits without an error. `pullfish` supports exponential-family likelihoods only: the
geometry is computed in their natural parameters, where the Fisher information has a closed form and the pullback
Fisher equals the generalized Gauss–Newton matrix. To add one, subclass
`pullfish.likelihoods.ExponentialFamilyLikelihood` (see [CONTRIBUTING.md](CONTRIBUTING.md)).

Each call is compiled on first use, once per `num_samples` (and input shape). To use many different `num_samples`, or
to bound memory for large models, pass `chunk_size`: draws and predictions then run in calls of that fixed size,
compiled once. With a `key` and a `chunk_size`, the predictions draw one chunk at a time, so all draws are never held
in memory at once.

## Methods

| Estimator | Method | Adds to the shared interface |
|---|---|---|
| `KernelDiffusion` | Diffusion on the kernel of the Jacobian (Roy et al., 2024) | `sample_paths` for whole chains (`save_every=k` keeps every k-th step); `step_size`, `num_steps`, `solver` (default `"euler_heun"`, a Stratonovich solver from diffrax), `differentiable=True` to backpropagate through the chains; `decomposition="auto"` is `"eigh"`, the fastest |

**Kernel diffusion.** Each step moves along the kernel of the Jacobian, so it keeps the predictions on the training
data to first order. The steps are not projected back onto the set of parameters with the trained predictions, so
long chains with large steps drift slowly off it.

**Lower-level API.** The estimators are built from parts that you can also use directly, for example to develop a
new method. `PullbackManifold` combines a model, a likelihood and a prior; its `get_local_geometry(theta, X)` returns
a `LocalGeometry` with matrix-free products with the Jacobian and the metric at the parameters `theta`. The function
behind `KernelDiffusion` is `diffuse_on_kernel`. These work on flat parameter vectors rather than pytrees.

## Examples

- [`examples/quickstart.py`](examples/quickstart.py): train an MLP classifier, fit an estimator and predict.
- One folder per method, e.g. [`examples/kernel_diffusion/`](examples/kernel_diffusion/): from a 2D toy problem to an
  MLP classifier.

The examples need the `examples` extra: `uv sync --extra examples`.

## Citing

The methods in `pullfish` are implementations of published work. If you use one, cite the paper it comes from:

| Method | Paper |
|---|---|
| `KernelDiffusion` | Roy et al., *Reparameterization invariance in approximate Bayesian inference*, NeurIPS 2024 ([arXiv:2406.03334](https://arxiv.org/abs/2406.03334)) |

```bibtex
@inproceedings{roy2024reparameterization,
  title     = {Reparameterization invariance in approximate {B}ayesian inference},
  author    = {Roy, Hrittik and Miani, Marco and Ek, Carl Henrik and Hennig, Philipp and
               Pf{\"o}rtner, Marvin and Tatzel, Lukas and Hauberg, S{\o}ren},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024},
}
```

To cite the software itself, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository").

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## License

MIT, see [LICENCE.txt](LICENCE.txt).
