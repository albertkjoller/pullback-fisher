# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0.0, minor versions may change the API, with a
deprecation period where possible.

## [Unreleased]

Early development (0.0.1): the API may still change without a deprecation period until 0.1.0.

### Added
- `Wrapped`: pushes the tangent distribution of a `TangentEstimator` onto the manifold with an approximate exponential
  map. `Wrapped(LaplaceApproximation(...))` is the wrapped Laplace approximation of Hartmann et al. Draws whose
  exponential map did not converge are flagged (`sample(..., return_diagnostics=True)`). `WrappedDistribution` and the
  maps behind it are in `pullfish.distributions` and `pullfish.geometry` (`approx_expmap`, `approx_logmap`,
  `GaussNewtonSettings` and the log-determinants of the log map). Requires `jax>=0.5.0` and `matfree>=0.5.1`.
- `LaplaceApproximation`: the Laplace approximation with the pullback Fisher metric, a Gaussian centred at the trained
  parameters, with `log_prob` and a closed-form `entropy`. `TangentEstimator` is the base class for new methods of this
  kind, and `pullfish.distributions` holds the distributions behind them (`Laplace`).
- `KernelDiffusion`: diffusion on the kernel of the Jacobian, for any model `apply_fn(params, X)` with a parameter
  pytree, with diffrax SDE solvers (Euler–Heun by default, or Heun, SPaRK, Euler–Maruyama); `differentiable=True`
  for gradients through the chains; `sample` (end points only), `sample_paths` (whole chains, thinned with `save_every`), `predict`,
  `predict_proba`, `posterior_predictive`. Its `decomposition="auto"` is the eigendecomposition, the fastest.
- Likelihoods: Bernoulli, categorical, Gaussian with known and with learned variance, with links from the usual model
  outputs (logits, means) to natural parameters.
- Matrix-free geometry: `PullbackManifold` and `LocalGeometry`, with SVD, eigendecomposition and low-rank Lanczos
  decompositions of the whitened Jacobian.
- Subspaces: inference over all parameters or a subset of them (`subspace=`, e.g. `IndexSubspace.from_pytree_mask`).
- Predictions from given draws: `posterior_predictive`, `predict_proba` and `predict` take `samples=` (draws from
  `sample`), so one set of draws serves several inputs; with a `key` instead they draw through `sample`.
- Compiled estimator methods with jit: `sample`, `sample_paths` and the predictions each run as compiled programs; `chunk_size` draws in calls of a fixed size, so any `num_samples` reuses one compilation.
