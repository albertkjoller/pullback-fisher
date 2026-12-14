# Contributing

Thanks for your interest in pullfish. Bug reports, questions and pull requests are welcome.

## Reporting bugs and asking questions

Open an [issue](https://github.com/albertkjoller/pullback-fisher/issues). For a bug, include a minimal script that
reproduces it, the error message, and your versions of Python, JAX and pullfish (`pullfish.__version__`).

## Development setup

The project uses [uv](https://docs.astral.sh/uv/).

    git clone https://github.com/albertkjoller/pullback-fisher.git
    cd pullback-fisher
    uv sync --dev --extra examples

Run the tests (in double precision, set in `tests/conftest.py`), the linter and the formatter:

    uv run pytest
    uv run ruff check .
    uv run ruff format .

The lint and format rules are set in `pyproject.toml` under `[tool.ruff]`; CI runs the same checks.

## Pull requests

- Open an issue first for larger changes, so the design can be discussed before you write the code.
- Keep each pull request to one change, with tests for new behaviour.
- Public functions and classes have docstrings with their arguments, shapes and return values.
- From 0.1.0 on, the public API only grows: new arguments get defaults, and renaming or removing anything needs a
  deprecation period.
- Add a line under "Unreleased" in [CHANGELOG.md](CHANGELOG.md).

## Ideas for contributions

- **Representation space.** The geometry is built for a model's parameters. The same construction applies to other
  coordinates, such as a representation fed to a fixed head, `predict_fn(z, X) = head(z)`, possibly without data.
  Supporting and testing this (in `PullbackManifold` and the estimators) would be a welcome addition.
- **Multi-output regression.** The Gaussian likelihoods take one output per data point. A Gaussian with independent
  outputs is still an exponential family, so it fits the existing structure (see "Adding a likelihood" below).

## Adding a likelihood

Likelihoods are exponential families in canonical form,

$$
\log p(y \mid \boldsymbol{\eta}) = \log h(y) + \boldsymbol{\eta}^\top \mathbf{T}(y) - A(\boldsymbol{\eta}).
$$

Subclass `pullfish.likelihoods.ExponentialFamilyLikelihood` (in `pullfish/likelihoods/base.py`) and implement
`sufficient_stats`, `log_partition`, `log_base_measure`, `mean_obs` and `var_obs`; override `natural_from_output` to
map the model's usual output (e.g. logits or a mean) to the natural parameters $\boldsymbol{\eta}$. The Fisher
information then follows from the log-partition by automatic differentiation; override `fisher` and the Fisher
products with closed forms where they are cheaper. Add the new likelihood to the cases in
`tests/test_likelihood_fisher.py`, which check the Fisher against the negative Hessian of the log-likelihood and the
covariance of the score.

The square-root products (`sqrt_fisher_vp`, `sqrt_fisher_T_vp`) may use any factor $\mathbf{L}$ with
$\mathbf{L}\mathbf{L}^\top = \mathcal{I}$ (the Fisher) per data point, not only the symmetric square root: the geometry
depends on $\mathbf{L}$ only through $\mathbf{L}\mathbf{L}^\top$, since another factor $\mathbf{L}\mathbf{Q}$
($\mathbf{Q}$ orthogonal) changes the whitened Jacobian $\mathbf{A} = \mathbf{L}^\top \mathbf{J}$ to
$\mathbf{Q}^\top \mathbf{A}$ and leaves $\mathbf{A}^\top \mathbf{A} = \mathbf{J}^\top \mathcal{I} \mathbf{J}$ unchanged.
Pick the cheapest stable one, e.g. as the categorical likelihood does with

$$
\mathbf{L} = \mathrm{diag}(\sqrt{\mathbf{p}})\,\bigl(\mathbb{I}_P - \beta \sqrt{\mathbf{p}}\sqrt{\mathbf{p}}^\top\bigr), \qquad \beta = \frac{1}{1 + \sqrt{p_\text{ref}}},
$$

where $\mathbf{p}$ holds the probabilities of the $P$ non-reference classes and $p_\text{ref}$ that of the reference
class.

Store a likelihood's settings (e.g. `sigma`) as hashable attributes set in `__init__`: likelihoods are static in
`jax.jit`, and two with the same class and settings compare equal, so they share compiled functions.

Likelihoods outside the exponential family are not supported: the Fisher would no longer follow from a
log-partition, nor equal the generalized Gauss–Newton matrix. Open an issue first if you would like to work on
that.
