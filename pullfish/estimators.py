"""
Estimators for fitting models to data using the pullback Fisher metric.

The estimators follow scikit-learn's naming (fit, sample, predict, predict_proba) but are functional, like the rest of
the package: every estimator is an equinox Module, and fit returns a new, fitted estimator instead of modifying the
one it is called on, e.g.

    kd = KernelDiffusion(apply_fn, "classification", prior_precision=1.0).fit(params, X)

so fitting and predicting work under jax.jit and jax.vmap. The building blocks (PullbackManifold, LocalGeometry) are
available on the fitted estimator for advanced use.

Models are given as apply_fn(params, X) -> outputs, with params any pytree of float arrays. By default the outputs are
the usual ones for the likelihood (link="standard"):

    "binary"                      one logit per data point, (N,) or (N, 1)
    "classification"              C logits per data point, (N, C)
    "regression"                  the mean, (N,) or (N, 1), with unit noise; pass GaussianLikelihoodKnownVariance(sigma)
                                  for another noise level
    "heteroscedastic_regression"  (mean, raw noise) per data point, (N, 2), variance softplus(raw) + min_var

and each likelihood converts them to natural parameters (natural_from_output). Logits are raw scores, without a final
sigmoid or softmax: passing probabilities gives wrong results without an error. With link="natural" the model outputs
the natural parameters directly, (N, P).
"""

from __future__ import annotations

import abc
import dataclasses
import itertools
import math
from collections.abc import Callable
from typing import Any, ClassVar, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree

from .distributions import AbstractTangentDistribution, Laplace, WrappedDistribution
from .geometry import GaussNewtonSettings, LocalGeometry, PullbackManifold, log_det_dlogmap
from .geometry.maps import DEFAULT_GN_SETTINGS
from .likelihoods import (
    BernoulliLikelihood,
    CategoricalLikelihood,
    ExponentialFamilyLikelihood,
    GaussianLikelihoodKnownVariance,
    GaussianLikelihoodUnknownVariance,
)
from .methods.diffusion import SOLVERS, diffuse_on_kernel
from .subspace import FullSpace, Subspace

LIKELIHOOD_NAMES = ("binary", "classification", "regression", "heteroscedastic_regression")


class NotFittedError(RuntimeError):
    """An estimator method that needs a fitted estimator was called on an unfitted one."""


# ---------------------------------------------------------------------------------------------- model adapter


class FlatModel(eqx.Module):
    """
    predict_fn(theta, X) = link(apply_fn(unravel(theta), X)): a pytree model as a function of flat parameters that
    returns natural parameters, as PullbackManifold expects. Only static fields, so equal models compare and hash
    equal and compiled functions are reused across fits.
    """

    apply_fn: Callable = eqx.field(static=True)
    likelihood: ExponentialFamilyLikelihood = eqx.field(static=True)
    link: Literal["standard", "natural"] = eqx.field(static=True)
    treedef: Any = eqx.field(static=True)  # structure of the params pytree
    leaf_specs: tuple = eqx.field(static=True)  # ((shape, dtype), ...) of its leaves

    @classmethod
    def from_params(cls, apply_fn, likelihood, link, params):
        leaves, treedef = jax.tree.flatten(params)
        specs = tuple((tuple(jnp.shape(leaf)), jnp.result_type(leaf)) for leaf in leaves)
        return cls(apply_fn, likelihood, link, treedef, specs)

    def ravel(self, params) -> jax.Array:
        """params pytree -> (K_full,) flat parameters."""
        return ravel_pytree(params)[0]

    def as_flat(self, params) -> jax.Array:
        """
        (K_full,) flat parameters from either a params pytree (raveled) or flat parameters (returned as they are). Told apart
        by structure; a model whose params are one (K_full,) array matches both, and both give the same result.
        """
        leaves, treedef = jax.tree.flatten(params)
        shapes = tuple(shape for shape, _ in self.leaf_specs)
        if treedef == self.treedef and tuple(tuple(jnp.shape(leaf)) for leaf in leaves) == shapes:
            return self.ravel(params)
        K_full = sum(math.prod(shape) for shape in shapes)
        if len(leaves) == 1 and jnp.shape(leaves[0]) == (K_full,):
            return jnp.asarray(leaves[0])
        raise ValueError(f"expected a params pytree like the one passed to fit, or flat parameters of shape ({K_full},)")

    def unravel(self, theta: jax.Array):
        """
        (K_full,) flat parameters -> params pytree.

        Split at static offsets rather than sliced: the transpose of a split is one concatenation, while each slice
        transposes to a zero-padded (K_full,) buffer that the backward pass then sums, so VJPs through the model
        would cost an extra O(num_leaves * K_full).
        """
        offsets = list(itertools.accumulate(math.prod(shape) for shape, _ in self.leaf_specs[:-1]))
        parts = jnp.split(theta, offsets)
        leaves = [part.reshape(shape).astype(dtype) for part, (shape, dtype) in zip(parts, self.leaf_specs, strict=True)]
        return jax.tree.unflatten(self.treedef, leaves)

    def __call__(self, theta: jax.Array, X: jax.Array) -> jax.Array:
        output = self.apply_fn(self.unravel(theta), X)
        return output if self.link == "natural" else self.likelihood.natural_from_output(output)


def resolve_likelihood(likelihood, apply_fn, params, X) -> ExponentialFamilyLikelihood:
    """A likelihood object from a name (see LIKELIHOOD_NAMES) or the object itself; "classification" reads the
    number of classes from the shape of the model output."""
    if isinstance(likelihood, ExponentialFamilyLikelihood):
        return likelihood
    if likelihood == "binary":
        return BernoulliLikelihood()
    if likelihood == "classification":
        num_classes = jax.eval_shape(apply_fn, params, X).shape[-1]
        return CategoricalLikelihood(num_classes)
    if likelihood == "regression":
        return GaussianLikelihoodKnownVariance(1.0)
    if likelihood == "heteroscedastic_regression":
        return GaussianLikelihoodUnknownVariance()
    raise ValueError(f"unknown likelihood {likelihood!r}; use one of {LIKELIHOOD_NAMES} or a likelihood object")


def resolve_subspace(subspace) -> Subspace:
    """subspace="all" or a Subspace (e.g. IndexSubspace.from_pytree_mask(params, mask))."""
    if isinstance(subspace, Subspace):
        return subspace
    if subspace == "all":
        return FullSpace()
    raise ValueError(f"unknown subspace {subspace!r}; use 'all' or a Subspace, e.g. IndexSubspace.from_pytree_mask")


def resolve_decomposition(decomposition, rank, auto: str = "svd") -> str:
    """decomposition="auto": the estimator's choice (auto) without a rank, "lanczos" with one."""
    if decomposition == "auto":
        return auto if rank is None else "lanczos"
    if decomposition not in ("svd", "eigh", "lanczos"):
        raise ValueError(f"unknown decomposition {decomposition!r}; use 'auto', 'svd', 'eigh' or 'lanczos'")
    return decomposition


@dataclasses.dataclass(frozen=True)
class GeometryOptions:
    """
    Advanced settings of the geometry, passed on to PullbackManifold (see its docstring); None keeps its default.

    Args:
        atol, rtol: eigenvalue cutoffs; directions with eigenvalues below max(atol, rtol * lambda_max) count as kernel
        per_example: build the whitened Jacobian per data point (requires that output n depends only on X[n]);
            only matters when it is materialized (decomposition "svd"/"eigh" with fewer outputs than parameters)
        gram_batch_size: for decomposition="eigh" with fewer outputs than parameters, build the Gram matrix in chunks
        lanczos_matvecs: Lanczos iterations for decomposition="lanczos": how accurately the rank eigenpairs are found
            (default 2 * rank)
    """

    atol: float | None = None
    rtol: float | None = None
    per_example: bool | None = None
    gram_batch_size: int | None = None
    lanczos_matvecs: int | None = None

    def as_kwargs(self) -> dict:
        return {name: value for name, value in dataclasses.asdict(self).items() if value is not None}


# ---------------------------------------------------------------------------------------------- chunked draws


def draw_chunks(key: jax.Array, num_samples: int, chunk_size: int | None) -> tuple[int, list[jax.Array], list[int]]:
    """
    How num_samples draws are split into compiled calls.

    chunk_size=None: one call of num_samples draws with key. Otherwise ceil(num_samples / chunk_size) calls of
    chunk_size draws each, with keys split from key; the last call's surplus draws are discarded. The compiled
    programs depend on the number of draws per call only, so with a chunk_size any num_samples reuses one program.

    Returns:
        draws per call, the key of each call, the number of draws kept from each call
    """
    if not isinstance(num_samples, int) or num_samples < 1:
        raise ValueError(f"num_samples must be a positive Python int, got {num_samples!r}")
    if chunk_size is None:
        return num_samples, [key], [num_samples]
    _check_chunk_size(chunk_size)
    num_chunks = -(-num_samples // chunk_size)
    kept = [chunk_size] * (num_chunks - 1) + [num_samples - chunk_size * (num_chunks - 1)]
    return chunk_size, list(jax.random.split(key, num_chunks)), kept


def _check_chunk_size(chunk_size):
    if not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be None or a positive Python int, got {chunk_size!r}")


def _split_draws(thetas: jax.Array, chunk_size: int | None):
    """
    Yield (S, K) draws as (chunk, number of real draws in it) pairs: one chunk with chunk_size=None, otherwise chunks
    of chunk_size, the last padded by repeating its final draw so every chunk has the same shape (one compilation).
    A generator, so only the chunk in use is copied out of thetas.
    """
    num_draws = thetas.shape[0]
    if chunk_size is None:
        yield thetas, num_draws
        return
    _check_chunk_size(chunk_size)
    for start in range(0, num_draws, chunk_size):
        chunk = thetas[start : start + chunk_size]
        kept = chunk.shape[0]
        if kept < chunk_size:
            chunk = jnp.concatenate([chunk, jnp.repeat(chunk[-1:], chunk_size - kept, axis=0)])
        yield chunk, kept


def _concatenate_chunks(parts, kept):
    """
    Join the outputs of the calls along the leading axis, kept[i] entries from call i. Only the last call has surplus
    entries; it is trimmed before joining, so the draws are copied once.
    """
    if len(parts) == 1:
        return parts[0]
    return jax.tree.map(lambda *xs: jnp.concatenate([*xs[:-1], xs[-1][: kept[-1]]]), *parts)


def _merge_moments(stats):
    """
    Combine per-call (count, mean of means, sum of squared deviations of means, sum of variances) with Chan's
    parallel update. Returns the overall mean, aleatoric variance (mean of variances) and epistemic variance
    (variance of means).

    The parallel update merges two batches' (count, mean, sum of squared deviations) exactly, from deviations rather
    than raw sums of squares, so it stays accurate when the variance is small next to the mean: T. F. Chan, G. H. Golub
    and R. J. LeVeque, "Updating formulae and a pairwise algorithm for computing sample variances", 1979.
    """
    count, mean, m2, var_sum = stats[0]
    for count_b, mean_b, m2_b, var_sum_b in stats[1:]:
        total = count + count_b
        delta = mean_b - mean
        mean = mean + delta * (count_b / total)
        m2 = m2 + m2_b + delta**2 * (count * count_b / total)
        var_sum, count = var_sum + var_sum_b, total
    return mean, var_sum / count, m2 / count


# ---------------------------------------------------------------------------------------------- shared interface


class PosteriorEstimator(eqx.Module):
    """
    Shared interface of the estimators: fit(params, X, y=None, *, key=None) returns a fitted estimator, from which draws
    are taken (sample) and predictions made (predict, predict_proba, posterior_predictive). sample is the only way to
    draw samples: the predictions average the likelihood over draws, either given to them (samples=, so one set of draws
    serves any number of inputs) or drawn through sample. So every estimator that can sample can predict. Estimators
    with a density add log_prob and entropy.

    Compilation: drawing (sample) and evaluating the model on draws (the predictions) are compiled programs
    (eqx.filter_jit), and so are log_prob and entropy. The estimator's arrays (the fitted geometry, prior_precision)
    are traced; everything else (num_samples, flags, the model, the configuration) is static. A program is compiled
    once per static setting and shape, e.g. once per num_samples; pass chunk_size to work in calls of a fixed size
    instead, so every num_samples reuses one program (and memory holds one chunk at a time).

    Subclasses implement fit, is_fitted, _sample_flat and _model.
    """

    @abc.abstractmethod
    def fit(self, params, X: jax.Array, y: jax.Array | None = None, *, key: jax.Array | None = None):
        """
        Fit the approximate posterior around trained parameters.
        Args:
            params: trained parameters (e.g. the MAP), a pytree
            X: (N, ...) training inputs
            y: (N, ...) training targets; not used by every estimator
            key: PRNG key; not used by every estimator
        Returns:
            the fitted estimator (a new object: write est = est.fit(...))
        """

    @property
    @abc.abstractmethod
    def is_fitted(self) -> bool:
        """Whether fit has been called on this estimator."""

    def _check_fitted(self):
        if not self.is_fitted:
            raise NotFittedError(
                f"this {type(self).__name__} is not fitted. fit returns a new, fitted estimator: write "
                f"est = est.fit(params, X), not est.fit(params, X) directly."
            )

    @abc.abstractmethod
    def _model(self) -> FlatModel:
        """The model as a function of flat parameters (with its likelihood)."""

    @abc.abstractmethod
    def _sample_flat(self, key: jax.Array, num_samples: int):
        """(num_samples, K_full) flat draws and diagnostics (or None)."""

    def sample(
        self, key: jax.Array, num_samples: int, *, flat: bool = False, return_diagnostics: bool = False, chunk_size: int | None = None
    ):
        """
        Draws from the approximate posterior.
        Args:
            key: PRNG key
            num_samples: number of draws
            flat: return flat parameter vectors (num_samples, K_full) instead of pytrees
            return_diagnostics: also return the sampler's diagnostics (None if there are none)
            chunk_size: draw in compiled calls of chunk_size draws (see draw_chunks); None: one call
        Returns:
            draws: a params pytree with a leading (num_samples,) axis on every leaf, or (num_samples, K_full) if flat;
            and the diagnostics with return_diagnostics
        """
        self._check_fitted()
        size, keys, kept = draw_chunks(key, num_samples, chunk_size)
        draws, diagnostics = _concatenate_chunks([self._sample_jit(k, size, flat) for k in keys], kept)
        return (draws, diagnostics) if return_diagnostics else draws

    @eqx.filter_jit
    def _sample_jit(self, key, num_samples, flat):
        thetas, diagnostics = self._sample_flat(key, num_samples)
        draws = thetas if flat else jax.vmap(self._model().unravel)(thetas)
        return draws, diagnostics

    def posterior_predictive(
        self,
        X: jax.Array,
        key: jax.Array | None = None,
        num_samples: int = 100,
        *,
        samples=None,
        return_components: bool = False,
        chunk_size: int | None = None,
    ):
        """
        Predictive mean and variance of the observations at X, averaged over draws theta_1, ..., theta_S by the law
        of total variance. With m_s = E[y | theta_s] and v_s = Var[y | theta_s] the likelihood's mean and variance
        under draw s:

            mean      = 1/S sum_s m_s
            aleatoric = 1/S sum_s v_s                 the noise, E_theta[Var[y | theta]]
            epistemic = 1/S sum_s (m_s - mean)^2      the disagreement of the draws, Var_theta[E[y | theta]]
            variance  = aleatoric + epistemic         Var[y]

        For classification m_s are the class probabilities and v_s = p_k (1 - p_k) per class (the diagonal of the
        covariance); for regression the mean and the noise variance. The epistemic variance divides by S (the
        variance of the draws themselves), not S - 1.

        The draws are either given (samples, e.g. from sample, so the same draws serve several inputs) or drawn
        here with sample(key, num_samples); the two give the same result for the same key, num_samples and
        chunk_size.

        Args:
            X: (M, ...) inputs
            key: PRNG key for the draws; not used with samples
            num_samples: number of draws; not used with samples
            samples: draws from sample, a params pytree with a leading axis or (S, K_full) flat vectors
            return_components: also return the aleatoric (noise) and epistemic (parameter) variance
            chunk_size: evaluate (and draw) chunk_size draws per compiled call, holding the model outputs of one
                chunk at a time; without samples, draws are taken one chunk at a time too. None: one call
        Returns:
            mean, variance, each (M,) or (M, C) for classification, and with return_components aleatoric and
            epistemic variance
        """
        self._check_fitted()
        # Each chunk is reduced right away to its statistics, so only one chunk of draws is in use at a time
        if samples is not None:
            chunks = _split_draws(self._flatten_samples(samples), chunk_size)
            stats = [self._predictive_stats_jit(X, thetas, jnp.asarray(n)) for thetas, n in chunks]
        elif key is None:
            raise ValueError("pass a key (and num_samples) to draw samples, or the draws themselves as samples=")
        else:
            # the same chunks and keys as sample, so the same draws; drawn and reduced in one call per chunk
            size, keys, kept = draw_chunks(key, num_samples, chunk_size)
            stats = [self._sampled_stats_jit(X, k, size, jnp.asarray(n)) for k, n in zip(keys, kept, strict=True)]

        # Merge the chunks' statistics to the overall mean and variance, with Chan's parallel update
        mean, aleatoric, epistemic = _merge_moments(stats)
        if return_components:
            return mean, aleatoric + epistemic, aleatoric, epistemic
        return mean, aleatoric + epistemic

    def _flatten_samples(self, samples) -> jax.Array:
        """Draws as (S, K_full) flat vectors, from a params pytree with a leading axis or from flat vectors."""
        thetas = jax.vmap(self._model().ravel)(samples)
        num_params = sum(math.prod(shape) for shape, _ in self._model().leaf_specs)
        if thetas.ndim != 2 or thetas.shape[1] != num_params:
            raise ValueError(
                f"samples must be draws from sample: a params pytree with a leading axis, or ({num_params},) flat "
                f"vectors with a leading axis; got flat shape {thetas.shape}"
            )
        return thetas

    @eqx.filter_jit
    def _sampled_stats_jit(self, X, key, num_samples, num_kept):
        """Draw num_samples draws, then their moment statistics, as one program."""
        thetas, _ = self._sample_flat(key, num_samples)
        return self._predictive_stats_jit(X, thetas, num_kept)

    @eqx.filter_jit
    def _predictive_stats_jit(self, X, thetas, num_kept):
        """
        Moment statistics of the first num_kept draws, with m_s and v_s as in posterior_predictive:

            (n, mean = 1/n sum_s m_s, M2 = sum_s (m_s - mean)^2, sum_s v_s),   each (M,) or (M, C)

        merged across chunks by _merge_moments (M2 by Chan's update, the variance sums by adding). num_kept is traced,
        so any count reuses the compiled program. The chunk may end in padding (repeats of its last draw, so every
        chunk has one shape): it is masked out rather than sliced off, which would change the shape.
        """
        model = self._model()
        etas = jax.vmap(lambda theta: model(theta, X))(thetas)  # (S, M, P) natural parameters of each draw
        means, variances = model.likelihood.mean_obs(etas), model.likelihood.var_obs(etas)  # m_s, v_s

        num_draws = thetas.shape[0]
        is_real = jnp.arange(num_draws) < num_kept  # (S,) --> True for draws, False for the padding at the chunk end
        is_real = is_real.reshape(
            num_draws, *([1] * (means.ndim - 1))
        )  # as (S, 1, ..., 1), so it broadcasts to output, (S, M) or (S, M, C)
        count = num_kept.astype(means.dtype)  # n
        mean = jnp.sum(means, axis=0, where=is_real) / count  # 1/n sum_s m_s
        m2 = jnp.sum((means - mean) ** 2, axis=0, where=is_real)  # sum_s (m_s - mean)^2
        variance_sum = jnp.sum(variances, axis=0, where=is_real)  # sum_s v_s
        return count, mean, m2, variance_sum

    def predict_proba(
        self, X: jax.Array, key: jax.Array | None = None, num_samples: int = 100, *, samples=None, chunk_size: int | None = None
    ) -> jax.Array:
        """
        Class probabilities averaged over draws, (M, C); for "binary" (M, 2) with columns (y=0, y=1). Only for
        classification likelihoods. key, num_samples, samples and chunk_size as in posterior_predictive.
        """
        likelihood = self._model().likelihood
        if not isinstance(likelihood, (BernoulliLikelihood, CategoricalLikelihood)):
            raise TypeError(f"predict_proba needs a classification likelihood, not {type(likelihood).__name__}")
        mean, _ = self.posterior_predictive(X, key, num_samples, samples=samples, chunk_size=chunk_size)
        return jnp.stack([1 - mean, mean], axis=-1) if isinstance(likelihood, BernoulliLikelihood) else mean

    def predict(
        self, X: jax.Array, key: jax.Array | None = None, num_samples: int = 100, *, samples=None, chunk_size: int | None = None
    ) -> jax.Array:
        """
        Point predictions from draws: the most probable class for classification, the predictive mean for
        regression. (M,) key, num_samples, samples and chunk_size as in posterior_predictive.
        """
        kwargs = dict(samples=samples, chunk_size=chunk_size)
        likelihood = self._model().likelihood
        if isinstance(likelihood, (BernoulliLikelihood, CategoricalLikelihood)):
            return jnp.argmax(self.predict_proba(X, key, num_samples, **kwargs), axis=-1)
        return self.posterior_predictive(X, key, num_samples, **kwargs)[0]

    def log_prob(self, params) -> jax.Array:
        """Log-density of the approximate posterior at params (a pytree, or a flat vector)."""
        raise NotImplementedError(f"{type(self).__name__} is a sampler without a density; it has no log_prob")

    def entropy(self, key: jax.Array | None = None, num_samples: int = 1000, *, chunk_size: int | None = None) -> jax.Array:
        """Entropy of the approximate posterior."""
        raise NotImplementedError(f"{type(self).__name__} is a sampler without a density; it has no entropy")


# ---------------------------------------------------------------------------------------------- pullback estimators


class PullbackEstimator(PosteriorEstimator):
    """
    An estimator built on the pullback Fisher geometry of a model: holds the model, the likelihood, the prior and the
    geometry configuration, shared by every method. A method subclasses it, adds its own options (keyword-only, after
    the shared ones) and implements fit with _build_manifold.

    Args:
        apply_fn: the model, apply_fn(params, X) -> outputs, see the module docstring
        likelihood: "binary", "classification", "regression", "heteroscedastic_regression" or a likelihood object
        prior_precision: precision of the isotropic Gaussian prior on the parameters (an array leaf: it can be
            vmapped over and differentiated)
        subspace: "all", or a Subspace of the parameters to approximate (the others stay at their trained values),
            e.g. IndexSubspace.from_pytree_mask(params, mask)
        decomposition: of the whitened Jacobian: "auto" (the method's choice, or "lanczos" when rank is given),
            "svd" (most accurate), "eigh" (faster, loses eigenvalues below ~machine precision times the largest) or
            "lanczos" (low rank, matrix-free)
        rank: number of eigenpairs kept with decomposition="lanczos": the approximation is exactly this rank
        link: "standard" (the model outputs logits / means) or "natural" (the model outputs natural parameters)
        geometry_options: advanced settings of the geometry (eigenvalue cutoffs, Jacobian construction, Lanczos
            iterations), see GeometryOptions
    """

    apply_fn: Callable = eqx.field(static=True)
    likelihood: str | ExponentialFamilyLikelihood = eqx.field(static=True)
    prior_precision: jax.Array = eqx.field(converter=jnp.asarray)
    subspace: str | Subspace = eqx.field(static=True, default="all", kw_only=True)
    decomposition: Literal["auto", "svd", "eigh", "lanczos"] = eqx.field(static=True, default="auto", kw_only=True)
    rank: int | None = eqx.field(static=True, default=None, kw_only=True)
    link: Literal["standard", "natural"] = eqx.field(static=True, default="standard", kw_only=True)
    geometry_options: GeometryOptions = eqx.field(static=True, default=GeometryOptions(), kw_only=True)

    # what decomposition="auto" resolves to (without a rank); a method sets its own
    _auto_decomposition: ClassVar[str] = "svd"

    def __check_init__(self):
        if self.link not in ("standard", "natural"):
            raise ValueError(f"unknown link {self.link!r}; use 'standard' or 'natural'")
        resolve_decomposition(self.decomposition, self.rank, self._auto_decomposition)
        resolve_subspace(self.subspace)

    def _build_manifold(self, params, X: jax.Array) -> tuple[PullbackManifold, jax.Array]:
        """The pullback manifold of this estimator's model and configuration, and the flat trained parameters."""
        likelihood = resolve_likelihood(self.likelihood, self.apply_fn, params, X)
        model = FlatModel.from_params(self.apply_fn, likelihood, self.link, params)
        manifold = PullbackManifold(
            model,
            likelihood,
            self.prior_precision,
            subspace=resolve_subspace(self.subspace),
            decomposition=resolve_decomposition(self.decomposition, self.rank, self._auto_decomposition),
            rank=self.rank,
            **self.geometry_options.as_kwargs(),
        )
        return manifold, model.ravel(params)


# ---------------------------------------------------------------------------------------------- kernel diffusion


class KernelDiffusion(PullbackEstimator):
    """
    Diffusion on the kernel of the Jacobian at the trained parameters: chains move only in directions that leave the
    predictions on the training data unchanged to first order. The steps are not corrected back onto the set of
    parameters with the trained predictions, so the chains drift slowly off it. A sampler
    without a density.

    This implements the method of Roy et al., "Reparameterization invariance in approximate Bayesian inference",
    NeurIPS 2024 (arXiv:2406.03334); cite it when you use this estimator.

    Args:
        apply_fn, likelihood, prior_precision, subspace, decomposition, rank, link, geometry_options: see
            PullbackEstimator. The decomposition is computed at every step, so "auto" picks the fast "eigh": its
            accuracy limit only moves directions that barely change the predictions into the kernel
        step_size: diffusion time per step
        num_steps: steps per chain
        solver: the diffrax SDE solver, with constant steps: "euler_heun" (the default), "heun" or "spark" solve the
            Stratonovich SDE; "euler" (Euler-Maruyama) the Itô SDE
        differentiable: draw the Brownian motion from a VirtualBrownianTree so gradients can be taken through the
            paths (slower); False uses a cheaper Brownian path that only supports the forward pass.

    Memory: the chains run in parallel and each holds the geometry of its current step, for the default "eigh" with
    fewer outputs O than parameters K the whitened Jacobian (O, K). geometry_options=GeometryOptions(gram_batch_size=B)
    avoids holding it, rank= (Lanczos) bounds the rest, and chunk_size (in sample, sample_paths and the predictions)
    bounds the number of chains held at once.

    Fitted attributes: manifold_, theta_ (the flat trained parameters), X_.
    """

    _auto_decomposition: ClassVar[str] = "eigh"

    step_size: float = eqx.field(static=True, default=1e-3, kw_only=True)
    num_steps: int = eqx.field(static=True, default=1000, kw_only=True)
    solver: Literal["euler_heun", "heun", "spark", "euler"] = eqx.field(static=True, default="euler_heun", kw_only=True)
    differentiable: bool = eqx.field(static=True, default=False, kw_only=True)
    manifold_: PullbackManifold | None = eqx.field(default=None, kw_only=True)  # set by fit
    theta_: jax.Array | None = eqx.field(default=None, kw_only=True)
    X_: jax.Array | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self):
        if self.solver not in SOLVERS:
            raise ValueError(f"unknown solver {self.solver!r}; use one of {SOLVERS}")

    def fit(self, params, X: jax.Array, y: jax.Array | None = None, *, key: jax.Array | None = None):
        """
        Set the anchor of the chains: the trained parameters and the data whose predictions are kept. The chains
        run when samples are requested. y and key are not used.
        Returns:
            the fitted KernelDiffusion (a new object)
        """
        manifold, theta = self._build_manifold(params, X)
        return dataclasses.replace(self, manifold_=manifold, theta_=theta, X_=X)

    @property
    def is_fitted(self) -> bool:
        return self.manifold_ is not None

    def _model(self) -> FlatModel:
        self._check_fitted()
        return self.manifold_.predict_fn

    def _paths_flat(self, key, num_chains, save_path=True, save_every=1):
        """(num_chains, num_saved, K_full) flat paths from the trained parameters, see diffuse_on_kernel; only the
        (num_chains, K_full) end points with save_path=False."""
        return diffuse_on_kernel(
            key,
            self.manifold_,
            self.theta_,
            self.X_,
            num_chains,
            self.step_size,
            self.num_steps,
            solver=self.solver,
            differentiable=self.differentiable,
            save_path=save_path,
            save_every=save_every,
        )

    def _sample_flat(self, key, num_samples):
        return self._paths_flat(key, num_samples, save_path=False), None

    def sample_paths(self, key: jax.Array, num_chains: int, *, flat: bool = False, save_every: int = 1, chunk_size: int | None = None):
        """
        Whole chains, from the trained parameters on.
        Args:
            key: PRNG key
            num_chains: number of chains
            flat: return flat parameter vectors instead of pytrees
            save_every: keep every save_every-th step (and always the last); the chains still take every step.
                Paths hold num_chains * num_saved * K_full values, so thin them for long chains of large models
            chunk_size: run the chains in compiled calls of chunk_size chains (see draw_chunks); None: one call
        Returns:
            a params pytree with leading (num_chains, num_saved) axes, or (num_chains, num_saved, K_full), with
            num_saved = 1 + ceil(num_steps / save_every); the first entry is the trained parameters
        """
        self._check_fitted()
        size, keys, kept = draw_chunks(key, num_chains, chunk_size)
        return _concatenate_chunks([self._paths_jit(k, size, flat, save_every) for k in keys], kept)

    @eqx.filter_jit
    def _paths_jit(self, key, num_chains, flat, save_every):
        paths = self._paths_flat(key, num_chains, save_every=save_every)
        return paths if flat else jax.vmap(jax.vmap(self._model().unravel))(paths)


# ---------------------------------------------------------------------------------------------- tangent estimators


class TangentEstimator(PullbackEstimator):
    """
    An estimator whose posterior is a distribution of tangent vectors v at the trained parameters mu (an AbstractTangentDistribution):
    displacements of the subspace coordinates, theta = embed(coords_mu + v).

    Wrapped pushes the same distribution onto the manifold with the approximate exponential map instead.

    A new method of this kind needs a subclass of AbstractTangentDistribution and a subclass of this class that builds it in _fit;
    Wrapped then works for it unchanged:

        class MyApproximation(TangentEstimator):
            def _fit(self, params, X, y, key):
                manifold, theta = self._build_manifold(params, X)
                return MyTangentDistribution(manifold.get_local_geometry(theta, X))

    Args: see PullbackEstimator.

    Fitted attributes: posterior_ (the tangent distribution), geometry_ (the local geometry at mu on the training inputs, used by
    every method, so none of them needs X) and manifold_.
    """

    posterior_: AbstractTangentDistribution | None = eqx.field(default=None, kw_only=True)  # set by fit
    geometry_: LocalGeometry | None = eqx.field(default=None, kw_only=True)

    @abc.abstractmethod
    def _fit(self, params, X: jax.Array, y: jax.Array | None, key: jax.Array | None) -> AbstractTangentDistribution:
        """Build the tangent distribution: the only part a new method implements. Arguments as in fit."""

    def fit(self, params, X: jax.Array, y: jax.Array | None = None, *, key: jax.Array | None = None):
        """
        Fit the tangent distribution around the trained parameters: builds it with _fit, then stores it and its geometry.
        Args:
            params: trained parameters (e.g. the MAP), a pytree
            X: (N, ...) training inputs
            y: (N, ...) training targets; not used by every estimator
            key: PRNG key; not used by every estimator
        Returns:
            the fitted estimator (a new object)
        """
        posterior = self._fit(params, X, y, key)
        geometry = posterior.local_geometry(X)
        return dataclasses.replace(self, posterior_=posterior, geometry_=geometry)

    @property
    def is_fitted(self) -> bool:
        return self.posterior_ is not None

    @property
    def manifold_(self) -> PullbackManifold:
        self._check_fitted()
        return self.posterior_.manifold

    def _model(self) -> FlatModel:
        return self.manifold_.predict_fn

    def _sample_flat(self, key, num_samples):
        return self.posterior_.sample_batch(jax.random.split(key, num_samples), geo=self.geometry_)

    def log_prob(self, params) -> jax.Array:
        """
        Log-density at params, with respect to the Lebesgue measure on the approximated parameters (the subspace).
        Args:
            params: a params pytree, or a flat (K_full,) vector
        Returns:
            scalar log-density
        """
        self._check_fitted()
        return self._log_prob_jit(params)

    @eqx.filter_jit
    def _log_prob_jit(self, params):
        theta = self._model().as_flat(params)
        return self.posterior_.log_prob(theta, geo=self.geometry_)

    def entropy(self, key: jax.Array | None = None, num_samples: int = 1000, *, chunk_size: int | None = None) -> jax.Array:
        """Entropy of the tangent distribution, in closed form; key, num_samples and chunk_size are not used."""
        self._check_fitted()
        return self._entropy_jit()

    @eqx.filter_jit
    def _entropy_jit(self):
        return self.posterior_._entropy_tangent(self.geometry_)


class LaplaceApproximation(TangentEstimator):
    """
    The Laplace approximation with the pullback Fisher (generalized Gauss-Newton) metric G at the trained parameters mu:
    theta = embed(coords_mu + v), v ~ N(0, G^{-1}). G is never formed, and products with it come from Jacobian products and the
    decomposition of a whitened Jacobian of the model. Wrapped(LaplaceApproximation(...)) is the wrapped Laplace approximation.

    Args: see PullbackEstimator.

    Fitted attributes: posterior_ (a Laplace distribution), geometry_ and manifold_.
    """

    def _fit(self, params, X, y, key):
        """The local geometry at the trained parameters; y and key are not used."""
        manifold, theta = self._build_manifold(params, X)
        return Laplace(manifold.get_local_geometry(theta, X))


class Wrapped(PosteriorEstimator):
    """
    Wraps the tangent distribution of a TangentEstimator onto the manifold: theta = approx_expmap_mu(v), with v drawn from the
    estimator's tangent distribution. Wrapped(LaplaceApproximation(...)) is the wrapped Laplace approximation of Hartmann et al.,
    "Beyond Laplace: Closed-form wrapped Gaussian posterior approximations on statistical manifolds" (arXiv:2607.01909).

        wla = Wrapped(LaplaceApproximation(apply_fn, "classification", prior_precision=1.0)).fit(params, X)

    For nonlinear models such as neural networks, the approximate log map is only invertible near the trained parameters, and the
    exponential map can fail for draws far from them, more often with a weak prior. Failed draws are flagged: see
    sample(..., return_diagnostics=True).

    Args:
        estimator: the TangentEstimator to wrap (fitted or not; fit fits it)
        solver_settings: settings of the Gauss-Newton solve in the approximate exponential map, see GaussNewtonSettings

    Fitted attributes: estimator_ (the fitted inner estimator), posterior_ (a WrappedDistribution of its tangent distribution),
    geometry_ and manifold_ (those of estimator_).
    """

    estimator: TangentEstimator
    solver_settings: GaussNewtonSettings = eqx.field(static=True, default=DEFAULT_GN_SETTINGS)
    estimator_: TangentEstimator | None = eqx.field(default=None, kw_only=True)  # set by fit
    posterior_: WrappedDistribution | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self):
        if not isinstance(self.estimator, TangentEstimator):
            raise TypeError(
                f"Wrapped needs an estimator whose posterior is a tangent distribution (a TangentEstimator, e.g. "
                f"LaplaceApproximation); {type(self.estimator).__name__} is not one"
            )

    def fit(self, params, X: jax.Array, y: jax.Array | None = None, *, key: jax.Array | None = None):
        """
        Fit the inner estimator and wrap its tangent distribution. Arguments as in TangentEstimator.fit.
        Returns:
            the fitted Wrapped estimator (a new object)
        """
        fitted = self.estimator.fit(params, X, y, key=key)
        posterior = WrappedDistribution(fitted.posterior_, self.solver_settings)
        return dataclasses.replace(self, estimator_=fitted, posterior_=posterior)

    @property
    def is_fitted(self) -> bool:
        return self.posterior_ is not None

    @property
    def manifold_(self) -> PullbackManifold:
        self._check_fitted()
        return self.estimator_.manifold_

    @property
    def geometry_(self) -> LocalGeometry:
        self._check_fitted()
        return self.estimator_.geometry_

    def _model(self) -> FlatModel:
        return self.manifold_.predict_fn

    def _sample_flat(self, key, num_samples):
        """Draws and the exponential map's diagnostics ("residual", "failed"), see approx_expmap."""
        return self.posterior_.sample_batch(jax.random.split(key, num_samples), geo=self.geometry_)

    def log_prob(self, params) -> jax.Array:
        """
        Log-density at params, with respect to the Lebesgue measure on the approximated parameters: the tangent log-density at
        approx_logmap(theta) plus log|det d approx_logmap / d coords|.
        Args:
            params: a params pytree, or a flat (K_full,) vector
        Returns:
            scalar log-density
        """
        self._check_fitted()
        return self._log_prob_jit(params)

    @eqx.filter_jit
    def _log_prob_jit(self, params):
        theta = self._model().as_flat(params)
        return self.posterior_.log_prob(theta, geo=self.geometry_)

    def entropy(self, key: jax.Array | None = None, num_samples: int = 1000, *, chunk_size: int | None = None) -> jax.Array:
        """
        Entropy estimated from num_samples draws, H = H[tangent distribution] - E[log|det d logmap / d coords|], drawn in calls of
        chunk_size (see draw_chunks).
        """
        self._check_fitted()
        if key is None:
            raise ValueError("the entropy of a wrapped distribution is estimated from draws; pass a key")
        size, keys, kept = draw_chunks(key, num_samples, chunk_size)
        log_det_sum = sum(self._log_det_sum_jit(k, size, jnp.asarray(n)) for k, n in zip(keys, kept, strict=True))
        return self._tangent_entropy_jit() - log_det_sum / num_samples

    @eqx.filter_jit
    def _tangent_entropy_jit(self):
        return self.posterior_.base._entropy_tangent(self.geometry_)

    @eqx.filter_jit
    def _log_det_sum_jit(self, key, num_samples, num_kept):
        """Sum of log|det d logmap / d coords| over the first num_kept of num_samples draws."""
        thetas, _ = self._sample_flat(key, num_samples)
        log_dets = jax.vmap(lambda theta: log_det_dlogmap(self.geometry_, theta))(thetas)
        return jnp.sum(jnp.where(jnp.arange(num_samples) < num_kept, log_dets, 0.0))
