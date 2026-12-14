"""The Wrapped estimator: agreement with the distributions, densities, entropies, chunks, other tangent distributions."""

import jax
import jax.numpy as jnp
import pytest
from helpers import KEY, make_problem, mlp, predictive_moments
from jax.flatten_util import ravel_pytree
from test_laplace import ScaledLaplace, ScaledLaplaceApproximation

import pullfish as pf


def test_wrapped_laplace_matches_the_distribution():
    params, X = make_problem(3)
    wla = pf.Wrapped(pf.LaplaceApproximation(mlp, "classification", 0.5)).fit(params, X)

    theta, unravel = ravel_pytree(params)
    likelihood = pf.CategoricalLikelihood(3)
    predict_fn = lambda t, X: likelihood.natural_from_output(mlp(unravel(t), X))
    q = pf.WrappedDistribution(pf.Laplace(pf.PullbackManifold(predict_fn, likelihood, 0.5).get_local_geometry(theta, X)))

    expected, _ = q.sample_batch(jax.random.split(KEY, 4))
    draws = wla.sample(KEY, 4, flat=True)
    assert jnp.allclose(draws, expected)
    assert jnp.allclose(wla.log_prob(draws[0]), q.log_prob(expected[0]))
    # pytree draws are the flat draws, unraveled, with the same density
    tree_draws = wla.sample(KEY, 4)
    assert jnp.allclose(jax.vmap(lambda d: ravel_pytree(d)[0])(tree_draws), draws)
    assert jnp.allclose(wla.log_prob(jax.tree.map(lambda a: a[0], tree_draws)), wla.log_prob(draws[0]))


def test_lanczos_log_det_is_that_of_its_log_map():
    # with lanczos the log map solves with the low-rank G_r, and log_det_dlogmap = log|M| - log|G_r| is exact for it
    params, X = make_problem(3)
    wla = pf.Wrapped(pf.LaplaceApproximation(mlp, "classification", 1.0, rank=8)).fit(params, X)
    geo = wla.geometry_
    assert geo.manifold.decomposition == "lanczos"
    theta = geo.embed(geo.coords_mu + 0.1 * jax.random.normal(KEY, (geo.K,)))
    jac = jax.jacfwd(lambda c: pf.geometry.approx_logmap(geo, geo.embed(c)))(geo.project(theta))
    assert jnp.allclose(pf.geometry.log_det_dlogmap(geo, theta), jnp.linalg.slogdet(jac)[1], rtol=1e-8)
    assert jnp.all(jnp.isfinite(wla.predict_proba(X, KEY, 4)))
    assert jnp.isfinite(wla.entropy(KEY, 16))


def test_chunked_draws_and_predictive_match_one_call():
    params, X = make_problem(3)
    wla = pf.Wrapped(pf.LaplaceApproximation(mlp, "classification", 0.5)).fit(params, X)

    draws, diagnostics = wla.sample(KEY, 7, flat=True, return_diagnostics=True, chunk_size=3)
    assert draws.shape == (7, ravel_pytree(params)[0].size)
    assert diagnostics["failed"].shape == (7,)

    model = wla.manifold_.predict_fn
    expected = predictive_moments(model.likelihood, jax.vmap(lambda t: model(t, X))(draws))
    chunked = wla.posterior_predictive(X, KEY, 7, return_components=True, chunk_size=3)
    for a, b in zip(chunked, expected, strict=True):
        assert jnp.allclose(a, b)


def test_chunked_entropy_matches_the_estimate_from_draws():
    params, X = make_problem(3)
    wla = pf.Wrapped(pf.LaplaceApproximation(mlp, "classification", 0.5)).fit(params, X)
    for chunk_size in (None, 4):
        draws = wla.sample(KEY, 10, flat=True, chunk_size=chunk_size)
        assert jnp.allclose(wla.entropy(KEY, 10, chunk_size=chunk_size), wla.posterior_.entropy(samples=draws))


def test_wrapped_works_for_another_tangent_distribution():
    params, X = make_problem(3)
    est = ScaledLaplaceApproximation(mlp, "classification", 0.5)
    flat_fit = est.fit(params, X)
    wrapped = pf.Wrapped(est).fit(params, X)
    assert isinstance(wrapped.posterior_.base, ScaledLaplace) and wrapped.estimator_.is_fitted
    assert wrapped.geometry_ is wrapped.estimator_.geometry_

    draws, diagnostics = wrapped.sample(KEY, 6, flat=True, return_diagnostics=True)
    expected, _ = pf.WrappedDistribution(flat_fit.posterior_).sample_batch(jax.random.split(KEY, 6))
    assert jnp.allclose(draws, expected) and diagnostics["failed"].shape == (6,)
    assert jnp.isfinite(wrapped.log_prob(draws[0])) and jnp.isfinite(wrapped.entropy(KEY, 8))


def test_invalid_use_raises():
    with pytest.raises(TypeError, match="TangentEstimator"):
        pf.Wrapped(pf.KernelDiffusion(mlp, "classification", 1.0))
    with pytest.raises(TypeError, match="Wrapped is not one"):
        pf.Wrapped(pf.Wrapped(pf.LaplaceApproximation(mlp, "classification", 1.0)))
    with pytest.raises(pf.NotFittedError):
        pf.Wrapped(pf.LaplaceApproximation(mlp, "classification", 1.0)).sample(KEY, 2)
    with pytest.raises(ValueError, match="pass a key"):
        pf.Wrapped(pf.LaplaceApproximation(mlp, "binary", 1.0)).fit(*make_problem(1)).entropy()


@pytest.mark.parametrize("decomposition", ["svd", "eigh"])
def test_log_prob_gradients_match_finite_differences(decomposition):
    # approx_logmap solves with G: its gradients must not go through the eigenvectors (see test_laplace.py)
    params, X = make_problem(3)
    theta, unravel = ravel_pytree(params)
    likelihood = pf.CategoricalLikelihood(3)
    predict_fn = lambda t, X: likelihood.natural_from_output(mlp(unravel(t), X))

    def log_prob(mu, alpha, point):
        manifold = pf.PullbackManifold(predict_fn, likelihood, alpha, decomposition=decomposition)
        return pf.WrappedDistribution(pf.Laplace(manifold.get_local_geometry(mu, X))).log_prob(point)

    point = theta + 0.05 * jax.random.normal(KEY, theta.shape)
    direction = jax.random.normal(jax.random.PRNGKey(1), theta.shape)
    h = 1e-6
    grad_mu, grad_alpha = jax.grad(log_prob, argnums=(0, 1))(theta, 0.5, point)
    fd_mu = (log_prob(theta + h * direction, 0.5, point) - log_prob(theta - h * direction, 0.5, point)) / (2 * h)
    fd_alpha = (log_prob(theta, 0.5 + h, point) - log_prob(theta, 0.5 - h, point)) / (2 * h)
    assert jnp.isclose(grad_mu @ direction, fd_mu, rtol=1e-5)
    assert jnp.isclose(grad_alpha, fd_alpha, rtol=1e-5)
