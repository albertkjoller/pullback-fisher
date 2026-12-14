"""The Laplace estimator: agreement with the distribution, densities, entropies, chunks, other tangent distributions."""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from helpers import KEY, make_problem, mlp, predictive_moments
from jax.flatten_util import ravel_pytree

import pullfish as pf


def test_laplace_matches_the_distribution():
    params, X = make_problem(3)
    la = pf.LaplaceApproximation(mlp, "classification", 0.5).fit(params, X)

    theta, unravel = ravel_pytree(params)
    likelihood = pf.CategoricalLikelihood(3)
    predict_fn = lambda t, X: likelihood.natural_from_output(mlp(unravel(t), X))
    q = pf.Laplace(pf.PullbackManifold(predict_fn, likelihood, 0.5).get_local_geometry(theta, X))

    expected, _ = q.sample_batch(jax.random.split(KEY, 4))
    draws = la.sample(KEY, 4, flat=True)
    assert jnp.allclose(draws, expected)
    assert jnp.allclose(la.log_prob(draws[0]), q.log_prob(expected[0]))
    # pytree draws are the flat draws, unraveled, with the same density
    tree_draws = la.sample(KEY, 4)
    assert jnp.allclose(jax.vmap(lambda d: ravel_pytree(d)[0])(tree_draws), draws)
    assert jnp.allclose(la.log_prob(jax.tree.map(lambda a: a[0], tree_draws)), la.log_prob(draws[0]))


def test_laplace_draws_have_the_inverse_metric_as_covariance():
    params, X = make_problem(1)
    la = pf.LaplaceApproximation(mlp, "binary", 2.0).fit(params, X)
    draws = la.sample(KEY, 20000, flat=True)
    covariance = jnp.cov(draws - la.geometry_.mu, rowvar=False)
    expected = jnp.linalg.inv(pf.geometry.materialize_metric(la.geometry_))
    assert jnp.allclose(covariance, expected, atol=0.05 * jnp.max(jnp.abs(expected)))


def test_entropy_is_differentiable_and_vmappable_in_the_prior_precision():
    params, X = make_problem(3)
    entropy = lambda alpha: pf.LaplaceApproximation(mlp, "classification", alpha).fit(params, X).entropy()
    alphas = jnp.array([0.5, 1.0, 2.0])
    assert jnp.allclose(jax.vmap(entropy)(alphas), jnp.array([entropy(a) for a in alphas]))
    eps = 1e-5
    assert jnp.isclose(jax.grad(entropy)(1.0), (entropy(1.0 + eps) - entropy(1.0 - eps)) / (2 * eps), rtol=1e-5)


def test_subspace_keeps_the_other_parameters_fixed():
    params, X = make_problem(3)
    subspace = pf.IndexSubspace.from_pytree_mask(params, [(True, False), (False, True)])  # first weights, last bias
    la = pf.LaplaceApproximation(mlp, "classification", 1.0, subspace=subspace).fit(params, X)
    assert la.geometry_.K == 2 * 6 + 3
    draws = la.sample(KEY, 3)
    assert jnp.all(draws[0][1] == params[0][1]) and jnp.all(draws[1][0] == params[1][0])
    assert not jnp.allclose(draws[0][0], params[0][0])


def test_chunked_draws_and_predictive_match_one_call():
    params, X = make_problem(3)
    la = pf.LaplaceApproximation(mlp, "classification", 0.5).fit(params, X)

    draws, diagnostics = la.sample(KEY, 7, flat=True, return_diagnostics=True, chunk_size=3)
    assert draws.shape == (7, ravel_pytree(params)[0].size)
    assert diagnostics is None

    model = la.manifold_.predict_fn
    expected = predictive_moments(model.likelihood, jax.vmap(lambda t: model(t, X))(draws))
    chunked = la.posterior_predictive(X, KEY, 7, return_components=True, chunk_size=3)
    for a, b in zip(chunked, expected, strict=True):
        assert jnp.allclose(a, b)


class ScaledLaplace(pf.distributions.AbstractTangentDistribution):
    """A Laplace whose draws are scaled by a constant: a stand-in for another tangent distribution."""

    laplace: pf.Laplace
    scale: float = eqx.field(static=True, default=2.0)

    @property
    def manifold(self):
        return self.laplace.manifold

    @property
    def mu(self):
        return self.laplace.mu

    def local_geometry(self, X=None, data_scale=1.0):
        return self.laplace.geo

    def _sample_tangent(self, key, geo=None):
        return self.scale * self.laplace._sample_tangent(key, geo)

    def _log_prob_tangent(self, v, geo=None):
        return self.laplace._log_prob_tangent(v / self.scale, geo) - v.shape[0] * jnp.log(self.scale)

    def _entropy_tangent(self, geo=None):
        return self.laplace._entropy_tangent(geo) + self.laplace.geo.K * jnp.log(self.scale)


class ScaledLaplaceApproximation(pf.TangentEstimator):
    def _fit(self, params, X, y, key):
        manifold, theta = self._build_manifold(params, X)
        return ScaledLaplace(pf.Laplace(manifold.get_local_geometry(theta, X)))


def test_tangent_estimator_works_for_another_tangent_distribution():
    params, X = make_problem(3)
    scaled = ScaledLaplaceApproximation(mlp, "classification", 0.5).fit(params, X)
    plain = pf.LaplaceApproximation(mlp, "classification", 0.5).fit(params, X)
    mu = plain.geometry_.mu
    assert jnp.allclose(scaled.sample(KEY, 4, flat=True) - mu, 2.0 * (plain.sample(KEY, 4, flat=True) - mu))
    assert jnp.allclose(scaled.entropy(), plain.entropy() + scaled.geometry_.K * jnp.log(2.0))
    theta = mu + 0.1
    assert jnp.allclose(scaled.log_prob(theta), plain.log_prob(mu + 0.05) - scaled.geometry_.K * jnp.log(2.0))


def test_unfitted_use_raises():
    with pytest.raises(pf.NotFittedError):
        pf.LaplaceApproximation(mlp, "classification", 1.0).sample(KEY, 2)


def test_log_prob_takes_a_pytree_or_flat_parameters():
    params, X = make_problem(3)
    la = pf.LaplaceApproximation(mlp, "classification", 0.5).fit(params, X)
    draw = la.sample(KEY, 1)
    tree = jax.tree.map(lambda a: a[0], draw)
    assert jnp.allclose(la.log_prob(tree), la.log_prob(ravel_pytree(tree)[0]))
    with pytest.raises(ValueError, match="params pytree"):
        la.log_prob(jnp.zeros(5))

    # params that are one flat array: a pytree and flat parameters at once
    line = lambda theta, X: X @ theta[:2] + theta[2]
    lb = pf.LaplaceApproximation(line, "binary", 1.0).fit(jnp.array([0.5, -0.2, 0.1]), X)
    assert jnp.isfinite(lb.log_prob(jnp.array([0.4, -0.1, 0.0])))


@pytest.mark.parametrize("n", [5, 200])  # more parameters than outputs, and fewer
def test_quadratic_form_is_the_metric(n):
    params, X = make_problem(3, n=n)
    la = pf.LaplaceApproximation(mlp, "classification", 0.5).fit(params, X)
    v = la.sample(KEY, 1, flat=True)[0] - la.geometry_.mu
    assert jnp.allclose(la.posterior_._quadratic_form(v), v @ la.geometry_.metric_v(v))


@pytest.mark.parametrize("decomposition", ["svd", "eigh"])
def test_log_prob_gradients_match_finite_differences(decomposition):
    # make_problem(3) has a rank-deficient whitened Jacobian (O = 40, K = 39), where gradients through the eigenvectors are
    # NaN (svd) or wrong (eigh); metric_power_v and the quadratic form avoid them
    params, X = make_problem(3)
    theta, unravel = ravel_pytree(params)
    likelihood = pf.CategoricalLikelihood(3)
    predict_fn = lambda t, X: likelihood.natural_from_output(mlp(unravel(t), X))

    def log_prob(mu, alpha, point):
        manifold = pf.PullbackManifold(predict_fn, likelihood, alpha, decomposition=decomposition)
        return pf.Laplace(manifold.get_local_geometry(mu, X)).log_prob(point)

    point = theta + 0.05 * jax.random.normal(KEY, theta.shape)
    direction = jax.random.normal(jax.random.PRNGKey(1), theta.shape)
    h = 1e-6
    grad_mu, grad_alpha = jax.grad(log_prob, argnums=(0, 1))(theta, 0.5, point)
    fd_mu = (log_prob(theta + h * direction, 0.5, point) - log_prob(theta - h * direction, 0.5, point)) / (2 * h)
    fd_alpha = (log_prob(theta, 0.5 + h, point) - log_prob(theta, 0.5 - h, point)) / (2 * h)
    assert jnp.isclose(grad_mu @ direction, fd_mu, rtol=1e-5)
    assert jnp.isclose(grad_alpha, fd_alpha, rtol=1e-5)
