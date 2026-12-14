"""Checks for the approximate exponential / logarithmic maps and the wrapped distributions built on them."""

import jax
import jax.numpy as jnp
import pytest

from pullfish.distributions import Laplace, WrappedDistribution
from pullfish.geometry import GaussNewtonSettings, PullbackManifold, approx_expmap, approx_logmap, log_det_dlogmap
from pullfish.likelihoods import BernoulliLikelihood, CategoricalLikelihood
from pullfish.subspace import IndexSubspace

# Undamped, tight LSMR and backtracking: converges in all cases below
SOLVE = GaussNewtonSettings(maxiter=50, damping=0.0, n_backtrack=8, inner_tol=1e-12, lsmr_maxiter=1000)

X = jax.random.normal(jax.random.PRNGKey(0), (6, 3))
CASES = {
    # K = 12 > O = 6
    "bernoulli_under": (
        PullbackManifold(lambda t, X: jnp.tanh(X @ t.reshape(3, 4)) @ jnp.ones((4, 1)) * t[0], BernoulliLikelihood(), 0.5),
        12,
    ),
    # K = 6 <= O = 12
    "categorical_over": (PullbackManifold(lambda t, X: jnp.tanh(X @ t.reshape(3, 2)) * 2, CategoricalLikelihood(3), 0.5), 6),
}


@pytest.fixture(scope="module", params=list(CASES), ids=list(CASES))
def geo(request):
    manifold, K = CASES[request.param]
    return manifold.get_local_geometry(jax.random.normal(jax.random.PRNGKey(1), (K,)), X, 2.0)


def test_logmap_is_identity_to_first_order(geo):
    delta = 1e-6 * jax.random.normal(jax.random.PRNGKey(2), (geo.K,))
    v = approx_logmap(geo, geo.embed(geo.coords_mu + delta))
    assert jnp.allclose(v, delta, rtol=1e-4, atol=1e-12)


def test_log_det_dlogmap_matches_autodiff(geo):
    theta = geo.embed(geo.coords_mu + 0.3 * jax.random.normal(jax.random.PRNGKey(3), (geo.K,)))
    jac = jax.jacfwd(lambda coords: approx_logmap(geo, geo.embed(coords)))(geo.project(theta))
    assert jnp.allclose(log_det_dlogmap(geo, theta), jnp.linalg.slogdet(jac)[1], rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("scale", [0.1, 1.0, 3.0])
def test_expmap_inverts_logmap(geo, scale):
    v = scale * jax.random.normal(jax.random.PRNGKey(4), (geo.K,))
    theta, diagnostics = approx_expmap(geo, v, SOLVE)
    assert diagnostics["residual"] < 1e-8
    assert jnp.allclose(approx_logmap(geo, theta), v, rtol=1e-8, atol=1e-10)


def test_wrapped_laplace_density_is_normalized_and_matches_its_samples():
    # 2D logistic regression with a frozen bias, so the density can be integrated on a grid
    Xb = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(5), (20, 2)) + 1, jax.random.normal(jax.random.PRNGKey(6), (20, 2)) - 1])
    predict = lambda t, X: (X @ t[:2] + t[2])[:, None]
    manifold = PullbackManifold(predict, BernoulliLikelihood(), 1.0, subspace=IndexSubspace(jnp.array([0, 1])))
    mu = jnp.array([1.5, 1.5, 0.1])
    q = WrappedDistribution(Laplace(manifold.get_local_geometry(mu, Xb)), SOLVE)

    w1 = jnp.linspace(mu[0] - 6, mu[0] + 6, 200)
    w2 = jnp.linspace(mu[1] - 6, mu[1] + 6, 200)
    W1, W2 = jnp.meshgrid(w1, w2)
    thetas = jnp.stack([W1.ravel(), W2.ravel(), jnp.full(W1.size, mu[2])], -1)
    density = jnp.exp(jax.vmap(q.log_prob)(thetas)).reshape(W1.shape)
    cell = (w1[1] - w1[0]) * (w2[1] - w2[0])
    assert jnp.isclose(density.sum() * cell, 1.0, atol=1e-3)

    samples, _ = q.sample_batch(jax.random.split(jax.random.PRNGKey(7), 20000))
    assert jnp.all(samples[:, 2] == mu[2])  # frozen coordinate untouched
    density_mean = jnp.array([jnp.sum(density * W1), jnp.sum(density * W2)]) / density.sum()
    assert jnp.allclose(samples[:, :2].mean(0), density_mean, atol=0.05)


def test_wrapped_laplace_is_normalized_for_separable_data_and_a_weak_prior():
    # Separable data and prior precision 1e-3: a strongly skewed posterior far from Gaussian. The log map is then a
    # bijection onto the whole tangent space (det M > 0 everywhere), so the change of variables integrates to 1.
    Xb = jnp.concatenate(
        [jax.random.normal(jax.random.PRNGKey(5), (20, 2)) * 0.3 + 1, jax.random.normal(jax.random.PRNGKey(6), (20, 2)) * 0.3 - 1]
    )
    yb = jnp.concatenate([jnp.ones(20), jnp.zeros(20)])[:, None]
    predict = lambda t, X: (X @ t[:2] + t[2])[:, None]
    likelihood, prior = BernoulliLikelihood(), 1e-3
    neg_log_joint = lambda t: -jnp.sum(likelihood.log_prob(yb, predict(t, Xb))) + prior / 2 * jnp.sum(t**2)
    mu = jnp.zeros(3)
    for _ in range(100):  # Newton's method: the exact MAP
        mu = mu - jnp.linalg.solve(jax.hessian(neg_log_joint)(mu), jax.grad(neg_log_joint)(mu))
    manifold = PullbackManifold(predict, likelihood, prior, subspace=IndexSubspace(jnp.array([0, 1])))
    q = WrappedDistribution(Laplace(manifold.get_local_geometry(mu, Xb)), SOLVE)

    w = jnp.linspace(-250, 250, 400)
    W1, W2 = jnp.meshgrid(w, w)
    thetas = jnp.stack([W1.ravel(), W2.ravel(), jnp.full(W1.size, mu[2])], -1)
    log_density = jax.vmap(q.log_prob)(thetas)
    assert jnp.all(jnp.isfinite(log_density))  # no folds of the log map on the grid
    assert jnp.isclose(jnp.exp(log_density).sum() * (w[1] - w[0]) ** 2, 1.0, atol=1e-2)
