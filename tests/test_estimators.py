"""
The user-facing estimator interface: pytree models, likelihood links, functional fit, jit / vmap, subspaces,
chunks.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import pytest
from jax.flatten_util import ravel_pytree

from helpers import KEY, make_problem, mlp, predictive_moments

import pullfish as pf
from pullfish.estimators import FlatModel


def diffusion(*args, **kwargs):
    """A short KernelDiffusion, cheap enough for the interface tests."""
    return pf.KernelDiffusion(*args, **{"step_size": 1e-3, "num_steps": 5, **kwargs})


def test_kernel_diffusion_matches_the_low_level_api():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 0.5).fit(params, X)

    theta, unravel = ravel_pytree(params)
    likelihood = pf.CategoricalLikelihood(3)
    predict_fn = lambda t, X: likelihood.natural_from_output(mlp(unravel(t), X))
    manifold = pf.PullbackManifold(predict_fn, likelihood, 0.5)
    expected = pf.diffuse_on_kernel(KEY, manifold, theta, X, 4, 1e-3, 5)

    assert jnp.allclose(kd.sample_paths(KEY, 4, flat=True), expected)
    draws = kd.sample(KEY, 4, flat=True)
    assert jnp.allclose(draws, expected[:, -1])
    # pytree draws are the flat draws, unraveled
    tree_draws = kd.sample(KEY, 4)
    assert jnp.allclose(jax.vmap(lambda d: ravel_pytree(d)[0])(tree_draws), draws)


def test_classification_link_matches_natural_outputs():
    # C logits through the link and the C-1 natural parameters from the model itself define the same geometry
    params, X = make_problem(3)

    def natural_model(p, X):
        logits = mlp(p, X)
        return logits[:, :-1] - logits[:, -1:]

    standard = diffusion(mlp, "classification", 1.0).fit(params, X)
    natural = diffusion(natural_model, pf.CategoricalLikelihood(3), 1.0, link="natural").fit(params, X)
    assert jnp.allclose(standard.predict_proba(X, KEY, 8), natural.predict_proba(X, KEY, 8))


def test_binary_and_regression_outputs():
    params, X = make_problem(1)
    binary = diffusion(mlp, "binary", 1.0).fit(params, X)
    probs = binary.predict_proba(X, KEY, 8)
    assert probs.shape == (X.shape[0], 2) and jnp.allclose(probs.sum(-1), 1.0)
    assert jnp.array_equal(binary.predict(X, KEY, 8), jnp.argmax(probs, -1))

    regression = diffusion(lambda p, X: mlp(p, X)[:, 0], "regression", 1.0).fit(params, X)
    mean, var, aleatoric, epistemic = regression.posterior_predictive(X, KEY, 8, return_components=True)
    assert mean.shape == var.shape == (X.shape[0],)
    assert jnp.allclose(aleatoric, 1.0) and jnp.allclose(var, aleatoric + epistemic)
    with pytest.raises(TypeError):
        regression.predict_proba(X, KEY)

    params2, X2 = make_problem(2)
    hetero = diffusion(mlp, "heteroscedastic_regression", 1.0).fit(params2, X2)
    assert jnp.all(hetero.posterior_predictive(X2, KEY, 8)[1] > 0)


def test_unfitted_estimators_raise():
    with pytest.raises(pf.NotFittedError, match="est = est.fit"):
        diffusion(mlp, "binary", 1.0).sample(KEY, 2)


def test_samplers_have_no_density():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 1.0).fit(params, X)
    with pytest.raises(NotImplementedError, match="no log_prob"):
        kd.log_prob(params)
    with pytest.raises(NotImplementedError, match="no entropy"):
        kd.entropy(KEY)


def test_fit_is_functional_and_reuses_compilations():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 1.0)
    fitted = kd.fit(params, X)
    assert not kd.is_fitted and fitted.is_fitted
    # equal configurations give equal (hashable) models, so jitted functions are not recompiled between fits
    assert fitted.manifold_.predict_fn == kd.fit(params, X).manifold_.predict_fn
    model = fitted.manifold_.predict_fn
    assert isinstance(model, FlatModel)
    theta = model.ravel(params)
    assert jnp.allclose(model.ravel(model.unravel(theta)), theta)


def test_jit_and_vmap_over_the_prior_precision():
    params, X = make_problem(3)
    probs = lambda a: diffusion(mlp, "classification", a).fit(params, X).predict_proba(X, KEY, 4)
    a = jnp.array([0.5, 1.0, 2.0])
    assert jnp.allclose(jax.vmap(probs)(a), jnp.stack([probs(x) for x in a]))

    fit_predict = eqx.filter_jit(lambda est, p, X, key: est.fit(p, X).predict_proba(X, key, 4))
    assert jnp.allclose(fit_predict(diffusion(mlp, "classification", 1.0), params, X, KEY), probs(1.0))


def test_subspace_keeps_the_other_parameters_fixed():
    # 5 points give 10 natural parameters, fewer than the 15 diffused parameters, so the subspace has a kernel
    params, X = make_problem(3, n=5)
    mask = [(True, False), (False, True)]  # first weight matrix and last bias
    subspace = pf.IndexSubspace.from_pytree_mask(params, mask)
    kd = diffusion(mlp, "classification", 1.0, subspace=subspace, step_size=1e-2).fit(params, X)
    assert kd.manifold_.get_local_geometry(kd.theta_, X).K == 2 * 6 + 3
    draws = kd.sample(KEY, 3)
    assert jnp.all(draws[0][1] == params[0][1]) and jnp.all(draws[1][0] == params[1][0])
    assert not jnp.allclose(draws[0][0], params[0][0])


def test_lanczos_low_rank():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 1.0, decomposition="lanczos", rank=8).fit(params, X)
    assert kd.manifold_.decomposition == "lanczos"
    assert jnp.all(jnp.isfinite(kd.predict_proba(X, KEY, 4)))


def test_invalid_options_raise():
    with pytest.raises(ValueError, match="unknown decomposition"):
        diffusion(mlp, "binary", 1.0, decomposition="qr")
    with pytest.raises(ValueError, match="unknown subspace"):
        diffusion(mlp, "binary", 1.0, subspace="some")
    with pytest.raises(ValueError, match="unknown link"):
        diffusion(mlp, "binary", 1.0, link="probit")
    params, X = make_problem(1)
    with pytest.raises(ValueError, match="unknown likelihood"):
        diffusion(mlp, "poisson", 1.0).fit(params, X)


def test_method_options_are_keyword_only():
    # only the model, the likelihood and the prior are positional, so options can be added without breaking calls
    with pytest.raises(TypeError):
        pf.KernelDiffusion(mlp, "binary", 1.0, "all")


def test_geometry_options_reach_the_manifold():
    params, X = make_problem(3)
    options = pf.GeometryOptions(atol=1e-3, per_example=False)
    kd = diffusion(mlp, "classification", 1.0, geometry_options=options).fit(params, X)
    assert kd.manifold_.atol == 1e-3 and not kd.manifold_.per_example
    assert kd.manifold_.gram_batch_size is None  # unset options keep the manifold's defaults


def test_chunked_draws_keep_num_samples_and_match_the_predictive():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 0.5).fit(params, X)

    draws, diagnostics = kd.sample(KEY, 7, flat=True, return_diagnostics=True, chunk_size=3)
    assert draws.shape == (7, ravel_pytree(params)[0].size) and diagnostics is None
    tree_draws = kd.sample(KEY, 7, chunk_size=3)
    assert jnp.allclose(jax.vmap(lambda p: ravel_pytree(p)[0])(tree_draws), draws)

    # The merged moments equal those of the same draws in one go (same key, same chunks)
    model = kd.manifold_.predict_fn
    expected = predictive_moments(model.likelihood, jax.vmap(lambda t: model(t, X))(draws))
    chunked = kd.posterior_predictive(X, KEY, 7, return_components=True, chunk_size=3)
    for a, b in zip(chunked, expected, strict=True):
        assert jnp.allclose(a, b)
    # Unchunked: a single call
    single = kd.posterior_predictive(X, KEY, 7, return_components=True)
    expected = predictive_moments(model.likelihood, jax.vmap(lambda t: model(t, X))(kd.sample(KEY, 7, flat=True)))
    for a, b in zip(single, expected, strict=True):
        assert jnp.allclose(a, b)


def test_predictions_from_given_samples_match_drawing_them():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 0.5).fit(params, X)
    draws = kd.sample(KEY, 7)
    expected = kd.posterior_predictive(X, KEY, 7, return_components=True)
    # pytree draws, flat draws, and chunked (with a padded last chunk) give the moments of drawing with the same key
    for samples, chunk_size in ((draws, None), (kd.sample(KEY, 7, flat=True), None), (draws, 3)):
        given = kd.posterior_predictive(X, samples=samples, return_components=True, chunk_size=chunk_size)
        for a, b in zip(given, expected, strict=True):
            assert jnp.allclose(a, b)
    assert jnp.allclose(kd.predict_proba(X, samples=draws), kd.predict_proba(X, KEY, 7))
    assert jnp.array_equal(kd.predict(X, samples=draws), kd.predict(X, KEY, 7))
    # one set of draws serves other inputs too
    X_other = make_problem(3, seed=1)[1]
    assert jnp.allclose(kd.predict_proba(X_other, samples=draws), kd.predict_proba(X_other, KEY, 7))


def test_predictions_need_a_key_or_samples():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 0.5).fit(params, X)
    with pytest.raises(ValueError, match="pass a key"):
        kd.predict_proba(X)
    with pytest.raises(ValueError, match="samples must be draws"):
        kd.predict_proba(X, samples=jnp.zeros((4, 3)))


def test_chunk_size_reuses_one_compilation_for_any_num_samples():
    traces = []

    def counting_mlp(params, X):
        traces.append(None)  # runs at trace time only
        return mlp(params, X)

    params, X = make_problem(3)
    kd = diffusion(counting_mlp, "classification", 0.5).fit(params, X)
    kd.predict_proba(X, KEY, 5, chunk_size=4)
    kd.sample(KEY, 5, chunk_size=4)
    before = len(traces)
    for num_samples in (3, 9, 13):
        kd.predict_proba(X, KEY, num_samples, chunk_size=4)
        kd.predict_proba(X, samples=kd.sample(KEY, num_samples, chunk_size=4), chunk_size=4)
    assert len(traces) == before


def test_invalid_chunk_size_raises():
    params, X = make_problem(3)
    kd = diffusion(mlp, "classification", 0.5).fit(params, X)
    with pytest.raises(ValueError, match="chunk_size"):
        kd.sample(KEY, 4, chunk_size=0)
    with pytest.raises(ValueError, match="num_samples"):
        kd.sample(KEY, 0)
