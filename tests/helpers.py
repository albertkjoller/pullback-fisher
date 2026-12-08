"""A small MLP problem shared by the estimator tests."""

import jax
import jax.numpy as jnp

KEY = jax.random.PRNGKey(1)


def mlp(params, X):
    (W1, b1), (W2, b2) = params
    return jnp.tanh(X @ W1 + b1) @ W2 + b2


def make_problem(num_outputs, n=20, seed=0):
    """MLP parameters (2 -> 6 -> num_outputs, 18 + 7 * num_outputs of them) and n random 2D inputs."""
    k = jax.random.split(jax.random.PRNGKey(seed), 3)
    X = jax.random.normal(k[0], (n, 2))
    params = [(jax.random.normal(k[1], (2, 6)) / 2, jnp.zeros(6)), (jax.random.normal(k[2], (6, num_outputs)) / 3, jnp.zeros(num_outputs))]
    return params, X


def predictive_moments(likelihood, etas):
    """Reference for posterior_predictive: mean, variance, aleatoric and epistemic variance of (S, N, P) draws in
    one go, by the law of total variance."""
    means, variances = likelihood.mean_obs(etas), likelihood.var_obs(etas)
    aleatoric, epistemic = variances.mean(0), means.var(0)
    return means.mean(0), aleatoric + epistemic, aleatoric, epistemic
