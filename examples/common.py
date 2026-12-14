"""
Shared helpers for the examples in the method folders, in the style of examples/quickstart.py: a small MLP on a
parameter pytree, its MAP training, the toy datasets, the command-line flags shared across methods, and saving figures.
Each method folder adds its own flags in a cli.py.

The scripts import it as examples.common, so run them as modules from the repository root:

    uv run --extra examples python -m examples.kernel_diffusion.regression
"""

import argparse
import os

import jax
import jax.numpy as jnp
import optax

# Cache compiled XLA programs on disk, so reruns skip recompiling functions whose code and shapes are unchanged
jax.config.update("jax_compilation_cache_dir", ".jax_cache")


### MODEL ###


def mlp(params, X):
    """apply_fn(params, X): an MLP on a parameter pytree (a list of (W, b) layers), with SiLU activations."""
    for W, b in params[:-1]:
        X = jax.nn.silu(X @ W + b)
    W, b = params[-1]
    return X @ W + b


def init_mlp(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [(jax.random.normal(k, (m, n)) / jnp.sqrt(m), jnp.zeros(n)) for k, m, n in zip(keys, sizes[:-1], sizes[1:])]


def train(params, X, y, nll, prior_precision, steps=5000, lr=1e-3):
    """MAP estimate: the negative log-likelihood nll(outputs, y) plus an isotropic Gaussian prior.

    Returns the trained parameters and the loss at every step."""

    def loss(params):
        return nll(mlp(params, X), y) + 0.5 * prior_precision * sum(jnp.sum(p**2) for p in jax.tree.leaves(params))

    optimizer = optax.adam(lr)

    @jax.jit
    def step(carry, _):
        params, state = carry
        value, grads = jax.value_and_grad(loss)(params)
        updates, state = optimizer.update(grads, state)
        return (optax.apply_updates(params, updates), state), value

    (params, _), losses = jax.lax.scan(step, (params, optimizer.init(params)), length=steps)
    return params, losses


def num_params(params):
    return sum(p.size for p in jax.tree.leaves(params))


### DATA ###


def make_blobs(key, n):
    """Two Gaussian blobs at (1, 1) and (-1, -1), centred; labels (n, 1)."""
    k_pos, k_neg = jax.random.split(key)
    cov = 0.1 * jnp.eye(2)
    X = jnp.concatenate(
        [
            jax.random.multivariate_normal(k_pos, jnp.ones(2), cov, (n // 2,)),
            jax.random.multivariate_normal(k_neg, -jnp.ones(2), cov, (n // 2,)),
        ]
    )
    y = jnp.concatenate([jnp.ones(n // 2), jnp.zeros(n // 2)])[:, None]
    return X - X.mean(0), y


def sinusoid_with_gap(key, n, noise_std):
    """y = sin(2x) plus noise, observed on [-3, -1] and [1, 3] with a gap in between; X (n, 1), y (n, 1)."""
    k_left, k_right, k_noise = jax.random.split(key, 3)
    x = jnp.concatenate(
        [
            jax.random.uniform(k_left, (n // 2,), minval=-3.0, maxval=-1.0),
            jax.random.uniform(k_right, (n - n // 2,), minval=1.0, maxval=3.0),
        ]
    )
    y = jnp.sin(2 * x) + noise_std * jax.random.normal(k_noise, x.shape)
    return x[:, None], y[:, None]


### COMMAND LINE AND FIGURES ###


def parser(description, **defaults):
    """The flags every script takes: the prior and the seed. Add groups with model_args and the method's own, e.g.
    examples/kernel_diffusion/cli.py."""
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prior-precision", type=float, default=1e-2, help="precision of the isotropic Gaussian prior")
    p.add_argument("--seed", type=int, default=42)
    p.set_defaults(**defaults)
    return p


def model_args(p, **defaults):
    """The data and the MLP with its training."""
    g = p.add_argument_group("data and model")
    g.add_argument("--n-data", type=int, default=50, help="number of training points")
    g.add_argument("--hidden-sizes", type=int, nargs="*", default=[32, 32], help="widths of the hidden layers")
    g.add_argument("--training-steps", type=int, default=5000, help="Adam steps for the MAP estimate")
    g.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    p.set_defaults(**defaults)
    return p


def save_figure(fig, script, name):
    """Save to figures/<name>.png in the folder of `script` (pass __file__), e.g. examples/kernel_diffusion/figures."""
    save_dir = os.path.join(os.path.dirname(os.path.abspath(script)), "figures")
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, f"{name}.png"), dpi=150)
