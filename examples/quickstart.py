"""
Quickstart: train a small MLP classifier, fit an estimator around the trained parameters, then draw parameters from
it and predict with it. The code shown in the README. Every estimator has the same interface, so swapping the
estimator is the only change needed to try another method (see the README's Methods table).

    uv run --extra examples python examples/quickstart.py
"""

import jax
import jax.numpy as jnp
import optax

import pullfish as pf


def mlp(params, X):
    """apply_fn(params, X): any function of a parameter pytree and the inputs, returning logits (N, C)."""
    for W, b in params[:-1]:
        X = jax.nn.silu(X @ W + b)
    W, b = params[-1]
    return X @ W + b


def init_mlp(key, sizes):
    keys = jax.random.split(key, len(sizes) - 1)
    return [(jax.random.normal(k, (m, n)) / jnp.sqrt(m), jnp.zeros(n)) for k, m, n in zip(keys, sizes[:-1], sizes[1:])]


def train(params, X, y, prior_precision, steps=2000, lr=1e-2):
    """MAP estimate: cross-entropy plus an isotropic Gaussian prior."""

    def loss(params):
        # softmax cross-entropy takes logits as inputs
        nll = optax.softmax_cross_entropy_with_integer_labels(mlp(params, X), y).sum()
        return nll + 0.5 * prior_precision * sum(jnp.sum(p**2) for p in jax.tree.leaves(params))

    optimizer = optax.adam(lr)

    @jax.jit
    def step(carry, _):
        params, state = carry
        grads = jax.grad(loss)(params)
        updates, state = optimizer.update(grads, state)
        return (optax.apply_updates(params, updates), state), None

    (params, _), _ = jax.lax.scan(step, (params, optimizer.init(params)), length=steps)
    return params


def plot(estimator, params, draws, X, y, X_test, grid_size=150):
    """The trained network's predictions next to the estimator's predictive and its parameter uncertainty."""
    import os

    import matplotlib.pyplot as plt

    # Inputs on a grid around the data and the test points
    lo = jnp.minimum(X.min(0), X_test.min(0)) - 1.0
    hi = jnp.maximum(X.max(0), X_test.max(0)) + 1.0
    x1, x2 = jnp.meshgrid(jnp.linspace(lo[0], hi[0], grid_size), jnp.linspace(lo[1], hi[1], grid_size))
    X_grid = jnp.stack([x1.ravel(), x2.ravel()], axis=-1)

    # The trained network alone, and the estimator's predictive from the same draws as above
    probs_map = jax.nn.softmax(mlp(params, X_grid))
    mean, _, _, epistemic = estimator.posterior_predictive(X_grid, samples=draws, return_components=True)

    panels = [
        ("Trained network: confidence", probs_map.max(-1), "viridis"),
        (f"{type(estimator).__name__}: confidence", mean.max(-1), "viridis"),
        (f"{type(estimator).__name__}: epistemic variance", epistemic.sum(-1), "magma"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    for ax, (title, values, cmap) in zip(axs, panels):
        image = ax.contourf(x1, x2, values.reshape(x1.shape), levels=20, cmap=cmap)
        fig.colorbar(image, ax=ax)
        ax.contour(x1, x2, mean.argmax(-1).reshape(x1.shape), levels=[0.5, 1.5], colors="w", linewidths=1)
        ax.scatter(*X.T, c=y, cmap="Set1", vmin=0, vmax=8, s=14, edgecolors="k", linewidths=0.4)
        ax.scatter(*X_test.T, marker="*", s=200, c="w", edgecolors="k", label="test points")
        ax.set_title(title)
        ax.set_xlabel("$x_1$")
        ax.set_aspect("equal")
    axs[0].set_ylabel("$x_2$")
    axs[0].legend(loc="lower left")
    fig.tight_layout()

    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(save_dir, exist_ok=True)
    fig.savefig(os.path.join(save_dir, "quickstart.png"), dpi=150)
    plt.show()


def main():

    # Generate keys
    key_data, key_init, key_pred = jax.random.split(jax.random.PRNGKey(0), 3)

    # Generate toy data: 3 classes, 2D, 30 points per class
    centres = jnp.array([[-2.0, 0.0], [2.0, 0.0], [0.0, 2.5]])
    y = jnp.repeat(jnp.arange(3), 30)
    X = centres[y] + jax.random.normal(key_data, (90, 2))
    X_test = jnp.array([[0.0, 0.5], [6.0, -6.0]])  # between the classes, far from the data

    # Train a small MLP classifier with one hidden layer of 16 units, outputting logits
    params = train(init_mlp(key_init, [2, 16, 3]), X, y, prior_precision=1e-2)
    print(f"Number of parameters: {sum(p.size for p in jax.tree.leaves(params))}")

    # Build the estimator which requires a model, a likelihood and a prior, plus the method's own options.
    # Any estimator can be swapped in here, as long as it has the same interface, here using kernel diffusion. See the
    # README for a table of methods and their options.
    estimator = pf.KernelDiffusion(mlp, "classification", prior_precision=1e-3, num_steps=2000, step_size=5e-2)
    estimator = estimator.fit(params, X)  # fit returns the fitted estimator

    # Draw parameter samples from the estimator and predict with them.
    draws = estimator.sample(key_pred, num_samples=50)
    print(f"draws: {jax.tree.map(jnp.shape, draws)[0]}")
    jax.block_until_ready(draws)

    # Predict with the sampled parameters
    probs_train = estimator.predict_proba(X, samples=draws)
    print(f"Training accuracy: {jnp.mean(jnp.argmax(probs_train, -1) == y):.2f}")

    # Shortcut when the draws are not needed: pass a key, and the draws are taken with estimator.sample internally
    # probs = estimator.predict_proba(X_test, key_pred, num_samples=20)
    # jax.block_until_ready(probs)

    # Plot the data, the decision boundary and the predictive uncertainty
    print("Plotting...")
    plot(estimator, params, draws, X, y, X_test)


if __name__ == "__main__":
    main()
