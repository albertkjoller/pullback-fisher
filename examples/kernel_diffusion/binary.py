"""
Kernel diffusion for a binary classification model: train a small MLP on 2D blobs data, fit a kernel diffusion
estimator around the trained parameters (on a random 10% of them), then plot the draws' predictions, the spectra of
the pullback Fisher at the draws, and the posterior predictive.

    uv run --extra examples python -m examples.kernel_diffusion.binary
    uv run --extra examples python -m examples.kernel_diffusion.binary --random-labels --decomposition svd
"""

import jax
import jax.numpy as jnp
import optax
from jax.flatten_util import ravel_pytree

import pullfish as pf
from examples.common import init_mlp, make_blobs, mlp, model_args, num_params, parser, save_figure, train
from examples.kernel_diffusion.cli import diffusion_args
from pullfish.subspace import IndexSubspace


def plot(estimator, params, draws, losses, X, y, suffix=""):
    """The training loss, the predictions of a few draws, the Fisher spectra at the draws, and the predictive."""
    import shutil

    import matplotlib.pyplot as plt

    # Use LaTeX if it is installed (usetex needs latex and dvipng). Otherwise matplotlib renders the same labels
    use_tex = bool(shutil.which("latex") and shutil.which("dvipng"))
    if use_tex:
        plt.rcParams.update(
            {
                "text.usetex": True,
                "text.latex.preamble": r"\usepackage{amsmath} \usepackage{amssymb} \usepackage{bm}",
                "font.family": "serif",
                "font.serif": ["Computer Modern Roman"],
            }
        )
    theta_tex = r"\boldsymbol{\theta}" if use_tex else r"\theta"

    # Inputs on a grid around the data
    grid_res = 50
    x1 = jnp.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, grid_res)
    x2 = jnp.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, grid_res)
    X_grid = jnp.array(jnp.meshgrid(x1, x2)).reshape(2, -1).T
    contour = lambda ax, values, cmap: ax.contourf(x1, x2, values.reshape(grid_res, grid_res), levels=20, cmap=cmap, alpha=0.5)

    def decorate(ax):
        ax.scatter(X[:, 0], X[:, 1], c=y[:, 0], cmap="coolwarm", edgecolor="k")
        ax.set_aspect("equal")
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")

    # The training loss
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(losses)
    ax.set_title("MAP loss over training steps")
    ax.set_xlabel("Step")
    ax.set_ylabel("Negative log joint")
    fig.tight_layout()
    save_figure(fig, __file__, f"kernel_diffusion_map_loss{suffix}")

    # The predictions of the trained network and of the first few draws
    probs = lambda p: jax.nn.sigmoid(mlp(p, X_grid))
    num_shown = min(jax.tree.leaves(draws)[0].shape[0], 5)
    fig, axs = plt.subplots(1, num_shown + 1, figsize=((num_shown + 1) * 4, 4), sharex=True, sharey=True)
    contour(axs[0], probs(params), "RdBu_r")
    axs[0].set_title(rf"${theta_tex}^{{\ast}}$")
    for c in range(num_shown):
        contour(axs[c + 1], probs(jax.tree.map(lambda leaf, c=c: leaf[c], draws)), "RdBu_r")
        axs[c + 1].set_title(rf"${theta_tex}^{{({c + 1})}}$")
    for ax in axs:
        decorate(ax)
    fig.tight_layout()
    save_figure(fig, __file__, f"kernel_diffusion{suffix}")

    # The eigenvalue spectra of the pullback Fisher at the trained parameters and at the draws.
    # The geometry works on flat parameter vectors, so flatten the draws first.
    spectrum = lambda theta: estimator.manifold_.get_local_geometry(theta, X).eigvals
    map_spectrum = spectrum(ravel_pytree(params)[0])
    spectra = jax.vmap(spectrum)(jax.vmap(lambda p: ravel_pytree(p)[0])(draws))
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.semilogy(map_spectrum[::-1], label=rf"${theta_tex}^{{\ast}}$", color="k", lw=2)
    for s in spectra:
        ax.semilogy(s[::-1], alpha=0.7)
    ax.set_xlabel("Eigenvalue index")
    ax.set_ylabel("Eigenvalue (log scale)")
    ax.set_title("Pullback Fisher spectra at the draws")
    fig.tight_layout()
    save_figure(fig, __file__, f"kernel_diffusion_spectra{suffix}")

    # The Bayesian model average over the same draws, with its variance split into aleatoric and epistemic parts
    mean, total, aleatoric, epistemic = estimator.posterior_predictive(X_grid, samples=draws, return_components=True)
    panels = [
        (r"Bayesian model average $\mathbb{E}[y]$", mean, "RdBu_r"),
        (rf"Aleatoric variance $\mathbb{{V}}[y \mid {theta_tex}]$", aleatoric, "viridis"),
        (rf"Epistemic variance $\mathbb{{V}}[\mathbb{{E}}[y \mid {theta_tex}]]$", epistemic, "viridis"),
        (r"Total variance $\mathbb{V}[y]$", total, "viridis"),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(16, 4), sharex=True, sharey=True)
    for ax, (title, values, cmap) in zip(axs, panels):
        contour(ax, values, cmap)
        ax.set_title(title)
        decorate(ax)
    fig.tight_layout()
    save_figure(fig, __file__, f"kernel_diffusion_bma{suffix}")
    plt.show()


def main():
    p = parser(__doc__)
    p.add_argument("--random-labels", action="store_true", help="shuffle the labels, so the data cannot be fitted")
    model_args(p)
    diffusion_args(p, diffusion_steps=5000, step_size=5e-3)
    args = p.parse_args()

    key_data, key_init, key_subspace, key_pred = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    X, y = make_blobs(key_data, args.n_data)
    if args.random_labels:
        y = jax.random.permutation(key_data, y, axis=0)

    # Train the MLP: one logit per point, the binary cross-entropy plus the prior
    nll = lambda logits, y: optax.sigmoid_binary_cross_entropy(logits, y).sum()
    params, losses = train(init_mlp(key_init, [2, *args.hidden_sizes, 1]), X, y, nll, args.prior_precision, args.training_steps, args.lr)
    K = num_params(params)
    print(f"MAP: {K} parameters, {args.n_data} points, loss {losses[0]:.2f} -> {losses[-1]:.2f}")

    # Diffuse only a random 10% of the parameters (indices into the flat parameter vector, ordered as by
    # ravel_pytree); the rest stay at the trained values. subspace="all" diffuses every parameter.
    subspace = IndexSubspace(jax.random.choice(key_subspace, K, shape=(K // 10,), replace=False))
    estimator = pf.KernelDiffusion(
        mlp,
        "binary",
        prior_precision=args.prior_precision,
        step_size=args.step_size,
        num_steps=args.diffusion_steps,
        solver=args.solver,
        subspace=subspace,
        decomposition=args.decomposition,
    )
    estimator = estimator.fit(params, X)  # fit returns the fitted estimator

    # One draw per chain: its end point. estimator.sample_paths(key, chains) returns the whole chains instead.
    draws = estimator.sample(key_pred, num_samples=args.chains)
    probs_train = estimator.predict_proba(X, samples=draws)
    print(f"Training accuracy: {jnp.mean((probs_train[:, 1] > 0.5) == y[:, 0]):.2f}")

    plot(estimator, params, draws, losses, X, y, suffix="_random" if args.random_labels else "")


if __name__ == "__main__":
    main()
