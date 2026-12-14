"""
Kernel diffusion for a regression model: train a small MLP on 1D data with a gap, fit a kernel diffusion estimator
around the trained parameters, then plot the posterior predictive.

    uv run --extra examples python -m examples.kernel_diffusion.regression
    uv run --extra examples python -m examples.kernel_diffusion.regression --diffusion-steps 500 --chains 100
"""

import jax
import jax.numpy as jnp

import pullfish as pf
from examples.common import init_mlp, mlp, model_args, num_params, parser, save_figure, sinusoid_with_gap, train
from examples.kernel_diffusion.cli import diffusion_args


def plot(estimator, params, draws, X, y):
    """Predictive mean with two standard deviations of the total and of the epistemic variance."""
    import matplotlib.pyplot as plt

    X_grid = jnp.linspace(-5.0, 5.0, 400)[:, None]
    mean, variance, _, epistemic = estimator.posterior_predictive(X_grid, samples=draws, return_components=True)
    x = X_grid[:, 0]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for var, color, alpha, std in [(variance, "C0", 0.2, 1), (variance, "C0", 0.2, 2), (variance, "C0", 0.2, 3)]:
        ax.fill_between(x, mean - std * jnp.sqrt(var), mean + std * jnp.sqrt(var), color=color, alpha=alpha, label=f"±{std} std, total")
    ax.plot(x, mean, color="C0", label="predictive mean")
    ax.plot(x, mlp(params, X_grid)[:, 0], "k--", lw=1, label="trained network")
    ax.scatter(X[:, 0], y[:, 0], s=10, color="k", zorder=3, label="data")
    ax.set_title(f"{type(estimator).__name__} on 1D regression")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.legend(loc="upper left")
    fig.tight_layout()
    save_figure(fig, __file__, "regression")
    plt.show()


def main():
    p = parser(__doc__, seed=0)
    p.add_argument("--noise-std", type=float, default=0.1, help="observation noise, known to the likelihood")
    model_args(p, n_data=80, lr=1e-2)
    diffusion_args(p, chains=50, diffusion_steps=200, step_size=1e-3)
    args = p.parse_args()

    key_data, key_init, key_pred = jax.random.split(jax.random.PRNGKey(args.seed), 3)
    X, y = sinusoid_with_gap(key_data, args.n_data, args.noise_std)

    # Train the MLP: the Gaussian negative log-likelihood with the known noise level, plus the prior
    nll = lambda f, y: 0.5 * jnp.sum((f - y) ** 2) / args.noise_std**2
    params, losses = train(init_mlp(key_init, [1, *args.hidden_sizes, 1]), X, y, nll, args.prior_precision, args.training_steps, args.lr)
    print(f"MAP: {num_params(params)} parameters, {args.n_data} points, loss {losses[0]:.2f} -> {losses[-1]:.2f}")

    # The estimator: the likelihood is a Gaussian with the known noise level. "regression" alone means unit noise.
    # The chains keep the predictions on the data only to first order, so the total diffusion time
    # (diffusion_steps * step_size) sets the trade-off: longer chains spread further, but also drift off the data
    estimator = pf.KernelDiffusion(
        mlp,
        pf.GaussianLikelihoodKnownVariance(sigma=args.noise_std),
        prior_precision=args.prior_precision,
        step_size=args.step_size,
        num_steps=args.diffusion_steps,
        solver=args.solver,
        decomposition=args.decomposition,
    )
    estimator = estimator.fit(params, X)  # fit returns the fitted estimator

    # Draw once, then predict anywhere with the same draws
    draws = estimator.sample(key_pred, num_samples=args.chains)
    mean, variance = estimator.posterior_predictive(X, samples=draws)  # (N,) each
    print(f"Training RMSE: {jnp.sqrt(jnp.mean((mean - y[:, 0]) ** 2)):.3f} (noise std {args.noise_std})")
    print(f"Mean predictive std on the data: {jnp.mean(jnp.sqrt(variance)):.3f}")

    plot(estimator, params, draws, X, y)


if __name__ == "__main__":
    main()
