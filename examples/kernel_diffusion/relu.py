"""
Kernel diffusion in the 2D parameter space of a single ReLU unit, f(x) = w2 relu(w1 x), on one input. The set of
parameters with the same prediction is the curve w1 w2 = const, so the chains can be seen moving along it.

    uv run --extra examples python -m examples.kernel_diffusion.relu
    uv run --extra examples python -m examples.kernel_diffusion.relu --theta0 1.0 1.0 --diffusion-steps 5000
"""

import jax
import jax.numpy as jnp
from examples.common import parser, save_figure
from examples.kernel_diffusion.cli import diffusion_args

import pullfish as pf


def relu_unit(theta, X):
    """f(theta, x) = w2 relu(w1 x) on inputs X (N, 1) -> (N, 1)."""
    w1, w2 = theta
    return w2 * jax.nn.relu(w1 * X)


def main():
    p = parser(__doc__, prior_precision=1.0)
    p.add_argument("--theta0", type=float, nargs=2, default=[2.0, 0.5], help="the parameters (w1, w2) to start from")
    diffusion_args(p, chains=100)
    args = p.parse_args()

    key = jax.random.PRNGKey(args.seed)

    # Generate a simple dataset for regression
    X = jnp.ones((1, 1))  # single input

    # The parameters theta = (w1, w2) and their prediction, kept fixed by the diffusion
    theta0 = jnp.array(args.theta0)
    f_map = relu_unit(theta0, X)

    # Kernel diffusion around theta0: regression with unit noise; fit returns the fitted estimator
    kd = pf.KernelDiffusion(
        relu_unit,
        "regression",
        prior_precision=args.prior_precision,
        step_size=args.step_size,
        num_steps=args.diffusion_steps,
        solver=args.solver,
        decomposition=args.decomposition,
    )
    kd = kd.fit(theta0, X)

    # Whole chains, (chains, steps + 1, 2), starting at theta0; kd.sample(key, n) returns only the end points
    theta_samples = kd.sample_paths(key, args.chains)

    # Plot the diffusion samples in the parameter space
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    fig, axs = plt.subplots(1, 3, figsize=(18, 6))

    # Plot the loss landscape for visualization
    loss = lambda th: jnp.sum((relu_unit(th, X) - f_map) ** 2)

    # loss landscape over (w1, w2)
    w1 = jnp.linspace(-1, 3, 300)
    w2 = jnp.linspace(-1, 3, 300)
    W1, W2 = jnp.meshgrid(w1, w2)
    L = jax.vmap(loss)(jnp.stack([W1.ravel(), W2.ravel()], 1)).reshape(W1.shape)

    axs[0].contourf(W1, W2, L, levels=201, cmap="pink", norm=PowerNorm(gamma=0.8))
    w = jnp.linspace(0.3, 4, 200)
    axs[0].plot(w, f_map.flatten() / w, "w--", label="Minimum")  # exact curve
    axs[0].plot(*theta0, "ro", label=r"$\theta_0$ (Initial Point)", markersize=8, zorder=5)

    for i in range(args.chains):
        axs[0].plot(theta_samples[i, -1, 0], theta_samples[i, -1, 1], "o", markersize=6, mec="k", mfc=f"C{i}", zorder=5)
        axs[1].plot(theta_samples[i, :, 0], color=f"C{i}", alpha=0.7)
        axs[2].plot(theta_samples[i, :, 1], color=f"C{i}", alpha=0.7)

    axs[0].set_title("Kernel Diffusion in Parameter Space")
    axs[0].set_xlabel(r"$w_1$")
    axs[0].set_ylabel(r"$w_2$")
    axs[0].set_xlim([0.1, 3])
    axs[0].set_ylim([0.1, 3])
    axs[0].legend()
    axs[0].set_aspect("equal", adjustable="box")
    axs[0].grid(False)

    axs[1].set_title("Diffusion of $w_1$ over Steps")
    axs[1].set_xlabel("Diffusion Step")
    axs[1].set_ylabel(r"$w_1$")
    axs[1].grid(True)

    axs[2].set_title("Diffusion of $w_2$ over Steps")
    axs[2].set_xlabel("Diffusion Step")
    axs[2].set_ylabel(r"$w_2$")
    axs[2].grid(True)
    plt.tight_layout()
    save_figure(fig, __file__, "kernel_diffusion_2d")
    plt.show()


if __name__ == "__main__":
    main()
