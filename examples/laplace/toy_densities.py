"""
The squiggle and Rosenbrock targets of Figure 4 in Hartmann et al., "Beyond Laplace: Closed-form wrapped Gaussian posterior
approximations on statistical manifolds" (arXiv:2607.01909), with the Laplace and the wrapped Laplace approximation.

Each target is a Gaussian bent by a map h, p(theta) ∝ N(h(theta) | 0, Sigma_y) over theta in R^2:

    squiggle:    h(theta) = (theta_1, theta_2 + sin(a theta_1))
    Rosenbrock:  h(theta) = (a - theta_1, b (theta_2 - theta_1^2))

It is the posterior of a regression model eta(theta) = L^{-1} h(theta), with Sigma_y = L L^T, that observes 0 with unit noise
under a flat prior. There are no inputs, so X is None.

The Laplace approximation is one Gaussian in theta, so it cannot follow the bend. The wrapped Laplace approximation is exact
here: it is a Gaussian in the outputs eta, mapped back to theta, which undoes the bend (h has a constant Jacobian determinant,
so the change of volume is constant too).

    uv run --extra examples python -m examples.laplace.toy_densities
"""

import jax
import jax.numpy as jnp

import pullfish as pf
from examples.common import parser, save_figure
from examples.laplace.cli import grid_kls, laplace_args, mass_levels

jax.config.update("jax_enable_x64", True)


def squiggle(a, cov):
    """h, its inverse, the MAP (where h = 0) and Sigma_y of the squiggle target."""
    h = lambda t: jnp.stack([t[0], t[1] + jnp.sin(a * t[0])])
    h_inv = lambda u: jnp.stack([u[0], u[1] - jnp.sin(a * u[0])])
    return h, h_inv, jnp.zeros(2), jnp.asarray(cov, dtype=float)


def rosenbrock(a, b, cov):
    """h, its inverse, the MAP (where h = 0) and Sigma_y of the Rosenbrock target."""
    h = lambda t: jnp.stack([a - t[0], b * (t[1] - t[0] ** 2)])
    h_inv = lambda u: jnp.stack([a - u[0], u[1] / b + (a - u[0]) ** 2])
    return h, h_inv, jnp.array([a, a**2]), jnp.asarray(cov, dtype=float)


TARGETS = {
    "Squiggle (a)": squiggle(1.5, jnp.diag(jnp.array([2.0, 0.1]))),
    "Squiggle (b)": squiggle(1.0, jnp.eye(2)),
    "Rosenbrock (a)": rosenbrock(2.0, 5.0, jnp.array([[6.0, -1.0], [-1.0, 5.0]])),
    "Rosenbrock (b)": rosenbrock(1.0, 1.0, jnp.eye(2)),
}


def main():
    p = laplace_args(parser(__doc__, prior_precision=1e-8), decomposition="svd")  # a nearly flat prior, since alpha = 0 is not allowed
    p.add_argument("--grid-res", type=int, default=300)
    args = p.parse_args()

    likelihood = pf.GaussianLikelihoodKnownVariance(1.0)  # for the exact target density
    # A tight, undamped solve of the exponential map, so the exactness shows up to rounding
    settings = pf.GaussNewtonSettings(maxiter=30, damping=0.0, n_backtrack=8, inner_tol=1e-10, lsmr_maxiter=100)
    key = jax.random.PRNGKey(args.seed)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(TARGETS), 3, figsize=(13, 4 * len(TARGETS)), squeeze=False)
    for row, (name, (h, h_inv, theta_map, cov)) in enumerate(TARGETS.items()):
        # eta(theta) = L^{-1} h(theta), one output per observed dimension: (2, 1)
        L = jnp.linalg.cholesky(cov)
        predict_fn = lambda theta, X, h=h, L=L: jax.scipy.linalg.solve_triangular(L, h(theta), lower=True)[:, None]

        # The Laplace and the wrapped Laplace approximation at the MAP (no inputs: X is None)
        laplace = pf.LaplaceApproximation(predict_fn, "regression", args.prior_precision, decomposition=args.decomposition, rank=args.rank)
        methods = {
            "Laplace": laplace.fit(theta_map, None),
            "Wrapped Laplace": pf.Wrapped(laplace, solver_settings=settings).fit(theta_map, None),
        }

        # Exact draws of the target (h has a constant Jacobian determinant): theta = h^{-1}(y), y ~ N(0, Sigma_y)
        key, k_true, k_q = jax.random.split(key, 3)
        exact = jax.vmap(h_inv)(jax.random.multivariate_normal(k_true, jnp.zeros(2), cov, (20000,)))

        # A grid over the central 99% of the exact draws in each coordinate, plus a margin of 15%
        lo, hi = jnp.percentile(exact, 0.5, axis=0), jnp.percentile(exact, 99.5, axis=0)
        pad = 0.15 * (hi - lo)
        t1 = jnp.linspace(lo[0] - pad[0], hi[0] + pad[0], args.grid_res)
        t2 = jnp.linspace(lo[1] - pad[1], hi[1] + pad[1], args.grid_res)
        T1, T2 = jnp.meshgrid(t1, t2)
        thetas = jnp.stack([T1.ravel(), T2.ravel()], -1)
        cell_area = (t1[1] - t1[0]) * (t2[1] - t2[0])

        # The target, normalized on the grid: log N(0 | eta(theta), I), up to a constant
        log_target = jax.vmap(lambda t, f=predict_fn: jnp.sum(likelihood.log_prob(jnp.zeros((2, 1)), f(t, None))))(thetas)
        log_p = log_target - jax.scipy.special.logsumexp(log_target) - jnp.log(cell_area)
        p_grid = jnp.exp(log_p).reshape(T1.shape)

        # Left: the target with exact draws
        ax = axes[row, 0]
        ax.contourf(T1, T2, p_grid, levels=20, cmap="pink")
        ax.scatter(*exact[:500].T, s=2, color="k", alpha=0.3)
        ax.set(title=f"{name}: target", ylabel=r"$\theta_2$")

        # Right: each approximation's density contours (dashed) and draws, over the target and its contours (solid)
        for col, (method_name, q) in enumerate(methods.items(), start=1):
            log_q = jax.vmap(lambda t, q=q: q.log_prob(t))(thetas)
            kl_qp, kl_pq, mass = grid_kls(log_q, log_p, cell_area)
            draws, diagnostics = q.sample(k_q, args.samples, flat=True, return_diagnostics=True)
            extra = ""
            if diagnostics is not None:  # wrapped only: drop draws whose exponential map failed, they are not draws of q
                ok = ~diagnostics["failed"]
                extra = f", max expmap residual {float(diagnostics['residual'][ok].max()):.0e}, failed {float(1 - ok.mean()):.2%}"
                draws = draws[ok]
            print(f"{name:15s} {method_name:16s}: KL(q||p) {kl_qp:.4f}, KL(p||q) {kl_pq:.4f}, integral of q {mass:.4f}{extra}")

            density = jnp.exp(log_q).reshape(T1.shape)
            ax = axes[row, col]
            ax.contourf(T1, T2, p_grid, levels=20, cmap="pink")
            ax.contour(T1, T2, p_grid, levels=mass_levels(p_grid, cell_area), colors="k", linewidths=0.8)
            ax.contour(T1, T2, density, levels=mass_levels(density, cell_area), colors="tab:red", linestyles="--", linewidths=1)
            ax.scatter(*draws[:500].T, s=2, color="tab:blue", alpha=0.4)
            ax.set(title=f"{method_name}: KL(q||p) = {kl_qp:.3f}, KL(p||q) = {kl_pq:.3f}")

        for ax in axes[row]:  # the MAP, and the same limits in every panel
            ax.scatter(*theta_map, marker="*", s=120, color="k")
            ax.set(xlim=(t1[0], t1[-1]), ylim=(t2[0], t2[-1]), xlabel=r"$\theta_1$")

    fig.tight_layout()
    save_figure(fig, __file__, "toy_densities")
    plt.show()


if __name__ == "__main__":
    main()
