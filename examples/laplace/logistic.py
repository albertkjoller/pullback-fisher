"""
The Laplace and the wrapped Laplace approximation for logistic regression on the blobs data, against the exact posterior.

The model eta = x @ w + b has three parameters theta = (w1, w2, b). The MAP is fitted over all three; the bias is then frozen with an
IndexSubspace, leaving a 2D posterior over (w1, w2) that can be computed exactly on a grid. The figure shows, for the exact posterior and
both approximations, the predictive with sampled decision boundaries (top) and the density with the regions holding 99%, 90% and 50% of its
mass (bottom).

    uv run --extra examples python -m examples.laplace.logistic
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

import pullfish as pf
from examples.common import make_blobs, parser, save_figure
from examples.laplace.cli import grid_kls, laplace_args, mass_levels
from pullfish.geometry import materialize_metric
from pullfish.subspace import IndexSubspace


def linear_model(theta, X):
    """The logit X @ w + b, with theta = (w1, w2, b); (N, 1)."""
    return (X @ theta[:2] + theta[2])[:, None]


def fit_map(X, y, likelihood, prior_precision, steps, lr):
    """MAP of theta by Adam on the negative log joint, the loop compiled as one lax.scan; returns theta and the losses."""
    loss = lambda t: -jnp.sum(likelihood.log_prob(y, linear_model(t, X))) + prior_precision / 2 * jnp.sum(t**2)
    optimizer = optax.adam(lr)

    def step(carry, _):
        theta, state = carry
        value, grad = jax.value_and_grad(loss)(theta)
        updates, state = optimizer.update(grad, state, theta)
        return (optax.apply_updates(theta, updates), state), value

    theta0 = jnp.zeros(3)
    (theta, _), losses = jax.lax.scan(step, (theta0, optimizer.init(theta0)), length=steps)
    return theta, losses


class GridPosterior(eqx.Module):
    """
    The exact posterior over (w1, w2) at the frozen bias, piecewise constant on the cells of a regular grid. Sampling is exact for
    this density: pick a cell with probability p(cell) dA, then jitter uniformly inside it. It has the estimators' sample, log_prob
    and posterior_predictive calls (flat parameters only), so the plots treat it like the approximations.
    """

    w1: jax.Array  # (n1,) grid nodes along w1
    w2: jax.Array  # (n2,) grid nodes along w2
    log_density: jax.Array  # (n2, n1) normalized log-density at the nodes, indexed [w2, w1] as in jnp.meshgrid
    bias: jax.Array  # (1,) the frozen bias
    likelihood: pf.BernoulliLikelihood = eqx.field(static=True)

    @property
    def cell(self) -> jax.Array:
        return jnp.array([self.w1[1] - self.w1[0], self.w2[1] - self.w2[0]])

    def _draw(self, key):
        """One draw: a cell with probability proportional to its density (inverse CDF), then a uniform point in that cell."""
        k_cell, k_jitter = jax.random.split(key)
        cdf = jnp.cumsum(jnp.exp(self.log_density.ravel()))  # unnormalized, dA is the same for all cells
        cell = jnp.searchsorted(cdf, jax.random.uniform(k_cell) * cdf[-1])  # pick a cell with probability proportional to its density
        cell = jnp.minimum(cell, cdf.size - 1)  # searchsorted can return len(cdf) if the random number is exactly 1.0
        i2, i1 = jnp.divmod(cell, self.w1.size)  # the grid is indexed [w2, w1] as in jnp.meshgrid
        jitter = (jax.random.uniform(k_jitter, (2,)) - 0.5) * self.cell  # add a uniform jitter inside the cell
        w = jnp.array([self.w1[i1], self.w2[i2]]) + jitter
        return jnp.concatenate([w, self.bias])  # return the draw as a flat parameter vector (w1, w2, b)

    def sample(self, key, num_samples, *, flat=True, return_diagnostics=False):
        draws = jax.vmap(self._draw)(jax.random.split(key, num_samples))
        return (draws, None) if return_diagnostics else draws  # exact draws: no diagnostics

    def log_prob(self, theta):
        # index of the nearest node along each axis: the cell is centred on its node, as in _draw
        i1 = jnp.round((theta[0] - self.w1[0]) / self.cell[0]).astype(int)
        i2 = jnp.round((theta[1] - self.w2[0]) / self.cell[1]).astype(int)
        # clip so the lookup is valid outside the grid too (no branching under jit)
        value = self.log_density[jnp.clip(i2, 0, self.w2.size - 1), jnp.clip(i1, 0, self.w1.size - 1)]
        inside = (i1 >= 0) & (i1 < self.w1.size) & (i2 >= 0) & (i2 < self.w2.size)  # check if theta is inside the grid
        return jnp.where(inside, value, -jnp.inf)  # return -inf outside the grid, so the density is zero

    def posterior_predictive(self, X, key, num_samples=100):
        etas = jax.vmap(lambda theta: linear_model(theta, X))(self.sample(key, num_samples))
        means = self.likelihood.mean_obs(etas)
        return means.mean(0), (self.likelihood.var_obs(etas).mean(0) + means.var(0))


def main():
    p = laplace_args(parser(__doc__), samples=500, decomposition="svd")
    p.add_argument("--n-data", type=int, default=50, help="number of training points")
    p.add_argument("--training-steps", type=int, default=20000, help="Adam steps for the MAP estimate")
    p.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate")
    args = p.parse_args()
    k_data, k_sample = jax.random.split(jax.random.PRNGKey(args.seed))

    # Data and the MAP over all three parameters (w1, w2, b)
    X, y = make_blobs(k_data, args.n_data)
    likelihood = pf.BernoulliLikelihood()
    theta_map, losses = fit_map(X, y, likelihood, args.prior_precision, args.training_steps, args.lr)
    print(f"MAP theta = (w1, w2, b) = {theta_map}, loss {float(losses[0]):.2f} -> {float(losses[-1]):.2f}")

    # The Laplace and the wrapped Laplace approximation over (w1, w2), with the bias frozen at its MAP value
    laplace = pf.LaplaceApproximation(
        linear_model,
        "binary",
        args.prior_precision,
        subspace=IndexSubspace(jnp.array([0, 1])),  # freeze the bias (index 2) at its MAP value
        decomposition=args.decomposition,
        rank=args.rank,
    )
    la = laplace.fit(theta_map, X)
    wrapped_la = pf.Wrapped(laplace).fit(theta_map, X)

    def log_joint(w):  # defines the log-joint over (w1, w2) with the bias frozen at its MAP value
        theta = jnp.concatenate([w, theta_map[2:]])
        return jnp.sum(likelihood.log_prob(y, linear_model(theta, X))) - args.prior_precision / 2 * jnp.sum(theta**2)

    # Grid of (w1, w2) of +-6 Laplace standard deviations around the MAP
    spread = 6 * jnp.sqrt(jnp.diag(jnp.linalg.inv(materialize_metric(la.geometry_))))
    w1 = jnp.linspace(theta_map[0] - spread[0], theta_map[0] + spread[0], 200)
    w2 = jnp.linspace(theta_map[1] - spread[1], theta_map[1] + spread[1], 200)
    W1, W2 = jnp.meshgrid(w1, w2)
    W = jnp.stack([W1.ravel(), W2.ravel()], -1)
    thetas = jnp.concatenate([W, jnp.broadcast_to(theta_map[2:], (W.shape[0], 1))], -1)  # all parameters, including the frozen bias

    # Construct the exact posterior over (w1, w2) with frozen bias, piecewise constant on the grid cells
    cell_area = (w1[1] - w1[0]) * (w2[1] - w2[0])
    log_joint_grid = jax.vmap(log_joint)(W).reshape(W1.shape)
    log_p = log_joint_grid - jax.scipy.special.logsumexp(log_joint_grid) - jnp.log(cell_area)  # normalize to a density on the grid
    exact = GridPosterior(w1, w2, log_p, theta_map[2:], likelihood)
    posterior = jnp.exp(log_p)

    # Input space grid for showing the predictive distribution and samples in function space
    x1 = jnp.linspace(X[:, 0].min() - 0.5, X[:, 0].max() + 0.5, 100)
    x2 = jnp.linspace(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5, 100)
    G1, G2 = jnp.meshgrid(x1, x2)
    X_grid = jnp.stack([G1.ravel(), G2.ravel()], -1)

    # Define the decision boundary function for plotting: w1 x1 + w2 x2 + b = 0 => x2 = -(w1 x1 + b) / w2
    boundary = lambda theta: -(theta[0] * x1 + theta[2]) / theta[1]

    import matplotlib.pyplot as plt

    methods = {"Exact posterior": exact, "Laplace": la, "Wrapped Laplace": wrapped_la}
    fig, axes = plt.subplots(2, len(methods), figsize=(5.5 * len(methods), 10), squeeze=False, sharex="row", sharey="row")
    for col, (name, method) in enumerate(methods.items()):
        ax_fit, ax_density = axes[0, col], axes[1, col]
        draws, diagnostics = method.sample(k_sample, args.samples, flat=True, return_diagnostics=True)
        # draws whose exponential map did not converge (wrapped only); kept, but drawn in red
        failed = jnp.zeros(draws.shape[0], dtype=bool) if diagnostics is None else diagnostics["failed"]
        if diagnostics is not None:
            print(f"{name}: {float(failed.mean()):.2%} of the draws failed")

        # Top: the predictive probability, sampled decision boundaries w1 x1 + w2 x2 + b = 0, and the data
        mean, _ = method.posterior_predictive(X_grid, k_sample, args.samples)
        cf_fit = ax_fit.contourf(G1, G2, mean.reshape(G1.shape), levels=jnp.linspace(0, 1, 21), cmap="RdBu_r", alpha=0.8)
        for theta in draws[~failed][:20]:
            ax_fit.plot(x1, boundary(theta), color="k", alpha=0.2, lw=0.8)
        for theta in draws[failed][:20]:
            ax_fit.plot(x1, boundary(theta), color="tab:red", alpha=0.8, lw=1.0)
        ax_fit.scatter(X[:, 0], X[:, 1], c=y[:, 0], cmap="RdBu_r", edgecolors="k", s=25)
        ax_fit.set(xlim=(x1[0], x1[-1]), ylim=(x2[0], x2[-1]), xlabel="$x_1$", ylabel="$x_2$" if col == 0 else None, title=name)
        ax_fit.set_aspect("equal")

        # Bottom: the exact posterior, filled; solid / dashed contours hold 99%, 90%, 50% of the exact / approximate mass
        log_q = jax.vmap(lambda t, method=method: method.log_prob(t))(thetas).reshape(W1.shape)
        density = jnp.exp(log_q)
        kl_qp, kl_pq, mass = grid_kls(log_q, log_p, cell_area)
        print(f"{name}: integral of the density on the grid {mass:.4f}, KL(q||p) {kl_qp:.4f}, KL(p||q) {kl_pq:.4f}")
        # plot the exact posterior density and its contours
        cf_post = ax_density.contourf(W1, W2, posterior, levels=20, cmap="pink")
        ax_density.contour(W1, W2, posterior, levels=mass_levels(posterior, cell_area), colors="k", linewidths=0.8)
        # plot the contours of the approximate posterior density
        ax_density.contour(W1, W2, density, levels=mass_levels(density, cell_area), colors="tab:red", linestyles="--", linewidths=1)
        # mark the MAP on the density plot
        ax_density.scatter(*theta_map[:2], marker="*", s=150, color="k")
        ax_density.set(xlabel=r"$\theta_1$", ylabel=r"$\theta_2$" if col == 0 else None, title=f"KL(q||p) = {kl_qp:.3f}")
        ax_density.set_aspect("equal")

    # D = {(x_n, y_n)} the training data; the bias is fixed at its MAP value throughout
    fig.colorbar(cf_fit, ax=list(axes[0]), label="$p(y^* = 1 \\mid x^*, \\mathcal{D})$", shrink=0.8, pad=0.05)
    fig.colorbar(cf_post, ax=list(axes[1]), label="$p(\\theta_1, \\theta_2 \\mid \\mathcal{D})$", shrink=0.8, pad=0.05)
    save_figure(fig, __file__, "logistic")
    plt.show()


if __name__ == "__main__":
    main()
