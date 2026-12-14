"""The command-line flags of the Laplace examples, added to the shared ones from examples/common.py."""


def laplace_args(p, **defaults):
    """The Laplace estimator and its draws."""
    g = p.add_argument_group("laplace")
    g.add_argument("--samples", type=int, default=2000, help="draws per approximation")
    g.add_argument("--decomposition", type=str, choices=["auto", "svd", "eigh", "lanczos"], default="auto")
    g.add_argument("--rank", type=int, default=None, help="eigenpairs kept, with --decomposition lanczos (or auto)")
    p.set_defaults(**defaults)
    return p


def mass_levels(density, cell_area, masses=(0.99, 0.9, 0.5)):
    """
    Contour levels of the highest-density regions: the region where the density is at least the level holds the given mass, so
    the contour at mass 0.9 encloses the most probable 90%. Masses are relative to the density's total mass on the grid.
    Args:
        density: density values on a regular grid, any shape
        cell_area: area of one grid cell
        masses: probability masses, in decreasing order, so the levels increase as matplotlib's contour requires
    Returns:
        (len(masses),) density levels
    """
    import jax.numpy as jnp

    d = jnp.sort(density.ravel())[::-1]  # sort cells by density, highest first
    cumulative = jnp.cumsum(d) * cell_area  # accumulate mass
    cumulative = cumulative / cumulative[-1]  # normalize to total mass 1
    return jnp.array([d[jnp.searchsorted(cumulative, mass)] for mass in masses])  # density levels for the given masses


def grid_kls(log_q, log_p, cell_area):
    """
    Compute the Kullback-Leibler divergences KL(q || p) and KL(p || q) on a grid.
    KL(q || p) and KL(p || q) on a grid, with p normalized on the grid and q renormalized on it too, so the KLs compare shapes. Cells where
    the first argument is 0 contribute nothing.
    """
    import jax.numpy as jnp

    mass = jnp.nansum(jnp.exp(log_q)) * cell_area  # total mass of q on the grid, for renormalization
    log_q = log_q - jnp.log(mass)  # renormalize q on the grid
    q, p = jnp.exp(log_q), jnp.exp(log_p)  # densities on the grid
    kl_qp = jnp.sum(jnp.where(q > 0, q * (log_q - log_p), 0.0)) * cell_area  # KL(q || p) = E_q[log q - log p] on the grid
    kl_pq = jnp.sum(jnp.where(p > 0, p * (log_p - log_q), 0.0)) * cell_area  # KL(p || q) = E_p[log p - log q] on the grid
    return float(kl_qp), float(kl_pq), float(mass)
