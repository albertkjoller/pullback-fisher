"""
Approximate exponential and logarithmic maps of the pullback manifold at mu, and their volume corrections.

The logarithmic map is in closed form. The exponential map inverts it with damped Gauss-Newton steps whose linear systems are solved
matrix-free with LSMR: each step uses Jacobian products at the current point and the decomposition at mu, and no new decomposition.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
from matfree import lstsq

if TYPE_CHECKING:
    from .manifold import LocalGeometry


class GaussNewtonSettings(eqx.Module):
    """
    Settings of the Gauss-Newton solve in approx_expmap. All static, so changing one recompiles. If many draws are flagged as
    failed, lower inner_tol or raise n_backtrack or maxiter.
    """

    maxiter: int = eqx.field(static=True, default=20)  # Gauss-Newton iterations, always all run
    damping: float = eqx.field(static=True, default=1e-3)  # LSMR damping (Levenberg-Marquardt regularization)
    inner_tol: float = eqx.field(static=True, default=1e-4)  # LSMR tolerances (atol = btol = ctol)
    lsmr_maxiter: int = eqx.field(static=True, default=100)  # LSMR iteration cap
    n_backtrack: int = eqx.field(static=True, default=8)  # step lengths 1, 1/2, ... tried per iteration; 0 takes every step
    max_residual: float = eqx.field(static=True, default=1e-2)  # failed if |approx_logmap(theta) - v|_G > this * |v|_G


DEFAULT_GN_SETTINGS = GaussNewtonSettings()


def approx_logmap(geo: LocalGeometry, theta: jax.Array) -> jax.Array:
    """
    Approximate logarithmic map at mu, in closed form:

        v = G^{-1} [alpha (coords - coords_mu) + 1/2 J_mu^T (I(eta_mu) (eta - eta_mu) + m(eta) - m(eta_mu))],

    with coords the subspace coordinates of theta, eta its natural parameters, G the metric at mu, J_mu the Jacobian and I(eta_mu)
    the Fisher at mu, and m the mean parameters. Close to mu, v = coords - coords_mu to first order. Its Jacobian is
    d v / d coords = G^{-1} M(theta), see log_det_M.

    Args:
        geo: local geometry at mu
        theta: (K_full,) all parameters
    Returns:
        tangent vector v (K,) at mu, in subspace coordinates
    """
    coords = geo.project(theta)
    eta = geo.predict(coords)
    data_term = geo.Iv(eta - geo.eta_mu) + geo.mean_params(eta) - geo.mean_params_mu
    rhs = 0.5 * geo.JTv(data_term) + geo.manifold.prior_precision * (coords - geo.coords_mu)
    return geo.metric_power_v(rhs, power=-1.0)


def approx_expmap(geo: LocalGeometry, v: jax.Array, settings: GaussNewtonSettings = DEFAULT_GN_SETTINGS):
    """
    Approximate exponential map at mu: the theta with approx_logmap(theta) = v.

    Solved for the subspace coordinates c of theta by damped Gauss-Newton on the residual r(c) = approx_logmap(embed(c)) - v, from
    the flat point c_0 = coords_mu + v (the standard Laplace draw). Iteration k solves

        d_k = argmin_d |D_k d - r(c_k)|^2 + damping^2 |d|^2,    with D_k = dr/dc at c_k,

    by LSMR, using D_k only through vector-Jacobian products. It then sets c_{k+1} = c_k - s d_k, with the step length
    s in {1, 1/2, ..., 2^(1 - n_backtrack)} that gives the smallest |r|, or keeps c_{k+1} = c_k if no step lowers |r|
    (n_backtrack = 0: always s = 1). After maxiter iterations, the c_k with the smallest |r(c_k)| is returned.

    The solve has failed if that c is not finite or |r(c)|_G > max_residual |v|_G, with |x|_G = sqrt(x^T G x) the metric norm at mu.
    It weighs each direction by how much it changes the predictions, so an error is judged where it matters. A failed point is
    returned anyway and flagged in the diagnostics: it is not an exact draw of the wrapped distribution, so the caller decides
    whether to keep it.

    Gradients (reverse mode only) go through all Gauss-Newton iterations. They match the derivative of the exact map only where the
    solve converged, and are costly: the backward pass revisits every iteration.

    Args:
        geo: local geometry at mu
        v: (K,) tangent vector at mu, in subspace coordinates
        settings: solver settings (maxiter, damping, n_backtrack, max_residual and the LSMR tolerances)
    Returns:
        theta = embed(c) (K_full,), all parameters, and diagnostics {"residual": |r(c)|_G / |v|_G, "failed": whether the solve
        failed}
    """
    coords = _gauss_newton_expmap(geo, v, settings)
    r = approx_logmap(geo, geo.embed(coords)) - v
    g_norm = lambda x: jnp.sqrt(x @ geo.metric_v(x))  # metric norm at mu
    residual = g_norm(r) / (g_norm(v) + 1e-30)
    failed = ~jnp.all(jnp.isfinite(coords)) | (residual > settings.max_residual)
    return geo.embed(coords), {"residual": residual, "failed": failed}


def _gauss_newton_expmap(geo: LocalGeometry, v: jax.Array, settings: GaussNewtonSettings):
    """The Gauss-Newton loop of approx_expmap; returns the coords with the smallest residual |approx_logmap - v| it saw."""
    defect = lambda coords: approx_logmap(geo, geo.embed(coords)) - v
    residual = lambda coords: jnp.linalg.norm(defect(coords))
    solver = lstsq.lsmr(atol=settings.inner_tol, btol=settings.inner_tol, ctol=settings.inner_tol, maxiter=settings.lsmr_maxiter)
    step_lengths = 0.5 ** jnp.arange(max(settings.n_backtrack, 1))

    def gn_step(carry, _):
        coords, resid, best, best_resid = carry
        current, vjp = jax.vjp(defect, coords)
        delta, _ = solver(lambda w: vjp(w)[0], current, damp=settings.damping)

        if settings.n_backtrack == 0:  # take every step; the best iterate is still the one returned
            coords = coords - delta
            resid = residual(coords)
        else:  # the best of the step lengths, taken only if it lowers the residual
            candidates = coords - step_lengths[:, None] * delta
            candidate_resids = jax.vmap(residual)(candidates)
            i = jnp.argmin(candidate_resids)
            accept = candidate_resids[i] < resid
            coords = jnp.where(accept, candidates[i], coords)
            resid = jnp.where(accept, candidate_resids[i], resid)

        improved = resid < best_resid
        return (coords, resid, jnp.where(improved, coords, best), jnp.where(improved, resid, best_resid)), None

    start = geo.coords_mu + v
    start_resid = residual(start)
    (_, _, best, _), _ = jax.lax.scan(gn_step, (start, start_resid, start, start_resid), None, length=settings.maxiter)
    return best


@jax.jit
def log_det_M(geo: LocalGeometry, theta: jax.Array) -> jax.Array:
    """
    log|det M| at theta, with M = G d(approx_logmap)/d(coords) = alpha I + 1/2 J_mu^T [I(eta_mu) + I(eta_theta)] J_theta.

    Formed as a (K, K) matrix when K <= O, otherwise by the determinant lemma as an (O, O) matrix: min(O, K) Jacobian products at mu and at
    theta, and a dense determinant. Returns log|det M|, without the sign: where det M <= 0 the log map is not invertible, and the
    density of the wrapped distribution is not defined there.

    Args:
        geo: local geometry at mu
        theta: (K_full,) all parameters
    Returns:
        scalar log-determinant
    """
    alpha, K, O = geo.manifold.prior_precision, geo.K, geo.O
    coords = geo.project(theta)
    state = geo.fisher_state(geo.predict(coords))  # the Fisher at theta
    I_sum_v = lambda w: geo.Iv(w) + geo.Iv(w, state)  # [I(eta_mu) + I(eta_theta)] w
    dtype = geo.coords_mu.dtype

    if K > O:  # det(alpha I_K + B C) = alpha^(K - O) det(alpha I_O + C B), with B = J_mu^T and C = 1/2 [I + I] J_theta
        column = lambda e: jnp.ravel(0.5 * I_sum_v(geo.Jv(geo.JTv(e), coords)))
        CB = jax.vmap(column, out_axes=1)(jnp.eye(O, dtype=dtype).reshape(O, *geo.eta_mu.shape))
        return (K - O) * jnp.log(alpha) + jnp.linalg.slogdet(alpha * jnp.eye(O, dtype=dtype) + CB)[1]

    Mv = lambda v: alpha * v + 0.5 * geo.JTv(I_sum_v(geo.Jv(v, coords)))
    return jnp.linalg.slogdet(jax.vmap(Mv, out_axes=1)(jnp.eye(K, dtype=dtype)))[1]


def log_det_dlogmap(geo: LocalGeometry, theta: jax.Array) -> jax.Array:
    """
    log|det d approx_logmap / d coords| at theta, the change-of-variables term of a density pushed through expmap. With
    d(logmap)/d(coords) = G^{-1} M, it is log|M| - log|G|, from log_det_M (exact, with its cost) and log_det_metric.

    Args:
        geo: local geometry at mu
        theta: (K_full,) all parameters
    Returns:
        scalar log-determinant
    """
    return log_det_M(geo, theta) - geo.log_det_metric()
