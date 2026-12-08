"""
The spectrum of the whitened Jacobian A = sqrt(data_scale) L^T J at mu, (O, K), from which every metric computation
follows: G = A^T A + alpha I. Each decomposition returns r eigenpairs as

    eigvals (r,)    eigenvalues of A A^T (equivalently A^T A), ascending
    U       (O, r)  left eigenvectors, eigenvectors of A A^T
    V       (K, r)  right eigenvectors, eigenvectors of A^T A; empty (0,) when O < K, where it would be as large as A
                    and nothing uses it

with r = min(O, K), or the rank for "lanczos". Eigenvalues at or below the cutoff are returned as computed;
LocalGeometry.build treats them as zero. Selected by PullbackManifold.decomposition, see decompose.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from matfree import decomp, eig

if TYPE_CHECKING:
    from .manifold import LocalGeometry


def decompose(geo: LocalGeometry):
    """(eigvals, U, V) of A at mu, with the method geo.manifold.decomposition."""
    return {"svd": svd_spectrum, "eigh": eigh_spectrum, "lanczos": lanczos_spectrum}[geo.manifold.decomposition](geo)


def svd_spectrum(geo: LocalGeometry):
    """
    Thin SVD of the materialized A (O, K). The most accurate: it resolves eigenvalues down to ~eps^2 * lambda_max, as
    it never squares A, but it is slower than eigh.
    """
    U, S, VT = jnp.linalg.svd(geo.whitened_jacobian(), full_matrices=False)  # descending
    V = jnp.flip(VT.T, axis=1) if geo.O >= geo.K else jnp.zeros((0,), dtype=S.dtype)
    return jnp.flip(S**2), jnp.flip(U, axis=1), V


def eigh_spectrum(geo: LocalGeometry):
    """
    eigh of the smaller of A A^T (O, O) and A^T A (K, K). Much faster than the SVD, but squaring A loses eigenvalues
    below ~eps * lambda_max. For O < K the Gram A A^T is built as set by manifold.gram_batch_size, see whitened_gram.
    """
    if geo.O < geo.K:
        eigvals, U = jnp.linalg.eigh(geo.whitened_gram(geo.manifold.gram_batch_size))
        return jnp.clip(eigvals, min=0.0), U, jnp.zeros((0,), dtype=eigvals.dtype)
    A = geo.whitened_jacobian()
    eigvals, V = jnp.linalg.eigh(A.T @ A)
    eigvals = jnp.clip(eigvals, min=0.0)  # rounding can make eigenvalues of a PSD matrix negative
    return eigvals, left_from_right(A @ V, eigvals, geo.cutoff(eigvals)), V


def lanczos_spectrum(geo: LocalGeometry):
    """
    Top-`rank` eigenpairs (rank capped at min(O, K)) by Lanczos on the smaller of A A^T and A^T A, each application
    one JVP and one VJP. Neither A nor a Gram matrix is formed; memory is lanczos_matvecs * min(O, K). The metric is
    then the low-rank G_r = alpha I + V_r Lambda_r V_r^T.
    """
    Av, ATv = geo.whitened_operators()
    rank = min(geo.manifold.rank, geo.O, geo.K)
    num_matvecs = geo.manifold.lanczos_matvecs or 2 * rank
    if geo.O < geo.K:
        eigvals, U = lanczos_top_eigh(lambda u: Av(ATv(u)), geo.O, rank, num_matvecs, geo.coords_mu.dtype)
        return eigvals, U, jnp.zeros((0,), dtype=eigvals.dtype)
    eigvals, V = lanczos_top_eigh(lambda v: ATv(Av(v)), geo.K, rank, num_matvecs, geo.coords_mu.dtype)
    AV = jax.vmap(Av, in_axes=1, out_axes=1)(V)
    return eigvals, left_from_right(AV, eigvals, geo.cutoff(eigvals)), V


def left_from_right(AV, eigvals, cutoff):
    """U = A V Lambda^{-1/2}, with columns zeroed where Lambda <= cutoff (their direction is in the kernel)."""
    keep = eigvals > cutoff
    return AV * jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, eigvals, 1.0)), 0.0)


def lanczos_top_eigh(matvec, n, rank, num_matvecs, dtype):
    """
    The top `rank` eigenpairs of a symmetric PSD (n, n) operator, by Lanczos (matfree, full reorthogonalization).
    Returns the eigenvalues, ascending and clipped at 0, (rank,), and the eigenvectors as columns, (n, rank).

    With num_matvecs >= n, the operator is materialized (n matvecs) and eigh is used instead: the same cost, exact,
    and Lanczos would have a NaN gradient there. Lanczos starts from a fixed vector, so the result is deterministic,
    and is differentiated by plain autodiff (matfree's custom adjoint needs the operator's parameters explicitly).
    """
    if num_matvecs >= n:
        dense = jax.vmap(matvec, out_axes=1)(jnp.eye(n, dtype=dtype))
        vals, vecs = jnp.linalg.eigh(0.5 * (dense + dense.T))  # symmetrized against rounding
        return jnp.clip(vals[-rank:], min=0.0), vecs[:, -rank:]

    v0 = jax.random.normal(jax.random.PRNGKey(0), (n,), dtype=dtype)
    tridiag = decomp.tridiag_sym(num_matvecs, custom_vjp=False)
    vals, vecs = eig.eigh_partial(tridiag)(matvec, v0)  # vecs as rows
    return jnp.clip(vals[-rank:], min=0.0), vecs[-rank:].T
