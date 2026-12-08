"""Linear algebra helpers: square roots of the Fisher blocks, and projections onto the image and kernel of J."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from ..geometry import LocalGeometry


def mat_sqrt(blocks: jax.Array, min_eigval: float = 1e-30):
    """Symmetric PSD square root of a batch of (P, P) matrices."""
    eigvals, eigvecs = jnp.linalg.eigh(blocks)
    sqrt_eigvals = jnp.sqrt(jnp.clip(eigvals, min=min_eigval))
    return jnp.einsum("nij,nj,nkj->nik", eigvecs, sqrt_eigvals, eigvecs)


def project_to_image(geo: LocalGeometry, epsilon: jax.Array) -> jax.Array:
    """
    Orthogonal projection of a tangent vector onto the row space of the Jacobian at mu, the directions that change
    the predictions: P_img = V V^T with V the right singular vectors of the whitened Jacobian A = L^T J above the
    eigenvalue cutoff.  (K,) -> (K,)

    When the decomposition stores V (O >= K), this is two (K, r) matrix products. Otherwise (O < K) it is applied
    matrix-free as J^+ J epsilon, from one Jacobian-vector and one vector-Jacobian product and the Gram eigenvectors.

    With decomposition="lanczos" the image is the span of the top `rank` eigenvectors, and the rest counts as kernel,
    consistent with the rank-r metric.
    """
    V = geo.eigvecs_right
    if V.ndim == 2:  # (K, r) right eigenvectors are stored
        keep = geo.eigvals > geo.cutoff(geo.eigvals)  # the same cutoff as in LocalGeometry.build
        return V @ jnp.where(keep, V.T @ epsilon, 0.0)
    return geo.J_pinv_v(geo.Jv(epsilon))


def project_to_kernel(geo: LocalGeometry, epsilon: jax.Array) -> jax.Array:
    """Orthogonal projection onto the kernel of the Jacobian at mu, (I - P_img) epsilon.  (K,) -> (K,)"""
    return epsilon - project_to_image(geo, epsilon)
