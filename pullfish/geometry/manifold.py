"""
A manifold defined by the pullback Fisher metric.

Names and shape symbols, used consistently:

    theta       (K_full,)  all parameters, as a flat vector
    coords      (K,)       the subspace coordinates of theta, the parameters inference is over (all by default)
    mu          (K_full,)  the base point, the parameters the local geometry is built at; coords_mu, eta_mu, ...
                           are values at mu

    K   subspace dimension (the length of a tangent vector)
    N   data points
    P   natural parameters per data point
    O   N * P, the total size of eta = predict_fn(theta, X)

The metric at theta is the Gauss-Newton (pullback Fisher) metric

    G(theta) = J^T I J + prior_precision * Identity_K

with J the (O, K) Jacobian of eta with respect to the subspace coordinates, and I the block-diagonal Fisher information
of the likelihood, defined from N blocks of shape (P, P). The prior adds a constant to the metric in every direction, so
it is always positive definite, and can also be interpreted as a regularizer. The metric is never materialized, only its
products with vectors, and its spectrum is computed in build with the method set by manifold.decomposition, see
spectrum.py.
"""

import dataclasses
from collections.abc import Callable
from functools import partial
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp

from ..likelihoods.base import ExponentialFamilyLikelihood
from ..subspace import FullSpace, Subspace
from .spectrum import decompose


class PullbackManifold(eqx.Module):
    """
    A manifold in parameter space with the pullback Fisher metric.

    Args:
        predict_fn: (coordinates, X) -> eta (N, P), the natural parameters of the likelihood at the coordinates
        likelihood: defines the Fisher information on the natural parameters
        prior_precision: precision of the isotropic Gaussian prior on the coordinates, added to the metric everywhere
        subspace: the coordinates to do inference over (default: all), see subspace.py
        decomposition: how the spectrum of A = L^T J is computed, "svd" (thin SVD of A), "eigh" (eigh of the smaller of
            A A^T and A^T A) or "lanczos" (the top `rank` eigenpairs of the smaller of A A^T and A^T A, matrix-free).
        rank: for decomposition="lanczos", the number of eigenpairs kept, so the metric is exactly rank r:
            G_r = alpha I + V_r Lambda_r V_r^T, the other directions carry only the prior. Every other function (powers,
            log-determinant, the kernel projection) uses G_r consistently.
        lanczos_matvecs: Lanczos iterations, which set how accurately those r eigenpairs are found (default 2 * rank;
            with rank iterations the last ones have not converged). Memory is lanczos_matvecs * min(O, K).
        atol, rtol: eigenvalues of A^T A at or below max(atol, rtol * lambda_max) are treated as zero, so their
            directions belong to the kernel. rtol=None picks the rounding-noise level of the decomposition, see
            LocalGeometry.build.
        per_example: build A from one Jacobian per data point (cost linear in N) instead of from VJPs of the whole batch
            (cost quadratic in N), see LocalGeometry.whitened_jacobian. Requires that row n of predict_fn(theta, X)
            depends only on X[n] (no batch norm in training mode, no attention across the batch). Ignored when X is
            None. Only matters when rows of A are materialized (decomposition "svd"/"eigh" with O < K): a row is
            nonzero for one data point, so a whole-batch VJP wastes work on the other N - 1. Lanczos and the metric
            products apply A to general vectors, where every point contributes, so they are unaffected.
        gram_batch_size: for decomposition="eigh" with O < K, how the (O, O) Gram matrix A A^T is formed.
            None materializes A (O, K) and forms A @ A.T. An int B builds the Gram matrix-free, B rows at a time, so
            A is never held. Relative to None it costs about c / P times as much, with c the cost of one model pass
            per data point and parameter, so it pays off in time as well as memory when P is large. B ~ 8-32 is a
            good default; see LocalGeometry.whitened_gram for the costs.
    """

    # Every field but prior_precision is static (part of the pytree structure, never traced): changing one recompiles.
    # prior_precision is an array leaf, so it can be traced, vmapped over and differentiated without recompiling.
    predict_fn: Callable = eqx.field(static=True)  # (theta, X) -> eta (N, P), natural parameters
    likelihood: ExponentialFamilyLikelihood = eqx.field(static=True)  # the likelihood, which defines the Fisher metric
    prior_precision: jax.Array = eqx.field(converter=jnp.asarray)  # the precision of the isotropic Gaussian prior
    subspace: Subspace = eqx.field(static=True, default=FullSpace())  # the subspace to do inference over
    decomposition: Literal["svd", "eigh", "lanczos"] = eqx.field(static=True, default="svd")  # see spectrum.py
    atol: float = eqx.field(static=True, default=1e-6)  # absolute eigenvalue cutoff
    rtol: float | None = eqx.field(static=True, default=None)  # relative cutoff; None: rounding-noise level
    per_example: bool = eqx.field(static=True, default=True)  # build A per data point, see whitened_jacobian
    gram_batch_size: int | None = eqx.field(static=True, default=None)  # see LocalGeometry.whitened_gram
    rank: int | None = eqx.field(static=True, default=None)  # eigenpairs kept by decomposition="lanczos"
    lanczos_matvecs: int | None = eqx.field(static=True, default=None)  # Lanczos iterations, default 2 * rank

    def __check_init__(self):
        if self.decomposition not in ("svd", "eigh", "lanczos"):
            raise ValueError(f"unknown decomposition {self.decomposition!r}, expected 'svd', 'eigh' or 'lanczos'")
        if self.decomposition == "lanczos" and (self.rank is None or self.rank < 1):
            raise ValueError("decomposition='lanczos' needs a positive rank")

    @eqx.filter_jit
    def get_local_geometry(self, mu: jax.Array, X: jax.Array, data_scale: float = 1.0):
        """
        The local geometry at the base point mu: the metric (pullback Fisher plus prior) and the spectrum of the
        whitened Jacobian, see LocalGeometry.

        Args:
            mu: (K_full,)  base point, all parameters
            X: (N, ...)  data points
            data_scale: scale of the data term, e.g. N/B when batching
        Returns:
            LocalGeometry instance, which is a registered pytree.
        """
        return LocalGeometry.build(manifold=self, X=X, data_scale=data_scale, mu=mu)


class LocalGeometry(eqx.Module):
    """
    The local geometry at a base point mu: the metric G = A^T A + alpha I on the tangent space at mu (vectors of the K
    subspace coordinates), the pullback of the Fisher plus the prior. A = sqrt(data_scale) L^T J is the whitened
    Jacobian at mu (O, K), with the Fisher I = L L^T and the prior precision alpha.

    A is never stored. It is available as products (Av, ATv, whitened_operators) or materialized on request
    (whitened_jacobian, whitened_gram), and its spectrum (eigvals, eigvecs_left, eigvecs_right) is computed in build
    with the method set by manifold.decomposition, see spectrum.py.

    L is the likelihood's factor of the Fisher (any L with L L^T = I, see sqrt_fisher_vp), so A, the Gram A A^T and
    eigvecs_left depend on that choice (another factor changes A to Q^T A, with Q orthogonal per data point). A^T A, and
    so the metric, its spectrum, eigvecs_right and everything built from them, does not.

    An equinox Module (a pytree), so it can be passed through jit and vmap.
    """

    manifold: PullbackManifold  # configuration, see PullbackManifold
    X: jax.Array  # (N, ...)  data points
    data_scale: float  # scale of the data term, e.g. N/B when batching
    mu: jax.Array  # (K_full,)  base point, all parameters
    coords_mu: jax.Array  # (K,)       its subspace coordinates
    eta_mu: jax.Array  # (N, P)     natural parameters at mu
    mean_params_mu: jax.Array  # (N, P)     data_scale * E[T(y)] at mu
    fisher_state_mu: dict  # likelihood-specific Fisher quantities at mu, see likelihood.fisher_state
    atol: float  # absolute eigenvalue cutoff, from the manifold
    rtol: float  # relative eigenvalue cutoff actually used (resolved if the manifold's rtol is None)
    eigvals: jax.Array = None  # (r,)    eigenvalues of A A^T, ascending
    eigvals_inv: jax.Array = None  # (r,)    their inverses, 0 at or below the cutoff
    eigvecs_left: jax.Array = None  # (O, r)  U, eigenvectors of A A^T, with r = min(O, K), or the rank for "lanczos"
    eigvecs_right: jax.Array = None  # (K, r)  V, eigenvectors of A^T A; empty (0,) when O < K (unused there)

    @classmethod
    def build(cls, manifold, X, data_scale, mu):
        """The local geometry at mu: one forward pass for eta and the Fisher, then the spectrum of A."""
        # Get the subspace coordinates and the predictions at mu, and the sizes O, K
        coords_mu = manifold.subspace.project(mu)
        eta_mu = manifold.predict_fn(manifold.subspace.embed(coords_mu, mu), X)
        O, K = eta_mu.size, coords_mu.shape[0]

        # Set the relative cutoff for the eigenvalues of A^T A
        rtol = manifold.rtol
        if rtol is None:  # rounding-noise level of the decomposition: eigh and lanczos square A, svd does not
            r_eps = min(O, K) * float(jnp.finfo(coords_mu.dtype).eps)
            rtol = r_eps**2 if manifold.decomposition == "svd" else r_eps

        # Instantiate the LocalGeometry with the Fisher and the cutoff, but without the spectrum
        geo = cls(
            manifold=manifold,
            X=X,
            data_scale=data_scale,
            mu=mu,
            coords_mu=coords_mu,
            eta_mu=eta_mu,
            mean_params_mu=data_scale * manifold.likelihood.mean_params(eta_mu),
            fisher_state_mu=manifold.likelihood.fisher_state(eta_mu),
            atol=manifold.atol,
            rtol=rtol,
        )

        # Compute the spectrum of A = sqrt(data_scale) L^T J at mu, with the method set by manifold.decomposition
        eigvals, U, V = decompose(geo)
        keep = eigvals > geo.cutoff(eigvals)  # eigenvalues above the cutoff
        safe_eigvals = jnp.where(keep, eigvals, 1.0)  # no division by 0, whose gradient would be NaN
        eigvals_inv = jnp.where(keep, 1.0 / safe_eigvals, 0.0)  # 1/lambda above the cutoff, 0 below

        # Return the LocalGeometry with the spectrum
        return dataclasses.replace(geo, eigvals=eigvals, eigvals_inv=eigvals_inv, eigvecs_left=U, eigvecs_right=V)

    @property
    def K(self):
        return self.coords_mu.shape[0]

    @property
    def O(self):
        return self.eta_mu.size

    def cutoff(self, eigvals):
        """Eigenvalues at or below max(atol, rtol * lambda_max) are treated as zero."""
        return jnp.maximum(self.atol, self.rtol * jnp.max(eigvals))

    # ------------------------------------------------------------------ coordinates and predictions

    def project(self, theta: jax.Array) -> jax.Array:
        """All parameters -> subspace coordinates."""
        return self.manifold.subspace.project(theta)

    def embed(self, coords: jax.Array) -> jax.Array:
        """Subspace coordinates -> all parameters, the rest taken from mu."""
        return self.manifold.subspace.embed(coords, self.mu)

    def predict(self, coords: jax.Array) -> jax.Array:
        """Predict natural parameters from the subspace coordinates."""
        return self.manifold.predict_fn(self.embed(coords), self.X)

    def mean_params(self, eta: jax.Array) -> jax.Array:
        """data_scale * E[T(y)] at natural parameters eta."""
        return self.data_scale * self.manifold.likelihood.mean_params(eta)

    # ------------------------------------------------------------------ Fisher products

    def fisher_state(self, eta: jax.Array) -> dict:
        """Fisher quantities at natural parameters eta, to pass as `state` to Iv / Lv / LTv."""
        return self.manifold.likelihood.fisher_state(eta)

    def Iv(self, w, state=None):
        """data_scale * I w, with I the Fisher at state (default mu).  (N, P) -> (N, P)"""
        state = self.fisher_state_mu if state is None else state
        return self.data_scale * self.manifold.likelihood.fvp(state, w)

    def Lv(self, w, state=None):
        """sqrt(data_scale) * L w, with the Fisher I = L L^T at state (default mu).  (N, P) -> (N, P)"""
        state = self.fisher_state_mu if state is None else state
        return jnp.sqrt(self.data_scale) * self.manifold.likelihood.sqrt_fisher_vp(state, w)

    def LTv(self, w, state=None):
        """sqrt(data_scale) * L^T w, with the Fisher I = L L^T at state (default mu).  (N, P) -> (N, P)"""
        state = self.fisher_state_mu if state is None else state
        return jnp.sqrt(self.data_scale) * self.manifold.likelihood.sqrt_fisher_T_vp(state, w)

    # ------------------------------------------------------------------ Jacobian products

    def Jv(self, v, coords=None):
        """Jacobian-vector product, with J the Jacobian at coords (default mu).  (K,) -> (N, P)"""
        coords = self.coords_mu if coords is None else coords
        return jax.jvp(self.predict, (coords,), (v,))[1]

    def JTv(self, w, coords=None):
        """vector-Jacobian product, with J the Jacobian at coords (default mu).  (N, P) -> (K,)"""
        coords = self.coords_mu if coords is None else coords
        return jax.vjp(self.predict, coords)[1](w)[0]

    # ------------------------------------------------------- the whitened Jacobian A = sqrt(data_scale) L^T J at mu

    def whitened_operators(self):
        """
        (Av, ATv) as two functions that share one linearization at mu, so repeated products (Lanczos, the
        matrix-free Gram) do not redo the forward pass. Linearization holds the forward pass's activations in memory.
        """
        _, J = jax.linearize(self.predict, self.coords_mu)
        J_T = jax.linear_transpose(J, self.coords_mu)
        Av = lambda v: jnp.ravel(self.LTv(J(v)))  # v is (K,) and Av is (O,), ordered like jnp.ravel of (N, P)
        ATv = lambda u: J_T(self.Lv(u.reshape(self.eta_mu.shape)))[0]  # u is (O,) and ATv is (K,)
        return Av, ATv

    # Av / ATv: a single product (one forward pass each). Several products in one place: call whitened_operators once
    # and reuse its functions (one shared forward pass).

    def Av(self, v):
        """A v.  (K,) -> (O,), ordered like jnp.ravel of (N, P)"""
        return self.whitened_operators()[0](v)

    def ATv(self, u):
        """A^T u.  (O,) -> (K,)"""
        return self.whitened_operators()[1](u)

    def whitened_jacobian(self):
        """
        Materialize A (O, K), from min(O, K) Jacobian products:
            O >= K:             K JVPs of the whole batch (columns A e_k); linear in N.
            O < K, per_example: per data point, P VJPs of that point's prediction alone; linear in N.
            O < K, otherwise:   O VJPs of the whole batch (rows A^T e_o), each a backward pass over all N points.
        per_example only matters here and in whitened_gram: a row A^T e_o involves one data point only.
        """
        if self.O >= self.K:
            Av, _ = self.whitened_operators()
            return jax.vmap(Av, out_axes=1)(jnp.eye(self.K, dtype=self.coords_mu.dtype))

        if self._per_example():
            N, P = self.eta_mu.shape
            basis = jnp.eye(P, dtype=self.eta_mu.dtype)[:, None, :]  # (P, 1, P)
            rows = lambda n: jax.vmap(self._point_whitened_vjp(n))(basis)  # (P, K)
            return jax.vmap(rows)(jnp.arange(N)).reshape(self.O, self.K)

        _, ATv = self.whitened_operators()
        return jax.vmap(ATv)(jnp.eye(self.O, dtype=self.eta_mu.dtype))

    def whitened_gram(self, batch_size: int | None = None):
        """
        The Gram matrix A A^T (O, O).

        Two ways to build it:
            batch_size=None:  build A, then A @ A.T
            batch_size=B:     row by row, B rows at a time, as row o = A (A^T e_o): a VJP gives the row A^T e_o of
                              A, a JVP over the whole batch multiplies it by A. A is never held.

        Cost per Gram row (c = cost of one model pass per data point and parameter):
            None:  c K for the row of A  +  O K to multiply it by A^T
            B:     c K for the row of A  +  c N K for the full-batch JVP
        The dense product pays K for each of the O = N P outputs; the JVP gives all P outputs of a data point in one
        pass. So B costs about (c N K) / (N P K) = c / P times as much as None: more when P is small, less when P is
        large. Both are quadratic in N overall.

        Memory: None holds A, O K. B holds the Gram, O^2, plus B rows and the JVP's intermediate values.

        per_example sets how each row A^T e_o is built, in both ways (see whitened_jacobian).
        """
        if batch_size is None:
            A = self.whitened_jacobian()
            return A @ A.T

        Av, ATv = self.whitened_operators()
        P = self.eta_mu.shape[1]
        dtype = self.eta_mu.dtype
        if self._per_example():  # row A^T e_o from a VJP of data point o // P alone
            row = lambda o: Av(self._point_whitened_vjp(o // P)(jax.nn.one_hot(o % P, P, dtype=dtype)[None]))
        else:  # otherwise from a VJP of the whole batch
            row = lambda o: Av(ATv(jax.nn.one_hot(o, self.O, dtype=dtype)))
        gram = jax.lax.map(row, jnp.arange(self.O), batch_size=batch_size)
        return 0.5 * (gram + gram.T)  # symmetrize away rounding differences between rows

    def _per_example(self):
        """Whether rows of A can come from one data point at a time, see PullbackManifold.per_example."""
        if not self.manifold.per_example or self.X is None:
            return False
        if self.X.shape[0] != self.eta_mu.shape[0]:
            raise ValueError(
                f"per_example=True needs one row of predict_fn per row of X, got X {self.X.shape} and eta "
                f"{self.eta_mu.shape}; set per_example=False on the PullbackManifold"
            )
        return True

    def _point_whitened_vjp(self, n):
        """w (1, P) -> J_n^T L_n w (K,), with J_n the Jacobian of data point n's prediction alone."""
        _, vjp = jax.vjp(lambda coords: self.manifold.predict_fn(self.embed(coords), self.X[n][None]), self.coords_mu)
        state_n = jax.tree_util.tree_map(lambda leaf: leaf[n][None], self.fisher_state_mu)  # a batch of one
        return lambda w: vjp(self.Lv(w, state_n))[0]

    # ------------------------------------------------------------------ the metric G = J^T I J + alpha I at mu

    @jax.jit
    def ggn_v(self, v):
        """J^T I J v at mu, the data part of the metric, exact (not from the spectrum).  (K,) -> (K,)"""
        return self.JTv(self.Iv(self.Jv(v)))

    @jax.jit
    def metric_v(self, v):
        """G v = J^T I J v + alpha v at mu, exact (not from the spectrum).  (K,) -> (K,)"""
        return self.ggn_v(v) + self.manifold.prior_precision * v

    @partial(jax.jit, static_argnames=("power",))
    def metric_power_v(self, v, power: float):
        """
        G^power v for power in {-1, -1/2, +1/2, +1}, matrix-free from the stored spectrum.  (K,) -> (K,)

        With decomposition="lanczos" only the top `rank` eigenpairs are stored, so every power (+1 too) uses the
        rank-r metric G_r = alpha I + V_r Lambda_r V_r^T. metric_v instead always applies the exact G.

        Gradients: for power=-1 with "svd" and "eigh", x = G^{-1} v is differentiated as the solution of G x = v, not through
        the decomposition: eigenvectors have no well-defined gradient where eigenvalues (nearly) coincide, as in the kernel of J,
        and differentiating them gives NaN or wrong values. Differentiating G x = v gives G dx + dG x = dv, so

            dx = G^{-1} (dv - dG x),

        where dG x is the change of metric_v(x) with x held fixed (model JVPs and VJPs). In reverse mode, with w = G^{-1} x_bar
        for the incoming gradient x_bar, the gradient with respect to v is w and that with respect to the inputs of G (alpha, e.g.)
        is -w^T dG x. jax.lax.custom_linear_solve computes this, using the spectral solve for both G^{-1} products and never
        differentiating it. The other powers, and "lanczos", are still differentiated through the decomposition.
        """
        if power == -1.0 and self.manifold.decomposition != "lanczos":
            solve = lambda _, b: self._spectral_power_v(b, -1.0)  # never differentiated by custom_linear_solve
            return jax.lax.custom_linear_solve(self.metric_v, v, solve, symmetric=True)
        return self._spectral_power_v(v, power)

    def _spectral_power_v(self, v, power: float):
        """G^power v from the stored spectrum; see metric_power_v."""
        alpha, lam = self.manifold.prior_precision, self.eigvals

        if self.K > self.O:  # from the Gram eigenvectors U: G^power = alpha^power I + A^T U diag(gain) U^T A
            sqrt_alpha, sqrt_alpha_lam = jnp.sqrt(alpha), jnp.sqrt(alpha + lam)
            gain = {
                -1.0: -1 / (alpha * (alpha + lam)),
                -0.5: -1 / (alpha * sqrt_alpha_lam + sqrt_alpha * (alpha + lam)),
                +0.5: 1 / (sqrt_alpha_lam + sqrt_alpha),
                +1.0: jnp.ones_like(lam),
            }[power]
            U = self.eigvecs_left
            Av, ATv = self.whitened_operators()  # one forward pass for both products
            return jnp.power(alpha, power) * v + ATv(U @ (gain * (U.T @ Av(v))))

        # O >= K: from the r stored eigenvectors V (K, r) of A^T A. G has eigenvalue alpha in all other directions
        V = self.eigvecs_right
        if V.shape[1] == self.K:  # all K eigenvectors stored: no alpha term, so alpha = 0 works with negative powers
            return V @ ((alpha + lam) ** power * (V.T @ v))
        # r < K: alpha^power v, plus a correction to (alpha + lam)^power along each stored eigenvector
        return alpha**power * v + V @ (((alpha + lam) ** power - alpha**power) * (V.T @ v))

    @jax.jit
    def log_det_metric(self):
        """
        log|G| = (K - r) log alpha + sum_i log(alpha + lambda_i) at mu, from the r stored eigenvalues: G has eigenvalue alpha + lambda_i
        along each stored eigenvector and alpha in the other K - r directions. r = K when O >= K, so the first term vanishes.

        For decomposition="lanczos" it is log|G_r| of the low-rank metric G_r, exact for G_r, so densities using it stay normalized.
        """
        alpha, K, r = self.manifold.prior_precision, self.K, self.eigvals.shape[0]
        return (K - r) * jnp.log(alpha) + jnp.sum(jnp.log(alpha + self.eigvals))

    # ------------------------------------------------------------------ from the spectrum

    def J_pinv_v(self, r):
        """
        J^+ r = A^+ L^T r = A^T U Lambda^{-1} U^T L^T r: the pseudoinverse of J, weighted by the Fisher I (the plain
        Moore-Penrose one when I is a multiple of the identity), from the stored spectrum with eigenvalues below the
        cutoff dropped.  (N, P) -> (K,)

        For a residual r in predictions it is the Gauss-Newton step: the shortest v minimizing (J v - r)^T I (J v - r).
        """
        U, Lambda_inv = self.eigvecs_left, self.eigvals_inv
        s = (U @ (Lambda_inv * (U.T @ jnp.ravel(self.LTv(r))))).reshape(r.shape)
        return self.JTv(self.Lv(s))
