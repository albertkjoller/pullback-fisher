"""
SDE solvers for vector fields whose drift and diffusion share an expensive computation, such as the local geometry.

diffrax evaluates the terms of a MultiTerm separately, so a drift and a diffusion that both need the local geometry at y build it
twice there; XLA does not merge the two builds. SharedSDETerm computes the shared part once per evaluation point. diffrax's
Euler and Heun take it as it is; SharedEulerHeun is diffrax's Euler-Heun scheme for it (EulerHeun itself needs a MultiTerm):

    terms = SharedSDETerm(
        prepare=lambda t, coords, args: manifold.get_local_geometry(manifold.subspace.embed(coords, theta0), X),
        drift=lambda geo: -geo.J_pinv_v(geo.eta_mu - eta0),
        diffusion=lambda geo, dW: jnp.sqrt(2.0) * project_to_kernel(geo, dW),
        bm=diffrax.UnsafeBrownianPath(shape, key),
    )
    sol = diffrax.diffeqsolve(terms, SharedEulerHeun(), t0, t1, dt0, y0, ...)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar

import diffrax
import jax
import jax.numpy as jnp


class SharedSDETerm(diffrax.AbstractTerm):
    """
    The Stratonovich SDE dy = drift(s) dt + diffusion(s, dW), with s = prepare(t, y, args) computed once per evaluation point
    and passed to both. Its control is (dt, dW).
    """

    prepare: Callable  # (t, y, args) -> s, the shared computation, e.g. the local geometry at y
    drift: Callable  # s -> dy/dt, a pytree like y
    diffusion: Callable  # (s, dW) -> the displacement for the increment dW, a pytree like y
    bm: diffrax.AbstractBrownianPath

    def vf(self, t, y, args):
        """The shared computation s at (t, y): the vector field, applied to a control by prod."""
        return self.prepare(t, y, args)

    def contr(self, t0, t1, **kwargs):
        return t1 - t0, self.bm.evaluate(t0, t1, **kwargs)

    def prod(self, vf, control):
        """drift(s) dt + diffusion(s, dW)."""
        dt, dW = control
        return jax.tree.map(lambda f, g: f * dt + g, self.drift(vf), self.diffusion(vf, dW))


class SharedEulerHeun(diffrax.EulerHeun):
    """
    diffrax's Euler-Heun scheme for a SharedSDETerm, with the shared computation done once at y0 and once at the predictor:

        y' = y0 + g(y0) dW,    y1 = y0 + f(y0) dt + 1/2 (g(y0) + g(y')) dW.

    Converges to the Stratonovich solution; as EulerHeun, use it with constant steps. The drift-only and diffusion-only parts
    come from prod with a zero dW or dt: one extra drift and diffusion product, not an extra prepare.
    """

    term_structure: ClassVar = SharedSDETerm

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        del solver_state, made_jump
        # diffeqsolve wraps the term (WrapTerm), which forwards only vf, contr, prod and vf_prod
        dt, dW = terms.contr(t0, t1)
        no_dt, no_dW = jnp.zeros_like(dt), jax.tree.map(jnp.zeros_like, dW)
        s0 = terms.vf(t0, y0, args)  # the one prepare at y0
        f0 = terms.prod(s0, (dt, no_dW))
        g0 = terms.prod(s0, (no_dt, dW))
        y_prime = jax.tree.map(jnp.add, y0, g0)
        g_prime = terms.vf_prod(t0, y_prime, args, (no_dt, dW))  # the one prepare at the predictor
        y1 = jax.tree.map(lambda y, f, g, gp: y + f + 0.5 * (g + gp), y0, f0, g0, g_prime)
        return y1, None, dict(y0=y0, y1=y1), None, diffrax.RESULTS.successful

    def func(self, terms, t0, y0, args):
        return terms.vf(t0, y0, args)
