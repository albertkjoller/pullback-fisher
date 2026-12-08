"""Kernel diffusion: chains that move along the kernel of the Jacobian, solved as an SDE with diffrax."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from ..linalg import project_to_kernel

if TYPE_CHECKING:
    from ..geometry import PullbackManifold

SOLVERS = ("euler_heun", "heun", "spark", "euler")

# name -> (solver, Lévy area its Brownian motion needs)
_DIFFRAX_SOLVERS = {
    "euler": (diffrax.Euler, diffrax.BrownianIncrement),  # Itô
    "euler_heun": (diffrax.EulerHeun, diffrax.BrownianIncrement),  # Stratonovich
    "heun": (diffrax.Heun, diffrax.BrownianIncrement),  # Stratonovich
    "spark": (diffrax.SPaRK, diffrax.SpaceTimeLevyArea),  # Stratonovich
}


@eqx.filter_jit
def diffuse_on_kernel(
    key: jax.Array,
    manifold: PullbackManifold,
    theta0: jax.Array,
    X: jax.Array,
    num_chains: int,
    step_size: float,
    num_steps: int,
    solver: Literal["euler_heun", "heun", "spark", "euler"] = "euler_heun",
    differentiable: bool = False,
    save_path: bool = True,
    save_every: int = 1,
) -> jax.Array:
    """
    Kernel diffusion dtheta = sqrt(2) P_ker(theta) dW, solved with diffrax in num_steps constant steps of step_size.

    P_ker(theta) projects onto the kernel of the whitened Jacobian at theta, so every step keeps the predictions on X to first order. With
    decomposition="lanczos" the kernel is everything outside the top `rank` directions, so the chains move more freely and drift faster.
    The state is the subspace coordinates of the manifold's subspace, the other parameters stay at theta0.

    Args:
        key: PRNG key
        manifold: the pullback manifold (model, likelihood, prior, subspace, decomposition)
        theta0: (K_full,) starting point, e.g. the MAP, all parameters
        X: (N, ...) data whose predictions are kept
        num_chains: number of chains
        step_size: diffusion time per step
        num_steps: steps per chain
        solver: "euler_heun" (default), "heun" or "spark" solve the Stratonovich SDE; "euler" (Euler-Maruyama) the Itô SDE
        differentiable: draw the Brownian motion from a VirtualBrownianTree, with a checkpointed adjoint, so gradients can be taken through
            the paths. False: an UnsafeBrownianPath, which draws each increment once, which is much cheaper, but only for the forward pass.
        save_path: return the paths. False returns only the end points, so memory does not grow with num_steps (what sampling needs)
        save_every: with save_path, keep every save_every-th step (and always the last), so long paths of large models fit in memory.
    Returns:
        (num_chains, num_saved, K_full) paths of all parameters, starting at theta0, with num_saved = 1 + ceil(num_steps / save_every)
        (num_steps + 1 by default); with save_path=False the (num_chains, K_full) end points
    """
    if solver not in _DIFFRAX_SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; use one of {SOLVERS}")
    if not isinstance(save_every, int) or save_every < 1:
        raise ValueError(f"save_every must be a positive int, got {save_every!r}")
    solver_cls, levy_area = _DIFFRAX_SOLVERS[solver]

    # The state is the subspace coordinates (coords); the Brownian motion lives in the same space
    coords0 = manifold.subspace.project(theta0)
    t0, t1 = 0.0, step_size * num_steps
    bm_shape = (coords0.shape[0],)
    bm_factor = jnp.sqrt(2.0)
    # the saved times: every save_every-th step and the last (linspace hits t1 exactly)
    saved_steps = sorted({*range(save_every, num_steps + 1, save_every), num_steps})
    ts = jnp.linspace(t0, t1, num_steps + 1)[jnp.array(saved_steps)]
    saveat = diffrax.SaveAt(ts=ts) if save_path else diffrax.SaveAt(t1=True)

    def f(t, coords, args):  # no drift
        return jnp.zeros_like(coords)

    def g(t, coords, args):
        """Diffusion sqrt(2) P_ker(coords), as a matrix-free operator applied to dW by diffrax."""
        # coords are subspace coordinates; rebuild all parameters to get the local geometry there
        geo = manifold.get_local_geometry(manifold.subspace.embed(coords, theta0), X)
        return lx.FunctionLinearOperator(lambda dW: bm_factor * project_to_kernel(geo, dW), jax.ShapeDtypeStruct(bm_shape, coords.dtype))

    def single_chain(key):
        if differentiable:
            # a Brownian motion that can be queried consistently, also by the recomputation in the backward pass.
            # tol below the step size, so every step's increment is resolved
            bm = diffrax.VirtualBrownianTree(t0, t1, step_size / 4, bm_shape, key, levy_area=levy_area)
            adjoint = diffrax.RecursiveCheckpointAdjoint()
        else:
            # constant steps query each interval exactly once, so fresh increments per query suffice. The default adjoint rejects this path.
            bm = diffrax.UnsafeBrownianPath(bm_shape, key, levy_area=levy_area)
            adjoint = diffrax.DirectAdjoint()  # runs the solve as a plain loop

        # Define the SDE as a multi-term: the drift f and the diffusion g, with the Brownian motion bm
        terms = diffrax.MultiTerm(diffrax.ODETerm(f), diffrax.ControlTerm(g, bm))

        # Solve the SDE with diffrax, returning the saved times. The solver is a diffrax.SDE solver, with a constant step size.
        sol = diffrax.diffeqsolve(
            terms,
            solver_cls(),
            t0,
            t1,
            dt0=step_size,
            y0=coords0,
            saveat=saveat,
            stepsize_controller=diffrax.ConstantStepSize(),
            max_steps=num_steps + 1,
            adjoint=adjoint,
        )

        # The solution sol.ys is in subspace coordinates; embed them back to all parameters, with the rest frozen at theta0.
        if not save_path:  # (1, K) end point in subspace coordinates -> (K_full,) all parameters
            return manifold.subspace.embed(sol.ys[-1], theta0)
        path = jnp.concatenate([coords0[None], sol.ys])  # include the starting point
        return jax.vmap(lambda coords: manifold.subspace.embed(coords, theta0))(path)  # (num_saved, K) -> (num_saved, K_full)

    # Run num_chains in parallel, each with a different key
    return jax.vmap(single_chain)(jax.random.split(key, num_chains))
