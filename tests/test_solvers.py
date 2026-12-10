"""SharedEulerHeun: the same scheme as diffrax's EulerHeun, with the shared computation done once per evaluation point."""

import re

import diffrax
import jax
import jax.numpy as jnp
import lineax as lx
import pytest

from helpers import KEY

import pullfish as pf
from pullfish.linalg import project_to_kernel
from pullfish.methods.solvers import SharedEulerHeun, SharedSDETerm

STEP, NUM_STEPS = 0.05, 8


X = jax.random.normal(jax.random.PRNGKey(0), (20, 2))


def problem():
    """
    A small regression manifold (4 parameters, 20 outputs, so the decomposition has distinct eigenvalues and gradients through
    it are finite), its start point, the geometry at a point, and predictions to restore towards (off those at theta0).
    """
    model = lambda theta, X: jnp.tanh(X @ theta[:2, None] * theta[2] + theta[3])
    manifold = pf.PullbackManifold(model, pf.GaussianLikelihoodKnownVariance(1.0), 1.0, decomposition="eigh")
    theta0 = jnp.array([0.5, -0.3, 1.0, 0.1])
    geo_at = lambda theta: manifold.get_local_geometry(theta, X)
    return manifold, theta0, geo_at, model(theta0, X) + 0.05


def solve(shared, rate, differentiable, saveat):
    """Kernel diffusion with a restoring drift, solved by SharedEulerHeun (shared) or diffrax's EulerHeun on a MultiTerm."""
    manifold, theta0, geo_at, eta0 = problem()
    drift = lambda geo: -rate * geo.J_pinv_v(geo.eta_mu - eta0)
    diffusion = lambda geo, dW: jnp.sqrt(2.0) * project_to_kernel(geo, dW)
    t1, shape = STEP * NUM_STEPS, theta0.shape
    if differentiable:
        bm, adjoint = diffrax.VirtualBrownianTree(0.0, t1, STEP / 4, shape, KEY), diffrax.RecursiveCheckpointAdjoint()
    else:
        bm, adjoint = diffrax.UnsafeBrownianPath(shape, KEY), diffrax.DirectAdjoint()
    if shared:
        terms, solver = SharedSDETerm(lambda t, y, args: geo_at(y), drift, diffusion, bm), SharedEulerHeun()
    else:
        g = lambda t, y, args: lx.FunctionLinearOperator(lambda dW: diffusion(geo_at(y), dW), jax.ShapeDtypeStruct(shape, y.dtype))
        terms = diffrax.MultiTerm(diffrax.ODETerm(lambda t, y, args: drift(geo_at(y))), diffrax.ControlTerm(g, bm))
        solver = diffrax.EulerHeun()
    sol = diffrax.diffeqsolve(
        terms, solver, 0.0, t1, STEP, theta0, saveat=saveat, adjoint=adjoint,
        stepsize_controller=diffrax.ConstantStepSize(), max_steps=NUM_STEPS + 1,
    )  # fmt: skip
    return sol.ys


@pytest.mark.parametrize("differentiable", [False, True])
@pytest.mark.parametrize("save_path", [False, True])
def test_matches_euler_heun(differentiable, save_path):
    ts = jnp.linspace(0.0, STEP * NUM_STEPS, NUM_STEPS + 1)[2::2]
    saveat = diffrax.SaveAt(ts=ts) if save_path else diffrax.SaveAt(t1=True)
    expected = solve(False, 2.0, differentiable, saveat)
    ys = solve(True, 2.0, differentiable, saveat)
    assert ys.shape == expected.shape == ((ts.size if save_path else 1), expected.shape[-1])
    assert jnp.allclose(ys, expected, atol=1e-12)


def test_gradients_match_euler_heun():
    saveat = diffrax.SaveAt(ts=jnp.linspace(0.0, STEP * NUM_STEPS, NUM_STEPS + 1)[1:])
    loss = lambda rate, shared: jnp.sum(solve(shared, rate, True, saveat) ** 2)
    grad = jax.grad(loss)(2.0, True)
    assert jnp.allclose(grad, jax.grad(loss)(2.0, False), rtol=1e-10)
    eps = 1e-5
    assert jnp.isclose(grad, (loss(2.0 + eps, True) - loss(2.0 - eps, True)) / (2 * eps), rtol=1e-5)


def test_builds_the_geometry_twice_per_step():
    # eigendecompositions in the compiled solve: at y0 and at the predictor; on a MultiTerm also once more for the drift
    def count(shared):
        hlo = jax.jit(lambda: solve(shared, 2.0, False, diffrax.SaveAt(t1=True))).lower().compile().as_text()
        return len(re.findall(r"syevd", hlo))

    if count(False) == 0:
        pytest.skip("the backend's eigendecomposition is not a LAPACK syevd call")
    assert count(True) == 2 and count(False) == 3


def test_without_drift_is_kernel_diffusion():
    manifold, theta0, geo_at, _ = problem()
    terms = SharedSDETerm(
        lambda t, y, args: geo_at(y),
        lambda geo: jnp.zeros_like(geo.coords_mu),
        lambda geo, dW: jnp.sqrt(2.0) * project_to_kernel(geo, dW),
        diffrax.UnsafeBrownianPath(theta0.shape, jax.random.split(KEY, 1)[0]),
    )
    sol = diffrax.diffeqsolve(
        terms, SharedEulerHeun(), 0.0, STEP * NUM_STEPS, STEP, theta0, adjoint=diffrax.DirectAdjoint(),
        stepsize_controller=diffrax.ConstantStepSize(), max_steps=NUM_STEPS + 1,
    )  # fmt: skip
    expected = pf.diffuse_on_kernel(KEY, manifold, theta0, X, 1, STEP, NUM_STEPS, save_path=False)
    assert jnp.allclose(sol.ys[-1], expected[0], atol=1e-12)
