"""The KernelDiffusion estimator: paths, draws, predictions kept on the training data, options."""

import jax
import jax.numpy as jnp
import pytest
from jax.flatten_util import ravel_pytree

from helpers import KEY, make_problem, mlp

import pullfish as pf


@pytest.mark.parametrize("solver", ["euler_heun", "heun", "spark", "euler"])
def test_kernel_diffusion(solver):
    params, X = make_problem(3)
    kd = pf.KernelDiffusion(mlp, "classification", 1.0, step_size=1e-3, num_steps=10, solver=solver).fit(params, X)
    paths = kd.sample_paths(KEY, 2, flat=True)
    theta = ravel_pytree(params)[0]
    assert paths.shape == (2, 11, theta.shape[0])
    assert jnp.allclose(paths[:, 0], theta)
    assert not jnp.allclose(paths[:, -1], theta)
    draws = kd.sample(KEY, 2, flat=True)
    assert jnp.allclose(draws, paths[:, -1])
    # the chains keep the predictions on the training data to first order
    probs = lambda t: jax.nn.softmax(mlp(kd.manifold_.predict_fn.unravel(t), X))
    assert jnp.max(jnp.abs(jax.vmap(probs)(draws) - probs(theta))) < 1e-2


def test_steps_stay_in_the_kernel():
    # every increment is orthogonal to the image of the whitened Jacobian at its start, so the predictions on the
    # training data change only at second order: the drift shrinks faster than the distance travelled.
    # Overparameterized (5 points, 39 parameters), so the kernel is large; compared in natural parameters, since
    # adding a constant to every logit is itself a direction in the kernel.
    params, X = make_problem(3, n=5)
    theta = ravel_pytree(params)[0]
    eta = lambda t, kd: kd.manifold_.predict_fn(t, X)
    ratio = {}
    for step_size in (1e-3, 1e-4):
        kd = pf.KernelDiffusion(mlp, "classification", 1.0, step_size=step_size, num_steps=1).fit(params, X)
        draws = kd.sample(KEY, 4, flat=True)
        moved = jnp.max(jnp.linalg.norm(draws - theta, axis=-1))
        drift = jnp.max(jnp.abs(jax.vmap(lambda t, kd=kd: eta(t, kd))(draws) - eta(theta, kd)))
        ratio[step_size] = drift / moved
    assert ratio[1e-4] < 0.5 * ratio[1e-3]


def test_low_level_paths_start_at_theta0():
    params, X = make_problem(3)
    kd = pf.KernelDiffusion(mlp, "classification", 1.0, num_steps=3).fit(params, X)
    paths = pf.diffuse_on_kernel(KEY, kd.manifold_, kd.theta_, X, 2, 1e-3, 3)
    assert paths.shape == (2, 4, kd.theta_.shape[0])
    assert jnp.allclose(paths[:, 0], kd.theta_)
    # save_path=False keeps only the end points: the same chains, without storing every step
    end_points = pf.diffuse_on_kernel(KEY, kd.manifold_, kd.theta_, X, 2, 1e-3, 3, save_path=False)
    assert end_points.shape == (2, kd.theta_.shape[0]) and jnp.allclose(end_points, paths[:, -1])


def test_gradients_through_the_paths():
    # differentiable=True draws from a VirtualBrownianTree, so the paths can be backpropagated through.
    # 5 points: the Gram matrix is small and well separated, so its eigendecomposition has finite gradients.
    params, X = make_problem(3, n=5)
    kd = pf.KernelDiffusion(mlp, "classification", 1.0, num_steps=3, differentiable=True).fit(params, X)
    run = lambda theta: pf.diffuse_on_kernel(KEY, kd.manifold_, theta, X, 2, 1e-2, 3, differentiable=True)
    grad = jax.grad(lambda theta: jnp.sum(run(theta)[:, -1] ** 2))(kd.theta_)
    assert grad.shape == kd.theta_.shape and jnp.all(jnp.isfinite(grad))
    # the tree and the cheap path are different Brownian motions, but both are valid draws
    assert jnp.all(jnp.isfinite(kd.sample(KEY, 2, flat=True)))


def test_unfitted_diffusion_raises():
    with pytest.raises(pf.NotFittedError, match="est = est.fit"):
        pf.KernelDiffusion(mlp, "binary", 1.0).sample(KEY, 2)


def test_invalid_diffusion_options_raise():
    with pytest.raises(ValueError, match="unknown solver"):
        pf.KernelDiffusion(mlp, "binary", 1.0, solver="rk4")


def test_chunked_chains():
    params, X = make_problem(1)
    kd = pf.KernelDiffusion(mlp, "binary", 1.0, num_steps=3).fit(params, X)
    paths = kd.sample_paths(KEY, 5, flat=True, chunk_size=2)
    assert paths.shape[:2] == (5, 4)
    assert jnp.allclose(paths[:, 0], ravel_pytree(params)[0])
    assert kd.sample(KEY, 5, flat=True, chunk_size=2).shape[0] == 5


@pytest.mark.parametrize("decomposition", ["svd", "eigh"])
@pytest.mark.parametrize("n", [5, 30])  # wide (10 outputs < 39 parameters) and tall (60 outputs > 39 parameters)
def test_kernel_projection(decomposition, n):
    # the projection uses the stored right eigenvectors when the Jacobian is tall and the Gram eigenvectors when it
    # is wide; either way the result is the orthogonal projection onto the kernel of J
    from pullfish.linalg import project_to_kernel

    params, X = make_problem(3, n=n)
    kd = pf.KernelDiffusion(mlp, "classification", 1.0, decomposition=decomposition).fit(params, X)
    geo = kd.manifold_.get_local_geometry(kd.theta_, X)
    assert (geo.eigvecs_right.ndim == 2) == (geo.O >= geo.K)
    eps = jax.random.normal(KEY, (geo.K,))
    v = project_to_kernel(geo, eps)
    assert jnp.allclose(v, eps - geo.J_pinv_v(geo.Jv(eps)), atol=1e-8)  # the matrix-free route
    # in the kernel up to the eigenvalue cutoff: directions with eigenvalues below it count as kernel by design
    cutoff = geo.cutoff(geo.eigvals)
    assert jnp.sum(geo.Av(v) ** 2) <= cutoff * jnp.sum(v**2) * (1 + 1e-6)
    assert jnp.allclose(project_to_kernel(geo, v), v, atol=1e-8)  # a projection


@pytest.mark.parametrize("save_every", [1, 2, 3, 10])
def test_save_every_thins_the_paths(save_every):
    # the same chains, with every save_every-th step and the last kept: 7 steps -> steps 0, k, 2k, ..., 7
    params, X = make_problem(1)
    kd = pf.KernelDiffusion(mlp, "binary", 1.0, num_steps=7).fit(params, X)
    full = kd.sample_paths(KEY, 2, flat=True)
    thinned = kd.sample_paths(KEY, 2, flat=True, save_every=save_every)
    steps = sorted({0, *range(save_every, 8, save_every), 7})
    assert thinned.shape == (2, len(steps), full.shape[-1])
    assert jnp.allclose(thinned, full[:, jnp.array(steps)])


def test_invalid_save_every_raises():
    params, X = make_problem(1)
    kd = pf.KernelDiffusion(mlp, "binary", 1.0, num_steps=3).fit(params, X)
    with pytest.raises(ValueError, match="save_every"):
        kd.sample_paths(KEY, 2, save_every=0)
