"""Benchmark the speed of the kernel diffusion solvers.

Times diffuse_on_kernel, the function KernelDiffusion calls, for each decomposition of the whitened Jacobian
(--decompositions) and each diffrax solver (--solvers; with --differentiable also with the Brownian motion that
supports gradients), on the MLP / blobs setup of binary.py. It builds the PullbackManifold directly. --n-data sets
whether the Jacobian is wide (fewer data points than parameters) or tall.

For every (method, chains, steps) combination it reports the first call (compile + run)
and the median over --repeats further calls (run only), then prints a table.

Usage:
    uv run python -m examples.kernel_diffusion.benchmark \
        --chains 1 4 16 --diffusion-steps 1000 10000 --repeats 3
"""

import statistics
import time

import jax
import optax
from jax.flatten_util import ravel_pytree

from examples.common import init_mlp, make_blobs, mlp, model_args, parser, train
from pullfish.geometry import PullbackManifold
from pullfish.likelihoods import BernoulliLikelihood
from pullfish.methods.diffusion import SOLVERS, diffuse_on_kernel


def get_methods(manifolds, theta, X, step_size, solvers, differentiable):
    """name -> fn(key, num_chains, num_steps), returning the diffusion paths, for every decomposition and solver."""
    methods = {}
    for decomposition, manifold in manifolds.items():
        for solver in solvers:
            for diff in (False, True) if differentiable else (False,):
                name = f"{decomposition} {solver}" + (" differentiable" if diff else "")
                methods[name] = lambda key, chains, steps, m=manifold, solver=solver, diff=diff: diffuse_on_kernel(
                    key, m, theta, X, chains, step_size, steps, solver=solver, differentiable=diff, save_path=False
                )
    return methods


def time_call(fn, *args):
    t = time.perf_counter()
    jax.block_until_ready(fn(*args))
    return time.perf_counter() - t


def main():
    p = model_args(parser(__doc__), training_steps=10000)
    p.add_argument("--chains", type=int, nargs="+", default=[4], help="number of parallel chains, one or more values")
    p.add_argument("--diffusion-steps", type=int, nargs="+", default=[1000], help="number of diffusion steps, one or more values")
    p.add_argument("--step-size", type=float, default=1e-4)
    p.add_argument("--solvers", type=str, nargs="+", default=list(SOLVERS), choices=SOLVERS)
    p.add_argument(
        "--decompositions",
        type=str,
        nargs="+",
        default=["svd", "eigh"],
        choices=["svd", "eigh"],
        help="decompositions of the whitened Jacobian computed at every step",
    )
    p.add_argument("--gram-batch-size", type=int, default=None, help="for eigh with fewer outputs than parameters: matrix-free Gram")
    p.add_argument("--differentiable", action="store_true", help="also benchmark every solver with differentiable=True")
    p.add_argument("--methods", type=str, nargs="*", default=None, help="only run methods whose name contains one of these strings")
    p.add_argument("--repeats", type=int, default=3, help="timed calls after the compile call")
    args = p.parse_args()

    # Same setup as binary.py: blobs data, MLP, Bernoulli likelihood, MAP point
    # The geometry works on flat parameter vectors, so the model is wrapped to take one
    k_data, k_model, k_walk = jax.random.split(jax.random.PRNGKey(args.seed), 3)
    X, y = make_blobs(k_data, args.n_data)
    nll = lambda logits, y: optax.sigmoid_binary_cross_entropy(logits, y).sum()
    params, _ = train(init_mlp(k_model, [2, *args.hidden_sizes, 1]), X, y, nll, args.prior_precision, args.training_steps, args.lr)
    theta_map, unravel = ravel_pytree(params)
    predict_fn = lambda theta, X: mlp(unravel(theta), X)
    manifolds = {
        dec: PullbackManifold(
            predict_fn, BernoulliLikelihood(), args.prior_precision, decomposition=dec, gram_batch_size=args.gram_batch_size
        )
        for dec in args.decompositions
    }
    shape = "wide (N < K)" if args.n_data < theta_map.size else "tall (N >= K)"
    print(f"{jax.devices()}  K={theta_map.size} parameters, N={args.n_data} points: the Jacobian is {shape}\n")

    methods = get_methods(manifolds, theta_map, X, args.step_size, args.solvers, args.differentiable)
    if args.methods:
        methods = {n: fn for n, fn in methods.items() if any(m in n for m in args.methods)}

    rows = []
    for chains in args.chains:
        for steps in args.diffusion_steps:
            for name, fn in methods.items():
                first = time_call(fn, k_walk, chains, steps)
                runs = [time_call(fn, k_walk, chains, steps) for _ in range(args.repeats)]
                run = statistics.median(runs) if runs else float("nan")
                rows.append((name, chains, steps, first, run, 1e3 * run / steps))
                print(f"  {name:44s} chains={chains:<4d} steps={steps:<6d} first {first:7.2f}s  run {run:7.2f}s", flush=True)

    header = ("method", "chains", "steps", "compile+run [s]", "run [s]", "ms / step")
    table = [header] + [(n, str(c), str(s), f"{f:.2f}", f"{r:.2f}", f"{ms:.3f}") for n, c, s, f, r, ms in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    print()
    for i, row in enumerate(table):
        print(" | ".join(cell.ljust(w) for cell, w in zip(row, widths)))
        if i == 0:
            print("-+-".join("-" * w for w in widths))


if __name__ == "__main__":
    main()
