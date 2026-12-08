"""The command-line flags of the kernel diffusion examples, added to the shared ones from examples/common.py."""

from pullfish.methods.diffusion import SOLVERS


def diffusion_args(p, **defaults):
    """The KernelDiffusion estimator and its draws."""
    g = p.add_argument_group("kernel diffusion")
    g.add_argument("--chains", type=int, default=20, help="number of chains, one draw each")
    g.add_argument("--diffusion-steps", type=int, default=1000, help="steps per chain")
    g.add_argument("--step-size", type=float, default=1e-3)
    g.add_argument("--solver", type=str, choices=SOLVERS, default="euler_heun")
    g.add_argument("--decomposition", type=str, choices=["auto", "svd", "eigh"], default="auto")
    p.set_defaults(**defaults)
    return p
