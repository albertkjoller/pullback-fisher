# Kernel diffusion examples

Kernel diffusion samples parameters that leave a model's predictions on the training data unchanged: the chains
move along the kernel of the Jacobian, so every step keeps the predictions to first order. The method is from Roy et
al., *Reparameterization invariance in approximate Bayesian inference*, NeurIPS 2024
([arXiv:2406.03334](https://arxiv.org/abs/2406.03334)); see [Citing](#citing) below.

| Script | What it shows |
|---|---|
| [`relu.py`](relu.py) | Diffusion in the 2D parameter space of a single ReLU unit, where the kernel is a known curve. |
| [`regression.py`](regression.py) | Diffusion for an MLP regressor on a sinusoid dataset, showing the posterior predictive. |
| [`binary.py`](binary.py) | Diffusion for an MLP classifier on the blobs data: paths, spectra and the averaged predictive. |
| [`benchmark.py`](benchmark.py) | Speed of the diffrax solvers and of the decompositions, with and without gradient support. |

Run them as modules from the repository root (so they can import the shared `examples/common.py`), with the
`examples` extra installed:

    uv sync --extra examples
    uv run python -m examples.kernel_diffusion.relu

The scripts share their command-line flags (`--help` lists them): `--prior-precision` and `--seed`; the data and
model (`--n-data`, `--hidden-sizes`, `--training-steps`, `--lr`); and the estimator (`--chains`, `--diffusion-steps`,
`--step-size`, `--solver`, `--decomposition`). For example:

    uv run python -m examples.kernel_diffusion.regression --chains 100 --diffusion-steps 500

Figures are written to `examples/kernel_diffusion/figures/`. [`examples/common.py`](../common.py) holds the shared
helpers, in the style of [`examples/quickstart.py`](../quickstart.py): the MLP and its training, the datasets, and the flags
shared across methods. The flags of kernel diffusion itself are in [`cli.py`](cli.py).

## Citing

Kernel diffusion is from Roy et al., *Reparameterization invariance in approximate Bayesian inference*, NeurIPS 2024
([arXiv:2406.03334](https://arxiv.org/abs/2406.03334)). If you use `KernelDiffusion`, cite:

```bibtex
@inproceedings{roy2024reparameterization,
  title     = {Reparameterization invariance in approximate {B}ayesian inference},
  author    = {Roy, Hrittik and Miani, Marco and Ek, Carl Henrik and Hennig, Philipp and
               Pf{\"o}rtner, Marvin and Tatzel, Lukas and Hauberg, S{\o}ren},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2024},
}
```
