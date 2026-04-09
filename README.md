# PSFZerNet

**Python module for aberrated Point Spread Function (PSF) recognition using Zernike polynomials.**

PSFZerNet uses machine learning to estimate the Wavefront Error (WFE) of an optical system directly from an image of its PSF, decomposed into Zernike polynomial coefficients.

## Features

- Estimate Zernike coefficients from a PSF image
- Modular model architectures (PyTorch / PyTorch Lightning)
- Utilities for PSF dataset loading, normalization, and visualization
- Diffusion-based and variational autoencoder PSF models

## Installation

### From PyPI (coming soon)

```bash
pip install psfzernet
```

### Reproducible environment (recommended for development)

The project uses [pixi](https://pixi.sh) for a fully reproducible cross-platform environment
(conda system deps + PyPI project deps, all declared in `pyproject.toml`):

```bash
git clone git@gitlab.in2p3.fr:dispers/psfzernet.git
cd psfzernet
pixi install          # default environment
pixi install -e dev   # includes pytest, mkdocs, etc.
```

Activate a shell inside the environment:

```bash
pixi shell            # default
pixi shell -e dev     # dev environment
```

Or run a single command without activating:

```bash
pixi run test         # equivalent to: pytest
pixi run docs         # equivalent to: mkdocs build
```

### Nix (alternative reproducible environment)

```bash
nix-shell
```

The `nix-shell` will automatically create a Python virtual environment and install the package in editable mode.

### Manual install (pip)

```bash
git clone git@gitlab.in2p3.fr:dispers/psfzernet.git
cd psfzernet
pip install -e .
```

To also install development tools (pytest, mkdocs):

```bash
pip install -e ".[dev]"
```

## Data path

PSFZerNet uses the environment variable `PSFZERNET_DATA_PATH` to locate datasets and saved models.

```bash
export PSFZERNET_DATA_PATH=/path/to/your/data
```

On DISPERS computers (CPPM GPU platform), data is stored in `/mnt/cppm_fs_dispers/data/`.

## Quickstart

```python
import os
os.environ['PSFZERNET_DATA_PATH'] = '/path/to/your/data'

from psfzernet.utils import list_datasets
datasets = list_datasets()
```

## Running tests

```bash
pytest
```

## Building the documentation

```bash
make docs
```

## License

See [LICENSE.md](LICENSE.md).

