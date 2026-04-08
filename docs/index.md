# PSFZerNet

**Python module for aberrated Point Spread Function (PSF) recognition using Zernike polynomials and machine learning.**

![PSF examples](images/Classifier_Images.png)

## Overview

**PSFZerNet** (**Zer**nike **Net**work) uses a convolutional neural network based on the Inception architecture to estimate the Wavefront Error (WFE) of an optical system directly from a low-resolution PSF image. The model outputs Zernike polynomial coefficients that parameterise the WFE, enabling accurate reconstruction of the instrumental response — even with under-sampled PSFs.

This work was presented at **SPIE Astronomical Telescopes + Instrumentation 2024** (Yokohama, Japan):  
*Decoding Optical Aberrations of Low-Resolution Instruments from PSFs: Machine Learning and Zernike Polynomials Perspectives* — Saunière, Gillard, Zoubian.

## Key features

| Feature | Details |
|---|---|
| **Zernike coefficient estimation** | Predict up to *N* Noll-indexed coefficients from a 32×32 PSF image |
| **Inception-based model (ZerNet)** | Three parallel inception blocks → dense head → tanh output |
| **Sign-ambiguity correction** | `sym_to_abs` resolves radially symmetric Zernike modes |
| **Normalization pipeline** | min-max (PSFs) and max (coefficients) normalizations matching the paper |
| **Noise injection** | `single_noise_add` / `get_noisy_psfs` at a target SNR |
| **Reconstruction metrics** | Frobenius-norm error (paper eq. 9) via `pixel_wise_difference` |
| **HDF5 dataset I/O** | `PSF_Reader` loads PSFCraft-generated datasets |
| **Multiple architectures** | ZerNet, ZerNet Improved, ResNet, EfficientNet, VAE, Diffusion models |

## Quickstart

### 1. Install

```bash
git clone git@gitlab.in2p3.fr:dispers/psfzernet.git
cd psfzernet
nix-shell          # reproducible environment via Nix (recommended)
# — or —
pip install -e ".[dev]"
```

### 2. Set the data path

PSFZerNet expects datasets and saved models under `PSFZERNET_DATA_PATH`:

```bash
export PSFZERNET_DATA_PATH=/path/to/your/data
```

On DISPERS / CPPM GPU platform: `/mnt/cppm_fs_dispers/data/`.

### 3. Use the API

```python
from psfzernet import PSF_Reader, train_test_validation_split, DEFAULT_WFE_BUDGET

# Load a dataset
reader = PSF_Reader("Newtonian_v1_0_N64_P10000_J21_mono.hdf5")
psfs, weights = reader.get_psfs_weights()

# Normalize (min-max for PSFs, max for coefficients — paper §2.3.1)
X, X_noisy, Y, Y_abs = reader.normalization(
    psfs, psfs, weights, abs(weights)
)

# Split: 70 % train, 20 % validation, 10 % test (paper §2.3.1)
x_tr, x_te, x_val, y_tr, y_te, y_val = train_test_validation_split(
    X, Y, random_state=42
)
```

### 4. Train ZerNet

```python
from psfzernet.modules.keras.models.ZerNet import get_model

model = get_model(img_size=32, N_orders=20, n_filters_conv=10, n_filters_dense=10)
model.compile(optimizer="adam", loss="mse", metrics=["accuracy"])
model.fit(x_tr, y_tr, epochs=40, batch_size=64, validation_data=(x_val, y_val))
```

## WFE budget

The default WFE budget from the paper (Section 2.1.2) is available as a package constant:

```python
from psfzernet import DEFAULT_WFE_BUDGET
# [0, 100, 100, 50, 50, 50, 36, 36, 36, 36, 18, 18, 18, 18, 18, 9, 9, 9, 9, 9, 9]
# j=1 (Piston) … j=21 (Pentafoil), values in nanometres
```

## Running tests

```bash
pytest
```

## Documentation

```bash
mkdocs serve   # live preview
mkdocs build   # build to public/
```

***

# Editing this README

When you're ready to make this README your own, just edit this file and use the handy template below (or feel free to structure it however you want - this is just a starting point!). Thank you to [makeareadme.com](https://www.makeareadme.com/) for this template.

## Suggestions for a good README
Every project is different, so consider which of these sections apply to yours. The sections used in the template are suggestions for most open source projects. Also keep in mind that while a README can be too long and detailed, too long is better than too short. If you think your README is too long, consider utilizing another form of documentation rather than cutting out information.

## Support
Tell people where they can go to for help. It can be any combination of an issue tracker, a chat room, an email address, etc.

## Roadmap
If you have ideas for releases in the future, it is a good idea to list them in the README.

## Contributing
State if you are open to contributions and what your requirements are for accepting them.

For people who want to make changes to your project, it's helpful to have some documentation on how to get started. Perhaps there is a script that they should run or some environment variables that they need to set. Make these steps explicit. These instructions could also be useful to your future self.

You can also document commands to lint the code or run tests. These steps help to ensure high code quality and reduce the likelihood that the changes inadvertently break something. Having instructions for running tests is especially helpful if it requires external setup, such as starting a Selenium server for testing in a browser.

## Authors and acknowledgment
Show your appreciation to those who have contributed to the project.

## License
For open source projects, say how it is licensed.

## Project status
If you have run out of energy or time for your project, put a note at the top of the README saying that development has slowed down or stopped completely. Someone may choose to fork your project or volunteer to step in as a maintainer or owner, allowing your project to keep going. You can also make an explicit request for maintainers.

