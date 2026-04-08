# Installation

## Recommended: Nix shell (fully reproducible)

[Nix](https://nixos.org/) pins every dependency at the system level. A single
command creates an isolated Python virtual environment and installs PSFZerNet in
editable mode:

```bash
git clone git@gitlab.in2p3.fr:dispers/psfzernet.git
cd psfzernet
nix-shell          # reads shell.nix, creates .venv/, runs pip install -e ".[dev]"
```

Subsequent shell entries reuse the cached environment.

## Manual: pip

```bash
git clone git@gitlab.in2p3.fr:dispers/psfzernet.git
cd psfzernet
pip install -e .          # core dependencies only
pip install -e ".[dev]"   # + pytest, mkdocs, mkdocstrings
```

## Alternative: conda / micromamba (CPPM GPU platform)

On the CPPM GPU platform you can activate the pre-installed micromamba:

```bash
export MAMBA_EXE='/opt/jupyterhub/micromamba/bin/micromamba'
export MAMBA_ROOT_PREFIX='/opt/jupyterhub/micromamba'
__mamba_setup="$("$MAMBA_EXE" shell hook --shell bash \
    --root-prefix "$MAMBA_ROOT_PREFIX" 2>/dev/null)"
eval "$__mamba_setup"
```

Create a new environment:

```bash
micromamba env create -n psfzernet \
    python=3.11 pip tensorflow keras torch h5py \
    numpy matplotlib scikit-learn scikit-image pillow ipykernel \
    -c conda-forge
micromamba activate psfzernet
pip install -e ".[dev]"
```

### Export / share an environment

```bash
# Exact (platform-specific)
micromamba env export > env/psfzernet_gpu_cppm.yml

# Portable (from-history only)
micromamba env export --from-history > env/psfzernet.yml
```

Restore:

```bash
micromamba env create -f env/psfzernet.yml
```

### Conda-lock (cross-platform pinning)

```bash
pip install conda-lock
conda-lock -f env/psfzernet.yml -p linux-64 -p osx-arm64
conda-lock install [-n psfzernet]
```

### Jupyter kernel

```bash
micromamba activate psfzernet
python -m ipykernel install --user --name=psfzernet
```

## Data path

PSFZerNet locates datasets and saved models via the environment variable
`PSFZERNET_DATA_PATH`. Set it before running any code:

```bash
export PSFZERNET_DATA_PATH=/path/to/your/data
```

On the CPPM GPU platform: `/mnt/cppm_fs_dispers/data/`.