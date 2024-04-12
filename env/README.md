# Environnemnt to run the PSFZernet

## Create environment from scratch

1. Install micromamba from https://mamba.readthedocs.io/en/latest/installation/micromamba-installation.html

On the CPPM GPU platform, you can use the following command the use the installed micromamba:
```bash
export MAMBA_EXE='/opt/jupyterhub/micromamba/bin/micromamba';
export MAMBA_ROOT_PREFIX='/opt/jupyterhub/micromamba';
__mamba_setup="$("$MAMBA_EXE" shell hook --shell bash --root-prefix "$MAMBA_ROOT_PREFIX" 2> /dev/null)"
eval "$__mamba_setup"
```

2. Create the environment from scratch
```bash
micromamba env create -p /share/users/<username>/path/to/envs pip tensorflow==2.15 ipykernel matplotlib numpy pillow keras scikit-learn torch h5py scikit-image -c conda-forge
```

3. Activate the environment
```bash
micromamba activate /share/users/<username>/path/to/envs
```

4. Install the PSFZernet
To be updated once the package setup is done.

## Export the environment

From the activated environment, run the following command to export the environment:
```bash
micromamba activate /share/users/<username>/path/to/envs
micromamba env export > psfzernet_gpu_cppm.yml
```
Take care this environment is platform dependent, and may not work on other platforms.

To export the environment to a platform independent file, run the following command:
```bash
micromamba activate /share/users/<username>/path/to/envs
micromamba env export --from-history > psfzernet.yml
```

## Import the environment

To import the environment, run the following command:
```bash
micromamba env create -f psfzernet.yml
```

## Create a Jupyter kernel

To create a Jupyter kernel from the environment, run the following command:
```bash
micromamba activate /share/users/<username>/path/to/envs
python -m ipykernel install --user --name=psfzernet
```

## Conda-lock

Conda-lock is a tool to lock the dependencies of a conda environment. It is useful to share environments on different platforms and keep it reproducible.

To install conda-lock, run the following command:
```bash
pip install conda-lock
```

To lock the environment, run the following command:
```bash
conda-lock -f psfzernet.yml -p linux-64 -p osx-64  -p osx-arm64
```
Note: The `-p` option is used to specify the platforms to lock the environment. You can specify multiple platforms:
- linux-64
- osx-64
- win-64
- osx-arm64, for Apple Silicon, e.g. M1/M2
- linux-aarch64, aka arm64, use for Docker on Apple Silicon
- linux-ppc64le

It will create a file `conda-lock.yml` with the locked dependencies.

To create an environment from the locked file, run the following command:
```bash
micromamba create -f conda-lock.yml
```

You can use conda-lock to create an environment from the locked file on different platforms:
```bash
conda-lock install [-p {prefix}|-n {name}]
```