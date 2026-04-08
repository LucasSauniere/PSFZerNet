{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  name = "psfzernet";

  buildInputs = with pkgs; [
    python313
    python313Packages.pip
    python313Packages.virtualenv
    pyenv

    # build deps for native extensions (numpy, h5py, etc.)
    gcc
    stdenv.cc.cc.lib
    hdf5
    zlib
    bzip2
    libffi
    openssl
    readline
    ncurses
    curl
    git
  ];

  shellHook = ''
    export PYENV_ROOT="$HOME/.pyenv"
    export PATH="$PYENV_ROOT/bin:$PATH"

    # Create and activate a local virtualenv
    if [ ! -d .venv ]; then
      echo "[nix-shell] Creating virtualenv in .venv ..."
      python -m venv .venv
    fi

    source .venv/bin/activate

    # Install project dependencies if not already installed
    if ! python -c "import psfzernet" &>/dev/null; then
      echo "[nix-shell] Installing dependencies via pip ..."
      pip install --upgrade pip
      pip install -e ".[dev]"
    fi

    echo "[nix-shell] psfzernet env ready. Python: $(python --version)"
  '';
}
