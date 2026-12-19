#!/usr/bin/env bash
# One-time setup for a Linux machine or VM (Ubuntu / Debian).
#
#   bash scripts/setup_linux.sh
#
# Installs Docker, kubectl and Minikube if they are missing, then creates
# .venv with the project dependencies. Safe to run again: anything already
# installed is left alone. Needs sudo for the system packages.
set -euo pipefail

cd "$(dirname "$0")/.."

say() { printf '\n==> %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

case "$(uname -m)" in
  x86_64) ARCH=amd64 ;;
  aarch64 | arm64) ARCH=arm64 ;;
  *) echo "unsupported CPU architecture: $(uname -m)" >&2; exit 1 ;;
esac

if [ "$(id -u)" -eq 0 ]; then
  echo "Run this as a normal user with sudo rights, not as root:" >&2
  echo "Minikube's docker driver refuses to run as root." >&2
  exit 1
fi

if have apt-get; then
  say "System packages"
  sudo apt-get update -y
  sudo apt-get install -y curl ca-certificates git python3 python3-venv python3-pip
else
  echo "apt-get not found: install curl, git and python3-venv with your package manager, then re-run." >&2
fi

# ---------------------------------------------------------------- Docker
if have docker; then
  say "Docker already installed: $(docker --version)"
else
  say "Installing Docker Engine"
  curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
  sudo sh /tmp/get-docker.sh
fi
sudo systemctl enable --now docker 2>/dev/null || sudo service docker start || true

NEED_RELOGIN=0
if ! id -nG "$USER" | tr ' ' '\n' | grep -qx docker; then
  say "Adding $USER to the docker group"
  sudo usermod -aG docker "$USER"
  NEED_RELOGIN=1
fi

# --------------------------------------------------------------- kubectl
if have kubectl; then
  say "kubectl already installed"
else
  say "Installing kubectl"
  KUBECTL_VERSION="$(curl -fsSL https://dl.k8s.io/release/stable.txt)"
  curl -fsSL -o /tmp/kubectl "https://dl.k8s.io/release/${KUBECTL_VERSION}/bin/linux/${ARCH}/kubectl"
  sudo install -m 0755 /tmp/kubectl /usr/local/bin/kubectl
fi

# -------------------------------------------------------------- Minikube
if have minikube; then
  say "Minikube already installed"
else
  say "Installing Minikube"
  curl -fsSL -o /tmp/minikube "https://storage.googleapis.com/minikube/releases/latest/minikube-linux-${ARCH}"
  sudo install -m 0755 /tmp/minikube /usr/local/bin/minikube
fi

# ---------------------------------------------------------------- Python
# The pinned packages need Python 3.12 or newer.
python_ok() { "$1" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; }

if [ -x .venv/bin/python ] && python_ok .venv/bin/python; then
  say "Virtual environment already exists"
else
  PYTHON=""
  for candidate in python3.13 python3.12 python3; do
    if have "$candidate" && python_ok "$candidate"; then PYTHON="$candidate"; break; fi
  done

  if [ -n "$PYTHON" ]; then
    say "Creating .venv with $($PYTHON --version)"
    "$PYTHON" -m venv .venv
  else
    say "System Python is older than 3.12: fetching Python 3.13 with uv (user-level, no sudo)"
    if ! have uv; then
      curl -LsSf https://astral.sh/uv/install.sh | sh
      export PATH="$HOME/.local/bin:$PATH"
    fi
    uv venv --python 3.13 --seed .venv
  fi
fi

say "Installing Python dependencies"
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-dev.txt

say "Done"
echo "Activate the environment:   source .venv/bin/activate"
if [ "$NEED_RELOGIN" -eq 1 ]; then
  echo
  echo "IMPORTANT: you were just added to the 'docker' group."
  echo "Log out and back in (or run: newgrp docker) before using docker or minikube."
fi
echo "Then run the pipeline:      python manage.py all"
