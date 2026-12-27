#!/usr/bin/env bash
# One-time setup: acemusic, the CLI environment, Flash weights, the adapter, and the model environment.
# Safe to rerun. Does not start the service.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ACEMUSIC="${ACEMUSIC:-$(command -v acemusic 2>/dev/null || true)}"
if [ -z "$ACEMUSIC" ] && [ -x "$HOME/.local/bin/acemusic" ]; then
  ACEMUSIC="$HOME/.local/bin/acemusic"
fi

if [ -z "$ACEMUSIC" ]; then
  echo "[quickstart] installing acemusic"
  # install.sh picks the build for this computer: macOS Apple silicon or Linux x86-64.
  curl -fsSL https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/latest/download/install.sh | sh
  ACEMUSIC="$HOME/.local/bin/acemusic"
fi

echo "[quickstart] CLI environment"
bash scripts/setup_env.sh
ENV_BIN="$(conda run -n memeshuggah python -c 'import sys; print(sys.executable)')"
ENV_BIN="$(dirname "$ENV_BIN")"

echo "[quickstart] Flash weights"
make model-ace

echo "[quickstart] adapter"
PATH="$ENV_BIN:$PATH" make adapter-ace

echo "[quickstart] model environment"
make ace-setup ACEMUSIC="$ACEMUSIC"

echo "[quickstart] done"
echo "Start the service:  make memeshuggah"
echo "Then:               conda activate memeshuggah"
echo "                    python -m memeshuggah.cli generate \"No God! Please No! Noooooooo!\""
