#!/usr/bin/env bash
# Creates the `memeshuggah` conda env with the latest PyTorch (MPS-enabled on Apple Silicon)
# plus the audio stack used by the CLI and the Gradio app.
set -eo pipefail

ENV_NAME="${ENV_NAME:-memeshuggah}"
PY_VER="${PY_VER:-3.11}"

# If a (slow) proxy is configured but PyPI is reachable directly, bypass the proxy for installs.
if [ -n "${HTTPS_PROXY:-}${https_proxy:-}" ] && curl -s -m 8 --noproxy '*' -o /dev/null -f https://pypi.org/simple/pip/; then
  echo "[setup] PyPI reachable directly; bypassing proxy for downloads"
  unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "[setup] env '$ENV_NAME' already exists, updating packages"
else
  conda create -y -n "$ENV_NAME" "python=$PY_VER"
fi
PY="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')"

# Latest stable torch wheels for macOS arm64 ship with MPS support.
"$PY" -m pip install --upgrade pip
"$PY" -m pip install --upgrade \
  torch torchaudio \
  "transformers>=4.45" accelerate peft datasets "huggingface_hub[cli,hf_xet]" \
  diffusers \
  soundfile librosa numpy scipy einops \
  sentence-transformers \
  mutagen requests tqdm pyyaml rich pyarrow pandas \
  gradio

"$PY" - <<'PYCHK'
import torch, torchaudio, transformers, diffusers, peft, datasets, soundfile, mutagen
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
print("torch", torch.__version__, "| device:", device)
print("torchaudio", torchaudio.__version__, "| transformers", transformers.__version__, "| diffusers", diffusers.__version__, "| peft", peft.__version__)
x = torch.randn(1024, 1024, device=device); y = (x @ x).sum().item(); print(device, "matmul ok:", y == y)
PYCHK
echo "[setup] done. Activate with: conda activate $ENV_NAME"
