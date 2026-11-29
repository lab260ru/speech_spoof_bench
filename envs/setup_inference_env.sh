#!/usr/bin/env bash
# Reproducible Arena inference env from public sources:
#   Python 3.10.19 (uv-managed), torch 2.7.0+cu128, TensorRT 10.16.1, fairseq 0.12.2, pyworld 0.3.5,
#   plus this repo's speech-spoof-bench (editable).
#
# Usage: bash envs/setup_inference_env.sh <env-dir>     (or set ARENA_ENV)
#        then: export ARENA_PY=<env-dir>/bin/python
# Needs: a C/C++ toolchain (Debian/Ubuntu: sudo apt install build-essential), libsox 14.4.2 (torchaudio sox_effects in some
#        wrappers, e.g. WhisperMFCCMesoNet; the sox_ng 14.7 fork segfaults - see arena-maintainer reference.md), git, python3 with venv,
#        an NVIDIA driver new enough for CUDA 12.8. No conda.
set -euo pipefail
ENV=${1:-${ARENA_ENV:?usage: setup_inference_env.sh <env-dir> (or set ARENA_ENV)}}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(dirname "$HERE")

for tool in cc c++ git python3; do
  command -v "$tool" >/dev/null || { echo "missing '$tool' (install build-essential / git / python3)" >&2; exit 1; }
done

# uv in a private bootstrap venv (does not touch the system pip).
python3 -m venv "$ENV.uvtool" && "$ENV.uvtool/bin/pip" install -q uv
UV="$ENV.uvtool/bin/uv"
$UV python install 3.10.19
$UV venv -p 3.10.19 "$ENV"
PY="$ENV/bin/python"

# Exact pins with --no-deps: the stack has known metadata conflicts (fairseq wants hydra<1.1 but works
# with 1.3.2), so the resolver must not touch the frozen set. torch/torchaudio/torchvision come from the
# cu128 index.
$UV pip install --no-deps -p "$PY" --index-strategy unsafe-best-match \
    --extra-index-url https://download.pytorch.org/whl/cu128 -r "$HERE/requirements-inference.txt"

# fairseq 0.12.2: the PyPI sdist lacks balanced_assignment.cpp -> build from the git tag.
# pyworld: built from source against the pinned numpy. Both build against the env's torch/numpy/Cython.
$UV pip install --no-deps --no-build-isolation -p "$PY" \
    "fairseq @ git+https://github.com/facebookresearch/fairseq@v0.12.2"
$UV pip install --no-deps --no-build-isolation --no-binary pyworld -p "$PY" pyworld==0.3.5

# The benchmark package itself, editable from this checkout.
$UV pip install --no-deps -p "$PY" -e "$REPO"

"$PY" - <<'EOF'
import torch, tensorrt, fairseq, pyworld, speech_spoof_bench
print("torch", torch.__version__, "cuda", torch.version.cuda, "| tensorrt", tensorrt.__version__,
      "| fairseq", fairseq.__version__, "| speech-spoof-bench", speech_spoof_bench.__version__)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
EOF
echo "OK. export ARENA_PY=$PY"
