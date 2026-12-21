#!/usr/bin/env bash
# Prepare Haru off-GPU. Start only via haru.service in a maintenance window.
set -euo pipefail
HF_CACHE="${HF_CACHE:-$HOME/projects/local-llm-stack/data/huggingface}"
# haru.server resolves the repo through huggingface_hub; point HF_HOME at the
# repo cache so the 9.9 GB already downloaded by scripts/download-model.sh is
# used instead of a fresh download into ~/.cache/huggingface.
export HF_HOME="$HF_CACHE"
VENV="${HARU_VENV:-$HOME/haru-venv}"
MODEL_REPO="higurashi-ai/Haru-4B"
PORT="${HARU_PORT:-8998}"
HOST="127.0.0.1"
CODE_BACKEND="${HARU_CODEC_BACKEND:-triton}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
TORCH_VERSION="${TORCH_VERSION:-2.9.1}"
RESERVATION_FILE="$HOME/.local/state/local-llm-cluster/gpu.json"

triton_env() {
  # GB10 needs sm_121a, newer than the assembler bundled with Triton 3.5.
  export TRITON_PTXAS_PATH="${TRITON_PTXAS_PATH:-/usr/local/cuda/bin/ptxas}"
  # On Sparks without system Python headers, use the venv-local dev package.
  local headers="$VENV/include/haru-python"
  if [[ -d "$headers" ]]; then
    local version
    version=$("$VENV/bin/python" -c 'import sys; print(f"python{sys.version_info.major}.{sys.version_info.minor}")')
    export CPATH="$headers/$version:$headers${CPATH:+:$CPATH}"
  fi
}

main() {
  case "${1:-serve}" in
    prepare)
      # CPU-only (no GPU job scheduled): build venv with CUDA torch, install
      # haru, verify imports. Does not touch the GPU, safe with DeepSeek up.
      # GB10 is aarch64 + CUDA 13.0; PyPI's default aarch64 torch is CPU-only,
      # so install a CUDA build from the PyTorch index FIRST.
      export CUDA_VISIBLE_DEVICES=""
      python3 -m venv "$VENV"
      "$VENV/bin/pip" install --upgrade pip
      "$VENV/bin/pip" install --index-url "$TORCH_INDEX_URL" "torch==$TORCH_VERSION"
      # sphn builds bundled Opus on aarch64. Its isolated CMake 4 build
      # needs a policy floor because Opus targets pre-3.5 CMake.
      CMAKE_POLICY_VERSION_MINIMUM="${CMAKE_POLICY_VERSION_MINIMUM:-3.5}" \
        "$VENV/bin/pip" install -e ./haru
      if [[ "$CODE_BACKEND" == triton ]]; then
        triton_env
        # Compile the CUDA driver binding before a maintenance window, without
        # creating a GPU context. Missing Python.h otherwise fails during warmup.
        "$VENV/bin/python" -I -c 'from triton.backends.nvidia.driver import CudaUtils; CudaUtils()'
        "$TRITON_PTXAS_PATH" --help | grep -w sm_121a >/dev/null
      fi
      # The outer haru/ checkout shadows the editable package from the repo root.
      "$VENV/bin/python" -I - <<'PY'
from haru.server import DemoAssets
import sphn
import torch

if not torch.backends.cuda.is_built():
    raise SystemExit("Haru requires a CUDA build of PyTorch")
print("Haru language assets:", len(DemoAssets().languages), "torch", torch.__version__, "cuda", torch.version.cuda)
PY
      ;;
    check)
      # Show readiness without touching GPU.
      local cache="${HF_HUB_CACHE:-$HF_HOME/hub}/models--${MODEL_REPO//\//--}"
      echo "haru repo:  $(test -f ./haru/pyproject.toml && echo present || echo MISSING)"
      if [[ -s "$cache/refs/main" && -s "$cache/snapshots/$(<"$cache/refs/main")/model.safetensors" ]]; then
        echo "weights:    cached"
      else
        echo "weights:    NOT cached"
      fi
      echo "venv:       $(test -x "$VENV/bin/haru-server" && echo ok || echo MISSING)"
      echo "reservation:$RESERVATION_FILE - $(test -f "$RESERVATION_FILE" && echo PRESENT || echo absent)"
      ;;
    serve)
      # Only the admitted systemd invocation may launch the GPU worker.
      /usr/bin/python3 -IB "$(dirname "$0")/haru-lease.py" verify
      export HF_HUB_OFFLINE=1
      if [[ "$CODE_BACKEND" == triton ]]; then
        triton_env
      fi
      exec "$VENV/bin/haru-server" \
        --hf-repo "$MODEL_REPO" --device cuda \
        --host "$HOST" --port "$PORT" \
        --codec-backend "$CODE_BACKEND" \
        --network-profile local
      ;;
    *)
      echo "usage: $0 {prepare|check|serve}" >&2
      exit 2
      ;;
  esac
}

main "$@"
