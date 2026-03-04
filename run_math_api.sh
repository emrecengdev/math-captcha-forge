#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -d ".venv" ]]; then
  echo "[setup] creating .venv"
  python3 -m venv .venv
fi

echo "[setup] activating .venv"
source .venv/bin/activate

echo "[setup] checking API dependencies"
if ! python - <<'PY' >/dev/null 2>&1
import importlib
for m in ("fastapi", "uvicorn", "onnxruntime", "numpy", "PIL"):
    importlib.import_module(m)
PY
then
  python -m pip install --upgrade pip
  python -m pip install -r requirements-ml.txt
fi

export MODEL_PATH="${MODEL_PATH:-artifacts/models/math_mnv3_17k_v1/model_fp32.onnx}"
export CLASS_MAP_PATH="${CLASS_MAP_PATH:-artifacts/math_dataset_17k_v1/class_map.json}"
export IMAGE_WIDTH="${IMAGE_WIDTH:-160}"
export IMAGE_HEIGHT="${IMAGE_HEIGHT:-64}"
export API_THREADS="${API_THREADS:-16}"
export MIN_CONFIDENCE="${MIN_CONFIDENCE:-0.60}"
export MIN_MARGIN="${MIN_MARGIN:-0.10}"
export ENABLE_TTA_FALLBACK="${ENABLE_TTA_FALLBACK:-1}"
export TTA_SHIFTS="${TTA_SHIFTS:--3,-1,1,3}"

export MODEL_PATH
echo "[setup] selected model: ${MODEL_PATH}"

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"

echo "[run] starting API on http://${HOST}:${PORT}"
python -m uvicorn math_pipeline.api_server:app --host "$HOST" --port "$PORT" --workers 1
