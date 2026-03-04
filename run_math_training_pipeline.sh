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

echo "[setup] checking ML dependencies"
if ! python - <<'PY' >/dev/null 2>&1
import importlib
for m in ("torch", "torchvision", "onnx", "onnxruntime", "numpy", "PIL", "tqdm"):
    importlib.import_module(m)
PY
then
  python -m pip install --upgrade pip
  python -m pip install -r requirements-ml.txt
fi

DATASET_ROOT="${DATASET_ROOT:-dataset/math_captcha}"
PREPARED_DIR="${PREPARED_DIR:-artifacts/math_dataset_17k_v1}"
MODEL_DIR="${MODEL_DIR:-artifacts/models/math_mnv3_17k_v1}"
EPOCHS="${EPOCHS:-40}"
BATCH_SIZE="${BATCH_SIZE:-192}"
CPU_THREADS="${CPU_THREADS:-48}"
NUM_WORKERS="${NUM_WORKERS:--1}"
MIN_LABEL="${MIN_LABEL:-0}"
MAX_LABEL="${MAX_LABEL:-105}"
ALLOWED_SIZES="${ALLOWED_SIZES:-130x30 325x75}"
SEED="${SEED:-42}"
QUANT_MODE="${QUANT_MODE:-static}"

# Data hardening
SPLIT_GROUP_MODE="${SPLIT_GROUP_MODE:-label_phash}"
PHASH_HAMMING_THRESHOLD="${PHASH_HAMMING_THRESHOLD:-4}"
TIME_AWARE_SPLIT="${TIME_AWARE_SPLIT:-1}"
EXACT_DEDUPE="${EXACT_DEDUPE:-1}"

# Training hardening
DISABLE_BALANCED_SAMPLER="${DISABLE_BALANCED_SAMPLER:-0}"
DISABLE_HARD_MINING="${DISABLE_HARD_MINING:-0}"
HARD_MINING_EPOCHS="${HARD_MINING_EPOCHS:-6}"
HARD_MINING_LR_FACTOR="${HARD_MINING_LR_FACTOR:-0.35}"
HARD_MINING_CONFIDENCE_THRESHOLD="${HARD_MINING_CONFIDENCE_THRESHOLD:-0.85}"
HARD_MINING_MISCLASSIFIED_WEIGHT="${HARD_MINING_MISCLASSIFIED_WEIGHT:-4.0}"
HARD_MINING_LOWCONF_WEIGHT="${HARD_MINING_LOWCONF_WEIGHT:-2.0}"
HARD_MINING_PATIENCE="${HARD_MINING_PATIENCE:-4}"

# Quantization tuning
QUANT_CALIBRATE_METHOD="${QUANT_CALIBRATE_METHOD:-percentile}"
QUANT_FORMAT="${QUANT_FORMAT:-qdq}"
QUANT_ACTIVATION_TYPE="${QUANT_ACTIVATION_TYPE:-quint8}"
QUANT_WEIGHT_TYPE="${QUANT_WEIGHT_TYPE:-qint8}"
QUANT_OP_TYPES="${QUANT_OP_TYPES:-Conv Gemm MatMul}"
NUM_CALIBRATION_SAMPLES="${NUM_CALIBRATION_SAMPLES:-1024}"

# Inference acceptance policy
MIN_CONFIDENCE="${MIN_CONFIDENCE:-0.60}"
MIN_MARGIN="${MIN_MARGIN:-0.10}"

PREP_EXTRA_ARGS=()
if [[ "$TIME_AWARE_SPLIT" == "1" ]]; then
  PREP_EXTRA_ARGS+=(--time-aware-split)
fi
if [[ "$EXACT_DEDUPE" != "1" ]]; then
  PREP_EXTRA_ARGS+=(--disable-exact-dedupe)
fi

TRAIN_EXTRA_ARGS=()
if [[ "$DISABLE_BALANCED_SAMPLER" == "1" ]]; then
  TRAIN_EXTRA_ARGS+=(--disable-balanced-sampler)
fi
if [[ "$DISABLE_HARD_MINING" == "1" ]]; then
  TRAIN_EXTRA_ARGS+=(--disable-hard-mining)
fi

read -r -a QUANT_OP_TYPES_ARR <<< "$QUANT_OP_TYPES"

echo "[run] step 1/5 prepare dataset"
python -m math_pipeline.prepare_dataset \
  --dataset-root "$DATASET_ROOT" \
  --output-dir "$PREPARED_DIR" \
  --allowed-sizes $ALLOWED_SIZES \
  --min-label "$MIN_LABEL" \
  --max-label "$MAX_LABEL" \
  --class-mode observed \
  --split-group-mode "$SPLIT_GROUP_MODE" \
  --phash-hamming-threshold "$PHASH_HAMMING_THRESHOLD" \
  --seed "$SEED" \
  "${PREP_EXTRA_ARGS[@]}"

echo "[run] step 2/5 train model"
python -m math_pipeline.train_classifier \
  --prepared-dir "$PREPARED_DIR" \
  --output-dir "$MODEL_DIR" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --device cpu \
  --torch-num-threads "$CPU_THREADS" \
  --num-workers "$NUM_WORKERS" \
  --hard-mining-epochs "$HARD_MINING_EPOCHS" \
  --hard-mining-lr-factor "$HARD_MINING_LR_FACTOR" \
  --hard-mining-confidence-threshold "$HARD_MINING_CONFIDENCE_THRESHOLD" \
  --hard-mining-misclassified-weight "$HARD_MINING_MISCLASSIFIED_WEIGHT" \
  --hard-mining-lowconf-weight "$HARD_MINING_LOWCONF_WEIGHT" \
  --hard-mining-patience "$HARD_MINING_PATIENCE" \
  --seed "$SEED" \
  "${TRAIN_EXTRA_ARGS[@]}"

echo "[run] step 3/5 export onnx"
python -m math_pipeline.export_onnx \
  --checkpoint "$MODEL_DIR/best.pt" \
  --output "$MODEL_DIR/model_fp32.onnx"

echo "[run] step 4/5 quantize onnx"
python -m math_pipeline.quantize_onnx \
  --input-onnx "$MODEL_DIR/model_fp32.onnx" \
  --output-onnx "$MODEL_DIR/model_int8.onnx" \
  --calibration-csv "$PREPARED_DIR/train.csv" \
  --num-calibration-samples "$NUM_CALIBRATION_SAMPLES" \
  --mode "$QUANT_MODE" \
  --calibrate-method "$QUANT_CALIBRATE_METHOD" \
  --quant-format "$QUANT_FORMAT" \
  --activation-type "$QUANT_ACTIVATION_TYPE" \
  --weight-type "$QUANT_WEIGHT_TYPE" \
  --op-types-to-quantize "${QUANT_OP_TYPES_ARR[@]}"

echo "[run] step 5/5 evaluate fp32 + int8 onnx"
python -m math_pipeline.evaluate_onnx \
  --model "$MODEL_DIR/model_fp32.onnx" \
  --class-map "$PREPARED_DIR/class_map.json" \
  --split-csv "$PREPARED_DIR/test.csv" \
  --batch-size 1 \
  --threads "$CPU_THREADS" \
  --min-confidence "$MIN_CONFIDENCE" \
  --min-margin "$MIN_MARGIN" \
  --output-json "$MODEL_DIR/eval_onnx_fp32.json"

python -m math_pipeline.evaluate_onnx \
  --model "$MODEL_DIR/model_int8.onnx" \
  --class-map "$PREPARED_DIR/class_map.json" \
  --split-csv "$PREPARED_DIR/test.csv" \
  --batch-size 1 \
  --threads "$CPU_THREADS" \
  --min-confidence "$MIN_CONFIDENCE" \
  --min-margin "$MIN_MARGIN" \
  --output-json "$MODEL_DIR/eval_onnx_int8.json"

python - <<PY
import json
from pathlib import Path
model_dir = Path("$MODEL_DIR")
fp32 = json.loads((model_dir / "eval_onnx_fp32.json").read_text())
int8 = json.loads((model_dir / "eval_onnx_int8.json").read_text())

fp32_acc = fp32["accuracy"]
int8_acc = int8["accuracy"]
fp32_cov = fp32["acceptance_metrics"]["coverage"]
int8_cov = int8["acceptance_metrics"]["coverage"]
fp32_lat = fp32["latency_ms_per_sample"]["mean"]
int8_lat = int8["latency_ms_per_sample"]["mean"]

# Prefer fp32 if quantized model drops too much quality.
if int8_acc >= fp32_acc - 0.015 and int8_cov >= fp32_cov - 0.05:
    chosen = "model_int8.onnx"
else:
    chosen = "model_fp32.onnx"

print("[summary] fp32_acc=%.4f int8_acc=%.4f fp32_cov=%.4f int8_cov=%.4f fp32_lat=%.3fms int8_lat=%.3fms" % (
    fp32_acc, int8_acc, fp32_cov, int8_cov, fp32_lat, int8_lat
))
print("[summary] recommended_deploy_model=%s" % chosen)
PY

echo "[done] training pipeline complete"
echo "  prepared dataset: $PREPARED_DIR"
echo "  model directory : $MODEL_DIR"
