# MathCaptchaForge

[![License](https://img.shields.io/github/license/emrecengdev/math-captcha-forge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](#requirements)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)](#training)
[![ONNX Runtime](https://img.shields.io/badge/runtime-ONNX_Runtime-005ced)](#inference-api)
[![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)](#inference-api)

Production-oriented math captcha solver with a full ML pipeline: data preparation, robust training, ONNX export, evaluation, and low-latency API inference.

Turkish README: [README.tr.md](README.tr.md)

## Architecture

```mermaid
flowchart LR
    A[Raw Dataset] --> B[prepare_dataset.py\nfilter + dedupe + pHash grouping]
    B --> C[train_classifier.py\nMobileNetV3 + hard-example mining]
    C --> D[best.pt]
    D --> E[export_onnx.py\nFP32 ONNX]
    E --> F[quantize_onnx.py\nINT8 candidate]
    E --> G[evaluate_onnx.py\naccuracy + latency + coverage]
    F --> G
    E --> H[api_server.py\nFastAPI + acceptance policy + TTA fallback]
```

## Performance Snapshot

Latest validated training/evaluation snapshot:

- Dataset size: `16,068`
- Classes: `103`
- Test accuracy (FP32): `95.63%`
- Test macro F1 (FP32): `93.48%`
- Mean latency (FP32): `5.45 ms / sample`
- Throughput (FP32): `183.4 samples/s`
- Deployment recommendation: `model_fp32.onnx`

Why FP32 as default:

- INT8 in this setup is faster but significantly less accurate.
- FP32 gives the best quality/safety tradeoff for production usage.

## Key Features

- Split hardening with exact dedupe and perceptual grouping (`label_phash`)
- Optional time-aware splitting for realistic validation
- Stage-2 hard-example mining during training
- Inference acceptance policy (`min_confidence`, `min_margin`)
- Optional TTA fallback for uncertain predictions
- Fully scriptable CPU-first pipeline

## Requirements

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt
```

## Training

Run full pipeline (prepare -> train -> export -> quantize -> evaluate):

```bash
./run_math_training_pipeline.sh
```

Recommended high-core CPU run:

```bash
EPOCHS=40 BATCH_SIZE=192 CPU_THREADS=64 NUM_WORKERS=16 MAX_LABEL=105 ./run_math_training_pipeline.sh
```

Common environment overrides:

- `DATASET_ROOT` default: `dataset/math_captcha`
- `PREPARED_DIR` default: `artifacts/math_dataset_17k_v1`
- `MODEL_DIR` default: `artifacts/models/math_mnv3_17k_v1`
- `SPLIT_GROUP_MODE` default: `label_phash`
- `TIME_AWARE_SPLIT` default: `1`
- `HARD_MINING_EPOCHS` default: `6`
- `MIN_CONFIDENCE` default: `0.60`
- `MIN_MARGIN` default: `0.10`

## Inference API

Start API:

```bash
./run_math_api.sh
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction request:

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=5" \
  -F "file=@dataset/math_captcha/images/sample.png"
```

Response includes:

- `prediction`
- `confidence`
- `margin`
- `accepted` / `reason`
- `used_tta_fallback`
- `top`

## CLI Prediction

```bash
python -m math_pipeline.predict \
  --image dataset/math_captcha/images/sample.png \
  --model artifacts/models/math_mnv3_17k_v1/model_fp32.onnx \
  --class-map artifacts/math_dataset_17k_v1/class_map.json
```

## Repository Layout

```text
math_pipeline/
  prepare_dataset.py
  train_classifier.py
  export_onnx.py
  quantize_onnx.py
  evaluate_onnx.py
  predict.py
  api_server.py
run_math_training_pipeline.sh
run_math_api.sh
check_public_release.sh
```

## Public Release Safety

Before each public push:

```bash
./check_public_release.sh
```

This checks publishable files for blocked private/source-specific terms.

## License

MIT License. See [LICENSE](LICENSE).
