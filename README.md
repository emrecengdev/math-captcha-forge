# MathCaptchaForge

[![License](https://img.shields.io/github/license/emrecengdev/math-captcha-forge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](#requirements)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)](#training)
[![ONNX Runtime](https://img.shields.io/badge/runtime-ONNX_Runtime-005ced)](#inference-api)
[![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)](#inference-api)

Production-grade math captcha solver pipeline focused on high accuracy and low-latency CPU inference.

- Turkish README: [README.tr.md](README.tr.md)

## Quick Links

- GitHub (code): https://github.com/emrecengdev/math-captcha-forge
- Hugging Face model: https://huggingface.co/emrecengdev/mathcaptchaforge-onnx
- Hugging Face dataset (Parquet): https://huggingface.co/datasets/emrecengdev/mathcaptchaforge-dataset-21k-parquet

## Architecture

```mermaid
flowchart LR
    A[Raw Captcha Dataset] --> B[prepare_dataset.py\nfilter + dedupe + pHash grouping]
    B --> C[train_classifier.py\nMobileNetV3 + hard-example mining]
    C --> D[best.pt]
    D --> E[export_onnx.py\nFP32 ONNX]
    E --> F[quantize_onnx.py\nINT8 candidate]
    E --> G[evaluate_onnx.py\naccuracy + latency + coverage]
    F --> G
    E --> H[api_server.py\nFastAPI + acceptance policy + TTA fallback]
```

## Performance Snapshot

Latest validated run on the current dataset:

| Metric | FP32 ONNX | INT8 ONNX |
|---|---:|---:|
| Accuracy | **96.14%** | 42.35% |
| Macro F1 | **93.20%** | 39.80% |
| Mean latency | 4.76 ms | **2.83 ms** |
| Throughput | 210.2 samples/s | **353.7 samples/s** |
| Acceptance coverage (`conf>=0.60`, `margin>=0.10`) | **96.82%** | 47.24% |

Deployment recommendation: **FP32 (`model_fp32.onnx`)**.

## Why This Project

- Robust data split strategy (`label_phash` + optional time-aware split)
- Hard-example mining fine-tuning stage for tougher samples
- Production-safe inference policy (`min_confidence`, `min_margin`)
- Optional TTA fallback for uncertain predictions
- Fully scriptable end-to-end pipeline for repeatable training/deployment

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

Recommended CPU run:

```bash
DATASET_ROOT=dataset/azcaptcha EPOCHS=40 BATCH_SIZE=192 CPU_THREADS=64 NUM_WORKERS=16 MAX_LABEL=105 ./run_math_training_pipeline.sh
```

Common environment overrides:

- `DATASET_ROOT` (default: `dataset/math_captcha`)
- `PREPARED_DIR` (default: `artifacts/math_dataset_17k_v1`)
- `MODEL_DIR` (default: `artifacts/models/math_mnv3_17k_v1`)
- `SPLIT_GROUP_MODE` (default: `label_phash`)
- `TIME_AWARE_SPLIT` (default: `1`)
- `HARD_MINING_EPOCHS` (default: `6`)
- `MIN_CONFIDENCE` (default: `0.60`)
- `MIN_MARGIN` (default: `0.10`)

## Inference API

Start API:

```bash
./run_math_api.sh
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Predict:

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=5" \
  -F "file=@dataset/math_captcha/images/sample.png"
```

Response fields:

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

## Hugging Face Assets

### Model Repo

`emrecengdev/mathcaptchaforge-onnx` includes:

- `model_fp32.onnx` (recommended)
- `class_map.json`
- `eval_onnx_fp32.json`
- `training_metrics.json`

### Dataset Repo

`emrecengdev/mathcaptchaforge-dataset-21k-parquet` includes:

- `train` / `validation` / `test` splits in Parquet
- image column compatible with Hub viewer
- split manifests and dataset card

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

Before every public push:

```bash
./check_public_release.sh
```

## License

MIT License. See [LICENSE](LICENSE).
