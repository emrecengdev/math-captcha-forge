<div align="center">

# MathCaptchaForge

Production-grade math captcha solver pipeline for high-accuracy, CPU-first inference.

[![License](https://img.shields.io/github/license/emrecengdev/math-captcha-forge)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](#requirements)
[![PyTorch](https://img.shields.io/badge/framework-PyTorch-ee4c2c)](#training)
[![ONNX Runtime](https://img.shields.io/badge/runtime-ONNX_Runtime-005ced)](#inference-api)
[![FastAPI](https://img.shields.io/badge/api-FastAPI-009688)](#inference-api)

</div>

> [!NOTE]
> Turkish version: [README.tr.md](README.tr.md)

## At A Glance

| Asset | Link | Purpose |
|---|---|---|
| GitHub | https://github.com/emrecengdev/math-captcha-forge | Source code and scripts |
| HF Model | https://huggingface.co/emrecengdev/mathcaptchaforge-onnx | Deployable ONNX model artifacts |
| HF Dataset | https://huggingface.co/datasets/emrecengdev/mathcaptchaforge-dataset-21k-parquet | Viewer-friendly Parquet dataset |

## Why This Exists

MathCaptchaForge is designed for practical deployment, not demo-only notebooks:

- Robust dataset preparation (dedupe + perceptual grouping)
- Repeatable training pipeline with hard-example mining
- ONNX export + evaluation for deployment decisions
- FastAPI service with confidence and margin-based acceptance policy
- Optional TTA fallback for uncertain predictions

## Performance Snapshot

Latest validated run:

| Metric | FP32 ONNX | INT8 ONNX |
|---|---:|---:|
| Accuracy | **96.14%** | 42.35% |
| Macro F1 | **93.20%** | 39.80% |
| Mean latency | 4.76 ms | **2.83 ms** |
| Throughput | 210.2 samples/s | **353.7 samples/s** |
| Acceptance coverage | **96.82%** | 47.24% |

> [!TIP]
> Recommended deployment model: `model_fp32.onnx`.

## Pipeline Flow

```mermaid
flowchart LR
    A[Raw Captcha Dataset] --> B[prepare_dataset.py\nfilter + dedupe + pHash grouping]
    B --> C[train_classifier.py\nMobileNetV3 + hard-example mining]
    C --> D[best.pt]
    D --> E[export_onnx.py\nFP32 ONNX]
    E --> F[quantize_onnx.py\nINT8 candidate]
    E --> G[evaluate_onnx.py\naccuracy + latency + coverage]
    F --> G
    E --> H[api_server.py\nFastAPI + policy + TTA fallback]
```

## Quick Start

### 1) Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt
```

### 2) Train End-to-End

```bash
./run_math_training_pipeline.sh
```

High-core CPU profile:

```bash
DATASET_ROOT=dataset/azcaptcha EPOCHS=40 BATCH_SIZE=192 CPU_THREADS=64 NUM_WORKERS=16 MAX_LABEL=105 ./run_math_training_pipeline.sh
```

### 3) Run API

```bash
./run_math_api.sh
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Prediction:

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=5" \
  -F "file=@dataset/math_captcha/images/sample.png"
```

## Configuration

<details>
<summary><strong>Common environment overrides</strong></summary>

- `DATASET_ROOT` (default: `dataset/math_captcha`)
- `PREPARED_DIR` (default: `artifacts/math_dataset_17k_v1`)
- `MODEL_DIR` (default: `artifacts/models/math_mnv3_17k_v1`)
- `SPLIT_GROUP_MODE` (default: `label_phash`)
- `TIME_AWARE_SPLIT` (default: `1`)
- `HARD_MINING_EPOCHS` (default: `6`)
- `MIN_CONFIDENCE` (default: `0.60`)
- `MIN_MARGIN` (default: `0.10`)

</details>

## CLI Inference

```bash
python -m math_pipeline.predict \
  --image dataset/math_captcha/images/sample.png \
  --model artifacts/models/math_mnv3_17k_v1/model_fp32.onnx \
  --class-map artifacts/math_dataset_17k_v1/class_map.json
```

## Hugging Face Contents

### Model Repository (`emrecengdev/mathcaptchaforge-onnx`)

- `model_fp32.onnx`
- `class_map.json`
- `eval_onnx_fp32.json`
- `training_metrics.json`

### Dataset Repository (`emrecengdev/mathcaptchaforge-dataset-21k-parquet`)

- `train` / `validation` / `test` Parquet shards
- image column for Hub dataset viewer
- split manifests + dataset card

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

```bash
./check_public_release.sh
```

> [!WARNING]
> Keep `.env`, raw private tooling, and non-public source artifacts out of public pushes.

## License

MIT License. See [LICENSE](LICENSE).
