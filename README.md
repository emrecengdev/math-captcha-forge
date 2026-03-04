# MathCaptchaForge

High-accuracy, CPU-optimized math captcha solver pipeline.

`MathCaptchaForge` provides an end-to-end workflow:
- dataset preparation with split hardening (dedupe + perceptual grouping)
- model training with hard-example mining
- ONNX export and quantization
- quality/latency evaluation with acceptance metrics
- FastAPI service for real-time inference

## Highlights

- Strong CPU deployment path (ONNX Runtime)
- Robust data split strategy (`label_phash` + optional time-aware split)
- Inference safety policy (`min_confidence`, `min_margin`)
- Optional TTA fallback for difficult samples
- Reproducible shell-first training and serving scripts

## Repository Structure

- `math_pipeline/prepare_dataset.py`
- `math_pipeline/train_classifier.py`
- `math_pipeline/export_onnx.py`
- `math_pipeline/quantize_onnx.py`
- `math_pipeline/evaluate_onnx.py`
- `math_pipeline/predict.py`
- `math_pipeline/api_server.py`
- `run_math_training_pipeline.sh`
- `run_math_api.sh`

## Requirements

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt
```

## Train (End-to-End)

```bash
./run_math_training_pipeline.sh
```

Useful overrides:

- `DATASET_ROOT` (default: `dataset/math_captcha`)
- `MAX_LABEL` (default: `105`)
- `CPU_THREADS` (default: `48`)
- `NUM_WORKERS` (default: `-1`)
- `SPLIT_GROUP_MODE` (default: `label_phash`)
- `TIME_AWARE_SPLIT` (default: `1`)
- `HARD_MINING_EPOCHS` (default: `6`)
- `MIN_CONFIDENCE` (default: `0.60`)
- `MIN_MARGIN` (default: `0.10`)

Training outputs:

- `artifacts/models/math_mnv3_17k_v1/model_fp32.onnx`
- `artifacts/models/math_mnv3_17k_v1/model_int8.onnx`
- `artifacts/models/math_mnv3_17k_v1/eval_onnx_fp32.json`
- `artifacts/models/math_mnv3_17k_v1/eval_onnx_int8.json`

## Run API

```bash
./run_math_api.sh
```

Health:

```bash
curl http://127.0.0.1:8000/health
```

Predict:

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=5" \
  -F "file=@dataset/math_captcha/images/sample.png"
```

Response includes:

- `prediction`, `confidence`, `margin`
- `accepted`, `reason`
- `used_tta_fallback`
- `top`

## Public Release Safety

Before public push, run:

```bash
./check_public_release.sh
```

This scans publishable files for blocked private/source-specific terms.

## License

MIT License.
