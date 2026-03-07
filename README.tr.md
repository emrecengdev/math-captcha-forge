# MathCaptchaForge (Turkce)

`MathCaptchaForge`, matematik tabanli captcha cozumleri icin uretim odakli bir egitim + cikarim pipeline'idir.

- English README: [README.md](README.md)

## Hizli Linkler

- GitHub: https://github.com/emrecengdev/math-captcha-forge
- Hugging Face Model: https://huggingface.co/emrecengdev/mathcaptchaforge-onnx
- Hugging Face Dataset (Parquet): https://huggingface.co/datasets/emrecengdev/mathcaptchaforge-dataset-21k-parquet

## Ozet Metrikler

Guncel dogrulanan sonuclar:

- FP32 Accuracy: **%96.14**
- FP32 Macro F1: **%93.20**
- FP32 Ortalama Gecikme: **4.76 ms**
- Onerilen deploy modeli: `model_fp32.onnx`

## Mimari

```mermaid
flowchart LR
    A[Ham Veri] --> B[prepare_dataset.py\nfiltre + dedupe + pHash]
    B --> C[train_classifier.py\nMobileNetV3 + hard mining]
    C --> D[best.pt]
    D --> E[export_onnx.py]
    E --> F[quantize_onnx.py]
    E --> G[evaluate_onnx.py]
    E --> H[api_server.py]
    F --> G
```

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt
```

## Egitim

```bash
DATASET_ROOT=dataset/azcaptcha EPOCHS=40 BATCH_SIZE=192 CPU_THREADS=64 NUM_WORKERS=16 MAX_LABEL=105 ./run_math_training_pipeline.sh
```

## API

```bash
./run_math_api.sh
curl http://127.0.0.1:8000/health
```

Tahmin istegi:

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=5" \
  -F "file=@dataset/math_captcha/images/sample.png"
```

## Guvenli Public Push

```bash
./check_public_release.sh
```

## Lisans

MIT ([LICENSE](LICENSE))
