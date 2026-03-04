# MathCaptchaForge (Turkce)

`MathCaptchaForge`, matematik tabanli captcha cozumleri icin uretim odakli bir ML pipeline sunar:

- veri hazirlama ve split hardening
- model egitimi (hard-example mining dahil)
- ONNX export + quantization
- dogruluk/gecikme olcumu
- FastAPI ile dusuk gecikmeli servis

English README: [README.md](README.md)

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

## Sonuc Ozeti

Guncel dogrulanan snapshot:

- Veri: `16,068`
- Sinif: `103`
- Test accuracy (FP32): `95.63%`
- Test macro F1 (FP32): `93.48%`
- Ortalama gecikme (FP32): `5.45 ms`
- Throughput (FP32): `183.4 ornek/sn`
- Onerilen model: `model_fp32.onnx`

## Hizli Baslangic

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-ml.txt
```

Tum pipeline:

```bash
./run_math_training_pipeline.sh
```

Yuksek cekirdekli CPU komutu:

```bash
EPOCHS=40 BATCH_SIZE=192 CPU_THREADS=64 NUM_WORKERS=16 MAX_LABEL=105 ./run_math_training_pipeline.sh
```

API baslat:

```bash
./run_math_api.sh
```

Saglik kontrolu:

```bash
curl http://127.0.0.1:8000/health
```

Tahmin istegi:

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=5" \
  -F "file=@dataset/math_captcha/images/sample.png"
```

## Guvenlik ve Yayin

Public push oncesi her zaman:

```bash
./check_public_release.sh
```

Lisans: [MIT](LICENSE)
