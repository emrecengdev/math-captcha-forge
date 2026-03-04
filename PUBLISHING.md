# Publishing Guide

Project name: **MathCaptchaForge**

## 1) Public GitHub Repository (Code + API)

Run safety checks first:

```bash
./check_public_release.sh
```

Then publish:

```bash
git init
git add .
git commit -m "Initial public release: MathCaptchaForge"
# create public repo and push
```

## 2) Hugging Face Model Repository

Recommended files:

- `artifacts/models/math_mnv3_17k_v1/model_fp32.onnx`
- `artifacts/math_dataset_17k_v1/class_map.json`
- `artifacts/models/math_mnv3_17k_v1/eval_onnx_fp32.json`

If INT8 quality is much lower, avoid publishing it as default.

## 3) Hugging Face Dataset Repository

Publish dataset independently from code.

Recommended package:

- `images/`
- `metadata.csv` and/or `train.csv`, `val.csv`, `test.csv`

Remove fields you do not want to expose before upload.

## 4) Security Checklist

- Never publish `.env`
- Keep private/internal tooling under `.private/`
- Re-run `./check_public_release.sh` before every push
