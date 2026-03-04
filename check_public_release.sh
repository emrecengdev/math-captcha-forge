#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PATTERN='captcha\.php|clients/captcha|source_page_url|private_collection_tool'

echo "[check] scanning publishable files for blocked terms"
if rg -n "$PATTERN" \
  --glob '!.venv/**' \
  --glob '!__pycache__/**' \
  --glob '!dataset/**' \
  --glob '!artifacts/**' \
  --glob '!.private/**' \
  --glob '!check_public_release.sh' \
  --glob '!.git/**'; then
  echo "[fail] blocked terms detected in publishable files"
  exit 1
fi

echo "[check] blocked terms not found"

if [[ -f ".env" ]]; then
  echo "[warn] .env exists locally (ignored by git). Ensure no secrets are uploaded anywhere."
fi

echo "[ok] public release check passed"
