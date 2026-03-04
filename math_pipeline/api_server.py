#!/usr/bin/env python3
from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from math_pipeline.common import load_json, preprocess_image_to_chw, softmax


@dataclass
class ApiConfig:
    model_path: Path
    class_map_path: Path
    image_width: int
    image_height: int
    threads: int
    min_confidence: float
    min_margin: float
    enable_tta_fallback: bool
    tta_shifts: list[int]


def parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    return cleaned in {"1", "true", "yes", "y", "on"}


def parse_shift_env(name: str, default: str) -> list[int]:
    raw = os.getenv(name, default)
    values: list[int] = []
    for token in raw.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        values.append(int(cleaned))
    return sorted(set(values))


def build_config() -> ApiConfig:
    model_path = Path(
        os.getenv("MODEL_PATH", "artifacts/models/math_mnv3_17k_v1/model_fp32.onnx")
    ).resolve()
    class_map_path = Path(
        os.getenv("CLASS_MAP_PATH", "artifacts/math_dataset_17k_v1/class_map.json")
    ).resolve()
    image_width = int(os.getenv("IMAGE_WIDTH", "160"))
    image_height = int(os.getenv("IMAGE_HEIGHT", "64"))
    threads = int(os.getenv("API_THREADS", "16"))
    min_confidence = float(os.getenv("MIN_CONFIDENCE", "0.60"))
    min_margin = float(os.getenv("MIN_MARGIN", "0.10"))
    enable_tta_fallback = parse_bool_env("ENABLE_TTA_FALLBACK", True)
    tta_shifts = parse_shift_env("TTA_SHIFTS", "-3,-1,1,3")

    return ApiConfig(
        model_path=model_path,
        class_map_path=class_map_path,
        image_width=image_width,
        image_height=image_height,
        threads=threads,
        min_confidence=min_confidence,
        min_margin=min_margin,
        enable_tta_fallback=enable_tta_fallback,
        tta_shifts=tta_shifts,
    )


class PredictorService:
    def __init__(self, config: ApiConfig) -> None:
        self.config = config
        if not config.model_path.exists():
            raise FileNotFoundError(f"Model not found: {config.model_path}")
        if not config.class_map_path.exists():
            raise FileNotFoundError(f"Class map not found: {config.class_map_path}")

        class_map = load_json(config.class_map_path)
        self.idx_to_class = {int(k): int(v) for k, v in class_map["idx_to_class"].items()}
        self.num_classes = int(class_map["num_classes"])

        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = max(1, config.threads)
        session_options.inter_op_num_threads = 1
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(config.model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"],
        )

    def _shifted_variant(self, image: Image.Image, dx: int) -> Image.Image:
        if dx == 0:
            return image.copy()
        w, h = image.size
        return image.transform(
            (w, h),
            Image.Transform.AFFINE,
            (1, 0, dx, 0, 1, 0),
            resample=Image.Resampling.BILINEAR,
            fillcolor=(255, 255, 255),
        )

    def _predict_probs(self, image: Image.Image) -> tuple[np.ndarray, float]:
        chw = preprocess_image_to_chw(
            image=image.convert("RGB"),
            out_w=self.config.image_width,
            out_h=self.config.image_height,
        )
        batch = np.expand_dims(chw, axis=0).astype(np.float32)

        t0 = time.perf_counter()
        logits = self.session.run(["logits"], {"input": batch})[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs = softmax(logits)[0]
        return probs, latency_ms

    def _apply_policy(self, probs: np.ndarray) -> tuple[int, float, float, bool, str]:
        sorted_idx = np.argsort(probs)[::-1]
        top1 = int(sorted_idx[0])
        top1_prob = float(probs[top1])
        top2_prob = float(probs[int(sorted_idx[1])]) if len(sorted_idx) > 1 else 0.0
        margin = top1_prob - top2_prob

        if top1_prob < self.config.min_confidence:
            return top1, top1_prob, margin, False, "low_confidence"
        if margin < self.config.min_margin:
            return top1, top1_prob, margin, False, "low_margin"
        return top1, top1_prob, margin, True, "accepted"

    def predict_image_bytes(self, image_bytes: bytes, top_k: int = 5) -> dict[str, Any]:
        if not image_bytes:
            raise ValueError("Empty file payload.")
        top_k = max(1, min(10, int(top_k)))

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                base_image = image.convert("RGB")
        except UnidentifiedImageError as exc:
            raise ValueError("Invalid image format.") from exc

        probs, latency_ms = self._predict_probs(base_image)
        pred_idx, confidence, margin, accepted, reason = self._apply_policy(probs)

        used_tta_fallback = False
        tta_latency_ms = 0.0
        if (not accepted) and self.config.enable_tta_fallback:
            shifts = [0] + self.config.tta_shifts
            probs_stack: list[np.ndarray] = []
            for dx in shifts:
                variant = self._shifted_variant(base_image, dx=dx)
                p, lat = self._predict_probs(variant)
                probs_stack.append(p)
                tta_latency_ms += lat
            probs = np.mean(np.stack(probs_stack, axis=0), axis=0)
            pred_idx, confidence, margin, accepted, reason = self._apply_policy(probs)
            used_tta_fallback = True

        sorted_indices = np.argsort(probs)[::-1][:top_k]
        top = [
            {
                "class_idx": int(i),
                "label": int(self.idx_to_class[int(i)]),
                "prob": float(probs[int(i)]),
            }
            for i in sorted_indices
        ]

        return {
            "prediction": int(self.idx_to_class[pred_idx]),
            "confidence": float(confidence),
            "margin": float(margin),
            "accepted": bool(accepted),
            "reason": reason,
            "top": top,
            "latency_ms": float(latency_ms),
            "tta_latency_ms": float(tta_latency_ms),
            "used_tta_fallback": bool(used_tta_fallback),
            "acceptance_policy": {
                "min_confidence": float(self.config.min_confidence),
                "min_margin": float(self.config.min_margin),
            },
        }


config = build_config()
service = PredictorService(config=config)
app = FastAPI(title="Math Captcha API", version="2.0.0")


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_path": str(config.model_path),
        "class_map_path": str(config.class_map_path),
        "num_classes": service.num_classes,
        "image_size": [config.image_width, config.image_height],
        "threads": config.threads,
        "acceptance_policy": {
            "min_confidence": config.min_confidence,
            "min_margin": config.min_margin,
            "enable_tta_fallback": config.enable_tta_fallback,
            "tta_shifts": config.tta_shifts,
        },
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = 5) -> dict[str, Any]:
    try:
        payload = await file.read()
        result = service.predict_image_bytes(payload, top_k=top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    return {
        "filename": file.filename,
        "prediction": result["prediction"],
        "confidence": result["confidence"],
        "margin": result["margin"],
        "accepted": result["accepted"],
        "reason": result["reason"],
        "used_tta_fallback": result["used_tta_fallback"],
        "latency_ms": result["latency_ms"],
        "tta_latency_ms": result["tta_latency_ms"],
        "top": result["top"],
        "acceptance_policy": result["acceptance_policy"],
    }
