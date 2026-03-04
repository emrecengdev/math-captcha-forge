#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from math_pipeline.common import load_json, preprocess_image_to_chw, softmax


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict math captcha result with ONNX model.")
    parser.add_argument("--model", default="artifacts/models/math_mnv3_17k_v1/model_fp32.onnx")
    parser.add_argument("--class-map", default="artifacts/math_dataset_17k_v1/class_map.json")
    parser.add_argument("--image", required=True, help="Path to captcha image.")
    parser.add_argument("--image-width", type=int, default=160)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--min-margin", type=float, default=0.10)
    parser.add_argument("--enable-tta-fallback", action="store_true")
    parser.add_argument("--tta-shifts", default="-3,-1,1,3")
    return parser.parse_args()


def shifted_variant(image: Image.Image, dx: int) -> Image.Image:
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


def parse_shift_tokens(value: str) -> list[int]:
    shifts: list[int] = []
    for token in value.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        shifts.append(int(cleaned))
    unique = sorted(set(shifts))
    return unique


def predict_probs(
    session: ort.InferenceSession,
    image: Image.Image,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    chw = preprocess_image_to_chw(
        image=image.convert("RGB"),
        out_w=image_width,
        out_h=image_height,
    )
    batch = np.expand_dims(chw, axis=0).astype(np.float32)
    logits = session.run(["logits"], {"input": batch})[0]
    probs = softmax(logits)[0]
    return probs


def apply_acceptance_policy(
    probs: np.ndarray,
    min_confidence: float,
    min_margin: float,
) -> tuple[int, float, float, bool, str]:
    sorted_idx = np.argsort(probs)[::-1]
    top1 = int(sorted_idx[0])
    top1_prob = float(probs[top1])
    top2_prob = float(probs[int(sorted_idx[1])]) if len(sorted_idx) > 1 else 0.0
    margin = top1_prob - top2_prob

    if top1_prob < min_confidence:
        return top1, top1_prob, margin, False, "low_confidence"
    if margin < min_margin:
        return top1, top1_prob, margin, False, "low_margin"
    return top1, top1_prob, margin, True, "accepted"


def main() -> int:
    args = parse_args()
    model_path = Path(args.model).resolve()
    class_map_path = Path(args.class_map).resolve()
    image_path = Path(args.image).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not class_map_path.exists():
        raise FileNotFoundError(f"Class map not found: {class_map_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    class_map = load_json(class_map_path)
    idx_to_class = {int(k): int(v) for k, v in class_map["idx_to_class"].items()}

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = max(1, args.threads)
    session_options.inter_op_num_threads = 1
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    with Image.open(image_path) as image:
        base_image = image.convert("RGB")

    probs = predict_probs(
        session=session,
        image=base_image,
        image_width=args.image_width,
        image_height=args.image_height,
    )
    pred_idx, confidence, margin, accepted, reason = apply_acceptance_policy(
        probs=probs,
        min_confidence=args.min_confidence,
        min_margin=args.min_margin,
    )

    used_tta_fallback = False
    if (not accepted) and args.enable_tta_fallback:
        shifts = parse_shift_tokens(args.tta_shifts)
        candidates = [0] + shifts
        stack: list[np.ndarray] = []
        for dx in candidates:
            variant = shifted_variant(base_image, dx=dx)
            stack.append(
                predict_probs(
                    session=session,
                    image=variant,
                    image_width=args.image_width,
                    image_height=args.image_height,
                )
            )
        probs = np.mean(np.stack(stack, axis=0), axis=0)
        pred_idx, confidence, margin, accepted, reason = apply_acceptance_policy(
            probs=probs,
            min_confidence=args.min_confidence,
            min_margin=args.min_margin,
        )
        used_tta_fallback = True

    top_k = max(1, min(10, int(args.top_k)))
    topk_idx = np.argsort(probs)[::-1][:top_k]
    topk = [
        {
            "class_idx": int(i),
            "label": int(idx_to_class[int(i)]),
            "prob": float(probs[int(i)]),
        }
        for i in topk_idx
    ]

    output = {
        "image": str(image_path),
        "prediction": int(idx_to_class[pred_idx]),
        "confidence": float(confidence),
        "margin": float(margin),
        "accepted": bool(accepted),
        "reason": reason,
        "used_tta_fallback": bool(used_tta_fallback),
        "acceptance_policy": {
            "min_confidence": float(args.min_confidence),
            "min_margin": float(args.min_margin),
        },
        "topk": topk,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
