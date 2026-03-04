#!/usr/bin/env python3
from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image
from tqdm import tqdm

from math_pipeline.common import (
    compute_accuracy,
    compute_confusion_matrix,
    compute_macro_f1_from_cm,
    load_csv_rows,
    load_json,
    preprocess_image_to_chw,
    save_json,
    softmax,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ONNX model accuracy and latency.")
    parser.add_argument("--model", default="artifacts/models/math_mnv3_17k_v1/model_fp32.onnx")
    parser.add_argument("--class-map", default="artifacts/math_dataset_17k_v1/class_map.json")
    parser.add_argument("--split-csv", default="artifacts/math_dataset_17k_v1/test.csv")
    parser.add_argument("--image-width", type=int, default=160)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--warmup-batches", type=int, default=5)
    parser.add_argument("--min-confidence", type=float, default=0.60)
    parser.add_argument("--min-margin", type=float, default=0.10)
    parser.add_argument("--output-json", default="artifacts/models/math_mnv3_17k_v1/eval_onnx_fp32.json")
    return parser.parse_args()


def batched(items: list[dict[str, str]], batch_size: int) -> list[list[dict[str, str]]]:
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    vals = sorted(values)
    idx = int(round((len(vals) - 1) * q))
    return vals[idx]


def main() -> int:
    args = parse_args()
    model_path = Path(args.model).resolve()
    class_map_path = Path(args.class_map).resolve()
    split_csv = Path(args.split_csv).resolve()
    output_json = Path(args.output_json).resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not class_map_path.exists():
        raise FileNotFoundError(f"Class map not found: {class_map_path}")
    if not split_csv.exists():
        raise FileNotFoundError(f"Split CSV not found: {split_csv}")

    class_map = load_json(class_map_path)
    class_to_idx = {str(k): int(v) for k, v in class_map["class_to_idx"].items()}
    num_classes = int(class_map["num_classes"])
    rows = load_csv_rows(split_csv)
    if not rows:
        raise RuntimeError("Empty split file.")

    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = max(1, args.threads)
    session_options.inter_op_num_threads = 1
    session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    batches = batched(rows, max(1, args.batch_size))
    y_true: list[int] = []
    y_pred: list[int] = []
    per_sample_latency_ms: list[float] = []

    accepted_count = 0
    accepted_correct = 0

    for batch_idx, batch in enumerate(tqdm(batches, desc="Evaluating", leave=False)):
        arrs: list[np.ndarray] = []
        labels: list[int] = []
        for row in batch:
            label_str = str(row["label"])
            if label_str not in class_to_idx:
                continue
            image_path = Path(row["image_path"])
            with Image.open(image_path) as image:
                chw = preprocess_image_to_chw(
                    image=image.convert("RGB"),
                    out_w=args.image_width,
                    out_h=args.image_height,
                )
            arrs.append(chw)
            labels.append(class_to_idx[label_str])

        if not arrs:
            continue
        input_batch = np.asarray(arrs, dtype=np.float32)

        t0 = time.perf_counter()
        logits = session.run(["logits"], {"input": input_batch})[0]
        elapsed = (time.perf_counter() - t0) * 1000.0

        if batch_idx >= args.warmup_batches:
            per_sample_latency_ms.append(elapsed / len(arrs))

        probs = softmax(logits)
        preds = np.argmax(probs, axis=1).tolist()
        y_true.extend(labels)
        y_pred.extend(int(x) for x in preds)

        if probs.shape[1] >= 2:
            sorted_idx = np.argsort(probs, axis=1)[:, ::-1]
            top1_idx = sorted_idx[:, 0]
            top2_idx = sorted_idx[:, 1]
            top1_prob = probs[np.arange(probs.shape[0]), top1_idx]
            top2_prob = probs[np.arange(probs.shape[0]), top2_idx]
        else:
            top1_idx = np.argmax(probs, axis=1)
            top1_prob = probs[:, 0]
            top2_prob = np.zeros_like(top1_prob)

        margin = top1_prob - top2_prob
        accepted = np.logical_and(top1_prob >= args.min_confidence, margin >= args.min_margin)
        accepted_count += int(accepted.sum())
        for i, is_acc in enumerate(accepted.tolist()):
            if is_acc and int(preds[i]) == int(labels[i]):
                accepted_correct += 1

    acc = compute_accuracy(y_true, y_pred)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    macro_f1 = compute_macro_f1_from_cm(cm)
    avg_latency = float(statistics.mean(per_sample_latency_ms)) if per_sample_latency_ms else 0.0
    p50_latency = float(percentile(per_sample_latency_ms, 0.50))
    p95_latency = float(percentile(per_sample_latency_ms, 0.95))
    throughput = 1000.0 / avg_latency if avg_latency > 0 else 0.0

    total = len(y_true)
    coverage = float(accepted_count / total) if total > 0 else 0.0
    accepted_acc = float(accepted_correct / accepted_count) if accepted_count > 0 else 0.0

    result: dict[str, Any] = {
        "model": str(model_path),
        "split_csv": str(split_csv),
        "num_samples": total,
        "batch_size": max(1, args.batch_size),
        "threads": max(1, args.threads),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "latency_ms_per_sample": {
            "mean": avg_latency,
            "p50": p50_latency,
            "p95": p95_latency,
        },
        "throughput_samples_per_sec": throughput,
        "acceptance_policy": {
            "min_confidence": float(args.min_confidence),
            "min_margin": float(args.min_margin),
        },
        "acceptance_metrics": {
            "coverage": coverage,
            "accepted_samples": int(accepted_count),
            "accepted_accuracy": accepted_acc,
            "rejected_samples": int(total - accepted_count),
        },
    }
    save_json(output_json, result)
    print(
        f"[done] acc={acc:.4f} macro_f1={macro_f1:.4f} "
        f"lat_mean={avg_latency:.3f}ms lat_p95={p95_latency:.3f}ms "
        f"throughput={throughput:.1f} samples/s"
    )
    print(
        f"[done] coverage={coverage:.4f} accepted_acc={accepted_acc:.4f} "
        f"policy(conf>={args.min_confidence:.2f}, margin>={args.min_margin:.2f})"
    )
    print(f"[done] report: {output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
