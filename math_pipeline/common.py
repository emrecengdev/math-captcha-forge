from __future__ import annotations

import csv
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


DEFAULT_IMAGE_WIDTH = 160
DEFAULT_IMAGE_HEIGHT = 64
DEFAULT_MEAN = [0.485, 0.456, 0.406]
DEFAULT_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv_rows(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_size_tokens(tokens: list[str]) -> set[tuple[int, int]]:
    sizes: set[tuple[int, int]] = set()
    for token in tokens:
        cleaned = token.strip().lower().replace(" ", "")
        if "x" not in cleaned:
            raise ValueError(f"Invalid size token '{token}', expected format WxH.")
        w_str, h_str = cleaned.split("x", maxsplit=1)
        sizes.add((int(w_str), int(h_str)))
    return sizes


def letterbox_resize(image: Image.Image, out_w: int, out_h: int) -> Image.Image:
    image = image.convert("RGB")
    in_w, in_h = image.size
    if in_w == 0 or in_h == 0:
        raise ValueError("Invalid image with zero width or height.")

    scale = min(out_w / in_w, out_h / in_h)
    resized_w = max(1, int(round(in_w * scale)))
    resized_h = max(1, int(round(in_h * scale)))
    resized = image.resize((resized_w, resized_h), Image.BILINEAR)

    canvas = Image.new("RGB", (out_w, out_h), (255, 255, 255))
    offset_x = (out_w - resized_w) // 2
    offset_y = (out_h - resized_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def preprocess_image_to_chw(
    image: Image.Image,
    out_w: int = DEFAULT_IMAGE_WIDTH,
    out_h: int = DEFAULT_IMAGE_HEIGHT,
    mean: list[float] | tuple[float, float, float] = DEFAULT_MEAN,
    std: list[float] | tuple[float, float, float] = DEFAULT_STD,
) -> np.ndarray:
    resized = letterbox_resize(image, out_w=out_w, out_h=out_h)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    chw = np.transpose(arr, (2, 0, 1))
    return chw.astype(np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def resolve_num_workers(requested: int) -> int:
    if requested >= 0:
        return requested
    cpu_count = os.cpu_count() or 8
    # Keep worker count conservative to avoid oversubscription on EPYC.
    return max(4, min(24, cpu_count // 4))


def compute_confusion_matrix(
    y_true: list[int], y_pred: list[int], num_classes: int
) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(y_true, y_pred):
        cm[truth, pred] += 1
    return cm


def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    return correct / len(y_true)


def compute_macro_f1_from_cm(cm: np.ndarray) -> float:
    per_class_f1: list[float] = []
    for i in range(cm.shape[0]):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        if tp == 0.0 and fp == 0.0 and fn == 0.0:
            continue
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        if precision + recall == 0.0:
            f1 = 0.0
        else:
            f1 = 2.0 * precision * recall / (precision + recall)
        per_class_f1.append(f1)
    if not per_class_f1:
        return 0.0
    return float(sum(per_class_f1) / len(per_class_f1))
