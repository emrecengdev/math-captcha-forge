#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch

from math_pipeline.train_classifier import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export trained MobileNetV3 classifier to ONNX.")
    parser.add_argument("--checkpoint", default="artifacts/models/math_mnv3_17k_v1/best.pt")
    parser.add_argument("--output", default="artifacts/models/math_mnv3_17k_v1/model_fp32.onnx")
    parser.add_argument("--opset", type=int, default=17)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    class_map = checkpoint["class_map"]
    num_classes = int(class_map["num_classes"])
    image_width = int(checkpoint.get("image_width", 160))
    image_height = int(checkpoint.get("image_height", 64))
    dropout = float(checkpoint.get("train_args", {}).get("dropout", 0.2))

    model = build_model(num_classes=num_classes, dropout=dropout)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, image_height, image_width, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=args.opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    try:
        torch.onnx.export(model, (dummy,), str(output_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (dummy,), str(output_path), **export_kwargs)

    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)
    print(f"[done] ONNX exported: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
