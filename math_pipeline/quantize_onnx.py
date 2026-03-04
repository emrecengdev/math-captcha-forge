#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

from math_pipeline.common import load_csv_rows, preprocess_image_to_chw


class CaptchaCalibrationDataReader(CalibrationDataReader):
    def __init__(self, csv_path: Path, image_height: int, image_width: int, num_samples: int) -> None:
        self.rows = load_csv_rows(csv_path)[:num_samples]
        self.image_height = image_height
        self.image_width = image_width
        self.idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self.idx >= len(self.rows):
            return None
        row = self.rows[self.idx]
        self.idx += 1

        image_path = Path(row["image_path"])
        with Image.open(image_path) as image:
            chw = preprocess_image_to_chw(
                image=image.convert("RGB"),
                out_w=self.image_width,
                out_h=self.image_height,
            )
        return {"input": np.expand_dims(chw, axis=0)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize ONNX model for fast CPU inference.")
    parser.add_argument("--input-onnx", default="artifacts/models/math_mnv3_17k_v1/model_fp32.onnx")
    parser.add_argument("--output-onnx", default="artifacts/models/math_mnv3_17k_v1/model_int8.onnx")
    parser.add_argument("--calibration-csv", default="artifacts/math_dataset_17k_v1/train.csv")
    parser.add_argument("--num-calibration-samples", type=int, default=1024)
    parser.add_argument("--image-width", type=int, default=160)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    parser.add_argument(
        "--calibrate-method",
        choices=["minmax", "entropy", "percentile", "distribution"],
        default="percentile",
    )
    parser.add_argument("--quant-format", choices=["qdq", "qoperator"], default="qdq")
    parser.add_argument("--activation-type", choices=["qint8", "quint8"], default="quint8")
    parser.add_argument("--weight-type", choices=["qint8", "quint8"], default="qint8")
    parser.add_argument(
        "--op-types-to-quantize",
        nargs="*",
        default=["Conv", "Gemm", "MatMul"],
        help="Operation types to quantize. Empty means all supported ops.",
    )
    return parser.parse_args()


def pick_calibration_method(name: str) -> CalibrationMethod:
    mapping = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
        "distribution": CalibrationMethod.Distribution,
    }
    return mapping[name]


def pick_quant_type(name: str) -> QuantType:
    mapping = {
        "qint8": QuantType.QInt8,
        "quint8": QuantType.QUInt8,
    }
    return mapping[name]


def pick_quant_format(name: str) -> QuantFormat:
    return QuantFormat.QDQ if name == "qdq" else QuantFormat.QOperator


def main() -> int:
    args = parse_args()
    input_onnx = Path(args.input_onnx).resolve()
    output_onnx = Path(args.output_onnx).resolve()
    calibration_csv = Path(args.calibration_csv).resolve()

    if not input_onnx.exists():
        raise FileNotFoundError(f"Input ONNX not found: {input_onnx}")
    if not calibration_csv.exists() and args.mode == "static":
        raise FileNotFoundError(f"Calibration CSV not found: {calibration_csv}")
    output_onnx.parent.mkdir(parents=True, exist_ok=True)

    op_types = args.op_types_to_quantize if args.op_types_to_quantize else None

    if args.mode == "dynamic":
        quantize_dynamic(
            model_input=str(input_onnx),
            model_output=str(output_onnx),
            op_types_to_quantize=op_types,
            weight_type=pick_quant_type(args.weight_type),
            per_channel=True,
            reduce_range=False,
        )
        print(f"[done] dynamic INT8 quantization complete: {output_onnx}")
        return 0

    data_reader = CaptchaCalibrationDataReader(
        csv_path=calibration_csv,
        image_height=args.image_height,
        image_width=args.image_width,
        num_samples=args.num_calibration_samples,
    )
    try:
        quantize_static(
            model_input=str(input_onnx),
            model_output=str(output_onnx),
            calibration_data_reader=data_reader,
            calibrate_method=pick_calibration_method(args.calibrate_method),
            quant_format=pick_quant_format(args.quant_format),
            activation_type=pick_quant_type(args.activation_type),
            weight_type=pick_quant_type(args.weight_type),
            op_types_to_quantize=op_types,
            per_channel=True,
            reduce_range=False,
            extra_options={
                "ActivationSymmetric": False,
                "WeightSymmetric": True,
                "CalibMovingAverage": True,
                "CalibMovingAverageConstant": 0.02,
            },
        )
        print(
            "[done] static INT8 quantization complete: "
            f"{output_onnx} (method={args.calibrate_method}, format={args.quant_format})"
        )
    except Exception as exc:
        print(f"[warn] static quantization failed: {exc}")
        print("[warn] falling back to dynamic quantization")
        quantize_dynamic(
            model_input=str(input_onnx),
            model_output=str(output_onnx),
            op_types_to_quantize=op_types,
            weight_type=pick_quant_type(args.weight_type),
            per_channel=True,
            reduce_range=False,
        )
        print(f"[done] dynamic INT8 quantization complete: {output_onnx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
