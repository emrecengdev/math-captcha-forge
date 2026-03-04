#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from random import Random
from typing import Any

import numpy as np
from PIL import Image

from math_pipeline.common import load_csv_rows, parse_size_tokens, save_json, set_seed, write_csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clean metadata and build math-only train/val/test splits."
    )
    parser.add_argument(
        "--dataset-root",
        default="dataset/math_captcha",
        help="Dataset root containing metadata.csv and images/.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts/math_dataset_17k_v1",
        help="Output directory for cleaned manifests and class map.",
    )
    parser.add_argument(
        "--metadata-file",
        default="metadata.csv",
        help="Metadata CSV file name under dataset root.",
    )
    parser.add_argument(
        "--allowed-sizes",
        nargs="+",
        default=["130x30", "325x75"],
        help="Keep only these image sizes (WxH).",
    )
    parser.add_argument(
        "--min-label",
        type=int,
        default=0,
        help="Minimum numeric label (inclusive).",
    )
    parser.add_argument(
        "--max-label",
        type=int,
        default=159,
        help="Maximum numeric label (inclusive).",
    )
    parser.add_argument(
        "--class-mode",
        choices=["observed", "range"],
        default="observed",
        help="Class mapping mode: observed labels only or full range min..max.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-group-mode",
        choices=["label", "label_phash"],
        default="label_phash",
        help="Split by label only, or by label + perceptual-hash groups.",
    )
    parser.add_argument(
        "--phash-hamming-threshold",
        type=int,
        default=4,
        help="Near-duplicate threshold for pHash grouping (smaller=stricter).",
    )
    parser.add_argument(
        "--disable-exact-dedupe",
        action="store_true",
        help="Disable exact image deduplication by content hash.",
    )
    parser.add_argument(
        "--time-aware-split",
        action="store_true",
        help="Keep temporal order inside each label group when splitting.",
    )
    return parser.parse_args()


def parse_timestamp(value: str) -> int:
    cleaned = value.strip()
    if not cleaned:
        return 0
    for fmt in ("%d/%m/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return int(datetime.strptime(cleaned, fmt).timestamp())
        except ValueError:
            continue
    return 0


def sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_dct_matrix(n: int) -> np.ndarray:
    mat = np.zeros((n, n), dtype=np.float32)
    factor = np.pi / (2.0 * n)
    scale = np.sqrt(2.0 / n)
    for k in range(n):
        alpha = np.sqrt(1.0 / n) if k == 0 else scale
        for i in range(n):
            mat[k, i] = alpha * np.cos((2 * i + 1) * k * factor)
    return mat


_DCT32 = build_dct_matrix(32)


def phash64(image: Image.Image) -> int:
    gray = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.float32)
    dct = _DCT32 @ arr @ _DCT32.T
    low = dct[:8, :8].flatten()
    median = float(np.median(low[1:])) if low.shape[0] > 1 else float(np.median(low))

    bits = 0
    for i, value in enumerate(low):
        if float(value) > median:
            bits |= 1 << i
    return bits


def cluster_indices_by_phash(
    indices: list[int],
    phash_values: list[int],
    hamming_threshold: int,
) -> list[list[int]]:
    if len(indices) <= 1:
        return [indices[:]] if indices else []
    if hamming_threshold < 0:
        return [[idx] for idx in indices]

    n = len(indices)
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            parent[ra] = rb
        elif rank[ra] > rank[rb]:
            parent[rb] = ra
        else:
            parent[rb] = ra
            rank[ra] += 1

    for i in range(n):
        p_i = phash_values[indices[i]]
        for j in range(i + 1, n):
            p_j = phash_values[indices[j]]
            if (p_i ^ p_j).bit_count() <= hamming_threshold:
                union(i, j)

    groups: dict[int, list[int]] = defaultdict(list)
    for local_i, global_idx in enumerate(indices):
        groups[find(local_i)].append(global_idx)
    return list(groups.values())


def split_label_groups(
    groups: list[list[int]],
    rows: list[dict[str, Any]],
    rng: Random,
    val_ratio: float,
    test_ratio: float,
    time_aware: bool,
) -> tuple[list[int], list[int], list[int]]:
    if not groups:
        return [], [], []

    if len(groups) == 1:
        return groups[0][:], [], []

    if time_aware:
        groups = sorted(
            groups,
            key=lambda g: min(int(rows[idx]["timestamp_epoch"]) for idx in g),
        )
    else:
        rng.shuffle(groups)
        groups = sorted(groups, key=len, reverse=True)

    total_samples = sum(len(g) for g in groups)
    target_test = max(1, int(round(total_samples * test_ratio))) if len(groups) >= 3 else 0
    target_val = max(1, int(round(total_samples * val_ratio))) if len(groups) >= 2 else 0
    target_train = max(1, total_samples - target_val - target_test)

    if target_train + target_val + target_test > total_samples:
        overflow = target_train + target_val + target_test - total_samples
        while overflow > 0 and target_test > 0:
            target_test -= 1
            overflow -= 1
        while overflow > 0 and target_val > 0:
            target_val -= 1
            overflow -= 1
        while overflow > 0 and target_train > 1:
            target_train -= 1
            overflow -= 1

    if time_aware:
        ordered_groups = groups
        train_groups: list[list[int]] = []
        val_groups: list[list[int]] = []
        test_groups: list[list[int]] = []
        c_train = c_val = c_test = 0
        for group in ordered_groups:
            g_size = len(group)
            if c_train < target_train:
                train_groups.append(group)
                c_train += g_size
            elif c_val < target_val:
                val_groups.append(group)
                c_val += g_size
            else:
                test_groups.append(group)
                c_test += g_size

        if not val_groups and len(train_groups) > 1:
            val_groups.append(train_groups.pop())
        if not test_groups and len(train_groups) > 1:
            test_groups.append(train_groups.pop())

        train = [idx for group in train_groups for idx in group]
        val = [idx for group in val_groups for idx in group]
        test = [idx for group in test_groups for idx in group]
        return train, val, test

    split_names = ["train", "val", "test"]
    target_by_split = {
        "train": target_train,
        "val": target_val,
        "test": target_test,
    }
    assigned: dict[str, list[list[int]]] = {name: [] for name in split_names}
    count_by_split = {name: 0 for name in split_names}

    for group in groups:
        deficits = {
            name: target_by_split[name] - count_by_split[name]
            for name in split_names
        }
        chosen = sorted(
            split_names,
            key=lambda name: (deficits[name], name == "train", name == "val"),
            reverse=True,
        )[0]
        assigned[chosen].append(group)
        count_by_split[chosen] += len(group)

    if not assigned["val"] and len(assigned["train"]) > 1:
        assigned["val"].append(assigned["train"].pop())
    if not assigned["test"] and len(assigned["train"]) > 1:
        assigned["test"].append(assigned["train"].pop())

    train = [idx for group in assigned["train"] for idx in group]
    val = [idx for group in assigned["val"] for idx in group]
    test = [idx for group in assigned["test"] for idx in group]
    return train, val, test


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    dataset_root = Path(args.dataset_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = dataset_root / args.metadata_file
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    allowed_sizes = parse_size_tokens(args.allowed_sizes)
    rows = load_csv_rows(metadata_path)

    kept_rows: list[dict[str, Any]] = []
    dropped_reasons: Counter[str] = Counter()
    numeric_re = re.compile(r"^\d+$")

    for row in rows:
        answer = str(row.get("decoded_answer", "")).strip()
        if not numeric_re.fullmatch(answer):
            dropped_reasons["non_numeric_label"] += 1
            continue
        label_int = int(answer)
        if label_int < args.min_label or label_int > args.max_label:
            dropped_reasons["label_out_of_range"] += 1
            continue

        img_rel = str(row.get("image_path", "")).strip()
        if not img_rel:
            dropped_reasons["missing_image_path"] += 1
            continue
        img_abs = (dataset_root / img_rel).resolve()
        if not img_abs.exists():
            dropped_reasons["image_missing"] += 1
            continue

        try:
            content_sha1 = sha1_file(img_abs)
            with Image.open(img_abs) as image:
                size = image.size
                p_hash = phash64(image)
        except Exception:
            dropped_reasons["image_read_error"] += 1
            continue

        if size not in allowed_sizes:
            dropped_reasons["disallowed_size"] += 1
            continue

        ts = parse_timestamp(str(row.get("request_time", "")))
        if ts == 0:
            ts = parse_timestamp(str(row.get("decoded_time", "")))

        kept_rows.append(
            {
                "id": str(row.get("id", "")),
                "image_path": str(img_abs),
                "label": str(label_int),
                "request_time": str(row.get("request_time", "")),
                "decoded_time": str(row.get("decoded_time", "")),
                "status": str(row.get("status", "")),
                "width": str(size[0]),
                "height": str(size[1]),
                "timestamp_epoch": str(ts),
                "content_sha1": content_sha1,
                "phash64": f"{p_hash:016x}",
            }
        )

    if not kept_rows:
        raise RuntimeError("No rows left after filtering. Check filter settings.")

    # Exact duplicate handling: keep one sample per image hash unless disabled.
    exact_dupe_removed = 0
    hash_label_conflicts = 0
    if not args.disable_exact_dedupe:
        by_hash: dict[str, list[int]] = defaultdict(list)
        for idx, item in enumerate(kept_rows):
            by_hash[item["content_sha1"]].append(idx)

        keep_indices: list[int] = []
        for _, idxs in by_hash.items():
            labels = {kept_rows[i]["label"] for i in idxs}
            if len(labels) > 1:
                hash_label_conflicts += len(idxs)
                dropped_reasons["exact_hash_label_conflict"] += len(idxs)
                continue
            keep_indices.append(idxs[0])
            if len(idxs) > 1:
                exact_dupe_removed += len(idxs) - 1
                dropped_reasons["exact_duplicate_removed"] += len(idxs) - 1

        keep_indices.sort()
        kept_rows = [kept_rows[i] for i in keep_indices]

    observed_labels = sorted({int(item["label"]) for item in kept_rows})
    if args.class_mode == "observed":
        class_values = observed_labels
    else:
        class_values = list(range(args.min_label, args.max_label + 1))

    class_to_idx = {str(v): i for i, v in enumerate(class_values)}
    idx_to_class = {str(i): int(v) for i, v in enumerate(class_values)}

    missing_for_range = []
    if args.class_mode == "range":
        observed_set = set(observed_labels)
        missing_for_range = [v for v in class_values if v not in observed_set]

    rng = Random(args.seed)
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for idx, item in enumerate(kept_rows):
        grouped_indices[item["label"]].append(idx)

    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []
    total_groups = 0

    phash_values = [int(item["phash64"], 16) for item in kept_rows]

    for _, label_indices in grouped_indices.items():
        if args.split_group_mode == "label_phash":
            groups = cluster_indices_by_phash(
                indices=label_indices,
                phash_values=phash_values,
                hamming_threshold=args.phash_hamming_threshold,
            )
        else:
            groups = [[idx] for idx in label_indices]

        total_groups += len(groups)
        tr, va, te = split_label_groups(
            groups=groups,
            rows=kept_rows,
            rng=rng,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            time_aware=args.time_aware_split,
        )
        train_indices.extend(tr)
        val_indices.extend(va)
        test_indices.extend(te)

    train_set = [kept_rows[i] for i in train_indices]
    val_set = [kept_rows[i] for i in val_indices]
    test_set = [kept_rows[i] for i in test_indices]

    fieldnames = [
        "id",
        "image_path",
        "label",
        "request_time",
        "decoded_time",
        "status",
        "width",
        "height",
        "timestamp_epoch",
        "content_sha1",
        "phash64",
    ]
    write_csv_rows(output_dir / "manifest_clean.csv", kept_rows, fieldnames)
    write_csv_rows(output_dir / "train.csv", train_set, fieldnames)
    write_csv_rows(output_dir / "val.csv", val_set, fieldnames)
    write_csv_rows(output_dir / "test.csv", test_set, fieldnames)

    label_counter = Counter(item["label"] for item in kept_rows)
    stats = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "total_input_rows": len(rows),
        "kept_rows": len(kept_rows),
        "dropped_rows": int(sum(dropped_reasons.values())),
        "drop_reasons": dict(dropped_reasons),
        "split_counts": {
            "train": len(train_set),
            "val": len(val_set),
            "test": len(test_set),
        },
        "allowed_sizes": sorted([f"{w}x{h}" for w, h in allowed_sizes]),
        "label_range": [args.min_label, args.max_label],
        "class_mode": args.class_mode,
        "num_classes": len(class_values),
        "observed_classes": observed_labels,
        "missing_classes_in_range_mode": missing_for_range,
        "label_distribution": {k: int(v) for k, v in sorted(label_counter.items(), key=lambda x: int(x[0]))},
        "seed": args.seed,
        "split_group_mode": args.split_group_mode,
        "time_aware_split": bool(args.time_aware_split),
        "phash_hamming_threshold": int(args.phash_hamming_threshold),
        "exact_dedupe_enabled": not bool(args.disable_exact_dedupe),
        "exact_duplicate_removed": int(exact_dupe_removed),
        "exact_hash_label_conflicts": int(hash_label_conflicts),
        "total_split_groups": int(total_groups),
    }
    save_json(output_dir / "stats.json", stats)
    save_json(
        output_dir / "class_map.json",
        {
            "class_mode": args.class_mode,
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
            "num_classes": len(class_values),
            "label_min": args.min_label,
            "label_max": args.max_label,
        },
    )

    print(f"[done] Wrote cleaned dataset to: {output_dir}")
    print(
        f"[done] kept={len(kept_rows)} train={len(train_set)} "
        f"val={len(val_set)} test={len(test_set)} groups={total_groups}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
