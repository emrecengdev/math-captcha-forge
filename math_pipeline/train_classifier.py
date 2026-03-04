#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from math_pipeline.common import (
    compute_accuracy,
    compute_confusion_matrix,
    compute_macro_f1_from_cm,
    load_csv_rows,
    load_json,
    preprocess_image_to_chw,
    resolve_num_workers,
    save_json,
    set_seed,
)


@dataclass
class EpochMetrics:
    stage: str
    epoch: int
    train_loss: float
    train_acc: float
    train_macro_f1: float
    val_loss: float
    val_acc: float
    val_macro_f1: float
    duration_seconds: float


class MathCaptchaDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        class_to_idx: dict[str, int],
        image_width: int,
        image_height: int,
        train_mode: bool,
    ) -> None:
        self.rows = load_csv_rows(csv_path)
        self.class_to_idx = class_to_idx
        self.image_width = image_width
        self.image_height = image_height
        self.train_mode = train_mode
        self.augment = T.Compose(
            [
                T.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.12, hue=0.02),
                T.RandomAffine(
                    degrees=4,
                    translate=(0.04, 0.10),
                    scale=(0.95, 1.05),
                    shear=3,
                    fill=255,
                ),
                T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.15),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.rows[idx]
        label_str = str(row["label"])
        if label_str not in self.class_to_idx:
            raise KeyError(f"Label {label_str} not found in class map.")
        label = self.class_to_idx[label_str]

        image_path = Path(row["image_path"])
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            if self.train_mode:
                image = self.augment(image)
            chw = preprocess_image_to_chw(
                image=image,
                out_w=self.image_width,
                out_h=self.image_height,
            )
        tensor = torch.from_numpy(chw)
        return tensor, label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV3-Small math-captcha classifier.")
    parser.add_argument("--prepared-dir", default="artifacts/math_dataset_17k_v1")
    parser.add_argument("--output-dir", default="artifacts/models/math_mnv3_17k_v1")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--early-stop-patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-width", type=int, default=160)
    parser.add_argument("--image-height", type=int, default=64)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--torch-num-threads", type=int, default=48)
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision on CUDA.")
    parser.add_argument("--disable-balanced-sampler", action="store_true")

    # Stage 2 hard-example mining.
    parser.add_argument("--disable-hard-mining", action="store_true")
    parser.add_argument("--hard-mining-epochs", type=int, default=6)
    parser.add_argument("--hard-mining-lr-factor", type=float, default=0.35)
    parser.add_argument("--hard-mining-confidence-threshold", type=float, default=0.85)
    parser.add_argument("--hard-mining-misclassified-weight", type=float, default=4.0)
    parser.add_argument("--hard-mining-lowconf-weight", type=float, default=2.0)
    parser.add_argument("--hard-mining-patience", type=int, default=4)

    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(num_classes: int, dropout: float) -> nn.Module:
    try:
        weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
    except Exception:
        weights = None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[3].in_features
    model.classifier[2] = nn.Dropout(p=dropout, inplace=True)
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def make_balanced_sampler(dataset: MathCaptchaDataset) -> WeightedRandomSampler:
    labels: list[int] = []
    for row in dataset.rows:
        labels.append(dataset.class_to_idx[str(row["label"])])
    class_counts: dict[int, int] = {}
    for label in labels:
        class_counts[label] = class_counts.get(label, 0) + 1
    weights = [1.0 / math.sqrt(class_counts[label]) for label in labels]
    weight_tensor = torch.tensor(weights, dtype=torch.double)
    return WeightedRandomSampler(weight_tensor, num_samples=len(labels), replacement=True)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
) -> tuple[float, float, float]:
    model.eval()
    losses: list[float] = []
    y_true: list[int] = []
    y_pred: list[int] = []
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            losses.append(float(loss.item()))
            preds = torch.argmax(logits, dim=1)
            y_true.extend(targets.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    avg_loss = float(sum(losses) / max(1, len(losses)))
    acc = compute_accuracy(y_true, y_pred)
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    macro_f1 = compute_macro_f1_from_cm(cm)
    return avg_loss, acc, macro_f1


def run_train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    amp_enabled: bool,
    num_classes: int,
    desc: str,
) -> tuple[float, float, float]:
    model.train()
    train_losses: list[float] = []
    y_true_train: list[int] = []
    y_pred_train: list[int] = []

    pbar = tqdm(dataloader, desc=desc, leave=False)
    for inputs, targets in pbar:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            logits = model(inputs)
            loss = criterion(logits, targets)

        if scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        train_losses.append(float(loss.item()))
        preds = torch.argmax(logits, dim=1)
        y_true_train.extend(targets.detach().cpu().tolist())
        y_pred_train.extend(preds.detach().cpu().tolist())
        pbar.set_postfix(loss=f"{train_losses[-1]:.4f}")

    train_loss = float(sum(train_losses) / max(1, len(train_losses)))
    train_acc = compute_accuracy(y_true_train, y_pred_train)
    train_cm = compute_confusion_matrix(y_true_train, y_pred_train, num_classes=num_classes)
    train_macro_f1 = compute_macro_f1_from_cm(train_cm)
    return train_loss, train_acc, train_macro_f1


def mine_hard_example_weights(
    model: nn.Module,
    dataset: MathCaptchaDataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    confidence_threshold: float,
    misclassified_weight: float,
    lowconf_weight: float,
) -> tuple[list[float], dict[str, Any]]:
    model.eval()
    loader = DataLoader(
        dataset,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=num_workers > 0,
    )

    weights = [1.0] * len(dataset)
    misclassified = 0
    lowconf = 0
    both = 0
    ptr = 0

    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="Mining hard examples", leave=False):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            logits = model(inputs)
            probs = torch.softmax(logits, dim=1)
            conf, preds = torch.max(probs, dim=1)

            batch_size_eff = targets.shape[0]
            for i in range(batch_size_eff):
                is_mis = bool(preds[i].item() != targets[i].item())
                is_low = bool(conf[i].item() < confidence_threshold)

                if is_mis and is_low:
                    both += 1
                if is_mis:
                    misclassified += 1
                if is_low:
                    lowconf += 1

                w = 1.0
                if is_low:
                    w = max(w, lowconf_weight)
                if is_mis:
                    w = max(w, misclassified_weight)
                weights[ptr + i] = float(w)
            ptr += batch_size_eff

    stats = {
        "num_samples": len(dataset),
        "confidence_threshold": float(confidence_threshold),
        "misclassified": int(misclassified),
        "low_confidence": int(lowconf),
        "both": int(both),
        "weight_min": float(min(weights) if weights else 0.0),
        "weight_max": float(max(weights) if weights else 0.0),
        "weight_mean": float(sum(weights) / max(1, len(weights))),
    }
    return weights, stats


def save_best_checkpoint(
    output_dir: Path,
    model: nn.Module,
    class_map: dict[str, Any],
    image_width: int,
    image_height: int,
    epoch: int,
    best_val_acc: float,
    train_args: dict[str, Any],
    stage: str,
) -> None:
    ckpt_path = output_dir / "best.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_map": class_map,
            "image_width": image_width,
            "image_height": image_height,
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "train_args": train_args,
            "stage": stage,
        },
        ckpt_path,
    )
    print(f"[info] saved best checkpoint -> {ckpt_path}")


def main() -> int:
    args = parse_args()
    set_seed(args.seed)

    prepared_dir = Path(args.prepared_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    class_map = load_json(prepared_dir / "class_map.json")
    class_to_idx = {str(k): int(v) for k, v in class_map["class_to_idx"].items()}
    num_classes = int(class_map["num_classes"])

    device = choose_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.torch_num_threads))
        try:
            torch.set_num_interop_threads(max(1, args.torch_num_threads // 8))
        except Exception:
            pass
    else:
        torch.backends.cudnn.benchmark = True

    train_ds = MathCaptchaDataset(
        csv_path=prepared_dir / "train.csv",
        class_to_idx=class_to_idx,
        image_width=args.image_width,
        image_height=args.image_height,
        train_mode=True,
    )
    val_ds = MathCaptchaDataset(
        csv_path=prepared_dir / "val.csv",
        class_to_idx=class_to_idx,
        image_width=args.image_width,
        image_height=args.image_height,
        train_mode=False,
    )
    test_ds = MathCaptchaDataset(
        csv_path=prepared_dir / "test.csv",
        class_to_idx=class_to_idx,
        image_width=args.image_width,
        image_height=args.image_height,
        train_mode=False,
    )

    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Train/val datasets are empty. Check split configuration.")

    num_workers = resolve_num_workers(args.num_workers)
    pin_memory = device.type == "cuda"

    sampler = None
    shuffle = True
    if not args.disable_balanced_sampler:
        sampler = make_balanced_sampler(train_ds)
        shuffle = False

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )

    model = build_model(num_classes=num_classes, dropout=args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler_enabled = device.type == "cuda" and args.amp
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    history: list[dict[str, Any]] = []
    best_val_acc = -1.0
    best_epoch = -1
    best_stage = "stage1"
    patience = 0

    print(
        f"[info] device={device} train={len(train_ds)} val={len(val_ds)} "
        f"test={len(test_ds)} classes={num_classes} workers={num_workers}"
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss, train_acc, train_macro_f1 = run_train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=(device.type == "cuda" and args.amp),
            num_classes=num_classes,
            desc=f"Stage1 {epoch}/{args.epochs}",
        )
        scheduler.step()

        val_loss, val_acc, val_macro_f1 = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
        )

        duration = time.perf_counter() - t0
        row = EpochMetrics(
            stage="stage1",
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            train_macro_f1=train_macro_f1,
            val_loss=val_loss,
            val_acc=val_acc,
            val_macro_f1=val_macro_f1,
            duration_seconds=duration,
        )
        history.append(asdict(row))
        print(
            f"[epoch {epoch}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f} "
            f"time={duration:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_stage = "stage1"
            patience = 0
            save_best_checkpoint(
                output_dir=output_dir,
                model=model,
                class_map=class_map,
                image_width=args.image_width,
                image_height=args.image_height,
                epoch=epoch,
                best_val_acc=best_val_acc,
                train_args=vars(args),
                stage="stage1",
            )
        else:
            patience += 1
            if patience >= args.early_stop_patience:
                print(f"[info] early stopping at epoch {epoch}")
                break

    hard_mining_stats: dict[str, Any] = {
        "enabled": not bool(args.disable_hard_mining),
        "executed": False,
    }

    if not args.disable_hard_mining and args.hard_mining_epochs > 0:
        best_ckpt = torch.load(output_dir / "best.pt", map_location=device)
        model.load_state_dict(best_ckpt["model_state_dict"])

        weights, hard_stats = mine_hard_example_weights(
            model=model,
            dataset=train_ds,
            device=device,
            batch_size=args.batch_size,
            num_workers=num_workers,
            confidence_threshold=args.hard_mining_confidence_threshold,
            misclassified_weight=args.hard_mining_misclassified_weight,
            lowconf_weight=args.hard_mining_lowconf_weight,
        )
        hard_mining_stats.update(hard_stats)
        hard_mining_stats["executed"] = True

        stage2_sampler = WeightedRandomSampler(
            torch.tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
        )
        stage2_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            sampler=stage2_sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=num_workers > 0,
        )

        stage2_lr = max(1e-6, args.lr * args.hard_mining_lr_factor)
        optimizer2 = torch.optim.AdamW(model.parameters(), lr=stage2_lr, weight_decay=args.weight_decay)
        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer2,
            T_max=max(1, args.hard_mining_epochs),
        )

        stage2_patience = 0
        for hard_epoch in range(1, args.hard_mining_epochs + 1):
            t0 = time.perf_counter()
            train_loss, train_acc, train_macro_f1 = run_train_epoch(
                model=model,
                dataloader=stage2_loader,
                criterion=criterion,
                optimizer=optimizer2,
                scaler=scaler,
                device=device,
                amp_enabled=(device.type == "cuda" and args.amp),
                num_classes=num_classes,
                desc=f"Stage2 {hard_epoch}/{args.hard_mining_epochs}",
            )
            scheduler2.step()

            val_loss, val_acc, val_macro_f1 = evaluate(
                model=model,
                dataloader=val_loader,
                criterion=criterion,
                device=device,
                num_classes=num_classes,
            )
            duration = time.perf_counter() - t0
            row = EpochMetrics(
                stage="stage2",
                epoch=hard_epoch,
                train_loss=train_loss,
                train_acc=train_acc,
                train_macro_f1=train_macro_f1,
                val_loss=val_loss,
                val_acc=val_acc,
                val_macro_f1=val_macro_f1,
                duration_seconds=duration,
            )
            history.append(asdict(row))
            print(
                f"[hard {hard_epoch}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_macro_f1:.4f} "
                f"time={duration:.1f}s"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_epoch = hard_epoch
                best_stage = "stage2"
                stage2_patience = 0
                save_best_checkpoint(
                    output_dir=output_dir,
                    model=model,
                    class_map=class_map,
                    image_width=args.image_width,
                    image_height=args.image_height,
                    epoch=hard_epoch,
                    best_val_acc=best_val_acc,
                    train_args=vars(args),
                    stage="stage2",
                )
            else:
                stage2_patience += 1
                if stage2_patience >= args.hard_mining_patience:
                    print(f"[info] stage2 early stopping at epoch {hard_epoch}")
                    break

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_map": class_map,
            "image_width": args.image_width,
            "image_height": args.image_height,
            "epoch": history[-1]["epoch"] if history else 0,
            "best_val_acc": best_val_acc,
            "train_args": vars(args),
            "stage": "final",
        },
        output_dir / "last.pt",
    )

    best_ckpt = torch.load(output_dir / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_acc, test_macro_f1 = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
    )

    summary = {
        "best_epoch": int(best_ckpt.get("epoch", best_epoch)),
        "best_stage": str(best_ckpt.get("stage", best_stage)),
        "best_val_acc": float(best_val_acc),
        "test_loss": test_loss,
        "test_acc": test_acc,
        "test_macro_f1": test_macro_f1,
        "hard_mining": hard_mining_stats,
        "history": history,
    }
    save_json(output_dir / "training_metrics.json", summary)
    save_json(
        output_dir / "runtime_config.json",
        {
            "prepared_dir": str(prepared_dir),
            "output_dir": str(output_dir),
            "device": str(device),
            "num_workers": num_workers,
            "batch_size": args.batch_size,
            "image_width": args.image_width,
            "image_height": args.image_height,
            "hard_mining_enabled": not bool(args.disable_hard_mining),
            "hard_mining_epochs": int(args.hard_mining_epochs),
        },
    )
    print(
        f"[done] best_stage={summary['best_stage']} best_epoch={summary['best_epoch']} "
        f"best_val_acc={best_val_acc:.4f} test_acc={test_acc:.4f} test_macro_f1={test_macro_f1:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
