from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

from common_models import DefectClassifier, UNetSmall
from data_utils import (
    ClassificationDataset,
    SeverstalSegmentationDataset,
    build_severstal_samples,
    discover_magnetic_samples,
    discover_neu_samples,
    split_severstal_samples,
    stratified_classification_split,
    summarize_labels,
)
from model_registry import DATASET_CONFIGS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=list(DATASET_CONFIGS.keys()))
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=3e-4)
    return parser.parse_args()


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def classifier_presets(dataset: str) -> dict:
    if dataset == "neu":
        return {"epochs": 15, "batch_size": 24, "image_size": 256}
    return {"epochs": 15, "batch_size": 16, "image_size": 256}


def severstal_presets() -> dict:
    return {"epochs": 10, "batch_size": 4, "image_size": 256}


def evaluate_classifier(model, loader, device):
    model.eval()
    all_true, all_pred = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            preds = torch.argmax(logits, dim=1)
            total_loss += loss.item()
            all_true.extend(labels.cpu().numpy().tolist())
            all_pred.extend(preds.cpu().numpy().tolist())
    acc = float(np.mean(np.array(all_true) == np.array(all_pred)))
    balanced = float(balanced_accuracy_score(all_true, all_pred))
    return {
        "loss": total_loss / max(len(loader), 1),
        "acc": acc,
        "balanced_acc": balanced,
        "y_true": all_true,
        "y_pred": all_pred,
    }


def train_classifier(args: argparse.Namespace) -> None:
    cfg = DATASET_CONFIGS[args.dataset]
    presets = classifier_presets(args.dataset)
    epochs = args.epochs or presets["epochs"]
    batch_size = args.batch_size or presets["batch_size"]
    image_size = args.image_size or presets["image_size"]

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    if args.dataset == "neu":
        samples, class_names = discover_neu_samples(data_root)
    else:
        samples, class_names = discover_magnetic_samples(data_root)

    train_samples, val_samples = stratified_classification_split(samples, class_names)
    print("All samples:", summarize_labels([(p, class_names.index(y)) for p, y in samples], class_names))
    print("Train split:", summarize_labels(train_samples, class_names))
    print("Validation split:", summarize_labels(val_samples, class_names))

    train_ds = ClassificationDataset(train_samples, image_size=image_size, train=True)
    val_ds = ClassificationDataset(val_samples, image_size=image_size, train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = DefectClassifier(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_score = -1.0
    ckpt_path = output_dir / f"{cfg.model_prefix}_best.pt"
    meta_path = output_dir / f"{cfg.model_prefix}_metadata.json"

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running += loss.item()

        metrics = evaluate_classifier(model, val_loader, device)
        scheduler.step(metrics["balanced_acc"])
        print(
            f"Epoch {epoch+1}/{epochs} | train_loss={running/max(len(train_loader),1):.4f} "
            f"val_loss={metrics['loss']:.4f} acc={metrics['acc']:.4f} balanced_acc={metrics['balanced_acc']:.4f}"
        )

        if metrics["balanced_acc"] > best_score:
            best_score = metrics["balanced_acc"]
            torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
            report = classification_report(metrics["y_true"], metrics["y_pred"], target_names=class_names, output_dict=True, zero_division=0)
            cm = confusion_matrix(metrics["y_true"], metrics["y_pred"]).tolist()
            metadata = {
                "dataset": args.dataset,
                "class_names": class_names,
                "image_size": image_size,
                "best_val_balanced_acc": best_score,
                "uncertainty_threshold": cfg.uncertainty_threshold,
                "classification_report": report,
                "confusion_matrix": cm,
            }
            meta_path.write_text(json.dumps(metadata, indent=2))

    print(f"Saved best model to {ckpt_path}")
    print(f"Saved metadata to {meta_path}")


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    numerator = 2 * (probs * targets).sum(dim=(2, 3))
    denominator = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + eps
    dice = numerator / denominator
    return 1 - dice.mean()


def evaluate_severstal(model, loader, device):
    model.eval()
    bce = nn.BCEWithLogitsLoss()
    total_loss = 0.0
    dices = []
    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)
            logits = model(images)
            loss = bce(logits, masks) + dice_loss(logits, masks)
            total_loss += loss.item()
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            inter = (preds * masks).sum(dim=(2, 3))
            denom = preds.sum(dim=(2, 3)) + masks.sum(dim=(2, 3)) + 1e-6
            batch_dice = (2 * inter / denom).mean(dim=1)
            dices.extend(batch_dice.cpu().numpy().tolist())
    return {
        "val_loss": total_loss / max(len(loader), 1),
        "dice_mean": float(np.mean(dices)) if dices else 0.0,
    }


def train_severstal(args: argparse.Namespace) -> None:
    cfg = DATASET_CONFIGS["severstal"]
    presets = severstal_presets()
    epochs = args.epochs or presets["epochs"]
    batch_size = args.batch_size or presets["batch_size"]
    image_size = args.image_size or presets["image_size"]

    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()

    samples = build_severstal_samples(data_root)
    train_samples, val_samples = split_severstal_samples(samples)
    print(f"Total Severstal samples: {len(samples)} | train={len(train_samples)} | val={len(val_samples)}")

    train_ds = SeverstalSegmentationDataset(train_samples, image_size=image_size, train=True)
    val_ds = SeverstalSegmentationDataset(val_samples, image_size=image_size, train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = UNetSmall(out_channels=4).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    best_score = -1.0
    ckpt_path = output_dir / f"{cfg.model_prefix}_seg_best.pt"
    meta_path = output_dir / f"{cfg.model_prefix}_seg_metadata.json"

    for epoch in range(epochs):
        model.train()
        running = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            images = images.to(device)
            masks = masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = bce(logits, masks) + dice_loss(logits, masks)
            loss.backward()
            optimizer.step()
            running += loss.item()

        metrics = evaluate_severstal(model, val_loader, device)
        print(
            f"Epoch {epoch+1}/{epochs} | train_loss={running/max(len(train_loader),1):.4f} "
            f"val_loss={metrics['val_loss']:.4f} dice_mean={metrics['dice_mean']:.4f}"
        )

        if metrics["dice_mean"] > best_score:
            best_score = metrics["dice_mean"]
            torch.save({"model_state_dict": model.state_dict()}, ckpt_path)
            metadata = {
                "dataset": "severstal",
                "class_names": cfg.class_names,
                "image_size": image_size,
                "best_val_dice": best_score,
                "mask_threshold": 0.5,
            }
            meta_path.write_text(json.dumps(metadata, indent=2))

    print(f"Saved best model to {ckpt_path}")
    print(f"Saved metadata to {meta_path}")


def main() -> None:
    args = parse_args()
    if args.dataset in {"neu", "magnetic"}:
        train_classifier(args)
    elif args.dataset == "severstal":
        train_severstal(args)
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")


if __name__ == "__main__":
    main()
