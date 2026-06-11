from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm

from common_models import UNetSmall


SEED = 42
NUM_CLASSES = 4
ORIG_HEIGHT = 256
ORIG_WIDTH = 1600


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rle_decode(mask_rle: str, shape: Tuple[int, int]) -> np.ndarray:
    if not isinstance(mask_rle, str) or not mask_rle.strip():
        return np.zeros(shape, dtype=np.uint8)

    s = mask_rle.split()
    starts = np.asarray(s[0::2], dtype=int) - 1
    lengths = np.asarray(s[1::2], dtype=int)
    ends = starts + lengths

    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1

    return img.reshape((shape[1], shape[0])).T


def load_severstal_annotations(csv_path: Path) -> Dict[str, np.ndarray]:
    df = pd.read_csv(csv_path)

    has_split_format = {"ImageId", "ClassId", "EncodedPixels"}.issubset(df.columns)
    has_combined_format = {"ImageId_ClassId", "EncodedPixels"}.issubset(df.columns)

    if not has_split_format and not has_combined_format:
        raise ValueError(
            "train.csv must contain either "
            "['ImageId', 'ClassId', 'EncodedPixels'] "
            "or ['ImageId_ClassId', 'EncodedPixels'] columns."
        )

    image_to_mask: Dict[str, np.ndarray] = {}

    if has_split_format:
        for _, row in df.iterrows():
            image_id = row["ImageId"]
            class_idx = int(row["ClassId"]) - 1
            encoded = row["EncodedPixels"]

            if image_id not in image_to_mask:
                image_to_mask[image_id] = np.zeros((NUM_CLASSES, ORIG_HEIGHT, ORIG_WIDTH), dtype=np.uint8)

            if isinstance(encoded, str) and encoded.strip():
                mask = rle_decode(encoded, (ORIG_HEIGHT, ORIG_WIDTH))
                image_to_mask[image_id][class_idx] = mask

    else:
        for _, row in df.iterrows():
            image_class = row["ImageId_ClassId"]
            encoded = row["EncodedPixels"]

            image_id, class_id_str = image_class.split("_")
            class_idx = int(class_id_str) - 1

            if image_id not in image_to_mask:
                image_to_mask[image_id] = np.zeros((NUM_CLASSES, ORIG_HEIGHT, ORIG_WIDTH), dtype=np.uint8)

            if isinstance(encoded, str) and encoded.strip():
                mask = rle_decode(encoded, (ORIG_HEIGHT, ORIG_WIDTH))
                image_to_mask[image_id][class_idx] = mask

    return image_to_mask


def summarize_dataset(image_ids: List[str], image_to_mask: Dict[str, np.ndarray]) -> Dict[str, int]:
    counts = {
        "images": len(image_ids),
        "class_1_positive": 0,
        "class_2_positive": 0,
        "class_3_positive": 0,
        "class_4_positive": 0,
        "any_defect": 0,
        "no_defect": 0,
    }

    for image_id in image_ids:
        mask = image_to_mask[image_id]
        has_any = False
        for i in range(NUM_CLASSES):
            if mask[i].sum() > 0:
                counts[f"class_{i+1}_positive"] += 1
                has_any = True
        if has_any:
            counts["any_defect"] += 1
        else:
            counts["no_defect"] += 1

    return counts


class SeverstalDataset(Dataset):
    def __init__(
        self,
        image_ids: List[str],
        image_dir: Path,
        image_to_mask: Dict[str, np.ndarray],
        image_size: Tuple[int, int] = (256, 800),
        train: bool = True,
    ) -> None:
        self.image_ids = image_ids
        self.image_dir = image_dir
        self.image_to_mask = image_to_mask
        self.image_size = image_size
        self.train = train

        if train:
            self.img_tf = transforms.Compose(
                [
                    transforms.Resize(image_size),
                    transforms.ColorJitter(brightness=0.08, contrast=0.08),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )
        else:
            self.img_tf = transforms.Compose(
                [
                    transforms.Resize(image_size),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ]
            )

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        image_path = self.image_dir / image_id

        image = Image.open(image_path).convert("RGB")
        image_tensor = self.img_tf(image)

        mask = self.image_to_mask[image_id]
        resized_mask = np.zeros((NUM_CLASSES, self.image_size[0], self.image_size[1]), dtype=np.float32)

        for c in range(NUM_CLASSES):
            mask_img = Image.fromarray(mask[c] * 255)
            mask_img = mask_img.resize((self.image_size[1], self.image_size[0]), Image.NEAREST)
            resized_mask[c] = (np.array(mask_img) > 0).astype(np.float32)

        mask_tensor = torch.from_numpy(resized_mask)
        return image_tensor, mask_tensor


def dice_score_from_logits(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    eps = 1e-6
    numerator = 2 * (preds * targets).sum(dim=(2, 3))
    denominator = preds.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + eps
    return float((numerator / denominator).mean().item())


def tversky_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.3, beta: float = 0.7, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    tp = (probs * targets).sum(dim=(2, 3))
    fp = (probs * (1 - targets)).sum(dim=(2, 3))
    fn = ((1 - probs) * targets).sum(dim=(2, 3))
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return 1 - score.mean()


def build_sampler(image_ids: List[str], image_to_mask: Dict[str, np.ndarray]) -> WeightedRandomSampler:
    weights = []
    for image_id in image_ids:
        mask = image_to_mask[image_id]
        has_defect = mask.sum() > 0
        weights.append(3.0 if has_defect else 1.0)

    return WeightedRandomSampler(
        weights=torch.tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
    )


def evaluate(model, loader, device, bce):
    model.eval()
    total_loss = 0.0
    dice_scores = []
    class_area_scores = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)
            masks = masks.to(device)

            logits = model(images)
            loss = 0.5 * bce(logits, masks) + 0.5 * tversky_loss(logits, masks)
            total_loss += float(loss.item())

            dice_scores.append(dice_score_from_logits(logits, masks))

            probs = torch.sigmoid(logits)
            binary = (probs > 0.5).float()
            area = binary.mean(dim=(2, 3)).cpu().numpy()
            class_area_scores.append(area)

    avg_loss = total_loss / max(len(loader), 1)
    avg_dice = float(np.mean(dice_scores)) if dice_scores else 0.0

    if class_area_scores:
        class_area_scores = np.concatenate(class_area_scores, axis=0)
        mean_area = class_area_scores.mean(axis=0).tolist()
    else:
        mean_area = [0.0] * NUM_CLASSES

    return avg_loss, avg_dice, mean_area


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, type=Path, help="Folder containing train.csv, train_images/, test_images/")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=800)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--val-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = args.data_root / "train.csv"
    train_image_dir = args.data_root / "train_images"

    if not csv_path.exists():
        raise FileNotFoundError(f"Missing {csv_path}")
    if not train_image_dir.exists():
        raise FileNotFoundError(f"Missing {train_image_dir}")

    image_to_mask = load_severstal_annotations(csv_path)
    image_ids = sorted([img_id for img_id in image_to_mask.keys() if (train_image_dir / img_id).exists()])

    if not image_ids:
        raise RuntimeError("No matching training images found.")

    train_ids, val_ids = train_test_split(
        image_ids,
        test_size=args.val_size,
        random_state=args.seed,
    )

    print("Train summary:", summarize_dataset(train_ids, image_to_mask))
    print("Validation summary:", summarize_dataset(val_ids, image_to_mask))

    image_size = (args.image_height, args.image_width)

    train_ds = SeverstalDataset(
        train_ids,
        train_image_dir,
        image_to_mask,
        image_size=image_size,
        train=True,
    )
    val_ds = SeverstalDataset(
        val_ids,
        train_image_dir,
        image_to_mask,
        image_size=image_size,
        train=False,
    )

    sampler = build_sampler(train_ids, image_to_mask)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    model = UNetSmall(out_channels=NUM_CLASSES).to(device)

    bce = nn.BCEWithLogitsLoss()
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_dice = -1.0
    ckpt_path = args.output_dir / "severstal_best.pt"
    meta_path = args.output_dir / "severstal_metadata.json"

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0

        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = 0.5 * bce(logits, masks) + 0.5 * tversky_loss(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item())

        val_loss, val_dice, mean_area = evaluate(model, val_loader, device, bce)
        scheduler.step(val_dice)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch+1}/{args.epochs} | "
            f"train_loss={running_loss / max(len(train_loader), 1):.4f} | "
            f"val_loss={val_loss:.4f} dice={val_dice:.4f} "
            f"lr={current_lr:.6f} mean_class_area={mean_area}"
        )

        if val_dice > best_dice:
            best_dice = val_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_dice": best_dice,
                    "epoch": epoch + 1,
                },
                ckpt_path,
            )
            meta = {
                "dataset": "severstal",
                "class_names": ["class_1", "class_2", "class_3", "class_4"],
                "image_size": [args.image_height, args.image_width],
                "best_dice": best_dice,
                "mask_threshold": 0.5,
            }
            meta_path.write_text(json.dumps(meta, indent=2))

    print(f"Saved best model to {ckpt_path}")
    print(f"Saved metadata to {meta_path}")


if __name__ == "__main__":
    main()