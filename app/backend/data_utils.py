from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset
from torchvision import transforms


NEU_ALIAS = {
    "cr": "crazing",
    "crazing": "crazing",
    "in": "inclusion",
    "inclusion": "inclusion",
    "pa": "patches",
    "patches": "patches",
    "ps": "pitted_surface",
    "pitted_surface": "pitted_surface",
    "rs": "rolled-in_scale",
    "rolled-in_scale": "rolled-in_scale",
    "rolled_in_scale": "rolled-in_scale",
    "sc": "scratches",
    "scratches": "scratches",
}

MAG_ALIAS = {
    "mt_blowhole": "blowhole",
    "blowhole": "blowhole",
    "mt_break": "break",
    "break": "break",
    "mt_crack": "crack",
    "crack": "crack",
    "mt_fray": "fray",
    "fray": "fray",
    "mt_free": "free",
    "free": "free",
    "mt_uneven": "uneven",
    "uneven": "uneven",
}

IM_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IM_EXTS


def _collect_recursive_class_images(
    root: Path,
    alias_map: Dict[str, str],
) -> List[Tuple[Path, str]]:
    samples: List[Tuple[Path, str]] = []
    seen = set()

    if not root.exists() or not root.is_dir():
        return samples

    for folder in root.rglob("*"):
        if not folder.is_dir():
            continue

        key = folder.name.strip().lower().replace(" ", "_")
        if key not in alias_map:
            continue

        label = alias_map[key]

        # If this folder has direct image children, collect them.
        direct_images = [p for p in folder.iterdir() if _is_image_file(p)]
        for p in direct_images:
            if p not in seen:
                samples.append((p, label))
                seen.add(p)

        # Also support one more nested common case such as Imgs/
        nested_imgs = folder / "Imgs"
        if nested_imgs.exists() and nested_imgs.is_dir():
            for p in nested_imgs.rglob("*"):
                if _is_image_file(p) and p not in seen:
                    samples.append((p, label))
                    seen.add(p)

    return samples


def discover_neu_samples(root: Path) -> Tuple[List[Tuple[Path, str]], List[str]]:
    """
    Supports common NEU layouts like:
    root/Cr/*.bmp
    root/crazing/*.jpg
    root/train/Cr/*.bmp
    root/NEU-DET/Cr/*.bmp
    root/images/Cr/*.bmp
    """
    candidate_roots = [
        root,
        root / "train",
        root / "training",
        root / "images",
        root / "NEU-DET",
        root / "neu-det",
        root / "NEU",
        root / "neu",
    ]

    samples: List[Tuple[Path, str]] = []
    seen = set()

    for candidate in candidate_roots:
        found = _collect_recursive_class_images(candidate, NEU_ALIAS)
        for p, label in found:
            if p not in seen:
                samples.append((p, label))
                seen.add(p)

    class_names = [
        "crazing",
        "inclusion",
        "patches",
        "pitted_surface",
        "rolled-in_scale",
        "scratches",
    ]

    if not samples:
        raise FileNotFoundError(
            f"No NEU images found under {root}. "
            f"Expected folders like Cr, In, Pa, PS, RS, Sc or full class names."
        )

    return samples, class_names


def discover_magnetic_samples(root: Path) -> Tuple[List[Tuple[Path, str]], List[str]]:
    """
    Supports common Magnetic Tile layouts like:
    root/MT_Blowhole/*.jpg
    root/MT_Blowhole/Imgs/*.jpg
    root/train/MT_Blowhole/*.jpg
    root/Magnetic-Tile/MT_Blowhole/*.jpg
    """
    candidate_roots = [
        root,
        root / "train",
        root / "training",
        root / "images",
        root / "Magnetic-Tile",
        root / "magnetic-tile",
        root / "magnetic_tile",
        root / "dataset",
    ]

    samples: List[Tuple[Path, str]] = []
    seen = set()

    for candidate in candidate_roots:
        found = _collect_recursive_class_images(candidate, MAG_ALIAS)
        for p, label in found:
            if p not in seen:
                samples.append((p, label))
                seen.add(p)

    class_names = ["blowhole", "break", "crack", "fray", "free", "uneven"]

    if not samples:
        raise FileNotFoundError(
            f"No Magnetic Tile images found under {root}. "
            f"Expected folders like MT_Blowhole, MT_Break, MT_Crack, MT_Fray, MT_Free, MT_Uneven."
        )

    return samples, class_names


def rle_decode(encoded: str | float | None, shape: tuple[int, int] = (256, 1600)) -> np.ndarray:
    if encoded is None or encoded == "" or (isinstance(encoded, float) and np.isnan(encoded)):
        return np.zeros(shape, dtype=np.uint8)

    s = np.asarray(str(encoded).split(), dtype=np.int64)
    starts = s[0::2] - 1
    lengths = s[1::2]
    ends = starts + lengths

    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1

    return img.reshape(shape, order="F")


def build_severstal_samples(root: Path) -> List[Tuple[Path, np.ndarray]]:
    csv_path = root / "train.csv"
    img_dir = root / "train_images"

    if not csv_path.exists() or not img_dir.exists():
        raise FileNotFoundError("Severstal expects train.csv and train_images/ under data-root.")

    df = pd.read_csv(csv_path)

    grouped: Dict[str, Dict[int, str | None]] = {}
    for _, row in df.iterrows():
        image_class = row["ImageId_ClassId"]
        encoded = row["EncodedPixels"] if isinstance(row["EncodedPixels"], str) else None
        image_id, class_id = image_class.split("_")
        grouped.setdefault(image_id, {})[int(class_id)] = encoded

    samples: List[Tuple[Path, np.ndarray]] = []
    for image_id, class_map in grouped.items():
        image_path = img_dir / image_id
        if not image_path.exists():
            continue

        mask = np.zeros((256, 1600, 4), dtype=np.uint8)
        for class_idx in range(1, 5):
            mask[:, :, class_idx - 1] = rle_decode(class_map.get(class_idx), (256, 1600))

        samples.append((image_path, mask))

    if not samples:
        raise FileNotFoundError("No Severstal training samples were built from train.csv.")

    return samples


class ClassificationDataset(Dataset):
    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        image_size: int,
        train: bool,
    ) -> None:
        aug = [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.12, contrast=0.12),
        ] if train else []

        self.samples = samples
        self.tf = transforms.Compose(
            [
                transforms.Grayscale(num_output_channels=3),
                transforms.Resize((image_size, image_size)),
                *aug,
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        image = Image.open(path).convert("L")
        return self.tf(image), label


class SeverstalSegmentationDataset(Dataset):
    def __init__(self, samples: List[Tuple[Path, np.ndarray]], image_size: int, train: bool) -> None:
        self.samples = samples
        self.image_size = image_size
        self.train = train
        self.img_tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, mask = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        image_tensor = self.img_tf(image)

        if self.train and np.random.rand() < 0.5:
            image_tensor = torch.flip(image_tensor, dims=[2])
            mask = np.flip(mask, axis=1).copy()

        mask_img = Image.fromarray(mask.astype(np.uint8) * 255)
        mask_img = mask_img.resize((self.image_size, self.image_size), Image.NEAREST)
        mask_arr = np.array(mask_img, dtype=np.uint8)

        if mask_arr.ndim == 2:
            mask_arr = np.expand_dims(mask_arr, axis=-1)

        mask_arr = np.transpose(mask_arr, (2, 0, 1))
        mask_tensor = torch.from_numpy(mask_arr).float() / 255.0
        return image_tensor, mask_tensor


def stratified_classification_split(samples: List[Tuple[Path, str]], class_names: List[str]):
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    indexed = [(p, class_to_idx[y]) for p, y in samples]
    labels = [y for _, y in indexed]
    train, val = train_test_split(indexed, test_size=0.2, random_state=42, stratify=labels)
    return train, val


def split_severstal_samples(samples: List[Tuple[Path, np.ndarray]]):
    indices = list(range(len(samples)))
    has_defect = [int(mask.sum() > 0) for _, mask in samples]
    train_idx, val_idx = train_test_split(indices, test_size=0.15, random_state=42, stratify=has_defect)
    train_samples = [samples[i] for i in train_idx]
    val_samples = [samples[i] for i in val_idx]
    return train_samples, val_samples


def summarize_labels(indexed_samples: List[Tuple[Path, int]], class_names: List[str]) -> Dict[str, int]:
    c = Counter(class_names[y] for _, y in indexed_samples)
    c["total"] = len(indexed_samples)
    return dict(c)