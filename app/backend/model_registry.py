from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass(frozen=True)
class DatasetConfig:
    key: str
    display_name: str
    model_type: str  # classification or segmentation
    model_prefix: str
    class_names: List[str]
    default_image_size: int
    uncertainty_threshold: float


DATASET_CONFIGS: Dict[str, DatasetConfig] = {
    "neu": DatasetConfig(
        key="neu",
        display_name="NEU Surface Defects",
        model_type="classification",
        model_prefix="neu",
        class_names=[
            "crazing",
            "inclusion",
            "patches",
            "pitted_surface",
            "rolled-in_scale",
            "scratches",
        ],
        default_image_size=256,
        uncertainty_threshold=0.70,
    ),
    "magnetic": DatasetConfig(
        key="magnetic",
        display_name="Magnetic Tile Defects",
        model_type="classification",
        model_prefix="magnetic",
        class_names=["blowhole", "break", "crack", "fray", "free", "uneven"],
        default_image_size=256,
        uncertainty_threshold=0.70,
    ),
    "severstal": DatasetConfig(
        key="severstal",
        display_name="Severstal Steel Defects",
        model_type="segmentation",
        model_prefix="severstal",
        class_names=["class_1", "class_2", "class_3", "class_4"],
        default_image_size=256,
        uncertainty_threshold=0.0,
    ),
}


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_models_dir() -> Path:
    return get_project_root() / "models"


def get_model_paths(dataset_key: str) -> dict:
    cfg = DATASET_CONFIGS[dataset_key]
    models_dir = get_models_dir()
    if cfg.model_type == "classification":
        return {
            "checkpoint": models_dir / f"{cfg.model_prefix}_best.pt",
            "metadata": models_dir / f"{cfg.model_prefix}_metadata.json",
        }
    return {
        "checkpoint": models_dir / f"{cfg.model_prefix}_seg_best.pt",
        "metadata": models_dir / f"{cfg.model_prefix}_seg_metadata.json",
    }
