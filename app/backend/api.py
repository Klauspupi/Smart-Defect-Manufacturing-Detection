from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from PIL import Image
from torchvision import transforms

from common_models import DefectClassifier, UNetSmall
from model_registry import DATASET_CONFIGS, get_model_paths

app = FastAPI(title="Factory Defect Suite API")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CACHE: Dict[str, Dict[str, Any]] = {}

CLASSIFICATION_NORMALIZE = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
SEVERSTAL_NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def image_to_base64(pil_image: Image.Image) -> str:
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def load_state_dict_compat(path: Path, device: torch.device):
    state = torch.load(path, map_location=device)
    if isinstance(state, dict):
        if "model_state_dict" in state:
            return state["model_state_dict"]
        if "state_dict" in state:
            return state["state_dict"]
    return state


def severstal_model_paths() -> Tuple[Path, Path]:
    models_dir = Path(__file__).resolve().parents[2] / "models"
    return models_dir / "severstal_best.pt", models_dir / "severstal_metadata.json"


def load_neu_or_severstal(dataset_key: str):
    if dataset_key in MODEL_CACHE:
        return MODEL_CACHE[dataset_key]

    cfg = DATASET_CONFIGS[dataset_key]

    if dataset_key == "severstal":
        checkpoint_path, metadata_path = severstal_model_paths()
    else:
        paths = get_model_paths(dataset_key)
        checkpoint_path = paths["checkpoint"]
        metadata_path = paths["metadata"]

    if not checkpoint_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Missing model files for dataset '{dataset_key}'. "
            f"Expected checkpoint={checkpoint_path} metadata={metadata_path}"
        )

    metadata = json.loads(metadata_path.read_text())

    if cfg.model_type == "classification":
        class_names = metadata.get("class_names") or cfg.class_names
        model = DefectClassifier(num_classes=len(class_names))
        metadata["class_names"] = class_names
        runtime_type = "classification"
    else:
        class_names = metadata.get("class_names") or cfg.class_names
        model = UNetSmall(out_channels=len(class_names))
        metadata["class_names"] = class_names
        runtime_type = "segmentation"

    state = load_state_dict_compat(checkpoint_path, DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()

    payload = {
        "model": model,
        "metadata": metadata,
        "runtime_type": runtime_type,
    }
    MODEL_CACHE[dataset_key] = payload
    return payload


@app.get("/health")
def health():
    details = {}
    for key in DATASET_CONFIGS.keys():
        if key == "magnetic":
            continue

        if key == "severstal":
            checkpoint_path, metadata_path = severstal_model_paths()
        else:
            paths = get_model_paths(key)
            checkpoint_path = paths["checkpoint"]
            metadata_path = paths["metadata"]

        details[key] = {
            "checkpoint_exists": checkpoint_path.exists(),
            "metadata_exists": metadata_path.exists(),
        }

    return {"status": "ok", "models": details}


def build_classifier_tensor(pil_image: Image.Image, image_size: int) -> torch.Tensor:
    tf = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            CLASSIFICATION_NORMALIZE,
        ]
    )
    return tf(pil_image.convert("L")).unsqueeze(0).to(DEVICE)


def build_severstal_tensor_hw(pil_image: Image.Image, image_height: int, image_width: int) -> torch.Tensor:
    tf = transforms.Compose(
        [
            transforms.Resize((image_height, image_width)),
            transforms.ToTensor(),
            SEVERSTAL_NORMALIZE,
        ]
    )
    return tf(pil_image.convert("RGB")).unsqueeze(0).to(DEVICE)


def make_gradcam_overlay(model: DefectClassifier, input_tensor: torch.Tensor, pred_idx: int, base_image: Image.Image):
    activations = []
    gradients = []

    target_layer = model.backbone.layer4[-1].conv2

    def forward_hook(_, __, output):
        activations.append(output.detach())

    def backward_hook(_, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    h1 = target_layer.register_forward_hook(forward_hook)
    h2 = target_layer.register_full_backward_hook(backward_hook)

    model.zero_grad(set_to_none=True)
    logits = model(input_tensor)
    score = logits[:, pred_idx].sum()
    score.backward()

    h1.remove()
    h2.remove()

    if not activations or not gradients:
        base = base_image.resize((input_tensor.shape[-1], input_tensor.shape[-1]))
        blank = Image.new("RGB", base.size, color=(0, 0, 0))
        return blank, base

    acts = activations[0][0]
    grads = gradients[0][0]
    weights = grads.mean(dim=(1, 2), keepdim=True)
    cam = (weights * acts).sum(dim=0)
    cam = torch.relu(cam)
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.cpu().numpy()

    image_size = input_tensor.shape[-1]
    cam_np = cv2.resize(cam_np, (image_size, image_size))
    heat = np.uint8(255 * cam_np)
    heatmap = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    base = np.array(base_image.resize((image_size, image_size)).convert("RGB"))
    overlay = cv2.addWeighted(base, 0.65, heatmap, 0.35, 0)

    return Image.fromarray(heatmap), Image.fromarray(overlay)


def make_severstal_overlay(
    pil_image: Image.Image,
    probs: np.ndarray,
    threshold: float,
    image_height: int,
    image_width: int,
    metadata: Dict[str, Any],
):
    binary = (probs > threshold).astype(np.uint8)
    class_areas = binary.reshape(binary.shape[0], -1).mean(axis=1)
    class_names = metadata["class_names"]
    best_idx = int(np.argmax(class_areas))
    best_score = float(class_areas.max())

    prediction = "no_defect" if best_score <= 0.0001 else class_names[best_idx]

    base = np.array(pil_image.resize((image_width, image_height)).convert("RGB"))
    colors = np.array(
        [
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
        ],
        dtype=np.uint8,
    )

    mask_rgb = np.zeros((image_height, image_width, 3), dtype=np.uint8)
    overlay = base.copy()

    for idx in range(binary.shape[0]):
        region = binary[idx] == 1
        if np.any(region):
            color = colors[idx % len(colors)]
            mask_rgb[region] = color
            overlay[region] = (0.6 * overlay[region] + 0.4 * color).astype(np.uint8)

    scores = {class_names[i]: round(float(class_areas[i]), 4) for i in range(len(class_names))}
    return prediction, best_score, scores, Image.fromarray(mask_rgb), Image.fromarray(overlay)


def get_severity(score: float) -> str:
    if score < 0.001:
        return "Low"
    if score < 0.01:
        return "Medium"
    return "High"


def get_explanation(dataset: str, prediction: str, severity: str) -> str:
    if dataset == "neu":
        if prediction == "uncertain":
            return "The NEU classifier could not make a reliable decision for this image."
        return f"The NEU classification model detected '{prediction}' with {severity.lower()} confidence impact and highlighted the most relevant visual region."

    if dataset == "severstal":
        if prediction == "no_defect":
            return "The Severstal segmentation model did not find a meaningful defect region above the decision threshold."
        return f"The Severstal segmentation model detected '{prediction}' and highlighted the predicted defect region. The estimated severity is {severity.lower()}."

    return "Prediction completed successfully."


@app.post("/predict")
async def predict(dataset: str = Form(...), file: UploadFile = File(...)):
    start_time = time.time()

    if dataset == "magnetic":
        raise HTTPException(status_code=400, detail="Magnetic dataset has been removed.")

    if dataset not in DATASET_CONFIGS:
        raise HTTPException(status_code=400, detail=f"Unsupported dataset: {dataset}")

    raw = await file.read()
    pil_image = Image.open(io.BytesIO(raw)).convert("RGB")

    loaded = load_neu_or_severstal(dataset)
    model = loaded["model"]
    metadata = loaded["metadata"]
    runtime_type = loaded["runtime_type"]

    if runtime_type == "classification":
        image_size_meta = metadata.get("image_size", 256)
        image_size = int(image_size_meta) if not isinstance(image_size_meta, list) else int(image_size_meta[0])

        input_tensor = build_classifier_tensor(pil_image, image_size)
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        sorted_idx = np.argsort(probs)[::-1]
        pred_idx = int(sorted_idx[0])
        pred_conf = float(probs[pred_idx])
        threshold = float(metadata.get("uncertainty_threshold", 0.70))
        prediction = metadata["class_names"][pred_idx] if pred_conf >= threshold else "uncertain"
        top3 = [
            {"class": metadata["class_names"][int(i)], "probability": float(probs[int(i)])}
            for i in sorted_idx[:3]
        ]

        mask_img, overlay_img = make_gradcam_overlay(model, input_tensor, pred_idx, pil_image)

        severity = get_severity(pred_conf)
        processing_time = round(time.time() - start_time, 3)

        return {
            "dataset": dataset,
            "model_used": "NEU classification model",
            "prediction": prediction,
            "raw_prediction": metadata["class_names"][pred_idx],
            "confidence": pred_conf,
            "severity": severity,
            "status": "Uncertain" if prediction == "uncertain" else "Defect detected",
            "explanation": get_explanation(dataset, prediction, severity),
            "top3": top3,
            "probabilities": {cls: round(float(prob), 4) for cls, prob in zip(metadata["class_names"], probs)},
            "highlight_base64": image_to_base64(mask_img),
            "overlay_base64": image_to_base64(overlay_img),
            "processing_time": processing_time,
        }

    image_size_meta = metadata.get("image_size", [256, 800])
    if isinstance(image_size_meta, list) and len(image_size_meta) == 2:
        image_height, image_width = int(image_size_meta[0]), int(image_size_meta[1])
    else:
        image_height = image_width = int(image_size_meta)

    input_tensor = build_severstal_tensor_hw(pil_image, image_height, image_width)
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits)[0].cpu().numpy()

    prediction, defect_score, scores, mask_img, overlay_img = make_severstal_overlay(
        pil_image,
        probs,
        float(metadata.get("mask_threshold", 0.2)),
        image_height,
        image_width,
        metadata,
    )

    severity = get_severity(defect_score)
    processing_time = round(time.time() - start_time, 3)

    return {
        "dataset": dataset,
        "model_used": "Severstal segmentation model",
        "prediction": prediction,
        "defect_score": round(float(defect_score), 4),
        "severity": severity,
        "status": "No defect detected" if prediction == "no_defect" else "Defect detected",
        "explanation": get_explanation(dataset, prediction, severity),
        "class_area_scores": scores,
        "mask_base64": image_to_base64(mask_img),
        "overlay_base64": image_to_base64(overlay_img),
        "processing_time": processing_time,
    }