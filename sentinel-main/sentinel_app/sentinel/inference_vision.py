"""Inferencia de visión artificial: EfficientNet-B0 fine-tuned (normal / flooded).

Conserva exactamente el preprocesamiento, orden de clases, normalización ImageNet
y Temperature Scaling (T = 0.9927) definidos en DISASTER_AI_Model_Training.ipynb.
"""
from __future__ import annotations

import hashlib
import io
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from .config import MODEL_BENCHMARK_NOTES
from .model_loader import ModelManager, ModelUnavailableError, _LoadedEntry
from .schemas import LocationPoint, ModalityAnalysisResult, ModelDescriptor
from .validation import InputValidationError


def convertir_a_rgb_seguro(im: Image.Image) -> Image.Image:
    """Convierte RGBA/LA/paleta con transparencia sobre fondo blanco, idéntico al notebook."""
    if im.mode == "RGB":
        return im
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        fondo = Image.new("RGB", rgba.size, (255, 255, 255))
        fondo.paste(rgba, mask=rgba.split()[3])
        return fondo
    return im.convert("RGB")


def _build_vision_architecture(arch: str, num_classes: int):
    import torch.nn as nn
    from torchvision import models

    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(m.classifier[1].in_features, num_classes))
        return m
    if arch == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(m.fc.in_features, num_classes))
        return m
    raise ModelUnavailableError("image", f"Arquitectura de visión no soportada: {arch}")


def _load_vision_bundle(manager: ModelManager) -> _LoadedEntry:
    try:
        import torch
        from torchvision import transforms
    except ImportError as exc:
        raise ModelUnavailableError(
            "image",
            f"Falta dependencia para visión: {exc}",
            how_to_fix="Instala torch y torchvision en el entorno virtual.",
        ) from exc

    ckpt_path = manager.ensure_vision_artifact()
    device = torch.device(manager.settings.device if manager.settings.device == "cuda" and torch.cuda.is_available() else "cpu")

    # El checkpoint contiene tensores y metadatos (strings, floats, listas) exportados en el notebook.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    arch = ckpt["architecture"]
    classes = list(ckpt["classes"])
    img_size = int(ckpt.get("img_size", 224))
    norm_mean = ckpt.get("norm_mean", [0.485, 0.456, 0.406])
    norm_std = ckpt.get("norm_std", [0.229, 0.224, 0.225])
    temperature = float(ckpt.get("calibration_temperature", 1.0))
    model_name = ckpt.get("model_name", "sentinel-vision-flood")
    model_version = str(ckpt.get("model_version", "0.1.0"))
    variant = ckpt.get("selected_run_name", "02_EfficientNetB0_FineTuned")

    model = _build_vision_architecture(arch, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval().to(device)

    eval_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ]
    )

    bundle = {
        "model": model,
        "device": device,
        "transform": eval_transform,
        "classes": classes,
        "temperature": temperature,
        "arch": arch,
        "model_name": model_name,
        "model_version": model_version,
        "variant": variant,
    }
    return _LoadedEntry(value=bundle, metadata={"path": str(ckpt_path)})


class VisionAnalyzer:
    """Clasificador binario normal/flooded con Temperature Scaling."""

    def __init__(self, manager: ModelManager):
        self.manager = manager

    def analyze_bytes(
        self,
        image_bytes: bytes,
        *,
        filename: Optional[str] = None,
        location: Optional[LocationPoint] = None,
        event_time: Optional[str] = None,
    ) -> ModalityAnalysisResult:
        import torch
        import torch.nn.functional as F

        entry = self.manager.get_or_load("vision", lambda: _load_vision_bundle(self.manager))
        b = entry.value

        try:
            with Image.open(io.BytesIO(image_bytes)) as im:
                im.load()
                rgb = convertir_a_rgb_seguro(im)
        except Exception as exc:
            raise InputValidationError(f"No se pudo procesar la imagen: {type(exc).__name__}", status_code=400)

        x = b["transform"](rgb).unsqueeze(0).to(b["device"])
        with torch.no_grad():
            logits = b["model"](x).float().cpu()
            probs = F.softmax(logits / b["temperature"], dim=1)[0].numpy()

        classes = b["classes"]
        pred_idx = int(probs.argmax())
        pred_label = classes[pred_idx]
        confidence = float(probs[pred_idx])
        entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))) / np.log(len(probs)))
        digest = hashlib.sha256(image_bytes).hexdigest()[:16]
        note = MODEL_BENCHMARK_NOTES["vision"]

        return ModalityAnalysisResult(
            analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
            modality="image",
            task="binary_flood_classification",
            status="executed",
            prediction={
                "label": pred_label,
                "label_es": "Inundación visible" if pred_label == "flooded" else "Sin inundación visible (normal)",
                "probabilities": {c: round(float(p), 4) for c, p in zip(classes, probs)},
                "uncertainty_entropy": round(entropy, 4),
                "calibrated": True,
                "calibration_temperature": round(b["temperature"], 4),
            },
            confidence=round(confidence, 4),
            event_time=event_time,
            location=location,
            model=ModelDescriptor(
                name=b["model_name"],
                version=b["model_version"],
                architecture=b["arch"],
                variant=b["variant"],
                dataset=note["dataset"],
                dataset_split=note["split"],
            ),
            evidence_ref=f"image:sha256:{digest} ({filename or 'memoria'})",
            verification_status="pendiente",
            warnings=[
                "Clasificación binaria normal/flooded; no estima profundidad ni categorías de daño.",
                "Entrenado en Flood10K (fuentes globales); requiere validación territorial continua en Junín.",
            ],
            limitations=[
                note["limitation"],
                note["license_note"],
            ],
        )
