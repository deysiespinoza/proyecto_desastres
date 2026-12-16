"""Carga perezosa (lazy loading), caché en memoria y verificación de integridad de artefactos."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .config import MODEL_BENCHMARK_NOTES, Settings, get_settings


class ModelUnavailableError(RuntimeError):
    """El artefacto o dependencia requerida para el modelo no está disponible."""

    def __init__(self, modality: str, message: str, how_to_fix: str = ""):
        super().__init__(message)
        self.modality = modality
        self.how_to_fix = how_to_fix


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha256_path(path: Path) -> str:
    if path.is_file():
        return _sha256_file(path)
    h = hashlib.sha256()
    for f in sorted((x for x in path.rglob("*") if x.is_file()), key=lambda x: x.relative_to(path).as_posix()):
        h.update(f.relative_to(path).as_posix().encode())
        h.update(_sha256_file(f).encode())
    return h.hexdigest()


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


@dataclass
class _LoadedEntry:
    value: Any
    metadata: Dict[str, Any]


class ModelManager:
    """Gestiona la carga bajo demanda de los 4 modelos sin cargar pesos al iniciar la app."""

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._cache: Dict[str, _LoadedEntry] = {}
        self._verified_hashes: Dict[str, str] = {}

    def loaded_keys(self) -> list[str]:
        with self._lock:
            return list(self._cache.keys())

    def is_loaded(self, key: str) -> bool:
        with self._lock:
            return key in self._cache

    def _read_manifest(self) -> Optional[dict]:
        p = self.settings.models_dir / "manifest.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def ensure_zip_component(self, comp_key: str, rel_path: str, modality_label: str) -> Path:
        target = self.settings.models_dir / rel_path
        if not target.exists():
            raise ModelUnavailableError(
                modality_label,
                f"No se encontró el artefacto '{rel_path}' en '{self.settings.models_dir}'.",
                how_to_fix=(
                    "Ejecuta `python scripts/prepare_artifacts.py` para extraerlo desde disaster_ai_models.zip "
                    "o configura SENTINEL_MODELS_DIR apuntando a la carpeta con los modelos."
                ),
            )
        if self.settings.verify_manifest and comp_key not in self._verified_hashes:
            man = self._read_manifest()
            if not man:
                raise ModelUnavailableError(
                    modality_label,
                    f"Falta manifest.json en '{self.settings.models_dir}' para verificar '{comp_key}'.",
                    how_to_fix="Ejecuta `python scripts/prepare_artifacts.py` o desactiva SENTINEL_VERIFY_MANIFEST=0.",
                )
            info = man.get("componentes", {}).get(comp_key)
            if not info:
                raise ModelUnavailableError(
                    modality_label,
                    f"El componente '{comp_key}' no figura en manifest.json.",
                )
            expected = info.get("sha256")
            actual = _sha256_path(target)
            if expected and actual != expected:
                raise ModelUnavailableError(
                    modality_label,
                    f"El hash SHA-256 de '{comp_key}' no coincide con manifest.json (artefacto alterado o incompleto).",
                    how_to_fix="Re-extrae con `python scripts/prepare_artifacts.py --force`.",
                )
            self._verified_hashes[comp_key] = actual
        return target

    def ensure_vision_artifact(self) -> Path:
        p = self.settings.vision_model_path
        if not p.exists():
            raise ModelUnavailableError(
                "image",
                f"No se encontró el checkpoint de visión en '{p}'.",
                how_to_fix="Configura SENTINEL_VISION_MODEL apuntando a flood_detector/sentinel_vision_flood_best.pt.",
            )
        return p

    def get_or_load(self, key: str, loader_fn: Callable[[], _LoadedEntry]) -> _LoadedEntry:
        with self._lock:
            if key not in self._cache:
                self._cache[key] = loader_fn()
            return self._cache[key]

    def manifest_summary(self) -> Dict[str, Any]:
        man = self._read_manifest() or {}
        vision_card = {}
        if self.settings.vision_card_path.exists():
            try:
                vision_card = json.loads(self.settings.vision_card_path.read_text(encoding="utf-8"))
            except Exception:
                vision_card = {}
        return {
            "zip_manifest_version": man.get("version"),
            "vision_model": {
                "name": vision_card.get("model_name", "sentinel-vision-flood"),
                "version": vision_card.get("version", "0.1.0"),
                "selected_variant": vision_card.get("selected_variant", "02_EfficientNetB0_FineTuned"),
            },
            "zip_components": {
                k: {
                    "mlflow_model": v.get("mlflow_model"),
                    "mlflow_version": v.get("mlflow_version"),
                }
                for k, v in man.get("componentes", {}).items()
            },
        }

    def availability_report(self) -> list[dict]:
        """Inspecciona disponibilidad en disco y dependencias SIN cargar pesos pesados en memoria."""
        has_torch = _has_module("torch")
        has_tv = _has_module("torchvision")
        has_tf = _has_module("transformers")
        has_audio = _has_module("librosa") or _has_module("soundfile")

        vision_ok = self.settings.vision_model_path.exists() and has_torch and has_tv
        text_path = self.settings.models_dir / "text_hf"
        text_ok = (text_path / "config.json").exists() and (text_path / "model.safetensors").exists() and has_torch and has_tf
        audio_path = self.settings.models_dir / "audio_ambient"
        audio_ok = (
            (audio_path / "config.json").exists()
            and (audio_path / "preprocessor_config.json").exists()
            and (audio_path / "model.safetensors").exists()
            and has_torch
            and has_tf
            and has_audio
        )
        ts_path = self.settings.models_dir / "timeseries" / "model.pt"
        ts_ok = ts_path.exists() and has_torch

        def _detail(ok: bool, path: Path, deps_ok: bool, missing_dep_msg: str) -> str:
            if not deps_ok:
                return missing_dep_msg
            if not path.exists():
                return f"Artefacto ausente en {path}"
            return "Listo (carga perezosa bajo demanda)"

        specs = [
            (
                "image",
                "Visión (Inundación normal/flooded)",
                vision_ok,
                "vision",
                self.settings.vision_model_path,
                MODEL_BENCHMARK_NOTES["vision"],
                _detail(vision_ok, self.settings.vision_model_path, has_torch and has_tv, "Falta torch o torchvision"),
            ),
            (
                "text",
                "Texto (XLM-RoBERTa HumAID EN)",
                text_ok,
                "text",
                text_path,
                MODEL_BENCHMARK_NOTES["text"],
                _detail(text_ok, text_path / "model.safetensors", has_torch and has_tf, "Falta torch o transformers"),
            ),
            (
                "audio_ambient",
                "Sonido ambiental (AST ESC-50)",
                audio_ok,
                "audio_ambient",
                audio_path,
                MODEL_BENCHMARK_NOTES["audio_ambient"],
                _detail(
                    audio_ok,
                    audio_path / "model.safetensors",
                    has_torch and has_tf and has_audio,
                    "Falta torch, transformers o librosa/soundfile",
                ),
            ),
            (
                "weather_timeseries",
                "Meteorología (LSTM + NASA POWER)",
                ts_ok,
                "weather_timeseries",
                ts_path,
                MODEL_BENCHMARK_NOTES["weather_timeseries"],
                _detail(ts_ok, ts_path, has_torch, "Falta torch")
                + " · Requiere conexión a NASA POWER",
            ),
        ]

        items = []
        for modality, display_name, ok, cache_key, path, note, detail in specs:
            items.append(
                {
                    "modality": modality,
                    "display_name": display_name,
                    "available": bool(ok),
                    "loaded_in_memory": self.is_loaded(cache_key),
                    "artifact_path": str(path),
                    "model_name": note["model_name"],
                    "version": note["version"],
                    "status_detail": detail,
                    "dataset_note": f"{note['dataset']} · {note['split']}",
                    "license_note": note["license_note"],
                    "limitation": note["limitation"],
                }
            )
        return items
