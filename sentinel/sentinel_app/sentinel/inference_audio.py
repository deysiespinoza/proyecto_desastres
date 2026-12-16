"""Inferencia de sonido ambiental: Audio Spectrogram Transformer (AST).

Carga exclusivamente desde audio_ambient/ (local_files_only=True) usando
preprocessor_config.json y config.json. Clasifica sonido ambiental
(fuego, lluvia, otro, tormenta, viento); NO transcribe voz ni llamadas.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Optional

import numpy as np

from .config import AUDIO_LABELS_ES, MODEL_BENCHMARK_NOTES
from .model_loader import ModelManager, ModelUnavailableError, _LoadedEntry
from .schemas import LocationPoint, ModalityAnalysisResult, ModelDescriptor
from .validation import InputValidationError


def _load_audio_bundle(manager: ModelManager) -> _LoadedEntry:
    try:
        import torch
        from transformers import ASTFeatureExtractor, ASTForAudioClassification
    except ImportError as exc:
        raise ModelUnavailableError(
            "audio_ambient",
            f"Falta dependencia para audio ambiental: {exc}",
            how_to_fix="Instala torch y transformers en el entorno virtual.",
        ) from exc

    path = manager.ensure_zip_component("audio_ambiental", "audio_ambient", "audio_ambient")
    pre_cfg = json.loads((path / "preprocessor_config.json").read_text(encoding="utf-8"))
    sampling_rate = int(pre_cfg.get("sampling_rate", 16000))
    device = manager.settings.device if manager.settings.device == "cuda" and torch.cuda.is_available() else "cpu"

    fe = ASTFeatureExtractor.from_pretrained(str(path), local_files_only=True)
    model = ASTForAudioClassification.from_pretrained(str(path), local_files_only=True).eval().to(device)
    bundle = {"feature_extractor": fe, "model": model, "device": device, "sampling_rate": sampling_rate}
    return _LoadedEntry(value=bundle, metadata={"path": str(path)})


def _load_waveform(path: str, target_sr: int, max_duration_s: float = 30.0) -> np.ndarray:
    try:
        import librosa
        wav, _ = librosa.load(path, sr=target_sr, mono=True, duration=max_duration_s)
        return np.asarray(wav, dtype=np.float32)
    except Exception as librosa_exc:
        try:
            import soundfile as sf
            data, sr = sf.read(path, dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != target_sr:
                raise InputValidationError(
                    f"Frecuencia de muestreo {sr} Hz requiere librosa para remuestrear a {target_sr} Hz.",
                    status_code=400,
                )
            max_samples = int(target_sr * max_duration_s)
            return np.asarray(data[:max_samples], dtype=np.float32)
        except InputValidationError:
            raise
        except Exception:
            raise InputValidationError(
                f"No se pudo decodificar el archivo de audio: {type(librosa_exc).__name__}",
                status_code=400,
            )


class AudioAmbientAnalyzer:
    """Clasificador acústico AST para sonido ambiental (no transcribe voz)."""

    def __init__(self, manager: ModelManager):
        self.manager = manager

    def analyze_file(
        self,
        audio_path: str,
        *,
        filename: Optional[str] = None,
        audio_sha256_prefix: Optional[str] = None,
        duration_s: Optional[float] = None,
        location: Optional[LocationPoint] = None,
        event_time: Optional[str] = None,
    ) -> ModalityAnalysisResult:
        import torch

        entry = self.manager.get_or_load("audio_ambient", lambda: _load_audio_bundle(self.manager))
        b = entry.value

        wav = _load_waveform(audio_path, target_sr=b["sampling_rate"], max_duration_s=30.0)
        if wav.size == 0:
            raise InputValidationError("El audio decodificado no contiene muestras.", status_code=400)

        inp = b["feature_extractor"](wav, sampling_rate=b["sampling_rate"], return_tensors="pt").to(b["device"])
        with torch.no_grad():
            probs_t = torch.softmax(b["model"](**inp).logits, dim=-1)[0].cpu().tolist()

        id2label = b["model"].config.id2label
        probs = {str(id2label[i]): float(probs_t[i]) for i in range(len(probs_t))}
        top_label = max(probs, key=probs.get)
        top_conf = probs[top_label]
        note = MODEL_BENCHMARK_NOTES["audio_ambient"]

        if not audio_sha256_prefix:
            with open(audio_path, "rb") as f:
                audio_sha256_prefix = hashlib.sha256(f.read()).hexdigest()[:16]

        return ModalityAnalysisResult(
            analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
            modality="audio_ambient",
            task="ambient_sound_classification",
            status="executed",
            prediction={
                "label": top_label,
                "label_es": AUDIO_LABELS_ES.get(top_label, top_label),
                "probabilities": {k: round(v, 4) for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)},
                "sampling_rate_hz": b["sampling_rate"],
                "duration_s": duration_s,
            },
            confidence=round(float(top_conf), 4),
            event_time=event_time,
            location=location,
            model=ModelDescriptor(
                name=note["model_name"],
                version=note["version"],
                architecture=note["architecture"],
                dataset=note["dataset"],
                dataset_split=note["split"],
            ),
            evidence_ref=f"audio:sha256:{audio_sha256_prefix} ({filename or 'temporal'})",
            verification_status="pendiente",
            warnings=[
                "Clasifica sonido ambiental únicamente (fuego, lluvia, otro, tormenta, viento); NO transcribe voz ni llamadas de emergencia.",
                "Evaluado en ESC-50 (clips de 5 s, conjunto pequeño); no valida por sí solo una inundación.",
            ],
            limitations=[
                note["limitation"],
                note["license_note"],
            ],
        )
