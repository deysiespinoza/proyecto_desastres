"""Fixtures compartidas para pruebas unitarias y de API sin pesos pesados ni red externa."""
from __future__ import annotations

import io
import os
import struct
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sentinel import api as api_mod
from sentinel.config import Settings
from sentinel.inference_audio import AudioAmbientAnalyzer
from sentinel.inference_text import TextAnalyzer, extract_spanish_lexical_cues
from sentinel.inference_vision import VisionAnalyzer
from sentinel.inference_weather import WeatherAnalyzer
from sentinel.model_loader import ModelManager, ModelUnavailableError
from sentinel.persistence import InMemoryReportRepository
from sentinel.schemas import LocationPoint, ModalityAnalysisResult, ModelDescriptor
from sentinel.service import SentinelService


def make_png_bytes(width: int = 64, height: int = 64, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    color = (30, 90, 160, 128) if mode == "RGBA" else (30, 90, 160)
    Image.new(mode, (width, height), color=color).save(buf, format="PNG")
    return buf.getvalue()


def make_wav_bytes(seconds: float = 1.0, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    n_frames = int(sample_rate * seconds)
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        frames = b"".join(struct.pack("<h", int(2500 * np.sin(i / 18.0))) for i in range(n_frames))
        w.writeframes(frames)
    return buf.getvalue()


class StubVisionAnalyzer(VisionAnalyzer):
    def __init__(self, manager: ModelManager):
        super().__init__(manager)
        self.fail_unavailable = False
        self.label = "flooded"

    def analyze_bytes(self, image_bytes: bytes, *, filename=None, location=None, event_time=None) -> ModalityAnalysisResult:
        if self.fail_unavailable:
            raise ModelUnavailableError("image", "Modelo de visión simulado no disponible.")
        probs = {"normal": 0.09, "flooded": 0.91} if self.label == "flooded" else {"normal": 0.88, "flooded": 0.12}
        return ModalityAnalysisResult(
            analysis_id="AN-TEST-VIS",
            modality="image",
            task="binary_flood_classification",
            status="executed",
            prediction={
                "label": self.label,
                "label_es": "Inundación visible" if self.label == "flooded" else "Sin inundación visible (normal)",
                "probabilities": probs,
                "uncertainty_entropy": 0.43,
                "calibrated": True,
                "calibration_temperature": 0.9927,
            },
            confidence=probs[self.label],
            event_time=event_time,
            location=location,
            model=ModelDescriptor(name="sentinel-vision-flood", version="0.1.0", architecture="efficientnet_b0"),
            evidence_ref=f"image:stub ({filename or 'mem'})",
            warnings=["Stub de pruebas; sin pesos reales."],
        )


class StubTextAnalyzer(TextAnalyzer):
    def __init__(self, manager: ModelManager):
        super().__init__(manager)
        self.fail_unavailable = False
        self.label = "infrastructure_and_utility_damage"

    def analyze(self, text: str, *, location=None, event_time=None) -> ModalityAnalysisResult:
        if self.fail_unavailable:
            raise ModelUnavailableError("text", "Modelo de texto simulado no disponible.")
        cues = extract_spanish_lexical_cues(text)
        return ModalityAnalysisResult(
            analysis_id="AN-TEST-TXT",
            modality="text",
            task="humanitarian_text_classification",
            status="executed",
            prediction={
                "label": self.label,
                "label_es": "Daño a infraestructura y servicios",
                "top_3": [{"label": self.label, "label_es": "Daño a infraestructura y servicios", "probability": 0.72}],
                "probabilities": {self.label: 0.72},
                "spanish_lexical_cues": cues,
            },
            confidence=0.72,
            event_time=event_time,
            location=location,
            model=ModelDescriptor(name="disasterai-texto_hf", version="1", architecture="XLMRobertaForSequenceClassification"),
            evidence_ref=f"text:stub (chars={len(text)})",
            warnings=["Entrenado en inglés (HumAID); entrada en español sin validación."],
        )


class StubAudioAnalyzer(AudioAmbientAnalyzer):
    def __init__(self, manager: ModelManager):
        super().__init__(manager)
        self.fail_unavailable = False
        self.label = "lluvia"

    def analyze_file(
        self, audio_path: str, *, filename=None, audio_sha256_prefix=None, duration_s=None, location=None, event_time=None
    ) -> ModalityAnalysisResult:
        if self.fail_unavailable:
            raise ModelUnavailableError("audio_ambient", "Modelo AST simulado no disponible.")
        return ModalityAnalysisResult(
            analysis_id="AN-TEST-AUD",
            modality="audio_ambient",
            task="ambient_sound_classification",
            status="executed",
            prediction={
                "label": self.label,
                "label_es": "Lluvia ambiental",
                "probabilities": {"lluvia": 0.81, "tormenta": 0.11, "viento": 0.04, "otro": 0.03, "fuego": 0.01},
                "sampling_rate_hz": 16000,
                "duration_s": duration_s,
            },
            confidence=0.81,
            event_time=event_time,
            location=location,
            model=ModelDescriptor(name="disasterai-audio_ambiental", version="1", architecture="ASTForAudioClassification"),
            evidence_ref=f"audio:stub ({filename or 'temp'})",
            warnings=["Clasifica sonido ambiental únicamente; no transcribe voz."],
        )


class StubWeatherAnalyzer(WeatherAnalyzer):
    def __init__(self, manager: ModelManager):
        super().__init__(manager)
        self.fail_network = False

    def analyze(self, lat: float, lon: float, *, event_time=None, parsed_date=None) -> ModalityAnalysisResult:
        loc = LocationPoint(lat=lat, lon=lon)
        if self.fail_network:
            return ModalityAnalysisResult(
                analysis_id="AN-TEST-MET-ERR",
                modality="weather_timeseries",
                task="precipitation_context_forecast",
                status="unavailable",
                prediction=None,
                confidence=None,
                event_time=event_time,
                location=loc,
                model=ModelDescriptor(name="disasterai-serie_temporal", version="1", architecture="LSTM"),
                evidence_ref=f"nasa_power:{lat:.4f},{lon:.4f}",
                error={"code": "WEATHER_SERVICE_UNAVAILABLE", "message": "Sin conexión a NASA POWER (simulado)."},
            )
        return ModalityAnalysisResult(
            analysis_id="AN-TEST-MET",
            modality="weather_timeseries",
            task="precipitation_context_forecast",
            status="executed",
            prediction={
                "disponible": True,
                "ultimo_dato": "2026-12-12",
                "precip_3d_mm": 16.5,
                "precip_7d_mm": 28.0,
                "lluvia_reciente_nivel": "alta",
                "modelo_pred_3d_mm": 9.4,
                "umbral_riesgo_mm": 8.87,
                "supera_umbral_modelo": True,
            },
            confidence=None,
            event_time=event_time,
            location=loc,
            model=ModelDescriptor(name="disasterai-serie_temporal", version="1", architecture="LSTM"),
            evidence_ref=f"nasa_power:{lat:.4f},{lon:.4f}",
            warnings=["Contexto aparte; nunca prueba del reporte."],
        )


@pytest.fixture()
def test_context(tmp_path: Path):
    settings = Settings(
        models_dir=tmp_path / "missing_models",
        models_zip=tmp_path / "missing.zip",
        vision_model_path=tmp_path / "missing_vision.pt",
        vision_card_path=tmp_path / "missing_card.json",
        verify_manifest=False,
        device="cpu",
        power_timeout_s=5.0,
        supabase_url="https://example.supabase.co",
        supabase_publishable_key="sb_publishable_test_only",
    )
    mgr = ModelManager(settings=settings)
    svc = SentinelService(
        model_manager=mgr,
        vision=StubVisionAnalyzer(mgr),
        text=StubTextAnalyzer(mgr),
        audio=StubAudioAnalyzer(mgr),
        weather=StubWeatherAnalyzer(mgr),
    )
    repo = InMemoryReportRepository()
    repo.register_operator("op@junin.edu.pe", "op-secret-123", "tok-operator", is_operator=True, name="Operador Junín")
    repo.register_operator("viewer@junin.edu.pe", "vw-secret-123", "tok-non-op", is_operator=False, name="Usuario Común")

    api_mod.app.dependency_overrides[api_mod.get_service] = lambda: svc
    api_mod.app.dependency_overrides[api_mod.get_repo] = lambda: repo
    client = TestClient(api_mod.app)
    yield client, svc, repo
    api_mod.app.dependency_overrides.clear()
