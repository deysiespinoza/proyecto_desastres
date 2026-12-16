"""Servicio de orquestación multimodal de SENTINEL.

Coordina validación, temporales efímeros con limpieza garantizada, ejecución
independiente por modalidad, fusión tardía y persistencia con procedencia.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import tempfile
import uuid
from contextlib import contextmanager
from typing import Iterator, Optional

from .config import ACADEMIC_DISCLAIMER, MODEL_BENCHMARK_NOTES
from .fusion import fuse_modalities
from .inference_audio import AudioAmbientAnalyzer
from .inference_text import TextAnalyzer
from .inference_vision import VisionAnalyzer
from .inference_weather import WeatherAnalyzer
from .model_loader import ModelManager, ModelUnavailableError
from .persistence import OperatorSessionOut, ReportRepository, new_report_id
from .schemas import (
    AnalysisErrorInfo,
    LocationPoint,
    ModalityAnalysisResult,
    ModelDescriptor,
    ReportOut,
)
from .validation import (
    InputValidationError,
    check_extension,
    check_size,
    validate_audio_file,
    validate_coords,
    validate_event_time,
    validate_image_bytes,
    validate_text,
    MAX_AUDIO_BYTES,
    AUDIO_EXT,
    IMAGE_EXT,
    MAX_IMAGE_BYTES,
)


@contextmanager
def managed_temp_file(data: bytes, filename: Optional[str]) -> Iterator[str]:
    """Crea un archivo temporal y garantiza su eliminación incluso si ocurre un error."""
    suffix = os.path.splitext(filename or "")[1].lower()
    fd, path = tempfile.mkstemp(prefix="sentinel_", suffix=suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield path
    finally:
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError:
            pass


def _unavailable_result(
    *,
    modality: str,
    task: str,
    status: str,
    code: str,
    message: str,
    evidence_ref: str,
    location: Optional[LocationPoint],
    event_time: Optional[str],
    note_key: str,
) -> ModalityAnalysisResult:
    note = MODEL_BENCHMARK_NOTES[note_key]
    return ModalityAnalysisResult(
        analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
        modality=modality,  # type: ignore[arg-type]
        task=task,
        status=status,  # type: ignore[arg-type]
        prediction=None,
        confidence=None,
        event_time=event_time,
        location=location,
        model=ModelDescriptor(
            name=note["model_name"],
            version=note["version"],
            architecture=note.get("architecture") or note.get("selected_variant"),
            dataset=note["dataset"],
            dataset_split=note["split"],
        ),
        evidence_ref=evidence_ref,
        verification_status="pendiente",
        warnings=[],
        limitations=[note["limitation"]],
        error=AnalysisErrorInfo(code=code, message=message),
    )


class SentinelService:
    """Fachada unificada para FastAPI y la UI Gradio."""

    def __init__(
        self,
        model_manager: Optional[ModelManager] = None,
        vision: Optional[VisionAnalyzer] = None,
        text: Optional[TextAnalyzer] = None,
        audio: Optional[AudioAmbientAnalyzer] = None,
        weather: Optional[WeatherAnalyzer] = None,
    ):
        self.models = model_manager or ModelManager()
        self.vision = vision or VisionAnalyzer(self.models)
        self.text = text or TextAnalyzer(self.models)
        self.audio = audio or AudioAmbientAnalyzer(self.models)
        self.weather = weather or WeatherAnalyzer(self.models)

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        *,
        filename: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        event_time: Optional[str] = None,
    ) -> ModalityAnalysisResult:
        coords = validate_coords(lat, lon)
        parsed_dt = validate_event_time(event_time)
        loc = LocationPoint(lat=coords[0], lon=coords[1]) if coords else None
        evt_iso = parsed_dt.isoformat() if parsed_dt else None
        validate_image_bytes(image_bytes, filename)
        # Procesamiento efímero sobre archivo temporal limitado para garantizar paridad y limpieza
        with managed_temp_file(image_bytes, filename or ".jpg") as tmp_path:
            with open(tmp_path, "rb") as f:
                raw = f.read()
            return self.vision.analyze_bytes(raw, filename=filename, location=loc, event_time=evt_iso)

    def analyze_text_input(
        self,
        text: str,
        *,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        event_time: Optional[str] = None,
    ) -> ModalityAnalysisResult:
        cleaned = validate_text(text)
        if not cleaned:
            raise InputValidationError("El texto no puede estar vacío.", status_code=422)
        coords = validate_coords(lat, lon)
        parsed_dt = validate_event_time(event_time)
        loc = LocationPoint(lat=coords[0], lon=coords[1]) if coords else None
        evt_iso = parsed_dt.isoformat() if parsed_dt else None
        return self.text.analyze(cleaned, location=loc, event_time=evt_iso)

    def analyze_audio_bytes(
        self,
        audio_bytes: bytes,
        *,
        filename: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        event_time: Optional[str] = None,
    ) -> ModalityAnalysisResult:
        coords = validate_coords(lat, lon)
        parsed_dt = validate_event_time(event_time)
        loc = LocationPoint(lat=coords[0], lon=coords[1]) if coords else None
        evt_iso = parsed_dt.isoformat() if parsed_dt else None
        if filename:
            check_extension(filename, AUDIO_EXT, "audio")
        check_size(len(audio_bytes), MAX_AUDIO_BYTES, "audio")
        digest = hashlib.sha256(audio_bytes).hexdigest()[:16]

        with managed_temp_file(audio_bytes, filename or ".wav") as tmp_path:
            meta = validate_audio_file(tmp_path, filename)
            return self.audio.analyze_file(
                tmp_path,
                filename=filename,
                audio_sha256_prefix=digest,
                duration_s=meta["duration_s"],
                location=loc,
                event_time=evt_iso,
            )

    def analyze_weather(
        self,
        lat: float,
        lon: float,
        *,
        event_time: Optional[str] = None,
    ) -> ModalityAnalysisResult:
        coords = validate_coords(lat, lon)
        assert coords is not None
        parsed_dt = validate_event_time(event_time)
        evt_iso = parsed_dt.isoformat() if parsed_dt else None
        return self.weather.analyze(coords[0], coords[1], event_time=evt_iso, parsed_date=parsed_dt)

    def build_multimodal_report(
        self,
        *,
        text: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_name: Optional[str] = None,
        audio_bytes: Optional[bytes] = None,
        audio_name: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        event_time: Optional[str] = None,
    ) -> ReportOut:
        cleaned_text = validate_text(text)
        coords = validate_coords(lat, lon)
        parsed_dt = validate_event_time(event_time)
        loc = LocationPoint(lat=coords[0], lon=coords[1]) if coords else None
        evt_iso = parsed_dt.isoformat() if parsed_dt else None

        has_image = image_bytes is not None and len(image_bytes) > 0
        has_audio = audio_bytes is not None and len(audio_bytes) > 0
        if not any([cleaned_text, has_image, has_audio]):
            raise InputValidationError(
                "Ingresa al menos una modalidad de reporte: texto, imagen o sonido ambiental.",
                status_code=400,
            )

        if has_image:
            if image_name:
                check_extension(image_name, IMAGE_EXT, "imagen")
            check_size(len(image_bytes), MAX_IMAGE_BYTES, "imagen")
            validate_image_bytes(image_bytes, image_name)

        if has_audio:
            if audio_name:
                check_extension(audio_name, AUDIO_EXT, "audio")
            check_size(len(audio_bytes), MAX_AUDIO_BYTES, "audio")

        # 1. Visión
        if has_image:
            try:
                vision_res = self.analyze_image_bytes(
                    image_bytes, filename=image_name, lat=coords[0] if coords else None, lon=coords[1] if coords else None, event_time=evt_iso
                )
            except ModelUnavailableError as exc:
                vision_res = _unavailable_result(
                    modality="image",
                    task="binary_flood_classification",
                    status="unavailable",
                    code="MODEL_UNAVAILABLE",
                    message=f"{exc} {exc.how_to_fix}".strip(),
                    evidence_ref=f"image:{image_name or 'memoria'}",
                    location=loc,
                    event_time=evt_iso,
                    note_key="vision",
                )
        else:
            vision_res = _unavailable_result(
                modality="image",
                task="binary_flood_classification",
                status="not_provided",
                code="NOT_PROVIDED",
                message="No se adjuntó imagen.",
                evidence_ref="none",
                location=loc,
                event_time=evt_iso,
                note_key="vision",
            )

        # 2. Texto
        if cleaned_text:
            try:
                text_res = self.text.analyze(cleaned_text, location=loc, event_time=evt_iso)
            except ModelUnavailableError as exc:
                text_res = _unavailable_result(
                    modality="text",
                    task="humanitarian_text_classification",
                    status="unavailable",
                    code="MODEL_UNAVAILABLE",
                    message=f"{exc} {exc.how_to_fix}".strip(),
                    evidence_ref=f"text:chars={len(cleaned_text)}",
                    location=loc,
                    event_time=evt_iso,
                    note_key="text",
                )
        else:
            text_res = _unavailable_result(
                modality="text",
                task="humanitarian_text_classification",
                status="not_provided",
                code="NOT_PROVIDED",
                message="No se ingresó texto.",
                evidence_ref="none",
                location=loc,
                event_time=evt_iso,
                note_key="text",
            )

        # 3. Audio ambiental
        if has_audio:
            try:
                audio_res = self.analyze_audio_bytes(
                    audio_bytes, filename=audio_name, lat=coords[0] if coords else None, lon=coords[1] if coords else None, event_time=evt_iso
                )
            except ModelUnavailableError as exc:
                audio_res = _unavailable_result(
                    modality="audio_ambient",
                    task="ambient_sound_classification",
                    status="unavailable",
                    code="MODEL_UNAVAILABLE",
                    message=f"{exc} {exc.how_to_fix}".strip(),
                    evidence_ref=f"audio:{audio_name or 'memoria'}",
                    location=loc,
                    event_time=evt_iso,
                    note_key="audio_ambient",
                )
        else:
            audio_res = _unavailable_result(
                modality="audio_ambient",
                task="ambient_sound_classification",
                status="not_provided",
                code="NOT_PROVIDED",
                message="No se adjuntó audio ambiental.",
                evidence_ref="none",
                location=loc,
                event_time=evt_iso,
                note_key="audio_ambient",
            )

        # 4. Contexto meteorológico (solo si se proporcionaron coordenadas; nunca inferidas desde texto)
        if coords:
            weather_res = self.weather.analyze(coords[0], coords[1], event_time=evt_iso, parsed_date=parsed_dt)
        else:
            weather_res = _unavailable_result(
                modality="weather_timeseries",
                task="precipitation_context_forecast",
                status="not_provided",
                code="COORDS_NOT_PROVIDED",
                message="Sin coordenadas proporcionadas; no se infiere ubicación desde texto ni se consulta NASA POWER.",
                evidence_ref="none",
                location=None,
                event_time=evt_iso,
                note_key="weather_timeseries",
            )

        fusion = fuse_modalities(vision=vision_res, text=text_res, audio=audio_res, weather=weather_res)
        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()

        input_summary = {
            "has_text": bool(cleaned_text),
            "text_length": len(cleaned_text) if cleaned_text else 0,
            "has_image": has_image,
            "image_sha256_prefix": hashlib.sha256(image_bytes).hexdigest()[:16] if has_image else None,
            "has_audio": has_audio,
            "audio_sha256_prefix": hashlib.sha256(audio_bytes).hexdigest()[:16] if has_audio else None,
            "has_coordinates": bool(coords),
            "raw_media_persisted": False,
        }

        return ReportOut(
            id=new_report_id(),
            created_at=now_iso,
            event_time=evt_iso,
            location=loc,
            input_summary=input_summary,
            modalities_executed=fusion.modalities_executed,
            modalities_skipped=fusion.modalities_skipped,
            modality_results=[vision_res, text_res, audio_res, weather_res],
            fusion_summary=fusion,
            weather_context=weather_res,
            experimental_priority=fusion.experimental_priority,
            verification_status="pendiente",
            model_manifest=self.models.manifest_summary(),
            academic_disclaimer=ACADEMIC_DISCLAIMER,
            is_synthetic_demo=False,
        )

    def create_and_persist_report(
        self,
        repo: ReportRepository,
        operator: OperatorSessionOut,
        access_token: str,
        **kwargs,
    ) -> ReportOut:
        report = self.build_multimodal_report(**kwargs)
        return repo.create_report(report, operator, access_token)
