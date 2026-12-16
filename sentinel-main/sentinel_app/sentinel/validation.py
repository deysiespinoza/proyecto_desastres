"""Validación estricta de entradas (texto, imagen, audio ambiental, coordenadas y fecha)."""
from __future__ import annotations

import contextlib
import datetime as dt
import io
import os
import re
import wave
from typing import Optional, Tuple

from PIL import Image, ImageFile

# Alineado con DISASTER_AI_Model_Training.ipynb (Cell 5): rechaza imágenes truncadas/corruptas.
ImageFile.LOAD_TRUNCATED_IMAGES = False

MAX_TEXT_CHARS = 2000
MIN_TEXT_CHARS = 3

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_AUDIO_SECONDS = 120.0
MIN_AUDIO_SECONDS = 0.5
AUDIO_EXT = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".webm"}


class InputValidationError(ValueError):
    """Error de validación de entrada con código HTTP sugerido."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


def now_utc_naive() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)


def check_extension(filename: Optional[str], allowed: set[str], kind: str) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    if ext not in allowed:
        raise InputValidationError(
            f"Formato de {kind} no admitido ('{ext or 'sin extensión'}'). Admitidos: {sorted(allowed)}",
            status_code=415,
        )
    return ext


def check_size(n_bytes: int, max_bytes: int, kind: str) -> None:
    if n_bytes <= 0:
        raise InputValidationError(f"El archivo de {kind} está vacío.", status_code=400)
    if n_bytes > max_bytes:
        mb = max_bytes // (1024 * 1024)
        raise InputValidationError(f"El archivo de {kind} supera el límite de {mb} MB.", status_code=413)


def validate_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text).strip()
    if not cleaned:
        return None
    if len(cleaned) < MIN_TEXT_CHARS:
        raise InputValidationError(
            f"El texto es demasiado corto (mínimo {MIN_TEXT_CHARS} caracteres).",
            status_code=422,
        )
    if len(cleaned) > MAX_TEXT_CHARS:
        raise InputValidationError(
            f"El texto supera el máximo de {MAX_TEXT_CHARS} caracteres.",
            status_code=422,
        )
    return cleaned


def validate_coords(lat: Optional[float], lon: Optional[float]) -> Optional[Tuple[float, float]]:
    if lat is None and lon is None:
        return None
    if lat is None or lon is None:
        raise InputValidationError("Envía latitud y longitud juntas (o deja ambas vacías).", status_code=422)
    try:
        lat_f, lon_f = float(lat), float(lon)
    except (TypeError, ValueError):
        raise InputValidationError("Las coordenadas deben ser valores numéricos.", status_code=422)
    if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
        raise InputValidationError(
            "Coordenadas fuera de rango (latitud -90..90, longitud -180..180).",
            status_code=422,
        )
    return lat_f, lon_f


def validate_event_time(value: Optional[str | dt.datetime]) -> Optional[dt.datetime]:
    if value in (None, ""):
        return None
    try:
        parsed = value if isinstance(value, dt.datetime) else dt.datetime.fromisoformat(str(value).strip())
    except ValueError:
        raise InputValidationError(
            "La fecha del evento debe estar en formato ISO 8601 (ej. 2026-12-15T14:30:00).",
            status_code=422,
        )
    if parsed.tzinfo is not None:
        parsed = parsed.astimezone(dt.timezone.utc).replace(tzinfo=None)
    if parsed > now_utc_naive() + dt.timedelta(days=1):
        raise InputValidationError("La fecha del evento no puede estar en el futuro.", status_code=422)
    return parsed


def validate_image_file(path: str, filename: Optional[str] = None) -> dict:
    if filename:
        check_extension(filename, IMAGE_EXT, "imagen")
    check_size(os.path.getsize(path), MAX_IMAGE_BYTES, "imagen")
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.load()
            width, height = im.size
            fmt = im.format
            mode = im.mode
    except InputValidationError:
        raise
    except Exception as exc:
        raise InputValidationError(
            f"No se pudo decodificar la imagen (archivo corrupto o formato inválido): {type(exc).__name__}",
            status_code=400,
        )
    if width <= 0 or height <= 0:
        raise InputValidationError("La imagen tiene dimensiones inválidas.", status_code=400)
    return {"width": width, "height": height, "format": fmt, "mode": mode}


def validate_image_bytes(data: bytes, filename: Optional[str] = None) -> dict:
    if filename:
        check_extension(filename, IMAGE_EXT, "imagen")
    check_size(len(data), MAX_IMAGE_BYTES, "imagen")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            width, height = im.size
            fmt = im.format
            mode = im.mode
    except Exception as exc:
        raise InputValidationError(
            f"No se pudo decodificar la imagen: {type(exc).__name__}",
            status_code=400,
        )
    return {"width": width, "height": height, "format": fmt, "mode": mode}


def validate_audio_file(path: str, filename: Optional[str] = None) -> dict:
    """Valida extensión, tamaño y duración del audio (reutilizado y endurecido de disaster_core/validation.py)."""
    if filename:
        check_extension(filename, AUDIO_EXT, "audio")
    check_size(os.path.getsize(path), MAX_AUDIO_BYTES, "audio")
    dur = None
    if path.lower().endswith(".wav"):
        with contextlib.suppress(Exception):
            with wave.open(path, "rb") as w:
                fr = w.getframerate()
                if fr > 0:
                    dur = w.getnframes() / float(fr)
    if dur is None:
        try:
            import soundfile as sf
            info = sf.info(path)
            if info.samplerate > 0:
                dur = info.frames / float(info.samplerate)
        except Exception:
            try:
                import librosa
                dur = float(librosa.get_duration(path=path))
            except Exception:
                raise InputValidationError(
                    "No se pudo leer el audio (formato o códec no soportado).",
                    status_code=400,
                )
    if dur is None or dur < MIN_AUDIO_SECONDS:
        val = 0.0 if dur is None else dur
        raise InputValidationError(f"Audio demasiado corto ({val:.1f} s; mínimo {MIN_AUDIO_SECONDS} s).", status_code=400)
    if dur > MAX_AUDIO_SECONDS:
        raise InputValidationError(
            f"Audio demasiado largo ({dur:.0f} s; máximo {MAX_AUDIO_SECONDS:.0f} s).",
            status_code=413,
        )
    return {"duration_s": round(float(dur), 2)}
