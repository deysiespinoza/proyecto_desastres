"""Pruebas de validación de entradas y limpieza de archivos temporales."""
from __future__ import annotations

import pytest

from sentinel import validation as V
from sentinel.service import managed_temp_file
from tests.conftest import make_png_bytes, make_wav_bytes


def test_validate_text_limits():
    assert V.validate_text("   ") is None
    assert V.validate_text("  El río subió en Pilcomayo  ") == "El río subió en Pilcomayo"
    with pytest.raises(V.InputValidationError):
        V.validate_text("ab")
    with pytest.raises(V.InputValidationError):
        V.validate_text("x" * (V.MAX_TEXT_CHARS + 1))


def test_validate_coords_and_dates():
    assert V.validate_coords(None, None) is None
    assert V.validate_coords(-12.0651, -75.2049) == (-12.0651, -75.2049)
    with pytest.raises(V.InputValidationError):
        V.validate_coords(-12.0, None)
    with pytest.raises(V.InputValidationError):
        V.validate_coords(95.0, -75.0)
    with pytest.raises(V.InputValidationError):
        V.validate_event_time("ayer")
    with pytest.raises(V.InputValidationError):
        V.validate_event_time("2999-01-01T00:00:00")


def test_validate_image_and_audio_bytes():
    meta_img = V.validate_image_bytes(make_png_bytes(mode="RGBA"), "foto.png")
    assert meta_img["width"] == 64 and meta_img["mode"] == "RGBA"

    with pytest.raises(V.InputValidationError):
        V.validate_image_bytes(b"corrupto", "foto.jpg")
    with pytest.raises(V.InputValidationError):
        V.check_extension("script.exe", V.IMAGE_EXT, "imagen")

    with managed_temp_file(make_wav_bytes(1.0), "lluvia.wav") as wav_path:
        meta_aud = V.validate_audio_file(wav_path, "lluvia.wav")
        assert meta_aud["duration_s"] >= 0.9

    with managed_temp_file(b"no-audio-data", "malo.wav") as bad_path:
        with pytest.raises(V.InputValidationError):
            V.validate_audio_file(bad_path, "malo.wav")


def test_managed_temp_file_cleans_up_on_error():
    captured_path = None
    with pytest.raises(RuntimeError):
        with managed_temp_file(b"hola", "evidencia.jpg") as p:
            captured_path = p
            raise RuntimeError("error simulado")
    import os
    assert captured_path is not None and not os.path.exists(captured_path)
