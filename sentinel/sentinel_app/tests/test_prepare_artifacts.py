"""Pruebas del script reproducible de preparación de artefactos (sin pesos grandes)."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

from scripts.prepare_artifacts import extract_artifacts, sha256_path, verify_artifacts


def test_extract_only_allowed_and_no_overwrite_without_force(tmp_path: Path):
    # Crear un ZIP simulado con componentes válidos + archivos extra + intento zip-slip
    src_dir = tmp_path / "src"
    (src_dir / "text_hf").mkdir(parents=True)
    (src_dir / "audio_ambient").mkdir(parents=True)
    (src_dir / "timeseries").mkdir(parents=True)

    (src_dir / "text_hf" / "config.json").write_text('{"id2label": {}}', encoding="utf-8")
    (src_dir / "audio_ambient" / "config.json").write_text('{"id2label": {}}', encoding="utf-8")
    (src_dir / "timeseries" / "model.pt").write_bytes(b"fake-ts-weights")

    manifest = {
        "version": "test-v1",
        "componentes": {
            "texto_hf": {"ruta": "text_hf", "sha256": sha256_path(src_dir / "text_hf")},
            "audio_ambiental": {"ruta": "audio_ambient", "sha256": sha256_path(src_dir / "audio_ambient")},
            "serie_temporal": {"ruta": "timeseries/model.pt", "sha256": sha256_path(src_dir / "timeseries" / "model.pt")},
        },
    }
    (src_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    zip_path = tmp_path / "models.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for f in src_dir.rglob("*"):
            if f.is_file():
                zf.write(f, f.relative_to(src_dir).as_posix())
        zf.writestr("extra_ignored/basura.txt", "no extraer")
        zf.writestr("../escape.txt", "zip slip")

    dest = tmp_path / "dest"
    res1 = extract_artifacts(zip_path, dest, force=False)
    assert res1["extracted_count"] == 4
    assert res1["ignored_count"] == 2
    assert not (dest / "extra_ignored").exists()
    assert not (tmp_path / "escape.txt").exists()

    ver1 = verify_artifacts(dest)
    assert ver1["ok"] is True

    # Modificar un archivo y verificar que sin --force NO lo reemplaza
    (dest / "timeseries" / "model.pt").write_bytes(b"modificado")
    res2 = extract_artifacts(zip_path, dest, force=False)
    assert res2["extracted_count"] == 0
    assert res2["skipped_existing_count"] == 4
    assert verify_artifacts(dest)["ok"] is False

    # Con --force sí reemplaza y restaura el hash válido
    res3 = extract_artifacts(zip_path, dest, force=True)
    assert res3["extracted_count"] == 4
    assert verify_artifacts(dest)["ok"] is True
