"""Preparación reproducible de artefactos desde disaster_ai_models.zip.

Extrae únicamente:
  - text_hf/
  - audio_ambient/
  - timeseries/
  - manifest.json
  - config.json (si existe)

No sobrescribe archivos existentes sin autorización explícita (--force) y valida
los hashes SHA-256 declarados en manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

ALLOWED_ROOT_DIRS = {"text_hf", "audio_ambient", "timeseries"}
ALLOWED_ROOT_FILES = {"manifest.json", "config.json"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_path(path: Path) -> str:
    """Hash determinista de archivo o carpeta compatible con disaster_core.utils.sha256_path."""
    if path.is_file():
        return sha256_file(path)
    h = hashlib.sha256()
    for f in sorted((x for x in path.rglob("*") if x.is_file()), key=lambda x: x.relative_to(path).as_posix()):
        h.update(f.relative_to(path).as_posix().encode())
        h.update(sha256_file(f).encode())
    return h.hexdigest()


def is_allowed_member(filename: str) -> bool:
    norm = filename.replace("\\", "/").lstrip("/")
    p = PurePosixPath(norm)
    parts = p.parts
    if not parts or p.is_absolute() or ".." in parts or re.match(r"^[A-Za-z]:", parts[0]):
        return False
    if "__MACOSX" in parts:
        return False
    if len(parts) == 1:
        return parts[0] in ALLOWED_ROOT_FILES
    return parts[0] in ALLOWED_ROOT_DIRS


def extract_artifacts(zip_path: Path, dest_dir: Path, force: bool = False) -> dict:
    if not zip_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo ZIP en: {zip_path}")

    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)

    extracted: list[str] = []
    skipped_existing: list[str] = []
    ignored: list[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel_norm = info.filename.replace("\\", "/")
            if not is_allowed_member(rel_norm):
                ignored.append(rel_norm)
                continue
            parts = PurePosixPath(rel_norm.lstrip("/")).parts
            target = dest_resolved.joinpath(*parts).resolve()
            if dest_resolved not in target.parents:
                ignored.append(rel_norm)
                continue
            if target.exists() and not force:
                skipped_existing.append(rel_norm)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            extracted.append(rel_norm)

    return {
        "zip_path": str(zip_path),
        "dest_dir": str(dest_resolved),
        "extracted_count": len(extracted),
        "skipped_existing_count": len(skipped_existing),
        "ignored_count": len(ignored),
        "extracted": extracted,
        "skipped_existing": skipped_existing,
    }


def verify_artifacts(dest_dir: Path) -> dict:
    manifest_path = dest_dir / "manifest.json"
    if not manifest_path.exists():
        return {"ok": False, "error": f"Falta manifest.json en {dest_dir}", "components": {}}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    components = manifest.get("componentes", {})
    results: dict[str, dict] = {}
    all_ok = True

    for name, info in components.items():
        rel = info.get("ruta", "")
        target = dest_dir / rel
        expected = info.get("sha256")
        if not target.exists():
            results[name] = {
                "ok": False,
                "ruta": rel,
                "reason": "artefacto ausente",
                "sha256_expected": expected,
            }
            all_ok = False
            continue
        actual = sha256_path(target)
        matched = (actual == expected) if expected else True
        if not matched:
            all_ok = False
        results[name] = {
            "ok": matched,
            "ruta": rel,
            "sha256_expected": expected,
            "sha256_actual": actual,
        }

    return {
        "ok": all_ok,
        "manifest_version": manifest.get("version"),
        "components": results,
    }


def main(argv: list[str] | None = None) -> int:
    app_root = Path(__file__).resolve().parents[1]
    repo_root = app_root.parent
    default_zip = Path(os.environ.get("SENTINEL_MODELS_ZIP", repo_root / "disaster_ai_models.zip"))
    default_dest = Path(os.environ.get("SENTINEL_MODELS_DIR", repo_root / "disaster_ai_models"))

    parser = argparse.ArgumentParser(
        description="Extrae y verifica los artefactos locales de SENTINEL desde disaster_ai_models.zip."
    )
    parser.add_argument("--zip", type=Path, default=default_zip, help="Ruta al ZIP disaster_ai_models.zip")
    parser.add_argument("--dest", type=Path, default=default_dest, help="Carpeta destino de extracción")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Autoriza sobrescribir archivos existentes en destino (por defecto NO reemplaza).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Solo valida hashes SHA-256 contra manifest.json sin extraer del ZIP.",
    )
    args = parser.parse_args(argv)

    summary: dict = {}
    if not args.verify_only:
        summary["extraction"] = extract_artifacts(args.zip, args.dest, force=args.force)

    summary["verification"] = verify_artifacts(args.dest)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["verification"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
