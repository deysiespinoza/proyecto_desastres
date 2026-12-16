"""Configuración centralizada de rutas, constantes de modelos y metadatos académicos."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

APP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = APP_DIR.parent

# Carga .env sin sobrescribir variables ya presentes y sin imprimir ni exponer secretos.
for candidate_env in (REPO_ROOT / ".env", APP_DIR / ".env"):
    if candidate_env.exists():
        load_dotenv(candidate_env, override=False)

ACADEMIC_DISCLAIMER = (
    "Prototipo académico. No sustituye a las autoridades ni emite alertas oficiales. "
    "Toda salida de IA requiere verificación humana."
)

JUNIN_REFERENCE_COORDS = {"lat": -12.0651, "lon": -75.2049, "label": "Huancayo / Valle del Mantaro (referencia NASA POWER)"}

VERIFICATION_STATUSES = (
    "pendiente",
    "confirmado",
    "descartado",
    "requiere_mas_informacion",
)

# Etiquetas HumAID en text_hf/config.json con descripción fiel en español (sin inventar riesgo oficial).
HUMAID_LABELS_ES = {
    "caution_and_advice": "Precaución y recomendaciones",
    "displaced_people_and_evacuations": "Personas desplazadas y evacuaciones",
    "infrastructure_and_utility_damage": "Daño a infraestructura y servicios",
    "injured_or_dead_people": "Personas heridas o fallecidas",
    "missing_or_found_people": "Personas desaparecidas o encontradas",
    "not_humanitarian": "No humanitario / sin señal humanitaria",
    "other_relevant_information": "Otra información relevante",
    "requests_or_urgent_needs": "Solicitudes o necesidades urgentes",
    "rescue_volunteering_or_donation_effort": "Rescate, voluntariado o donaciones",
    "sympathy_and_support": "Mensajes de solidaridad o apoyo",
}

AUDIO_LABELS_ES = {
    "fuego": "Fuego / combustión",
    "lluvia": "Lluvia ambiental",
    "otro": "Otro sonido ambiental",
    "tormenta": "Tormenta / truenos",
    "viento": "Viento fuerte",
}

# Métricas reportadas por las fichas técnicas existentes (con dataset y split explícitos).
MODEL_BENCHMARK_NOTES = {
    "vision": {
        "model_name": "sentinel-vision-flood",
        "version": "0.1.0",
        "selected_variant": "02_EfficientNetB0_FineTuned",
        "dataset": "Flood10K (DOI: 10.17632/4sgcd7zdsp.1)",
        "split": "test held-out (n=1,049; train=8,251; val=1,027)",
        "metrics": {"accuracy": 0.9704, "f1_macro": 0.9704, "f1_flooded": 0.9702, "roc_auc": 0.9901, "ece_after": 0.0243},
        "license_note": "Imágenes de redes sociales/Google (solo prototipo académico; licencia comercial no validada).",
        "limitation": "Entrenado en Flood10K global; no garantiza rendimiento en Junín ni clasifica niveles de daño.",
    },
    "text": {
        "model_name": "disasterai-texto_hf",
        "version": "1",
        "architecture": "XLMRobertaForSequenceClassification",
        "dataset": "QCRI/HumAID-event-type (tweets en inglés, 2016-2019; n=18,000)",
        "split": "test (f1_macro=0.7040, accuracy=0.7373) / val (f1_macro=0.7344)",
        "license_note": "CC BY-NC(-SA) 4.0 — uso estrictamente NO comercial.",
        "limitation": "Entrenado en inglés; entrada en español no cuenta con validación territorial ni lingüística.",
    },
    "audio_ambient": {
        "model_name": "disasterai-audio_ambiental",
        "version": "1",
        "architecture": "ASTForAudioClassification",
        "dataset": "ESC-50 (clips ambientales de 5 s; n=240)",
        "split": "test fold 5 (accuracy=0.8913, f1_macro=0.9000; conjunto pequeño)",
        "license_note": "CC BY-NC (ESC-50 / Freesound) — uso estrictamente NO comercial.",
        "limitation": "Clasifica sonido ambiental únicamente; NO transcribe voz ni llamadas de emergencia.",
    },
    "weather_timeseries": {
        "model_name": "disasterai-serie_temporal",
        "version": "1",
        "architecture": "LSTM (RNNReg)",
        "dataset": "NASA POWER MERRA-2/GEOS-IT (2015-2025, lat -12.0651, lon -75.2049)",
        "split": "test cronológico (LSTM MAE=3.492 ± 0.108, RMSE=7.648 ± 0.112, risk_PR_AUC=0.519 ± 0.053)",
        "license_note": "Datos abiertos NASA POWER.",
        "limitation": "Rejilla ~0.5°x0.625° (~50 km, no es estación local); latencia de días; requiere conexión; contexto aparte, nunca prueba de incidente.",
    },
}


@dataclass(frozen=True)
class Settings:
    models_dir: Path
    models_zip: Path
    vision_model_path: Path
    vision_card_path: Path
    verify_manifest: bool
    device: str
    power_timeout_s: float
    supabase_url: str
    supabase_publishable_key: str


def _resolve_path(env_var: str, default_path: Path) -> Path:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return default_path
    p = Path(raw)
    if not p.is_absolute():
        # Relativo a APP_DIR primero si existe, si no relativo a REPO_ROOT
        cand_app = (APP_DIR / p).resolve()
        cand_repo = (REPO_ROOT / p).resolve()
        return cand_app if cand_app.exists() else cand_repo
    return p


def get_settings() -> Settings:
    models_dir = _resolve_path("SENTINEL_MODELS_DIR", REPO_ROOT / "disaster_ai_models")
    models_zip = _resolve_path("SENTINEL_MODELS_ZIP", REPO_ROOT / "disaster_ai_models.zip")
    vision_model_path = _resolve_path(
        "SENTINEL_VISION_MODEL", REPO_ROOT / "flood_detector" / "sentinel_vision_flood_best.pt"
    )
    vision_card_path = _resolve_path(
        "SENTINEL_VISION_CARD", REPO_ROOT / "flood_detector" / "model_card_vision.json"
    )
    verify_manifest = os.environ.get("SENTINEL_VERIFY_MANIFEST", "1").strip() != "0"
    device = os.environ.get("SENTINEL_DEVICE", "cpu").strip() or "cpu"
    power_timeout_s = float(os.environ.get("SENTINEL_POWER_TIMEOUT_S", "30"))
    supabase_url = (
        os.environ.get("NEXT_PUBLIC_SUPABASE_URL") or os.environ.get("SUPABASE_URL") or ""
    ).strip().rstrip("/")
    supabase_publishable_key = (
        os.environ.get("NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY")
        or os.environ.get("SUPABASE_PUBLISHABLE_KEY")
        or ""
    ).strip()
    return Settings(
        models_dir=models_dir,
        models_zip=models_zip,
        vision_model_path=vision_model_path,
        vision_card_path=vision_card_path,
        verify_manifest=verify_manifest,
        device=device,
        power_timeout_s=power_timeout_s,
        supabase_url=supabase_url,
        supabase_publishable_key=supabase_publishable_key,
    )
