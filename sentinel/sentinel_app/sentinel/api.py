"""API REST de SENTINEL (FastAPI). Documentación interactiva en /docs."""
from __future__ import annotations

import logging
from typing import List, Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from .config import ACADEMIC_DISCLAIMER, JUNIN_REFERENCE_COORDS, Settings, get_settings
from .demo_data import build_synthetic_demo_reports
from .model_loader import ModelUnavailableError
from .persistence import (
    AuthError,
    OperatorSessionOut,
    PersistenceError,
    ReportNotFoundError,
    ReportRepository,
    SupabaseReportRepository,
)
from .schemas import (
    HealthResponse,
    ModalityAnalysisResult,
    OperatorLoginIn,
    ReportOut,
    TextAnalyzeIn,
    VerificationUpdateIn,
)
from .service import SentinelService
from .validation import AUDIO_EXT, IMAGE_EXT, MAX_AUDIO_BYTES, MAX_IMAGE_BYTES, InputValidationError, check_extension, check_size

logger = logging.getLogger("sentinel.api")

API_DESCRIPTION = f"""
**SENTINEL | Centro de análisis de reportes (Junín, Perú)**

{ACADEMIC_DISCLAIMER}

* Cuatro análisis independientes (Visión EfficientNet-B0, Texto XLM-RoBERTa HumAID, Sonido Ambiental AST ESC-50 y Meteorología LSTM + NASA POWER).
* Fusión tardía explicable para **prioridad experimental de revisión** (nunca nivel oficial de riesgo ni alerta).
* Autenticación de operadores mediante **Supabase Auth** y control de acceso mediante **Row Level Security (RLS)**.
"""

TAGS = [
    {"name": "sistema", "description": "Salud y disponibilidad de modelos"},
    {"name": "analisis", "description": "Inferencia individual por modalidad"},
    {"name": "auth", "description": "Autenticación de operadores con Supabase Auth"},
    {"name": "reportes", "description": "Registro, consulta, mapa y verificación (requiere operador autenticado)"},
    {"name": "demo", "description": "Datos sintéticos claramente marcados para demostración"},
]

app = FastAPI(
    title="SENTINEL API",
    version="0.1.0",
    description=API_DESCRIPTION,
    openapi_tags=TAGS,
)

_service: Optional[SentinelService] = None
_repo: Optional[ReportRepository] = None


def get_service() -> SentinelService:
    global _service
    if _service is None:
        _service = SentinelService()
    return _service


def get_repo() -> ReportRepository:
    global _repo
    if _repo is None:
        _repo = SupabaseReportRepository()
    return _repo


def _extract_bearer(authorization: Optional[str]) -> str:
    if not authorization:
        raise AuthError("Falta cabecera Authorization: Bearer <token>.", status_code=401)
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        raise AuthError("Formato inválido en Authorization (se esperaba Bearer <token>).", status_code=401)
    return parts[1].strip()


def require_operator(
    authorization: Optional[str] = Header(None, description="Token JWT de operador (Bearer <access_token>)"),
    repo: ReportRepository = Depends(get_repo),
) -> tuple[OperatorSessionOut, str]:
    token = _extract_bearer(authorization)
    session = repo.verify_operator_token(token)
    return session, token


@app.exception_handler(InputValidationError)
async def _handle_validation(_: Request, exc: InputValidationError):
    return JSONResponse(status_code=exc.status_code, content={"error": "VALIDATION_ERROR", "detail": str(exc)})


@app.exception_handler(ModelUnavailableError)
async def _handle_model_missing(_: Request, exc: ModelUnavailableError):
    return JSONResponse(
        status_code=503,
        content={
            "error": "MODEL_UNAVAILABLE",
            "modality": exc.modality,
            "detail": str(exc),
            "how_to_fix": exc.how_to_fix,
        },
    )


@app.exception_handler(AuthError)
async def _handle_auth(_: Request, exc: AuthError):
    return JSONResponse(status_code=exc.status_code, content={"error": "AUTH_ERROR", "detail": str(exc)})


@app.exception_handler(PersistenceError)
async def _handle_persistence(_: Request, exc: PersistenceError):
    return JSONResponse(status_code=exc.status_code, content={"error": "PERSISTENCE_ERROR", "detail": str(exc)})


@app.exception_handler(ReportNotFoundError)
async def _handle_not_found(_: Request, exc: ReportNotFoundError):
    return JSONResponse(status_code=404, content={"error": "NOT_FOUND", "detail": f"Reporte '{exc.args[0]}' no encontrado."})


def _read_upload_bounded(upload: Optional[UploadFile], max_bytes: int, kind: str) -> tuple[Optional[bytes], Optional[str]]:
    if upload is None or not getattr(upload, "filename", ""):
        return None, None
    data = upload.file.read(max_bytes + 1)
    check_size(len(data), max_bytes, kind)
    return data, upload.filename


# ------------------------------------------------------------------ Salud y modelos
@app.get("/health", response_model=HealthResponse, tags=["sistema"], summary="Estado del servicio y de los 4 modelos")
def health(
    svc: SentinelService = Depends(get_service),
    repo: ReportRepository = Depends(get_repo),
):
    models_info = svc.models.availability_report()
    return HealthResponse(
        status="ok",
        service="SENTINEL",
        version="0.1.0",
        academic_disclaimer=ACADEMIC_DISCLAIMER,
        supabase_configured=repo.is_configured(),
        models_loaded_count=len(svc.models.loaded_keys()),
        models=models_info,
    )


@app.get("/api/v1/models", tags=["sistema"], summary="Disponibilidad, rutas y fichas de los 4 modelos")
def list_models(svc: SentinelService = Depends(get_service)):
    return {
        "academic_disclaimer": ACADEMIC_DISCLAIMER,
        "loaded_in_memory": svc.models.loaded_keys(),
        "manifest": svc.models.manifest_summary(),
        "models": svc.models.availability_report(),
    }


# ------------------------------------------------------------------ Análisis independientes
@app.post("/api/v1/analyze/image", response_model=ModalityAnalysisResult, tags=["analisis"], summary="Analiza una imagen (normal/flooded)")
def analyze_image(
    file: UploadFile = File(..., description="Imagen JPG, PNG, WEBP o BMP (máx. 10 MB)"),
    lat: Optional[float] = Form(None, ge=-90.0, le=90.0),
    lon: Optional[float] = Form(None, ge=-180.0, le=180.0),
    event_time: Optional[str] = Form(None, description="Fecha ISO 8601 opcional"),
    svc: SentinelService = Depends(get_service),
):
    data, name = _read_upload_bounded(file, MAX_IMAGE_BYTES, "imagen")
    assert data is not None
    check_extension(name, IMAGE_EXT, "imagen")
    return svc.analyze_image_bytes(data, filename=name, lat=lat, lon=lon, event_time=event_time)


@app.post("/api/v1/analyze/text", response_model=ModalityAnalysisResult, tags=["analisis"], summary="Analiza texto (XLM-RoBERTa HumAID + pistas léxicas ES)")
def analyze_text(body: TextAnalyzeIn, svc: SentinelService = Depends(get_service)):
    return svc.analyze_text_input(body.text, lat=body.lat, lon=body.lon, event_time=body.event_time)


@app.post("/api/v1/analyze/audio", response_model=ModalityAnalysisResult, tags=["analisis"], summary="Clasifica sonido ambiental (AST; no transcribe voz)")
def analyze_audio(
    file: UploadFile = File(..., description="Audio ambiental WAV/MP3/OGG/FLAC/M4A/WEBM (0.5 s - 120 s, máx. 25 MB)"),
    lat: Optional[float] = Form(None, ge=-90.0, le=90.0),
    lon: Optional[float] = Form(None, ge=-180.0, le=180.0),
    event_time: Optional[str] = Form(None, description="Fecha ISO 8601 opcional"),
    svc: SentinelService = Depends(get_service),
):
    data, name = _read_upload_bounded(file, MAX_AUDIO_BYTES, "audio")
    assert data is not None
    check_extension(name, AUDIO_EXT, "audio")
    return svc.analyze_audio_bytes(data, filename=name, lat=lat, lon=lon, event_time=event_time)


@app.get("/api/v1/weather", response_model=ModalityAnalysisResult, tags=["analisis"], summary="Contexto meteorológico reciente (NASA POWER + LSTM)")
def analyze_weather(
    lat: float = Query(JUNIN_REFERENCE_COORDS["lat"], ge=-90.0, le=90.0, description="Latitud (por defecto referencia Huancayo, Junín)"),
    lon: float = Query(JUNIN_REFERENCE_COORDS["lon"], ge=-180.0, le=180.0, description="Longitud (por defecto referencia Huancayo, Junín)"),
    event_time: Optional[str] = Query(None, description="Fecha ISO 8601 opcional"),
    svc: SentinelService = Depends(get_service),
):
    return svc.analyze_weather(lat, lon, event_time=event_time)


# ------------------------------------------------------------------ Auth de operador
@app.post("/api/v1/auth/login", response_model=OperatorSessionOut, tags=["auth"], summary="Inicio de sesión de operador vía Supabase Auth")
def operator_login(body: OperatorLoginIn, repo: ReportRepository = Depends(get_repo)):
    logger.info("Intento de autenticación de operador recibido")
    return repo.authenticate_operator(body.email, body.password)


@app.get("/api/v1/auth/me", response_model=OperatorSessionOut, tags=["auth"], summary="Valida sesión de operador actual")
def operator_me(auth_ctx: tuple[OperatorSessionOut, str] = Depends(require_operator)):
    session, _ = auth_ctx
    return session


# ------------------------------------------------------------------ Reportes (protegidos por Auth + RLS)
@app.post("/api/v1/reports", response_model=ReportOut, tags=["reportes"], summary="Analiza y guarda un reporte multimodal (operador autenticado)")
def create_report(
    text: Optional[str] = Form(None),
    image: Optional[UploadFile] = File(None),
    audio: Optional[UploadFile] = File(None),
    lat: Optional[float] = Form(None, ge=-90.0, le=90.0),
    lon: Optional[float] = Form(None, ge=-180.0, le=180.0),
    event_time: Optional[str] = Form(None),
    auth_ctx: tuple[OperatorSessionOut, str] = Depends(require_operator),
    svc: SentinelService = Depends(get_service),
    repo: ReportRepository = Depends(get_repo),
):
    operator, token = auth_ctx
    img_bytes, img_name = _read_upload_bounded(image, MAX_IMAGE_BYTES, "imagen")
    aud_bytes, aud_name = _read_upload_bounded(audio, MAX_AUDIO_BYTES, "audio")
    report = svc.create_and_persist_report(
        repo,
        operator,
        token,
        text=text,
        image_bytes=img_bytes,
        image_name=img_name,
        audio_bytes=aud_bytes,
        audio_name=aud_name,
        lat=lat,
        lon=lon,
        event_time=event_time,
    )
    logger.info("Reporte creado id=%s modalidades=%s", report.id, report.modalities_executed)
    return report


@app.get("/api/v1/reports", response_model=List[ReportOut], tags=["reportes"], summary="Lista reportes recientes con filtros (operador autenticado)")
def list_reports(
    status: Optional[Literal["pendiente", "confirmado", "descartado", "requiere_mas_informacion"]] = Query(None),
    date_from: Optional[str] = Query(None, description="Fecha mínima ISO 8601"),
    date_to: Optional[str] = Query(None, description="Fecha máxima ISO 8601"),
    limit: int = Query(50, ge=1, le=200),
    auth_ctx: tuple[OperatorSessionOut, str] = Depends(require_operator),
    repo: ReportRepository = Depends(get_repo),
):
    _, token = auth_ctx
    return repo.list_reports(token, status=status, date_from=date_from, date_to=date_to, limit=limit)


@app.get("/api/v1/reports/{report_id}", response_model=ReportOut, tags=["reportes"], summary="Consulta ficha trazable de un reporte")
def get_report(
    report_id: str,
    auth_ctx: tuple[OperatorSessionOut, str] = Depends(require_operator),
    repo: ReportRepository = Depends(get_repo),
):
    _, token = auth_ctx
    rep = repo.get_report(report_id, token)
    if rep is None:
        raise ReportNotFoundError(report_id)
    return rep


@app.patch("/api/v1/reports/{report_id}/verification", response_model=ReportOut, tags=["reportes"], summary="Actualiza estado de verificación humana")
def update_verification(
    report_id: str,
    body: VerificationUpdateIn,
    auth_ctx: tuple[OperatorSessionOut, str] = Depends(require_operator),
    repo: ReportRepository = Depends(get_repo),
):
    operator, token = auth_ctx
    updated = repo.update_verification(report_id, body.estado, body.nota, operator, token)
    logger.info("Verificación actualizada id=%s estado=%s", report_id, body.estado)
    return updated


@app.get("/api/v1/reports/{report_id}/audit", tags=["reportes"], summary="Bitácora de verificación de un reporte")
def get_report_audit(
    report_id: str,
    auth_ctx: tuple[OperatorSessionOut, str] = Depends(require_operator),
    repo: ReportRepository = Depends(get_repo),
):
    _, token = auth_ctx
    if repo.get_report(report_id, token) is None:
        raise ReportNotFoundError(report_id)
    return repo.get_audit_log(report_id, token)


@app.get("/api/v1/map/reports", response_model=List[ReportOut], tags=["reportes"], summary="Reportes con coordenadas válidas para mapa")
def map_reports(
    status: Optional[Literal["pendiente", "confirmado", "descartado", "requiere_mas_informacion"]] = Query(None),
    date_from: Optional[str] = Query(None),
    date_to: Optional[str] = Query(None),
    auth_ctx: tuple[OperatorSessionOut, str] = Depends(require_operator),
    repo: ReportRepository = Depends(get_repo),
):
    _, token = auth_ctx
    return repo.list_map_reports(token, status=status, date_from=date_from, date_to=date_to)


@app.get("/api/v1/demo/synthetic", response_model=List[ReportOut], tags=["demo"], summary="Escenarios sintéticos ilustrativos (no son inferencias reales)")
def synthetic_demo():
    return build_synthetic_demo_reports()
