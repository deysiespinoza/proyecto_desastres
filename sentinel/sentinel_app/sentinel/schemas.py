"""Esquemas Pydantic y contrato normalizado de análisis y reportes para SENTINEL."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

VerificationStatus = Literal[
    "pendiente",
    "confirmado",
    "descartado",
    "requiere_mas_informacion",
]

ModalityName = Literal[
    "image",
    "text",
    "audio_ambient",
    "weather_timeseries",
]

AnalysisStatus = Literal[
    "executed",
    "not_provided",
    "unavailable",
    "error",
]


class LocationPoint(BaseModel):
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)


class ModelDescriptor(BaseModel):
    name: str
    version: str
    architecture: Optional[str] = None
    variant: Optional[str] = None
    dataset: Optional[str] = None
    dataset_split: Optional[str] = None


class AnalysisErrorInfo(BaseModel):
    code: str
    message: str


class ModalityAnalysisResult(BaseModel):
    """Contrato normalizado de resultado por modalidad."""
    analysis_id: str
    modality: ModalityName
    task: str
    status: AnalysisStatus
    prediction: Optional[Dict[str, Any]] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    event_time: Optional[str] = None
    location: Optional[LocationPoint] = None
    model: ModelDescriptor
    evidence_ref: str
    verification_status: VerificationStatus = "pendiente"
    warnings: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    error: Optional[AnalysisErrorInfo] = None


class FusionSummary(BaseModel):
    experimental_priority: Literal["alta", "media", "baja", "informativa"]
    experimental_priority_label: str
    priority_disclaimer: str
    modalities_executed: List[str]
    modalities_skipped: List[str]
    concordances: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)
    triggered_rules: List[Dict[str, str]] = Field(default_factory=list)
    confidence_comparability_warning: str
    summary_text: str
    weather_context_note: Optional[str] = None


class ReportOut(BaseModel):
    id: str
    created_at: str
    event_time: Optional[str] = None
    location: Optional[LocationPoint] = None
    input_summary: Dict[str, Any]
    modalities_executed: List[str]
    modalities_skipped: List[str]
    modality_results: List[ModalityAnalysisResult]
    fusion_summary: FusionSummary
    weather_context: Optional[ModalityAnalysisResult] = None
    experimental_priority: str
    verification_status: VerificationStatus = "pendiente"
    verified_by_name: Optional[str] = None
    verified_at: Optional[str] = None
    operator_note: Optional[str] = None
    model_manifest: Dict[str, Any] = Field(default_factory=dict)
    academic_disclaimer: str
    is_synthetic_demo: bool = False


class VerificationUpdateIn(BaseModel):
    estado: Literal["confirmado", "descartado", "requiere_mas_informacion"]
    nota: Optional[str] = Field(None, max_length=500)


class TextAnalyzeIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000)
    event_time: Optional[str] = None
    lat: Optional[float] = Field(None, ge=-90.0, le=90.0)
    lon: Optional[float] = Field(None, ge=-180.0, le=180.0)


class OperatorLoginIn(BaseModel):
    email: str = Field(..., min_length=3, max_length=200)
    password: str = Field(..., min_length=6, max_length=200)


class OperatorSessionOut(BaseModel):
    authenticated: bool
    is_operator: bool
    user_id: Optional[str] = None
    email: Optional[str] = None
    display_name: Optional[str] = None
    access_token: Optional[str] = None
    message: str


class ModelAvailabilityItem(BaseModel):
    modality: str
    display_name: str
    available: bool
    loaded_in_memory: bool
    artifact_path: str
    model_name: str
    version: str
    status_detail: str
    dataset_note: str
    license_note: str
    limitation: str


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    academic_disclaimer: str
    supabase_configured: bool
    models_loaded_count: int
    models: List[ModelAvailabilityItem]
