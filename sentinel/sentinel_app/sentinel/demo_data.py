"""Escenarios de demostración CLARAMENTE SINTÉTICOS para mostrar la UI.

Nunca deben confundirse con inferencias reales ni guardarse como reportes reales
de personas. Todos llevan `is_synthetic_demo=True`.
"""
from __future__ import annotations

from .config import ACADEMIC_DISCLAIMER
from .fusion import fuse_modalities
from .schemas import LocationPoint, ModalityAnalysisResult, ModelDescriptor, ReportOut


def build_synthetic_demo_reports() -> list[ReportOut]:
    """Construye dos fichas sintéticas ilustrativas (con y sin coordenadas)."""
    loc_huancayo = LocationPoint(lat=-12.0651, lon=-75.2049)

    v1 = ModalityAnalysisResult(
        analysis_id="DEMO-VIS-01",
        modality="image",
        task="binary_flood_classification",
        status="executed",
        prediction={
            "label": "flooded",
            "label_es": "Inundación visible",
            "probabilities": {"normal": 0.08, "flooded": 0.92},
            "uncertainty_entropy": 0.402,
            "calibrated": True,
            "calibration_temperature": 0.9927,
        },
        confidence=0.92,
        event_time="2026-12-15T14:00:00",
        location=loc_huancayo,
        model=ModelDescriptor(name="sentinel-vision-flood (DEMO SINTÉTICA)", version="0.1.0", architecture="efficientnet_b0"),
        evidence_ref="demo:synthetic_image_01",
        warnings=["Ejemplo sintético ilustrativo (no corresponde a una fotografía real)."],
    )
    t1 = ModalityAnalysisResult(
        analysis_id="DEMO-TXT-01",
        modality="text",
        task="humanitarian_text_classification",
        status="executed",
        prediction={
            "label": "infrastructure_and_utility_damage",
            "label_es": "Daño a infraestructura y servicios",
            "top_3": [
                {"label": "infrastructure_and_utility_damage", "label_es": "Daño a infraestructura y servicios", "probability": 0.64},
                {"label": "requests_or_urgent_needs", "label_es": "Solicitudes o necesidades urgentes", "probability": 0.21},
                {"label": "caution_and_advice", "label_es": "Precaución y recomendaciones", "probability": 0.08},
            ],
            "spanish_lexical_cues": {"inundacion": ["desborde"], "evacuacion_o_dano_infra": ["viviendas afectadas"]},
            "spanish_lexical_note": "Reglas léxicas de apoyo sobre texto sintético.",
        },
        confidence=0.64,
        event_time="2026-12-15T14:00:00",
        location=loc_huancayo,
        model=ModelDescriptor(name="disasterai-texto_hf (DEMO SINTÉTICA)", version="1", architecture="XLMRobertaForSequenceClassification"),
        evidence_ref="demo:synthetic_text_01",
        warnings=["Ejemplo sintético. Modelo entrenado en HumAID inglés; sin validación en español."],
    )
    a1 = ModalityAnalysisResult(
        analysis_id="DEMO-AUD-01",
        modality="audio_ambient",
        task="ambient_sound_classification",
        status="executed",
        prediction={
            "label": "lluvia",
            "label_es": "Lluvia ambiental",
            "probabilities": {"lluvia": 0.78, "tormenta": 0.14, "viento": 0.05, "otro": 0.02, "fuego": 0.01},
        },
        confidence=0.78,
        event_time="2026-12-15T14:00:00",
        location=loc_huancayo,
        model=ModelDescriptor(name="disasterai-audio_ambiental (DEMO SINTÉTICA)", version="1", architecture="ASTForAudioClassification"),
        evidence_ref="demo:synthetic_audio_01",
        warnings=["Ejemplo sintético. Clasifica sonido ambiental, no voz."],
    )
    w1 = ModalityAnalysisResult(
        analysis_id="DEMO-MET-01",
        modality="weather_timeseries",
        task="precipitation_context_forecast",
        status="executed",
        prediction={
            "disponible": True,
            "ultimo_dato": "2026-12-12",
            "precip_3d_mm": 18.4,
            "precip_7d_mm": 34.2,
            "lluvia_reciente_nivel": "alta",
            "modelo_pred_3d_mm": 9.8,
            "umbral_riesgo_mm": 8.87,
            "supera_umbral_modelo": True,
        },
        confidence=None,
        event_time="2026-12-15T14:00:00",
        location=loc_huancayo,
        model=ModelDescriptor(name="disasterai-serie_temporal (DEMO SINTÉTICA)", version="1", architecture="LSTM"),
        evidence_ref="demo:synthetic_nasa_power",
        warnings=["Datos sintéticos ilustrativos de contexto meteorológico (nunca prueba de incidente)."],
    )
    f1 = fuse_modalities(vision=v1, text=t1, audio=a1, weather=w1)

    r1 = ReportOut(
        id="DEMO-SINTETICO-001",
        created_at="2026-12-15T14:05:00+00:00",
        event_time="2026-12-15T14:00:00",
        location=loc_huancayo,
        input_summary={"demo_sintetica": True, "nota": "Escenario sintético de demostración UI"},
        modalities_executed=f1.modalities_executed,
        modalities_skipped=f1.modalities_skipped,
        modality_results=[v1, t1, a1, w1],
        fusion_summary=f1,
        weather_context=w1,
        experimental_priority=f1.experimental_priority,
        verification_status="pendiente",
        academic_disclaimer=ACADEMIC_DISCLAIMER,
        is_synthetic_demo=True,
    )

    # Segundo caso sintético: solo texto, sin coordenadas (demuestra location=None)
    t2 = ModalityAnalysisResult(
        analysis_id="DEMO-TXT-02",
        modality="text",
        task="humanitarian_text_classification",
        status="executed",
        prediction={
            "label": "caution_and_advice",
            "label_es": "Precaución y recomendaciones",
            "top_3": [{"label": "caution_and_advice", "label_es": "Precaución y recomendaciones", "probability": 0.58}],
            "spanish_lexical_cues": {"posible_no_incidente": ["simulacro"]},
            "spanish_lexical_note": "Reglas léxicas detectan marcador de simulacro.",
        },
        confidence=0.58,
        event_time="2026-12-15T11:00:00",
        location=None,
        model=ModelDescriptor(name="disasterai-texto_hf (DEMO SINTÉTICA)", version="1"),
        evidence_ref="demo:synthetic_text_02",
        warnings=["Ejemplo sintético sin coordenadas."],
    )
    f2 = fuse_modalities(text=t2)
    r2 = ReportOut(
        id="DEMO-SINTETICO-002",
        created_at="2026-12-15T11:02:00+00:00",
        event_time="2026-12-15T11:00:00",
        location=None,
        input_summary={"demo_sintetica": True, "has_coordinates": False},
        modalities_executed=f2.modalities_executed,
        modalities_skipped=f2.modalities_skipped,
        modality_results=[t2],
        fusion_summary=f2,
        weather_context=None,
        experimental_priority=f2.experimental_priority,
        verification_status="pendiente",
        academic_disclaimer=ACADEMIC_DISCLAIMER,
        is_synthetic_demo=True,
    )
    return [r1, r2]
