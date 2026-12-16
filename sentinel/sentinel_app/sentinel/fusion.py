"""Fusión tardía explícita, simple y explicable para SENTINEL.

Principios:
  1. La salida representa PRIORIDAD EXPERIMENTAL DE REVISIÓN (no es probabilidad de
     desastre, nivel oficial de riesgo INDECI ni recomendación de evacuación).
  2. No se comparan ni suman confianzas entre modelos heterogéneos.
  3. El contexto meteorológico (NASA POWER + LSTM) se muestra aparte como
     plausibilidad contextual, nunca como prueba del reporte.
  4. Si faltan modalidades, el resumen se calcula únicamente con la evidencia presente.
"""
from __future__ import annotations

from typing import Dict, List, Optional

from .schemas import FusionSummary, ModalityAnalysisResult

_PRIORITY_LABELS = {
    "alta": "Alta (revisión prioritaria experimental)",
    "media": "Media (revisión en cola normal)",
    "baja": "Baja (seguimiento)",
    "informativa": "Informativa (sin evidencia suficiente de incidente)",
}

_PRIORITY_DISCLAIMER = (
    "Prioridad experimental de revisión generada por reglas explícitas del prototipo. "
    "NO representa probabilidad de desastre, nivel oficial de riesgo ni recomendación de evacuación."
)

_COMPARABILITY_WARNING = (
    "Las confianzas provienen de modelos y datasets distintos (Flood10K, HumAID inglés, ESC-50); "
    "no son comparables entre sí ni equivalen a certeza operativa."
)

_HUMANITARIAN_INCIDENT_LABELS = {
    "injured_or_dead_people",
    "missing_or_found_people",
    "displaced_people_and_evacuations",
    "requests_or_urgent_needs",
    "infrastructure_and_utility_damage",
}

_NON_INCIDENT_TEXT_LABELS = {
    "not_humanitarian",
    "sympathy_and_support",
}


def _evaluate_weather_plausibility(
    weather: Optional[ModalityAnalysisResult],
    has_flood_signal: bool,
) -> Optional[str]:
    if weather is None or weather.status == "not_provided":
        return None
    if weather.status != "executed" or not weather.prediction:
        msg = weather.error.message if weather.error else "no disponible"
        return f"Contexto meteorológico no disponible ({msg}); no se asumió lluvia ni se usó como prueba."
    pred = weather.prediction
    nivel = pred.get("lluvia_reciente_nivel", "desconocido")
    p3 = pred.get("precip_3d_mm")
    p7 = pred.get("precip_7d_mm")
    m3 = pred.get("modelo_pred_3d_mm")
    thr = pred.get("umbral_riesgo_mm")
    supera = pred.get("supera_umbral_modelo")
    ult = pred.get("ultimo_dato")

    compat = (
        "plausibilidad contextual favorable para lluvias/anegamiento"
        if nivel in ("alta", "muy_alta") or supera
        else "lluvia reciente baja o normal según rejilla NASA POWER"
    )
    if has_flood_signal and nivel == "baja" and not supera:
        compat += " (no contradice por sí solo un reporte local debido a la escala ~50 km y latencia de NASA POWER)"
    return (
        f"Contexto aparte (hasta {ult}): nivel={nivel}, precipitación 3d={p3} mm / 7d={p7} mm, "
        f"estimación LSTM 3d={m3} mm (umbral ref.={thr} mm) -> {compat}. Nunca constituye prueba del reporte."
    )


def fuse_modalities(
    *,
    vision: Optional[ModalityAnalysisResult] = None,
    text: Optional[ModalityAnalysisResult] = None,
    audio: Optional[ModalityAnalysisResult] = None,
    weather: Optional[ModalityAnalysisResult] = None,
) -> FusionSummary:
    """Combina resultados disponibles mediante reglas transparentes sin pesos pseudocientíficos."""
    report_mods = {
        "image": vision,
        "text": text,
        "audio_ambient": audio,
    }
    executed: List[str] = []
    skipped: List[str] = []

    for mod_name, res in [*report_mods.items(), ("weather_timeseries", weather)]:
        if res is not None and res.status == "executed":
            executed.append(mod_name)
        else:
            skipped.append(mod_name)

    triggered_rules: List[Dict[str, str]] = []
    concordances: List[str] = []
    conflicts: List[str] = []

    def add_rule(rule_id: str, description: str) -> None:
        triggered_rules.append({"rule": rule_id, "description": description})

    # Señales discretas por modalidad ejecutada
    vision_flooded = bool(
        vision and vision.status == "executed" and vision.prediction and vision.prediction.get("label") == "flooded"
    )
    vision_normal = bool(
        vision and vision.status == "executed" and vision.prediction and vision.prediction.get("label") == "normal"
    )

    text_label = (text.prediction or {}).get("label") if (text and text.status == "executed") else None
    text_cues = (text.prediction or {}).get("spanish_lexical_cues", {}) if (text and text.status == "executed") else {}
    has_non_incident_cue = "posible_no_incidente" in text_cues
    has_active_es_cue = any(
        k in text_cues
        for k in ("inundacion", "lluvia_intensa", "derrumbe", "mencion_personas_afectadas", "solicitud_ayuda", "evacuacion_o_dano_infra")
    )
    has_person_or_help_cue = any(
        k in text_cues for k in ("mencion_personas_afectadas", "solicitud_ayuda")
    ) or text_label in {"injured_or_dead_people", "missing_or_found_people", "displaced_people_and_evacuations", "requests_or_urgent_needs"}

    text_incident_signal = bool(
        text
        and text.status == "executed"
        and not (has_non_incident_cue and not has_person_or_help_cue)
        and (text_label in _HUMANITARIAN_INCIDENT_LABELS or has_active_es_cue)
    )
    text_non_incident = bool(
        text
        and text.status == "executed"
        and (
            (has_non_incident_cue and not has_person_or_help_cue)
            or (text_label in _NON_INCIDENT_TEXT_LABELS and not has_active_es_cue)
        )
    )

    audio_label = (audio.prediction or {}).get("label") if (audio and audio.status == "executed") else None
    audio_rain_storm = bool(audio and audio.status == "executed" and audio_label in {"lluvia", "tormenta"})

    # Reglas explícitas
    if vision_flooded:
        add_rule("R1_VISION_FLOODED", "La imagen fue clasificada como 'flooded' por el modelo EfficientNet-B0.")
    elif vision_normal:
        add_rule("R1B_VISION_NORMAL", "La imagen fue clasificada como 'normal' (sin inundación visible).")

    if text_incident_signal:
        add_rule(
            "R2_TEXT_INCIDENT_CUE",
            f"El texto presenta señal humanitaria/léxica compatible con incidente (etiqueta HumAID='{text_label}').",
        )
    elif text_non_incident:
        add_rule(
            "R2B_TEXT_NON_INCIDENT",
            f"El texto sugiere contenido no incidente/solidaridad/simulacro (etiqueta='{text_label}').",
        )

    if audio_rain_storm:
        add_rule(
            "R3_AUDIO_RAIN_STORM",
            f"El sonido ambiental fue clasificado como '{audio_label}' (contexto acústico auxiliar).",
        )

    # Concordancias y conflictos
    if vision_flooded and (text_incident_signal or audio_rain_storm):
        parts = ["imagen=flooded"]
        if text_incident_signal:
            parts.append("texto con señal de incidente")
        if audio_rain_storm:
            parts.append(f"audio={audio_label}")
        msg = "Concordancia entre modalidades: " + " + ".join(parts) + "."
        concordances.append(msg)
        add_rule("C1_MULTIMODAL_CONCORDANCE", msg)

    if vision_normal and text_incident_signal:
        msg = "Conflicto: la imagen indica 'normal' pero el texto describe una posible afectación o inundación."
        conflicts.append(msg)
        add_rule("K1_CONFLICT_VISION_TEXT", msg)

    if vision_flooded and text_non_incident:
        msg = "Conflicto: la imagen indica 'flooded' pero el texto sugiere contenido no humanitario o simulacro."
        conflicts.append(msg)
        add_rule("K2_CONFLICT_FLOODED_NONINCIDENT", msg)

    # Cálculo discreto de prioridad experimental
    report_exec_count = sum(1 for r in report_mods.values() if r is not None and r.status == "executed")

    if report_exec_count == 0:
        priority = "informativa"
        add_rule("T0_NO_REPORT_MODALITY", "No se ejecutó ninguna modalidad de reporte (imagen/texto/audio); contexto meteorológico solo no genera prioridad.")
    elif text_non_incident and not vision_flooded:
        priority = "baja"
        add_rule("T1_NON_INCIDENT_CAP", "Señal de simulacro/no-incidente sin evidencia visual de inundación.")
    elif conflicts:
        priority = "media"
        add_rule("T2_CONFLICT_REVIEW", "Ante conflicto entre modalidades se asigna revisión 'media' para inspección humana.")
    elif vision_flooded and (text_incident_signal or audio_rain_storm):
        priority = "alta"
    elif report_exec_count == 1 and audio_rain_storm and not vision_flooded and not text_incident_signal:
        priority = "baja"
        add_rule("T3_AUDIO_ONLY_CAP", "El sonido ambiental por sí solo no confirma un evento; prioridad experimental 'baja'.")
    elif vision_flooded or text_incident_signal:
        priority = "media"
        add_rule("T4_SINGLE_MODALITY_CAP", "Evidencia de una sola modalidad sin corroboración independiente; prioridad experimental 'media'.")
    else:
        priority = "baja"

    has_flood_signal = vision_flooded or text_incident_signal or audio_rain_storm
    weather_note = _evaluate_weather_plausibility(weather, has_flood_signal)

    summary_parts = [
        f"Prioridad experimental de revisión: {_PRIORITY_LABELS[priority]}.",
        f"Modalidades ejecutadas: {', '.join(executed) if executed else 'ninguna'}.",
    ]
    if skipped:
        summary_parts.append(f"Modalidades no ejecutadas/omitidas: {', '.join(skipped)}.")
    if concordances:
        summary_parts.extend(concordances)
    if conflicts:
        summary_parts.extend(conflicts)

    return FusionSummary(
        experimental_priority=priority,
        experimental_priority_label=_PRIORITY_LABELS[priority],
        priority_disclaimer=_PRIORITY_DISCLAIMER,
        modalities_executed=executed,
        modalities_skipped=skipped,
        concordances=concordances,
        conflicts=conflicts,
        triggered_rules=triggered_rules,
        confidence_comparability_warning=_COMPARABILITY_WARNING,
        summary_text=" ".join(summary_parts),
        weather_context_note=weather_note,
    )
