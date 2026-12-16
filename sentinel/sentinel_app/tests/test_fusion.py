"""Pruebas de la fusión tardía explícita y explicable."""
from __future__ import annotations

from sentinel.fusion import fuse_modalities
from sentinel.schemas import ModalityAnalysisResult, ModelDescriptor


def _res(mod: str, label: str, cues=None, status="executed", pred_extra=None):
    pred = {"label": label}
    if cues is not None:
        pred["spanish_lexical_cues"] = cues
    if pred_extra:
        pred.update(pred_extra)
    return ModalityAnalysisResult(
        analysis_id=f"AN-{mod}",
        modality=mod,  # type: ignore[arg-type]
        task="test",
        status=status,  # type: ignore[arg-type]
        prediction=pred if status == "executed" else None,
        confidence=0.8 if (status == "executed" and mod != "weather_timeseries") else None,
        model=ModelDescriptor(name="stub", version="1"),
        evidence_ref="stub",
    )


def test_fusion_weather_only_never_creates_incident_priority():
    w = _res("weather_timeseries", "n/a", pred_extra={"lluvia_reciente_nivel": "muy_alta", "ultimo_dato": "2026-12-12"})
    f = fuse_modalities(weather=w)
    assert f.experimental_priority == "informativa"
    assert "image" in f.modalities_skipped and "text" in f.modalities_skipped
    assert f.weather_context_note is not None


def test_fusion_multimodal_concordance_gives_alta():
    v = _res("image", "flooded")
    t = _res("text", "infrastructure_and_utility_damage", cues={"inundacion": ["desborde"]})
    a = _res("audio_ambient", "lluvia")
    f = fuse_modalities(vision=v, text=t, audio=a)
    assert f.experimental_priority == "alta"
    assert any("Concordancia" in c for c in f.concordances)
    assert "NO representa probabilidad" in f.priority_disclaimer


def test_fusion_conflict_vision_normal_vs_flood_text():
    v = _res("image", "normal")
    t = _res("text", "requests_or_urgent_needs", cues={"inundacion": ["inundacion"]})
    f = fuse_modalities(vision=v, text=t)
    assert f.experimental_priority == "media"
    assert any("Conflicto" in c for c in f.conflicts)


def test_fusion_single_modality_never_alta():
    v = _res("image", "flooded")
    f = fuse_modalities(vision=v)
    assert f.experimental_priority == "media"
    assert {"text", "audio_ambient", "weather_timeseries"} <= set(f.modalities_skipped)


def test_fusion_audio_only_capped_at_baja():
    a = _res("audio_ambient", "tormenta")
    f = fuse_modalities(audio=a)
    assert f.experimental_priority == "baja"
