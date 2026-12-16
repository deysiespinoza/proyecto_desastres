"""Inferencia de texto: XLM-RoBERTa local (HumAID) + reglas léxicas transparentes en español.

Carga exclusivamente archivos locales desde text_hf/ (local_files_only=True).
Indica explícitamente que el entrenamiento fue en inglés (HumAID) y que una entrada
en español no tiene validación territorial ni lingüística.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
import uuid
from typing import Dict, List, Optional

from .config import HUMAID_LABELS_ES, MODEL_BENCHMARK_NOTES
from .model_loader import ModelManager, ModelUnavailableError, _LoadedEntry
from .schemas import LocationPoint, ModalityAnalysisResult, ModelDescriptor

# Reglas léxicas transparentes en español (reutilizadas de disaster_core/nlp_rules.py).
# Se reportan como pistas léxicas auxiliares, separadas de la salida del modelo XLM-RoBERTa.
_TIPO_LEX_ES = {
    "inundacion": [
        r"\binunda\w*",
        r"\bdesbord\w*",
        r"\bcrecida\b",
        r"\banegad\w*|\baniego\w*",
        r"\bagua\b.{0,40}\b(entra|entro|entrando|llega|llego|llegando|sube|subiendo|invade|invadiendo)\b",
        r"\b(rio|quebrada|canal|laguna)\b.{0,30}\b(sube|subiendo|crece|creciendo|rebals\w*)",
    ],
    "lluvia_intensa": [
        r"\bllu(eve|via|vias)\b.{0,30}\b(fuerte|intensa|torrencial|incesante)",
        r"\b(fuerte|intensa|torrencial)\w*\b.{0,15}\bllu\w*",
        r"\baguacero\w*",
        r"\btormenta\w*",
        r"\bgranizad\w*|\bgranizo\b",
    ],
    "derrumbe": [
        r"\bderrumb\w*",
        r"\bhuaico\w*|\bhuayco\w*|\bllocll\w*",
        r"\bdeslizamiento\w*|\bdeslave\w*|\baluvion\w*",
    ],
}

_SENAL_LEX_ES = {
    "mencion_personas_afectadas": [
        r"\bherid\w*",
        r"\bmuert\w*|\bfallecid\w*|\bvictimas?\b",
        r"\batrapad\w*",
        r"\bdesaparecid\w*",
        r"\bahogad\w*",
    ],
    "solicitud_ayuda": [
        r"\bayuda\b|\bauxilio\b|\bsocorro\b",
        r"\brescat\w*",
        r"\bnecesit\w*",
    ],
    "evacuacion_o_dano_infra": [
        r"\bevacu\w*",
        r"\bdamnificad\w*",
        r"\balbergue\w*",
        r"\b(puente|carretera|via|vivienda|casa)s?\b.{0,25}\b(colaps\w*|destru\w*|bloque\w*|inund\w*|afectad\w*)",
    ],
    "posible_no_incidente": [
        r"\bsimulacro\w*",
        r"\bcharla\w*|\bconferencia\w*|\btaller\w*|\bcapacitacion\w*",
    ],
}


def _normalizar_es(texto: str) -> str:
    t = unicodedata.normalize("NFD", texto.lower())
    t = "".join(c for c in t if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", t).strip()


def extract_spanish_lexical_cues(texto: str) -> Dict[str, List[str]]:
    """Extrae coincidencias léxicas auditables en español (sin inferir riesgo oficial)."""
    norm = _normalizar_es(texto)
    cues: Dict[str, List[str]] = {}
    for grupo, pats in {**_TIPO_LEX_ES, **_SENAL_LEX_ES}.items():
        hits: List[str] = []
        for pat in pats:
            for m in re.finditer(pat, norm):
                hits.append(m.group(0)[:40])
                if len(hits) >= 4:
                    break
        if hits:
            cues[grupo] = hits
    return cues


def _load_text_bundle(manager: ModelManager) -> _LoadedEntry:
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise ModelUnavailableError(
            "text",
            f"Falta dependencia para texto: {exc}",
            how_to_fix="Instala torch y transformers en el entorno virtual.",
        ) from exc

    path = manager.ensure_zip_component("texto_hf", "text_hf", "text")
    device = manager.settings.device if manager.settings.device == "cuda" and torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True).eval().to(device)
    bundle = {"tokenizer": tok, "model": model, "device": device}
    return _LoadedEntry(value=bundle, metadata={"path": str(path)})


class TextAnalyzer:
    """Clasificador de categoría humanitaria XLM-RoBERTa (HumAID inglés) cargado localmente."""

    def __init__(self, manager: ModelManager):
        self.manager = manager

    def analyze(
        self,
        text: str,
        *,
        location: Optional[LocationPoint] = None,
        event_time: Optional[str] = None,
    ) -> ModalityAnalysisResult:
        import torch

        entry = self.manager.get_or_load("text", lambda: _load_text_bundle(self.manager))
        b = entry.value
        tok, model, device = b["tokenizer"], b["model"], b["device"]

        enc = tok(text, truncation=True, max_length=128, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
            probs_t = torch.softmax(logits, dim=-1)[0].cpu().tolist()

        id2label = model.config.id2label
        probs = {str(id2label[i]): float(probs_t[i]) for i in range(len(probs_t))}
        ordered = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_conf = ordered[0]
        top3 = [
            {
                "label": lbl,
                "label_es": HUMAID_LABELS_ES.get(lbl, lbl),
                "probability": round(prob, 4),
            }
            for lbl, prob in ordered[:3]
        ]

        cues = extract_spanish_lexical_cues(text)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        note = MODEL_BENCHMARK_NOTES["text"]

        return ModalityAnalysisResult(
            analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
            modality="text",
            task="humanitarian_text_classification",
            status="executed",
            prediction={
                "label": top_label,
                "label_es": HUMAID_LABELS_ES.get(top_label, top_label),
                "top_3": top3,
                "probabilities": {k: round(v, 4) for k, v in probs.items()},
                "spanish_lexical_cues": cues,
                "spanish_lexical_note": (
                    "Reglas léxicas transparentes de apoyo (no es un modelo ML entrenado)."
                    if cues
                    else "Sin coincidencias léxicas de inundación/ayuda en español."
                ),
            },
            confidence=round(float(top_conf), 4),
            event_time=event_time,
            location=location,
            model=ModelDescriptor(
                name=note["model_name"],
                version=note["version"],
                architecture=note["architecture"],
                dataset=note["dataset"],
                dataset_split=note["split"],
            ),
            evidence_ref=f"text:sha256:{digest} (chars={len(text)})",
            verification_status="pendiente",
            warnings=[
                "Entrenado exclusivamente con tweets en inglés (HumAID); una entrada en español no cuenta con validación territorial ni lingüística.",
                "Clasifica categoría temática humanitaria (no mide nivel oficial de urgencia ni confirma riesgo real).",
            ],
            limitations=[
                note["limitation"],
                note["license_note"],
            ],
        )
