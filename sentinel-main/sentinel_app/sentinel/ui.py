"""Interfaz web Gradio para SENTINEL | Centro de análisis de reportes."""
from __future__ import annotations

import html
import os
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

from . import api as api_mod
from .config import ACADEMIC_DISCLAIMER, JUNIN_REFERENCE_COORDS, MODEL_BENCHMARK_NOTES
from .demo_data import build_synthetic_demo_reports
from .model_loader import ModelUnavailableError
from .persistence import AuthError, OperatorSessionOut, PersistenceError, ReportNotFoundError
from .schemas import ModalityAnalysisResult, ReportOut
from .validation import InputValidationError

CUSTOM_CSS = """
.sentinel-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    color: #f8fafc;
    padding: 18px 22px;
    border-radius: 12px;
    border-left: 6px solid #f59e0b;
    margin-bottom: 12px;
}
.sentinel-banner h1 { margin: 0 0 6px 0; font-size: 1.55rem; color: #ffffff; }
.sentinel-disclaimer {
    background: #fef3c7;
    color: #78350f;
    border: 1px solid #f59e0b;
    border-radius: 8px;
    padding: 10px 14px;
    font-weight: 600;
    margin-bottom: 12px;
}
.sentinel-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
    gap: 12px;
    margin: 10px 0;
}
.sentinel-card {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    padding: 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    color: #0f172a;
}
.sentinel-model-card *,
.sentinel-analysis-card *,
.sentinel-report-card * { color: #0f172a !important; }
.sentinel-model-card .sentinel-model-title { color: #0f172a !important; }
.sentinel-model-details,
.sentinel-model-details * { color: #334155 !important; }
.sentinel-model-details .sentinel-model-limit { color: #92400e !important; }
.sentinel-card .sentinel-badge.badge-ok { color: #166534 !important; }
.sentinel-card .sentinel-badge.badge-warn { color: #92400e !important; }
.sentinel-card .sentinel-badge.badge-err { color: #991b1b !important; }
.sentinel-card .sentinel-badge.badge-muted { color: #334155 !important; }
.sentinel-card-muted,
.sentinel-card-muted * { color: #475569 !important; }
.sentinel-card-warning,
.sentinel-card-warning * { color: #92400e !important; }
.sentinel-card-error,
.sentinel-card-error * { color: #991b1b !important; }
.sentinel-demo-banner { color: #1e40af !important; }
.sentinel-report-card code,
.sentinel-analysis-card code {
    color: #0f172a !important;
    background: #f1f5f9;
    border-radius: 4px;
    padding: 1px 3px;
}
.sentinel-card-weather {
    background: #f0f9ff;
    border: 1px solid #7dd3fc;
    border-left: 5px solid #0284c7;
}
.sentinel-badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 700;
}
.badge-ok { background: #dcfce7; color: #166534; }
.badge-warn { background: #fef3c7; color: #92400e; }
.badge-err { background: #fee2e2; color: #991b1b; }
.badge-muted { background: #e2e8f0; color: #334155; }
"""


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val))


def _read_filepath_bytes(path: Optional[str]) -> Tuple[Optional[bytes], Optional[str]]:
    if not path:
        return None, None
    with open(path, "rb") as f:
        return f.read(), os.path.basename(path)


def render_models_status_html() -> str:
    svc = api_mod.get_service()
    items = svc.models.availability_report()
    cards = []
    for it in items:
        badge_cls = "badge-ok" if it["available"] else "badge-err"
        badge_txt = "Disponible" if it["available"] else "No disponible"
        ram_txt = "Cargado en RAM" if it["loaded_in_memory"] else "En espera (carga perezosa)"
        cards.append(
            f"""
            <div class="sentinel-card sentinel-model-card">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
                <strong class="sentinel-model-title">{_esc(it['display_name'])}</strong>
                <span class="sentinel-badge {badge_cls}">{badge_txt}</span>
              </div>
              <div class="sentinel-model-details" style="font-size:0.84rem;margin-top:6px;">
                <div><b>Modelo:</b> {_esc(it['model_name'])} (v{_esc(it['version'])})</div>
                <div><b>Estado:</b> {_esc(it['status_detail'])} · <i>{ram_txt}</i></div>
                <div><b>Dataset / Split:</b> {_esc(it['dataset_note'])}</div>
                <div><b>Licencia:</b> {_esc(it['license_note'])}</div>
                <div class="sentinel-model-limit" style="margin-top:4px;"><b>Límite:</b> {_esc(it['limitation'])}</div>
              </div>
            </div>
            """
        )
    return f'<div class="sentinel-grid">{"".join(cards)}</div>'


def _render_modality_card(res: ModalityAnalysisResult) -> str:
    titles = {
        "image": "Visión (EfficientNet-B0)",
        "text": "Texto (XLM-RoBERTa + Léxico ES)",
        "audio_ambient": "Sonido Ambiental (AST)",
        "weather_timeseries": "Contexto Meteorológico (LSTM + NASA POWER) — APARTE",
    }
    is_weather = res.modality == "weather_timeseries"
    card_cls = "sentinel-card sentinel-card-weather" if is_weather else "sentinel-card"
    status_badge = {
        "executed": ("badge-ok", "Ejecutado"),
        "not_provided": ("badge-muted", "No proporcionado"),
        "unavailable": ("badge-warn", "No disponible"),
        "error": ("badge-err", "Error"),
    }.get(res.status, ("badge-muted", res.status))

    body_lines = [
        f"<div><b>Modelo / Versión:</b> {_esc(res.model.name)} v{_esc(res.model.version)}</div>",
        f"<div><b>Evidencia:</b> <code>{_esc(res.evidence_ref)}</code></div>",
    ]
    if res.status == "executed" and res.prediction:
        p = res.prediction
        if res.modality == "image":
            probs = p.get("probabilities", {})
            body_lines.append(f"<div><b>Etiqueta:</b> <code>{_esc(p.get('label'))}</code> ({_esc(p.get('label_es'))})</div>")
            body_lines.append(f"<div><b>Confianza calibrada:</b> {res.confidence:.2%} (T={p.get('calibration_temperature')})</div>")
            body_lines.append(
                f"<div><b>Probabilidades:</b> normal={probs.get('normal', 0):.2%} · flooded={probs.get('flooded', 0):.2%}</div>"
            )
        elif res.modality == "text":
            body_lines.append(f"<div><b>Etiqueta HumAID:</b> <code>{_esc(p.get('label'))}</code> ({_esc(p.get('label_es'))})</div>")
            body_lines.append(f"<div><b>Confianza del modelo:</b> {res.confidence:.2%}</div>")
            top3 = p.get("top_3") or []
            if top3:
                top_str = " | ".join(f"{_esc(x['label'])} ({x['probability']:.1%})" for x in top3)
                body_lines.append(f"<div><b>Top-3:</b> {top_str}</div>")
            cues = p.get("spanish_lexical_cues") or {}
            body_lines.append(
                f"<div><b>Pistas léxicas ES (reglas auxiliares):</b> {_esc(cues if cues else 'Ninguna coincidencia')}</div>"
            )
        elif res.modality == "audio_ambient":
            probs = p.get("probabilities", {})
            probs_str = " · ".join(f"{_esc(k)}={v:.1%}" for k, v in probs.items())
            body_lines.append(f"<div><b>Clase ambiental:</b> <code>{_esc(p.get('label'))}</code> ({_esc(p.get('label_es'))})</div>")
            body_lines.append(f"<div><b>Confianza del modelo:</b> {res.confidence:.2%}</div>")
            body_lines.append(f"<div><b>Probabilidades:</b> {probs_str}</div>")
        elif res.modality == "weather_timeseries":
            body_lines.append(f"<div><b>Último dato NASA POWER:</b> {_esc(p.get('ultimo_dato'))} (retraso {p.get('dias_de_retraso_respecto_a_hoy')} días)</div>")
            body_lines.append(f"<div><b>Lluvia acumulada 3d / 7d:</b> {p.get('precip_3d_mm')} mm / {p.get('precip_7d_mm')} mm (nivel: <b>{_esc(p.get('lluvia_reciente_nivel'))}</b>)</div>")
            body_lines.append(f"<div><b>Estimación LSTM 3 días:</b> {p.get('modelo_pred_3d_mm')} mm (umbral ref.: {p.get('umbral_riesgo_mm')} mm)</div>")
    elif res.error:
        body_lines.append(f"<div class='sentinel-card-error'><b>Motivo ({_esc(res.error.code)}):</b> {_esc(res.error.message)}</div>")

    warnings_html = "".join(f"<li>{_esc(w)}</li>" for w in res.warnings)
    if warnings_html:
        body_lines.append(f"<ul class='sentinel-card-warning' style='margin:6px 0 0 18px;font-size:0.82rem;'>{warnings_html}</ul>")

    return f"""
    <div class="{card_cls} sentinel-analysis-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
        <strong>{_esc(titles.get(res.modality, res.modality))}</strong>
        <span class="sentinel-badge {status_badge[0]}">{status_badge[1]}</span>
      </div>
      <div style="font-size:0.87rem;line-height:1.45;">
        {''.join(body_lines)}
      </div>
    </div>
    """


def render_report_card_html(rep: ReportOut, audit_logs: Optional[List[dict]] = None) -> str:
    demo_banner = ""
    if rep.is_synthetic_demo:
        demo_banner = (
            "<div class='sentinel-demo-banner' style='background:#dbeafe;padding:8px 12px;border-radius:8px;font-weight:700;margin-bottom:8px;'>"
            "ESCENARIO SINTÉTICO DE DEMOSTRACIÓN — NO ES UN REPORTE REAL NI UNA INFERENCIA REAL"
            "</div>"
        )
    loc_txt = (
        f"{rep.location.lat:.4f}, {rep.location.lon:.4f}"
        if rep.location
        else "Sin coordenadas proporcionadas (válido; no geolocalizado)"
    )
    cards = "".join(_render_modality_card(m) for m in rep.modality_results)
    rules_html = "".join(
        f"<li><code>{_esc(r['rule'])}</code>: {_esc(r['description'])}</li>" for r in rep.fusion_summary.triggered_rules
    )
    audit_html = ""
    if audit_logs:
        rows = "".join(
            f"<li>{_esc(a.get('changed_at'))} · <b>{_esc(a.get('operator_name'))}</b>: "
            f"{_esc(a.get('previous_status'))} → <b>{_esc(a.get('new_status'))}</b>"
            + (f" ({_esc(a.get('note'))})" if a.get("note") else "")
            + "</li>"
            for a in audit_logs
        )
        audit_html = f"<div style='margin-top:10px;'><b>Bitácora de verificación:</b><ul style='margin:4px 0 0 18px;'>{rows}</ul></div>"

    return f"""
    <div>
      {demo_banner}
      <div class="sentinel-card sentinel-report-card" style="margin-bottom:10px;">
        <div style="display:flex;flex-wrap:wrap;justify-content:space-between;gap:8px;align-items:center;">
          <div>
            <h3 style="margin:0;">Ficha de Reporte <code>{_esc(rep.id)}</code></h3>
            <div class="sentinel-card-muted" style="font-size:0.84rem;">
              Creado: {_esc(rep.created_at)} · Fecha evento: {_esc(rep.event_time or 'No indicada')} · Ubicación: {_esc(loc_txt)}
            </div>
          </div>
          <div>
            <span class="sentinel-badge badge-warn">Verificación: {_esc(rep.verification_status)}</span>
            <span class="sentinel-badge badge-muted">Prioridad experimental: {_esc(rep.experimental_priority)}</span>
          </div>
        </div>
        <hr style="margin:10px 0;border:none;border-top:1px solid #e2e8f0;" />
        <div><b>Resumen de fusión tardía:</b> {_esc(rep.fusion_summary.summary_text)}</div>
        <div class="sentinel-card-warning" style="font-size:0.84rem;margin-top:4px;">{_esc(rep.fusion_summary.priority_disclaimer)}</div>
        {f"<div style='margin-top:6px;background:#f0f9ff;padding:8px;border-radius:6px;font-size:0.85rem;'><b>Contexto meteorológico aparte:</b> {_esc(rep.fusion_summary.weather_context_note)}</div>" if rep.fusion_summary.weather_context_note else ""}
        <div style="margin-top:8px;font-size:0.84rem;">
          <b>Reglas activadas:</b>
          <ul style="margin:4px 0 0 18px;">{rules_html}</ul>
        </div>
        <div class="sentinel-card-muted" style="margin-top:8px;font-size:0.83rem;">
          <b>Evidencia y limitaciones:</b> {_esc(rep.fusion_summary.confidence_comparability_warning)}
          {f" · Nota de operador: <i>{_esc(rep.operator_note)}</i> (por {_esc(rep.verified_by_name)})" if rep.verified_by_name else ""}
        </div>
        {audit_html}
      </div>
      <div class="sentinel-grid">{cards}</div>
    </div>
    """


def render_simple_map_html(reports: List[ReportOut]) -> str:
    geo = [r for r in reports if r.location is not None]
    non_geo_count = len(reports) - len(geo)
    if not geo:
        return (
            "<div class='sentinel-card'>"
            "<b>Mapa de reportes geolocalizados (Junín)</b><br/>"
            "<span style='color:#475569;'>No hay reportes con coordenadas proporcionadas para mostrar en el mapa. "
            f"Reportes sin coordenadas (válidos, no mostrados como puntos): {non_geo_count}.</span>"
            "</div>"
        )

    lats = [r.location.lat for r in geo] + [-12.0651]
    lons = [r.location.lon for r in geo] + [-75.2049]
    min_lat, max_lat = min(lats) - 0.15, max(lats) + 0.15
    min_lon, max_lon = min(lons) - 0.15, max(lons) + 0.15
    w, h = 680, 280

    def proj(lat: float, lon: float) -> tuple[float, float]:
        x = 30 + ((lon - min_lon) / max(max_lon - min_lon, 1e-6)) * (w - 60)
        y = h - 30 - ((lat - min_lat) / max(max_lat - min_lat, 1e-6)) * (h - 60)
        return x, y

    colors = {
        "pendiente": "#f59e0b",
        "confirmado": "#dc2626",
        "descartado": "#64748b",
        "requiere_mas_informacion": "#0284c7",
    }
    rx, ry = proj(-12.0651, -75.2049)
    circles = [
        f"<rect x='{rx-4:.1f}' y='{ry-4:.1f}' width='8' height='8' fill='#0f172a' />"
        f"<text x='{rx+7:.1f}' y='{ry+4:.1f}' font-size='10' fill='#0f172a'>Ref. Huancayo (-12.07, -75.20)</text>"
    ]
    for r in geo:
        px, py = proj(r.location.lat, r.location.lon)
        c = colors.get(r.verification_status, "#f59e0b")
        tip = _esc(f"{r.id} | {r.verification_status} | prio={r.experimental_priority} ({r.location.lat:.3f}, {r.location.lon:.3f})")
        circles.append(
            f"<circle cx='{px:.1f}' cy='{py:.1f}' r='7' fill='{c}' stroke='#ffffff' stroke-width='2'>"
            f"<title>{tip}</title></circle>"
            f"<text x='{px+9:.1f}' y='{py+3:.1f}' font-size='10' fill='#1e293b'>{_esc(r.id[-6:])}</text>"
        )

    svg = (
        f"<svg viewBox='0 0 {w} {h}' style='width:100%;max-width:720px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;'>"
        f"<line x1='30' y1='{h-30}' x2='{w-30}' y2='{h-30}' stroke='#94a3b8' stroke-dasharray='3,3' />"
        f"<line x1='30' y1='30' x2='30' y2='{h-30}' stroke='#94a3b8' stroke-dasharray='3,3' />"
        f"{''.join(circles)}"
        "</svg>"
    )
    return (
        "<div class='sentinel-card'>"
        "<b>Mapa sencillo de reportes con coordenadas proporcionadas</b> "
        f"<span style='font-size:0.83rem;color:#475569;'>({len(geo)} geolocalizados · {non_geo_count} sin coordenadas no graficados)</span>"
        f"<div style='margin-top:8px;'>{svg}</div>"
        "<div style='font-size:0.8rem;color:#475569;margin-top:4px;'>"
        "Colores: <span style='color:#f59e0b;font-weight:700;'>● pendiente</span> · "
        "<span style='color:#dc2626;font-weight:700;'>● confirmado</span> · "
        "<span style='color:#0284c7;font-weight:700;'>● requiere más info</span> · "
        "<span style='color:#64748b;font-weight:700;'>● descartado</span>"
        "</div></div>"
    )


def create_gradio_app() -> gr.Blocks:
    with gr.Blocks(title="SENTINEL | Centro de análisis de reportes") as demo:
        session_state = gr.State({"token": None, "email": None, "display_name": None, "is_operator": False})

        gr.HTML(
            f"""
            <div class="sentinel-banner">
              <h1>SENTINEL | Centro de análisis de reportes</h1>
              <div>Prototipo académico multimodal de apoyo al análisis de reportes de inundaciones en Junín, Perú (Visión · Texto · Sonido ambiental · Contexto meteorológico).</div>
            </div>
            <div class="sentinel-disclaimer">{_esc(ACADEMIC_DISCLAIMER)}</div>
            """
        )

        # Barra de sesión de operador (Supabase Auth)
        with gr.Accordion("Sesión de operador autorizado (Supabase Auth + RLS)", open=False):
            with gr.Row():
                login_email = gr.Textbox(label="Correo de operador", placeholder="operador@ejemplo.edu.pe")
                login_pass = gr.Textbox(label="Contraseña", type="password")
                login_btn = gr.Button("Iniciar sesión", variant="primary")
                logout_btn = gr.Button("Cerrar sesión")
            auth_status_md = gr.Markdown("Estado actual: **Sin sesión de operador** (puedes consultar disponibilidad de modelos, probar análisis previos o cargar la demo sintética; guardar y verificar reportes requiere sesión de operador).")

        with gr.Tabs() as tabs:
            # ---------------------------------------------------------------- TAB 1: INICIO
            with gr.Tab("Inicio y Monitoreo", id="tab_home"):
                with gr.Row():
                    refresh_btn = gr.Button("Actualizar estado y reportes")
                    go_create_btn = gr.Button("+ Crear nuevo reporte", variant="primary")
                    demo_btn = gr.Button("Cargar demo sintética (ilustrativa)")

                gr.Markdown("### Disponibilidad de los cuatro modelos")
                models_html = gr.HTML(value=render_models_status_html)

                gr.Markdown("### Reportes recientes y mapa")
                with gr.Row():
                    filter_status = gr.Dropdown(
                        choices=["todos", "pendiente", "confirmado", "descartado", "requiere_mas_informacion"],
                        value="todos",
                        label="Filtrar por estado",
                    )
                    filter_from = gr.Textbox(label="Desde (ISO, ej. 2026-12-01)", placeholder="YYYY-MM-DD")
                    filter_to = gr.Textbox(label="Hasta (ISO, ej. 2026-12-31)", placeholder="YYYY-MM-DD")
                    query_reports_btn = gr.Button("Filtrar reportes")

                reports_msg = gr.Markdown("Inicia sesión como operador para consultar los reportes guardados en Supabase, o presiona **Cargar demo sintética**.")
                map_html = gr.HTML(value=render_simple_map_html([]))
                reports_table = gr.Dataframe(
                    headers=["ID", "Creado", "Prioridad exp.", "Verificación", "Lat", "Lon", "Modalidades"],
                    interactive=False,
                    label="Listado de reportes",
                )
                home_detail_html = gr.HTML()

            # ---------------------------------------------------------------- TAB 2: CREAR REPORTE
            with gr.Tab("Crear Reporte", id="tab_create"):
                gr.Markdown(
                    "Ingresa una o más evidencias. Se ejecutarán **únicamente** los módulos compatibles con los datos enviados; "
                    "las modalidades omitidas no bloquean el análisis."
                )
                with gr.Row():
                    with gr.Column():
                        in_text = gr.Textbox(label="Texto del reporte (opcional)", lines=4, placeholder="Describe lo observado...")
                        in_image = gr.Image(type="filepath", label="Fotografía (opcional — normal/flooded)")
                        in_audio = gr.Audio(
                            type="filepath",
                            label="Sonido ambiental (opcional — clasifica lluvia/tormenta/viento/fuego/otro; NO transcribe voz)",
                        )
                        with gr.Row():
                            in_lat = gr.Number(label="Latitud (opcional, null si se desconoce)", value=None)
                            in_lon = gr.Number(label="Longitud (opcional, null si se desconoce)", value=None)
                        use_junin_btn = gr.Button("Usar coordenadas de referencia Huancayo (-12.0651, -75.2049)", size="sm")
                        in_fecha = gr.Textbox(label="Fecha/hora del incidente ISO 8601 (opcional)", placeholder="2026-12-15T14:30:00")
                        submit_report_btn = gr.Button("Analizar reporte", variant="primary")
                    with gr.Column():
                        create_status_md = gr.Markdown()
                        create_card_html = gr.HTML()
                        create_json = gr.JSON(label="Contrato JSON normalizado", open=False)

            # ---------------------------------------------------------------- TAB 3: OPERADOR
            with gr.Tab("Revisión de Operador", id="tab_operator"):
                gr.Markdown("Consulta un reporte guardado y registra la verificación humana (requiere operador autenticado).")
                with gr.Row():
                    op_report_id = gr.Textbox(label="ID del reporte (ej. SNT-...)", scale=3)
                    op_load_btn = gr.Button("Cargar ficha y bitácora", scale=1)
                op_card_html = gr.HTML()
                with gr.Row():
                    op_new_status = gr.Dropdown(
                        choices=["confirmado", "descartado", "requiere_mas_informacion"],
                        value="confirmado",
                        label="Decisión humana",
                    )
                    op_note = gr.Textbox(label="Nota de verificación", placeholder="Observación breve del operador")
                    op_save_btn = gr.Button("Guardar verificación", variant="primary")
                op_result_md = gr.Markdown()

            # ---------------------------------------------------------------- TAB 4: PRUEBAS INDIVIDUALES
            with gr.Tab("Análisis Individual y Clima", id="tab_single"):
                gr.Markdown("Consulta cada módulo de manera independiente (no persiste reportes).")
                with gr.Row():
                    with gr.Column():
                        s_img = gr.Image(type="filepath", label="Probar Visión (EfficientNet-B0)")
                        s_img_btn = gr.Button("Analizar imagen")
                        s_img_out = gr.HTML()
                    with gr.Column():
                        s_txt = gr.Textbox(label="Probar Texto (XLM-RoBERTa HumAID + léxico ES)", lines=3)
                        s_txt_btn = gr.Button("Analizar texto")
                        s_txt_out = gr.HTML()
                with gr.Row():
                    with gr.Column():
                        s_aud = gr.Audio(type="filepath", label="Probar Sonido Ambiental (AST; no transcribe voz)")
                        s_aud_btn = gr.Button("Analizar audio ambiental")
                        s_aud_out = gr.HTML()
                    with gr.Column():
                        s_lat = gr.Number(label="Latitud", value=JUNIN_REFERENCE_COORDS["lat"])
                        s_lon = gr.Number(label="Longitud", value=JUNIN_REFERENCE_COORDS["lon"])
                        s_w_fecha = gr.Textbox(label="Fecha fin ISO (opcional)", placeholder="2026-12-15")
                        s_w_btn = gr.Button("Consultar contexto NASA POWER + LSTM")
                        s_w_out = gr.HTML()

        # ---------------------------------------------------------------- Callbacks
        def do_login(email: str, password: str):
            repo = api_mod.get_repo()
            try:
                sess = repo.authenticate_operator(email, password)
                st = {
                    "token": sess.access_token,
                    "email": sess.email,
                    "display_name": sess.display_name,
                    "is_operator": True,
                }
                msg = f"Sesión activa: **{sess.display_name or sess.email}** (Operador autorizado vía Supabase Auth + RLS)."
                return st, msg, ""
            except (AuthError, PersistenceError) as exc:
                return {"token": None, "email": None, "display_name": None, "is_operator": False}, f"Error de acceso: {exc}", ""

        def do_logout():
            return {"token": None, "email": None, "display_name": None, "is_operator": False}, "Sesión cerrada."

        def do_list_reports(state: dict, st_filter: str, d_from: str, d_to: str):
            models_box = render_models_status_html()
            token = (state or {}).get("token")
            if not token:
                return (
                    models_box,
                    "Sin sesión de operador: inicia sesión arriba para listar reportes de Supabase, o usa **Cargar demo sintética**.",
                    render_simple_map_html([]),
                    [],
                )
            repo = api_mod.get_repo()
            try:
                rows = repo.list_reports(
                    token,
                    status=None if st_filter == "todos" else st_filter,
                    date_from=d_from.strip() or None,
                    date_to=d_to.strip() or None,
                )
            except (AuthError, PersistenceError) as exc:
                return models_box, f"No se pudieron consultar reportes: {exc}", render_simple_map_html([]), []

            table = [
                [
                    r.id,
                    r.created_at[:19],
                    r.experimental_priority,
                    r.verification_status,
                    r.location.lat if r.location else None,
                    r.location.lon if r.location else None,
                    ", ".join(r.modalities_executed),
                ]
                for r in rows
            ]
            return models_box, f"Mostrando **{len(rows)}** reportes desde Supabase.", render_simple_map_html(rows), table

        def do_load_demo():
            demos = build_synthetic_demo_reports()
            table = [
                [
                    r.id,
                    r.created_at[:19],
                    r.experimental_priority,
                    r.verification_status,
                    r.location.lat if r.location else None,
                    r.location.lon if r.location else None,
                    ", ".join(r.modalities_executed),
                ]
                for r in demos
            ]
            cards = "".join(render_report_card_html(r) for r in demos)
            return (
                "**DEMO SINTÉTICA cargada** (datos ilustrativos creados localmente; NO son inferencias ni reportes reales).",
                render_simple_map_html(demos),
                table,
                cards,
            )

        def do_create_report(state: dict, text: str, img_path: Optional[str], aud_path: Optional[str], lat, lon, fecha: str):
            svc = api_mod.get_service()
            repo = api_mod.get_repo()
            try:
                img_bytes, img_name = _read_filepath_bytes(img_path)
                aud_bytes, aud_name = _read_filepath_bytes(aud_path)
                lat_v = float(lat) if lat not in (None, "") else None
                lon_v = float(lon) if lon not in (None, "") else None
                fecha_v = fecha.strip() if fecha and fecha.strip() else None
                token = (state or {}).get("token")
                if token:
                    op = repo.verify_operator_token(token)
                    rep = svc.create_and_persist_report(
                        repo,
                        op,
                        token,
                        text=text or None,
                        image_bytes=img_bytes,
                        image_name=img_name,
                        audio_bytes=aud_bytes,
                        audio_name=aud_name,
                        lat=lat_v,
                        lon=lon_v,
                        event_time=fecha_v,
                    )
                    status_msg = f"Reporte **`{rep.id}`** analizado y guardado en Supabase con estado **`pendiente`**."
                else:
                    rep = svc.build_multimodal_report(
                        text=text or None,
                        image_bytes=img_bytes,
                        image_name=img_name,
                        audio_bytes=aud_bytes,
                        audio_name=aud_name,
                        lat=lat_v,
                        lon=lon_v,
                        event_time=fecha_v,
                    )
                    status_msg = (
                        f"Análisis previo **`{rep.id}`** ejecutado (NO guardado porque no hay sesión de operador). "
                        "Inicia sesión como operador para persistir reportes."
                    )
                return status_msg, render_report_card_html(rep), rep.model_dump()
            except (InputValidationError, ModelUnavailableError, AuthError, PersistenceError) as exc:
                return f"Error: {exc}", "", None
            except Exception as exc:
                return f"Error inesperado ({type(exc).__name__}): {exc}", "", None

        def do_load_operator_report(state: dict, rid: str):
            token = (state or {}).get("token")
            if not token:
                return "Inicia sesión como operador para consultar reportes."
            if not rid or not rid.strip():
                return "Ingresa un ID de reporte válido."
            repo = api_mod.get_repo()
            try:
                rep = repo.get_report(rid.strip(), token)
                if rep is None:
                    return f"No se encontró el reporte `{rid.strip()}`."
                audits = repo.get_audit_log(rid.strip(), token)
                return render_report_card_html(rep, audits)
            except (AuthError, PersistenceError, ReportNotFoundError) as exc:
                return f"Error: {exc}"

        def do_verify_report(state: dict, rid: str, new_status: str, note: str):
            token = (state or {}).get("token")
            if not token:
                return "", "Debes iniciar sesión como operador autorizado para cambiar el estado de verificación."
            if not rid or not rid.strip():
                return "", "Ingresa un ID de reporte."
            repo = api_mod.get_repo()
            try:
                op = repo.verify_operator_token(token)
                updated = repo.update_verification(rid.strip(), new_status, note.strip() or None, op, token)
                audits = repo.get_audit_log(rid.strip(), token)
                return (
                    render_report_card_html(updated, audits),
                    f"Reporte `{updated.id}` actualizado a **{updated.verification_status}**.",
                )
            except (AuthError, PersistenceError, ReportNotFoundError) as exc:
                return "", f"Error al actualizar verificación: {exc}"

        def do_single_image(img_path: Optional[str]):
            if not img_path:
                return "Selecciona una imagen."
            try:
                b, n = _read_filepath_bytes(img_path)
                res = api_mod.get_service().analyze_image_bytes(b or b"", filename=n)
                return _render_modality_card(res)
            except Exception as exc:
                return f"Error: {exc}"

        def do_single_text(txt: str):
            try:
                res = api_mod.get_service().analyze_text_input(txt)
                return _render_modality_card(res)
            except Exception as exc:
                return f"Error: {exc}"

        def do_single_audio(aud_path: Optional[str]):
            if not aud_path:
                return "Selecciona un archivo de audio ambiental."
            try:
                b, n = _read_filepath_bytes(aud_path)
                res = api_mod.get_service().analyze_audio_bytes(b or b"", filename=n)
                return _render_modality_card(res)
            except Exception as exc:
                return f"Error: {exc}"

        def do_single_weather(lat, lon, fecha: str):
            try:
                res = api_mod.get_service().analyze_weather(
                    float(lat), float(lon), event_time=(fecha.strip() if fecha and fecha.strip() else None)
                )
                return _render_modality_card(res)
            except Exception as exc:
                return f"Error: {exc}"

        login_btn.click(do_login, [login_email, login_pass], [session_state, auth_status_md, login_pass])
        logout_btn.click(do_logout, None, [session_state, auth_status_md])
        refresh_btn.click(
            do_list_reports,
            [session_state, filter_status, filter_from, filter_to],
            [models_html, reports_msg, map_html, reports_table],
        )
        query_reports_btn.click(
            do_list_reports,
            [session_state, filter_status, filter_from, filter_to],
            [models_html, reports_msg, map_html, reports_table],
        )
        demo_btn.click(do_load_demo, None, [reports_msg, map_html, reports_table, home_detail_html])
        go_create_btn.click(lambda: gr.Tabs(selected="tab_create"), None, tabs)
        use_junin_btn.click(
            lambda: (JUNIN_REFERENCE_COORDS["lat"], JUNIN_REFERENCE_COORDS["lon"]),
            None,
            [in_lat, in_lon],
        )
        submit_report_btn.click(
            do_create_report,
            [session_state, in_text, in_image, in_audio, in_lat, in_lon, in_fecha],
            [create_status_md, create_card_html, create_json],
        )
        op_load_btn.click(do_load_operator_report, [session_state, op_report_id], op_card_html)
        op_save_btn.click(
            do_verify_report,
            [session_state, op_report_id, op_new_status, op_note],
            [op_card_html, op_result_md],
        )
        s_img_btn.click(do_single_image, s_img, s_img_out)
        s_txt_btn.click(do_single_text, s_txt, s_txt_out)
        s_aud_btn.click(do_single_audio, s_aud, s_aud_out)
        s_w_btn.click(do_single_weather, [s_lat, s_lon, s_w_fecha], s_w_out)

    return demo
