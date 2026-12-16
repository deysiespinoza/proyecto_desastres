"""Pruebas integradas de la API FastAPI (salud, 4 flujos, ausencias, Auth/RLS simulado, verificación)."""
from __future__ import annotations

from tests.conftest import make_png_bytes, make_wav_bytes

OP_HDR = {"Authorization": "Bearer tok-operator"}
NON_OP_HDR = {"Authorization": "Bearer tok-non-op"}


def test_docs_and_health_lazy_loading(test_context):
    client, svc, _ = test_context
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200

    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["models_loaded_count"] == 0  # Arranque sin cargar modelos pesados en memoria
    assert len(body["models"]) == 4
    assert all(m["available"] is False for m in body["models"])  # En test_context apuntan a rutas inexistentes
    assert "Prototipo académico" in body["academic_disclaimer"]

    models_resp = client.get("/api/v1/models")
    assert models_resp.status_code == 200
    assert models_resp.json()["loaded_in_memory"] == []
    assert svc.models.loaded_keys() == []


def test_four_individual_analysis_endpoints(test_context):
    client, svc, _ = test_context

    r_img = client.post("/api/v1/analyze/image", files={"file": ("f.png", make_png_bytes(), "image/png")})
    assert r_img.status_code == 200 and r_img.json()["prediction"]["label"] == "flooded"

    r_txt = client.post("/api/v1/analyze/text", json={"text": "El río se desbordó cerca de las viviendas"})
    assert r_txt.status_code == 200
    assert r_txt.json()["modality"] == "text"
    assert "inglés" in r_txt.json()["warnings"][0]

    r_aud = client.post("/api/v1/analyze/audio", files={"file": ("lluvia.wav", make_wav_bytes(), "audio/wav")})
    assert r_aud.status_code == 200
    assert r_aud.json()["prediction"]["label"] == "lluvia"
    assert "no transcribe voz" in r_aud.json()["warnings"][0].lower()

    r_w = client.get("/api/v1/weather", params={"lat": -12.0651, "lon": -75.2049})
    assert r_w.status_code == 200 and r_w.json()["status"] == "executed"

    # Si falla red NASA POWER, devuelve unavailable explícito sin inventar respuesta
    svc.weather.fail_network = True
    r_w_err = client.get("/api/v1/weather", params={"lat": -12.0651, "lon": -75.2049})
    assert r_w_err.status_code == 200
    assert r_w_err.json()["status"] == "unavailable"
    assert r_w_err.json()["prediction"] is None
    assert r_w_err.json()["error"]["code"] == "WEATHER_SERVICE_UNAVAILABLE"


def test_auth_and_rls_enforcement_on_reports(test_context):
    client, _, _ = test_context

    # Login operador válido vs inválido vs corto (422) vs no-operador (403)
    assert client.post("/api/v1/auth/login", json={"email": "op@junin.edu.pe", "password": "mala"}).status_code == 422
    assert client.post("/api/v1/auth/login", json={"email": "op@junin.edu.pe", "password": "clave-mala-123"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": "viewer@junin.edu.pe", "password": "vw-secret-123"}).status_code == 403
    ok_login = client.post("/api/v1/auth/login", json={"email": "op@junin.edu.pe", "password": "op-secret-123"})
    assert ok_login.status_code == 200 and ok_login.json()["access_token"] == "tok-operator"

    # Anónimo y no-operador bloqueados en creación, lectura, mapa y verificación
    assert client.post("/api/v1/reports", data={"text": "Inundación en vía"}).status_code == 401
    assert client.post("/api/v1/reports", headers=NON_OP_HDR, data={"text": "Inundación en vía"}).status_code == 403
    assert client.get("/api/v1/reports").status_code == 401
    assert client.get("/api/v1/reports", headers=NON_OP_HDR).status_code == 403
    assert client.get("/api/v1/map/reports", headers=NON_OP_HDR).status_code == 403
    assert client.patch("/api/v1/reports/SNT-1/verification", headers=NON_OP_HDR, json={"estado": "confirmado"}).status_code == 403


def test_multimodal_report_missing_modalities_and_partial_failures(test_context):
    client, svc, _ = test_context

    # Sin evidencias -> 400
    assert client.post("/api/v1/reports", headers=OP_HDR, data={}).status_code == 400

    # Solo texto, sin coordenadas -> válido, no aparece en mapa
    r_text_only = client.post(
        "/api/v1/reports",
        headers=OP_HDR,
        data={"text": "Se desbordó la acequia en Huancayo y hay casas afectadas"},
    )
    assert r_text_only.status_code == 200, r_text_only.text
    j1 = r_text_only.json()
    assert j1["verification_status"] == "pendiente"
    assert j1["location"] is None
    assert j1["modalities_executed"] == ["text"]
    assert set(j1["modalities_skipped"]) == {"image", "audio_ambient", "weather_timeseries"}

    # Reporte con imagen + audio + coords cuando audio no está disponible -> continúa flujo
    svc.audio.fail_unavailable = True
    r_partial = client.post(
        "/api/v1/reports",
        headers=OP_HDR,
        files={
            "image": ("rio.png", make_png_bytes(), "image/png"),
            "audio": ("ambiente.wav", make_wav_bytes(), "audio/wav"),
        },
        data={"text": "Inundación en puente", "lat": "-12.0651", "lon": "-75.2049"},
    )
    assert r_partial.status_code == 200, r_partial.text
    j2 = r_partial.json()
    assert "image" in j2["modalities_executed"] and "text" in j2["modalities_executed"]
    assert "audio_ambient" in j2["modalities_skipped"]
    aud_entry = next(m for m in j2["modality_results"] if m["modality"] == "audio_ambient")
    assert aud_entry["status"] == "unavailable"

    # Mapa solo devuelve el reporte con coordenadas (j2), no el sin coordenadas (j1)
    map_rows = client.get("/api/v1/map/reports", headers=OP_HDR).json()
    map_ids = {r["id"] for r in map_rows}
    assert j2["id"] in map_ids and j1["id"] not in map_ids


def test_operator_verification_workflow_and_filters(test_context):
    client, _, _ = test_context
    created = client.post(
        "/api/v1/reports",
        headers=OP_HDR,
        files={"image": ("inundacion.png", make_png_bytes(), "image/png")},
        data={"text": "Agua entrando a viviendas en Chilca", "lat": "-12.08", "lon": "-75.21"},
    ).json()
    rid = created["id"]
    assert created["verification_status"] == "pendiente"

    # Estado inválido (pendiente o inventado) -> 422
    assert client.patch(f"/api/v1/reports/{rid}/verification", headers=OP_HDR, json={"estado": "pendiente"}).status_code == 422

    # Confirmar con nota
    upd = client.patch(
        f"/api/v1/reports/{rid}/verification",
        headers=OP_HDR,
        json={"estado": "confirmado", "nota": "Validado con reporte local"},
    )
    assert upd.status_code == 200
    assert upd.json()["verification_status"] == "confirmado"
    assert upd.json()["operator_note"] == "Validado con reporte local"
    assert upd.json()["verified_by_name"] == "Operador Junín"

    # Filtros por estado
    assert len(client.get("/api/v1/reports", headers=OP_HDR, params={"status": "confirmado"}).json()) == 1
    assert len(client.get("/api/v1/reports", headers=OP_HDR, params={"status": "descartado"}).json()) == 0

    # Bitácora
    audit = client.get(f"/api/v1/reports/{rid}/audit", headers=OP_HDR).json()
    assert len(audit) == 1 and audit[0]["previous_status"] == "pendiente" and audit[0]["new_status"] == "confirmado"


def test_synthetic_demo_endpoint_marked_clearly(test_context):
    client, _, _ = test_context
    r = client.get("/api/v1/demo/synthetic")
    assert r.status_code == 200
    items = r.json()
    assert len(items) == 2 and all(item["is_synthetic_demo"] is True for item in items)
