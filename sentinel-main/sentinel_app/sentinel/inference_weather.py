"""Inferencia meteorológica: RNNReg (LSTM) + obtención causal de NASA POWER.

Reconstruye la arquitectura directamente desde timeseries/model.pt (kind, window,
feats, scaler_mean, scaler_scale, clim, risk_thr) sin recalcular parámetros.
Requiere conexión a NASA POWER; nunca inventa una respuesta cuando falla la red.
"""
from __future__ import annotations

import datetime as dt
import threading
import uuid
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import requests

from .config import JUNIN_REFERENCE_COORDS, MODEL_BENCHMARK_NOTES
from .model_loader import ModelManager, ModelUnavailableError, _LoadedEntry
from .schemas import AnalysisErrorInfo, LocationPoint, ModalityAnalysisResult, ModelDescriptor
from .validation import now_utc_naive

COLS = ["precip_mm", "temp_c", "humedad_pct", "viento_ms"]
POWER_RENAME = {"PRECTOTCORR": "precip_mm", "T2M": "temp_c", "RH2M": "humedad_pct", "WS2M": "viento_ms"}
POWER_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
FUENTE_NASA = "NASA POWER (MERRA-2/GEOS-IT, rejilla ~0.5°x0.625°; ~50 km, no es una estación local)"
NIVEL_ORDEN = ["baja", "normal", "alta", "muy_alta"]


class WeatherServiceError(RuntimeError):
    """Error al consultar o procesar la serie meteorológica (red o datos insuficientes)."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def build_rnn_from_checkpoint(ck: dict):
    import torch.nn as nn

    class RNNReg(nn.Module):
        def __init__(self, n_feat: int, hidden: int = 64, layers: int = 1, dropout: float = 0.2, kind: str = "gru"):
            super().__init__()
            rnn_cls = nn.GRU if kind == "gru" else nn.LSTM
            self.rnn = rnn_cls(
                n_feat,
                hidden,
                num_layers=layers,
                batch_first=True,
                dropout=dropout if layers > 1 else 0.0,
            )
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

        def forward(self, x):
            o, _ = self.rnn(x)
            return self.head(o[:, -1]).squeeze(-1)

    m = RNNReg(
        n_feat=int(ck["n_feat"]),
        hidden=int(ck["hidden"]),
        layers=int(ck["layers"]),
        dropout=float(ck["dropout"]),
        kind=str(ck["kind"]),
    )
    m.load_state_dict(ck["state_dict"])
    return m


def fetch_power_daily(lat: float, lon: float, start: str, end: str, timeout: float = 30.0) -> pd.DataFrame:
    """Descarga diaria desde NASA POWER API (reutilizado de disaster_core/series.py)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    parts = []
    cur = s
    with requests.Session() as session:
        while cur <= e:
            nxt = min(cur + pd.DateOffset(years=1) - pd.Timedelta(days=1), e)
            params = {
                "parameters": ",".join(POWER_RENAME),
                "community": "AG",
                "longitude": lon,
                "latitude": lat,
                "start": cur.strftime("%Y%m%d"),
                "end": nxt.strftime("%Y%m%d"),
                "format": "JSON",
            }
            resp = session.get(POWER_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            d = pd.DataFrame(payload["properties"]["parameter"])
            d.index = pd.to_datetime(d.index, format="%Y%m%d")
            d.index.name = "fecha"
            parts.append(d.replace(-999, np.nan).rename(columns=POWER_RENAME)[COLS])
            cur = nxt + pd.Timedelta(days=1)
    df = pd.concat(parts).sort_index()
    return df.loc[~df.index.duplicated()]


def limpiar_causal(df: pd.DataFrame, limit: int = 3) -> pd.DataFrame:
    """Frecuencia diaria + ffill causal (máx. `limit` días), sin usar datos futuros."""
    return df.asfreq("D").ffill(limit=limit)


def add_season(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["doy_sin"] = np.sin(2 * np.pi * d.index.dayofyear / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d.index.dayofyear / 365.25)
    return d


def contexto_desde_serie(
    df: pd.DataFrame,
    clim: dict,
    modelo_pred_mm: Optional[float],
    umbral_riesgo_mm: Optional[float],
    hoy: Optional[dt.date] = None,
) -> dict:
    """Resume lluvia acumulada reciente y estimación de horizonte del modelo."""
    hoy = hoy or dt.date.today()
    ult = df.dropna(subset=["precip_mm"]).index.max()
    p3 = float(df.precip_mm.loc[:ult].tail(3).sum())
    p7 = float(df.precip_mm.loc[:ult].tail(7).sum())
    c = clim[str(ult.month)]
    if p3 >= c["p3"]["q95"] or p7 >= c["p7"]["q95"]:
        nivel = "muy_alta"
    elif p3 >= c["p3"]["q90"] or p7 >= c["p7"]["q90"]:
        nivel = "alta"
    elif p3 >= c["p3"]["q50"] or p7 >= c["p7"]["q50"]:
        nivel = "normal"
    else:
        nivel = "baja"

    supera_umbral = None
    if modelo_pred_mm is not None and umbral_riesgo_mm is not None:
        supera_umbral = bool(modelo_pred_mm >= umbral_riesgo_mm)
        if supera_umbral and NIVEL_ORDEN.index(nivel) < NIVEL_ORDEN.index("alta"):
            nivel = "alta"

    rh7 = float(df.humedad_pct.loc[:ult].tail(7).mean())
    return {
        "disponible": True,
        "fuente": FUENTE_NASA,
        "ultimo_dato": str(ult.date()),
        "dias_de_retraso_respecto_a_hoy": (hoy - ult.date()).days,
        "precip_3d_mm": round(p3, 1),
        "precip_7d_mm": round(p7, 1),
        "lluvia_reciente_nivel": nivel,
        "ambiente_seco": bool(nivel == "baja" and rh7 <= c["rh_q25"]),
        "humedad_media_7d_pct": round(rh7, 1),
        "modelo_pred_3d_mm": None if modelo_pred_mm is None else round(float(modelo_pred_mm), 1),
        "umbral_riesgo_mm": None if umbral_riesgo_mm is None else round(float(umbral_riesgo_mm), 1),
        "supera_umbral_modelo": supera_umbral,
        "ubicacion_referencia_entrenamiento": JUNIN_REFERENCE_COORDS,
    }


def _load_timeseries_bundle(manager: ModelManager) -> _LoadedEntry:
    try:
        import torch
    except ImportError as exc:
        raise ModelUnavailableError(
            "weather_timeseries",
            f"Falta torch para el módulo meteorológico: {exc}",
            how_to_fix="Instala torch en el entorno virtual.",
        ) from exc

    p = manager.ensure_zip_component("serie_temporal", "timeseries/model.pt", "weather_timeseries")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    device = torch.device(manager.settings.device if manager.settings.device == "cuda" and torch.cuda.is_available() else "cpu")
    model = build_rnn_from_checkpoint(ck).eval().to(device)
    bundle = {"model": model, "checkpoint": ck, "device": device}
    return _LoadedEntry(value=bundle, metadata={"path": str(p)})


class WeatherAnalyzer:
    """Contexto meteorológico basado en NASA POWER + RNNReg (timeseries/model.pt)."""

    def __init__(self, manager: ModelManager, fetcher=fetch_power_daily):
        self.manager = manager
        self.fetcher = fetcher
        self._series_cache: Dict[tuple, tuple[dt.datetime, pd.DataFrame]] = {}
        self._cache_lock = threading.Lock()

    def analyze(
        self,
        lat: float,
        lon: float,
        *,
        event_time: Optional[str] = None,
        parsed_date: Optional[dt.datetime] = None,
    ) -> ModalityAnalysisResult:
        import torch

        note = MODEL_BENCHMARK_NOTES["weather_timeseries"]
        loc = LocationPoint(lat=lat, lon=lon)
        model_desc = ModelDescriptor(
            name=note["model_name"],
            version=note["version"],
            architecture=note["architecture"],
            dataset=note["dataset"],
            dataset_split=note["split"],
        )

        try:
            entry = self.manager.get_or_load("weather_timeseries", lambda: _load_timeseries_bundle(self.manager))
        except ModelUnavailableError as exc:
            return ModalityAnalysisResult(
                analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
                modality="weather_timeseries",
                task="precipitation_context_forecast",
                status="unavailable",
                prediction=None,
                confidence=None,
                event_time=event_time,
                location=loc,
                model=model_desc,
                evidence_ref=f"nasa_power:{lat:.4f},{lon:.4f}",
                verification_status="pendiente",
                warnings=["Contexto meteorológico aparte; nunca confirma ni descarta un reporte."],
                limitations=[note["limitation"]],
                error=AnalysisErrorInfo(code="MODEL_UNAVAILABLE", message=str(exc)),
            )

        b = entry.value
        ck = b["checkpoint"]
        model = b["model"]
        device = b["device"]

        fin = parsed_date.date() if parsed_date else dt.date.today()
        cache_key = (round(lat, 2), round(lon, 2), str(fin))

        try:
            with self._cache_lock:
                cached = self._series_cache.get(cache_key)
            if cached and (now_utc_naive() - cached[0]).total_seconds() < 6 * 3600:
                df_clean = cached[1]
            else:
                ini = fin - dt.timedelta(days=60)
                df_raw = self.fetcher(
                    lat,
                    lon,
                    ini.strftime("%Y%m%d"),
                    fin.strftime("%Y%m%d"),
                    timeout=self.manager.settings.power_timeout_s,
                )
                df_clean = limpiar_causal(df_raw)
                with self._cache_lock:
                    self._series_cache[cache_key] = (now_utc_naive(), df_clean)
        except Exception as exc:
            return ModalityAnalysisResult(
                analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
                modality="weather_timeseries",
                task="precipitation_context_forecast",
                status="unavailable",
                prediction=None,
                confidence=None,
                event_time=event_time,
                location=loc,
                model=model_desc,
                evidence_ref=f"nasa_power:{lat:.4f},{lon:.4f}",
                verification_status="pendiente",
                warnings=[
                    "No se pudo consultar NASA POWER (requiere conexión a internet y disponibilidad del servicio).",
                    "No se generó ninguna predicción meteorológica simulada.",
                ],
                limitations=[note["limitation"]],
                error=AnalysisErrorInfo(
                    code="WEATHER_SERVICE_UNAVAILABLE",
                    message=f"Fallo al consultar NASA POWER: {type(exc).__name__}: {str(exc)[:180]}",
                ),
            )

        df_valid = df_clean.dropna(subset=["precip_mm"])
        window = int(ck["window"])
        if len(df_valid) < window:
            return ModalityAnalysisResult(
                analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
                modality="weather_timeseries",
                task="precipitation_context_forecast",
                status="unavailable",
                prediction=None,
                confidence=None,
                event_time=event_time,
                location=loc,
                model=model_desc,
                evidence_ref=f"nasa_power:{lat:.4f},{lon:.4f}",
                verification_status="pendiente",
                warnings=["Datos insuficientes en NASA POWER para completar la ventana requerida de 14 días."],
                limitations=[note["limitation"]],
                error=AnalysisErrorInfo(
                    code="INSUFFICIENT_WEATHER_DATA",
                    message=f"Se requieren {window} días válidos; disponibles: {len(df_valid)}.",
                ),
            )

        d_season = add_season(df_valid)
        win = d_season[ck["feats"]].tail(window)
        if win.isna().any().any():
            return ModalityAnalysisResult(
                analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
                modality="weather_timeseries",
                task="precipitation_context_forecast",
                status="unavailable",
                prediction=None,
                confidence=None,
                event_time=event_time,
                location=loc,
                model=model_desc,
                evidence_ref=f"nasa_power:{lat:.4f},{lon:.4f}",
                verification_status="pendiente",
                warnings=["La ventana más reciente de NASA POWER contiene valores faltantes sin relleno causal."],
                limitations=[note["limitation"]],
                error=AnalysisErrorInfo(
                    code="INSUFFICIENT_WEATHER_DATA",
                    message="La ventana más reciente tiene valores NaN en variables meteorológicas.",
                ),
            )

        x = ((win.values - np.array(ck["scaler_mean"], dtype=np.float32)) / np.array(ck["scaler_scale"], dtype=np.float32)).astype("float32")
        with torch.no_grad():
            y_log1p = float(model(torch.tensor(x).unsqueeze(0).to(device)).item())
        pred_mm = float(max(np.expm1(y_log1p), 0.0))

        ctx = contexto_desde_serie(df_valid, ck["clim"], pred_mm, float(ck["risk_thr"]), hoy=fin)
        ctx["checkpoint_kind"] = str(ck["kind"])
        ctx["window_days"] = window
        ctx["horizon_days"] = int(ck.get("horizon", 3))
        ctx["variables"] = list(ck["feats"])

        return ModalityAnalysisResult(
            analysis_id=f"AN-{uuid.uuid4().hex[:8].upper()}",
            modality="weather_timeseries",
            task="precipitation_context_forecast",
            status="executed",
            prediction=ctx,
            confidence=None,  # Serie temporal de regresión: no aplica confianza de clasificación
            event_time=event_time,
            location=loc,
            model=model_desc,
            evidence_ref=f"nasa_power:{lat:.4f},{lon:.4f} (hasta {ctx['ultimo_dato']})",
            verification_status="pendiente",
            warnings=[
                "Contexto meteorológico aparte; NO confirma ni descarta un evento reportado.",
                "Rejilla NASA POWER (~0.5°x0.625°, ~50 km) con latencia de varios días: la estimación a 3 días parte del último dato disponible.",
            ],
            limitations=[
                note["limitation"],
                f"Referencia de entrenamiento: {JUNIN_REFERENCE_COORDS['label']} ({JUNIN_REFERENCE_COORDS['lat']}, {JUNIN_REFERENCE_COORDS['lon']}).",
            ],
        )
