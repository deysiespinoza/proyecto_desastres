"""Persistencia y autenticación de operadores con Supabase Auth + PostgREST + RLS.

Principios de seguridad:
  - Usa exclusivamente NEXT_PUBLIC_SUPABASE_URL y NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY.
  - NO requiere service_role key ni desactiva RLS.
  - Toda operación sobre reportes envía el JWT del operador autenticado en
    Authorization: Bearer <access_token> para que Postgres RLS valide auth.uid().
  - Nunca registra credenciales, tokens ni contenido íntegro de reportes en logs.
"""
from __future__ import annotations

import datetime as dt
import threading
import uuid
from typing import Any, Dict, List, Optional, Protocol

import httpx

from .config import ACADEMIC_DISCLAIMER, Settings, get_settings
from .schemas import OperatorSessionOut, ReportOut


class AuthError(RuntimeError):
    """Error de autenticación o permisos de operador (HTTP 401/403)."""

    def __init__(self, message: str, status_code: int = 401):
        super().__init__(message)
        self.status_code = status_code


class PersistenceError(RuntimeError):
    """Error de comunicación o configuración con Supabase."""

    def __init__(self, message: str, status_code: int = 503):
        super().__init__(message)
        self.status_code = status_code


class ReportNotFoundError(KeyError):
    """Reporte no encontrado."""


class ReportRepository(Protocol):
    def is_configured(self) -> bool: ...
    def authenticate_operator(self, email: str, password: str) -> OperatorSessionOut: ...
    def verify_operator_token(self, access_token: str) -> OperatorSessionOut: ...
    def create_report(self, report: ReportOut, operator: OperatorSessionOut, access_token: str) -> ReportOut: ...
    def list_reports(
        self,
        access_token: str,
        *,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 50,
    ) -> List[ReportOut]: ...
    def get_report(self, report_id: str, access_token: str) -> Optional[ReportOut]: ...
    def list_map_reports(
        self,
        access_token: str,
        *,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[ReportOut]: ...
    def update_verification(
        self,
        report_id: str,
        new_status: str,
        note: Optional[str],
        operator: OperatorSessionOut,
        access_token: str,
    ) -> ReportOut: ...
    def get_audit_log(self, report_id: str, access_token: str) -> List[Dict[str, Any]]: ...


def new_report_id() -> str:
    now = dt.datetime.now(dt.timezone.utc)
    return f"SNT-{now:%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"


def _row_to_report(row: Dict[str, Any]) -> ReportOut:
    lat = row.get("lat")
    lon = row.get("lon")
    location = {"lat": lat, "lon": lon} if (lat is not None and lon is not None) else None
    return ReportOut(
        id=row["id"],
        created_at=str(row["created_at"]),
        event_time=str(row["event_time"]) if row.get("event_time") else None,
        location=location,
        input_summary=row.get("input_summary") or {},
        modalities_executed=row.get("modalities_executed") or [],
        modalities_skipped=row.get("modalities_skipped") or [],
        modality_results=row.get("modality_results") or [],
        fusion_summary=row["fusion_summary"],
        weather_context=row.get("weather_context"),
        experimental_priority=row.get("experimental_priority", "informativa"),
        verification_status=row.get("verification_status", "pendiente"),
        verified_by_name=row.get("verified_by_name"),
        verified_at=str(row["verified_at"]) if row.get("verified_at") else None,
        operator_note=row.get("operator_note"),
        model_manifest=row.get("model_manifest") or {},
        academic_disclaimer=ACADEMIC_DISCLAIMER,
        is_synthetic_demo=False,
    )


class SupabaseReportRepository:
    """Repositorio sobre Supabase Auth + PostgREST ejecutando consultas con el JWT del operador."""

    def __init__(self, settings: Optional[Settings] = None, timeout: float = 15.0):
        self.settings = settings or get_settings()
        self.timeout = timeout

    def is_configured(self) -> bool:
        return bool(self.settings.supabase_url and self.settings.supabase_publishable_key)

    def _require_configured(self) -> None:
        if not self.is_configured():
            raise PersistenceError(
                "Supabase no está configurado (faltan NEXT_PUBLIC_SUPABASE_URL o NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY).",
                status_code=503,
            )

    def _base_headers(self, access_token: Optional[str] = None) -> Dict[str, str]:
        headers = {
            "apikey": self.settings.supabase_publishable_key,
            "Content-Type": "application/json",
        }
        if access_token:
            headers["Authorization"] = f"Bearer {access_token}"
        return headers

    def _check_operator_record(self, user: Dict[str, Any], access_token: str) -> tuple[bool, Optional[str]]:
        app_meta = user.get("app_metadata") or {}
        if app_meta.get("role") == "operator":
            display = (user.get("user_metadata") or {}).get("display_name") or user.get("email")
            return True, display

        uid = user.get("id")
        if not uid:
            return False, None
        url = f"{self.settings.supabase_url}/rest/v1/sentinel_operators"
        params = {"user_id": f"eq.{uid}", "is_active": "eq.true", "select": "display_name,is_active"}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(url, headers=self._base_headers(access_token), params=params)
            if r.status_code == 200:
                rows = r.json()
                if rows:
                    return True, rows[0].get("display_name") or user.get("email")
            return False, None
        except httpx.HTTPError as exc:
            raise PersistenceError(f"Error de red verificando operador en Supabase: {type(exc).__name__}", 503) from exc

    def authenticate_operator(self, email: str, password: str) -> OperatorSessionOut:
        self._require_configured()
        url = f"{self.settings.supabase_url}/auth/v1/token?grant_type=password"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.post(
                    url,
                    headers=self._base_headers(),
                    json={"email": email.strip(), "password": password},
                )
        except httpx.HTTPError as exc:
            raise PersistenceError(f"No se pudo contactar Supabase Auth: {type(exc).__name__}", 503) from exc

        if r.status_code in (400, 401):
            raise AuthError("Credenciales inválidas en Supabase Auth.", status_code=401)
        if r.status_code >= 400:
            raise PersistenceError(f"Supabase Auth devolvió HTTP {r.status_code}.", status_code=503)

        data = r.json()
        access_token = data.get("access_token")
        user = data.get("user") or {}
        if not access_token or not user.get("id"):
            raise AuthError("Respuesta de sesión incompleta de Supabase Auth.", status_code=401)

        is_op, display_name = self._check_operator_record(user, access_token)
        if not is_op:
            raise AuthError(
                "Cuenta autenticada, pero no tiene rol de operador autorizado en SENTINEL.",
                status_code=403,
            )

        return OperatorSessionOut(
            authenticated=True,
            is_operator=True,
            user_id=user["id"],
            email=user.get("email"),
            display_name=display_name,
            access_token=access_token,
            message="Sesión de operador verificada.",
        )

    def verify_operator_token(self, access_token: str) -> OperatorSessionOut:
        self._require_configured()
        if not access_token:
            raise AuthError("Se requiere token Bearer de operador.", status_code=401)
        url = f"{self.settings.supabase_url}/auth/v1/user"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(url, headers=self._base_headers(access_token))
        except httpx.HTTPError as exc:
            raise PersistenceError(f"No se pudo validar sesión en Supabase Auth: {type(exc).__name__}", 503) from exc

        if r.status_code in (401, 403):
            raise AuthError("Token de sesión inválido o expirado.", status_code=401)
        if r.status_code >= 400:
            raise PersistenceError(f"Error consultando Supabase Auth (HTTP {r.status_code}).", status_code=503)

        user = r.json()
        is_op, display_name = self._check_operator_record(user, access_token)
        if not is_op:
            raise AuthError("El usuario autenticado no posee rol de operador autorizado.", status_code=403)

        return OperatorSessionOut(
            authenticated=True,
            is_operator=True,
            user_id=user.get("id"),
            email=user.get("email"),
            display_name=display_name,
            access_token=None,
            message="Operador autorizado.",
        )

    def _raise_for_postgrest(self, resp: httpx.Response, default_msg: str) -> None:
        if resp.status_code in (401, 403):
            raise AuthError("Operación denegada por RLS o credenciales de operador.", status_code=resp.status_code)
        if resp.status_code >= 400:
            raise PersistenceError(f"{default_msg} (HTTP {resp.status_code}).", status_code=503)

    def create_report(self, report: ReportOut, operator: OperatorSessionOut, access_token: str) -> ReportOut:
        self._require_configured()
        url = f"{self.settings.supabase_url}/rest/v1/sentinel_reports"
        headers = {**self._base_headers(access_token), "Prefer": "return=representation"}
        payload = {
            "id": report.id,
            "created_at": report.created_at,
            "created_by": operator.user_id,
            "event_time": report.event_time,
            "lat": report.location.lat if report.location else None,
            "lon": report.location.lon if report.location else None,
            "input_summary": report.input_summary,
            "modalities_executed": report.modalities_executed,
            "modalities_skipped": report.modalities_skipped,
            "modality_results": [m.model_dump() for m in report.modality_results],
            "fusion_summary": report.fusion_summary.model_dump(),
            "weather_context": report.weather_context.model_dump() if report.weather_context else None,
            "experimental_priority": report.experimental_priority,
            "verification_status": "pendiente",
            "model_manifest": report.model_manifest,
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise PersistenceError(f"Error de red guardando reporte en Supabase: {type(exc).__name__}", 503) from exc

        self._raise_for_postgrest(r, "No se pudo guardar el reporte en Supabase")
        rows = r.json()
        return _row_to_report(rows[0])

    def list_reports(
        self,
        access_token: str,
        *,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 50,
    ) -> List[ReportOut]:
        self._require_configured()
        url = f"{self.settings.supabase_url}/rest/v1/sentinel_reports"
        params: List[tuple[str, str]] = [
            ("select", "*"),
            ("order", "created_at.desc"),
            ("limit", str(int(limit))),
        ]
        if status:
            params.append(("verification_status", f"eq.{status}"))
        if date_from:
            params.append(("created_at", f"gte.{date_from}"))
        if date_to:
            params.append(("created_at", f"lte.{date_to}"))

        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(url, headers=self._base_headers(access_token), params=params)
        except httpx.HTTPError as exc:
            raise PersistenceError(f"Error de red consultando reportes: {type(exc).__name__}", 503) from exc

        self._raise_for_postgrest(r, "Error consultando reportes")
        return [_row_to_report(row) for row in r.json()]

    def get_report(self, report_id: str, access_token: str) -> Optional[ReportOut]:
        self._require_configured()
        url = f"{self.settings.supabase_url}/rest/v1/sentinel_reports"
        params = {"id": f"eq.{report_id}", "select": "*", "limit": "1"}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(url, headers=self._base_headers(access_token), params=params)
        except httpx.HTTPError as exc:
            raise PersistenceError(f"Error de red obteniendo reporte: {type(exc).__name__}", 503) from exc

        self._raise_for_postgrest(r, "Error obteniendo reporte")
        rows = r.json()
        return _row_to_report(rows[0]) if rows else None

    def list_map_reports(
        self,
        access_token: str,
        *,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[ReportOut]:
        self._require_configured()
        url = f"{self.settings.supabase_url}/rest/v1/sentinel_reports"
        params: List[tuple[str, str]] = [
            ("select", "*"),
            ("lat", "not.is.null"),
            ("lon", "not.is.null"),
            ("order", "created_at.desc"),
            ("limit", "100"),
        ]
        if status:
            params.append(("verification_status", f"eq.{status}"))
        if date_from:
            params.append(("created_at", f"gte.{date_from}"))
        if date_to:
            params.append(("created_at", f"lte.{date_to}"))

        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(url, headers=self._base_headers(access_token), params=params)
        except httpx.HTTPError as exc:
            raise PersistenceError(f"Error de red consultando mapa: {type(exc).__name__}", 503) from exc

        self._raise_for_postgrest(r, "Error consultando reportes geolocalizados")
        return [_row_to_report(row) for row in r.json()]

    def update_verification(
        self,
        report_id: str,
        new_status: str,
        note: Optional[str],
        operator: OperatorSessionOut,
        access_token: str,
    ) -> ReportOut:
        current = self.get_report(report_id, access_token)
        if current is None:
            raise ReportNotFoundError(report_id)

        now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
        url = f"{self.settings.supabase_url}/rest/v1/sentinel_reports"
        headers = {**self._base_headers(access_token), "Prefer": "return=representation"}
        patch_payload = {
            "verification_status": new_status,
            "verified_by": operator.user_id,
            "verified_by_name": operator.display_name or operator.email,
            "verified_at": now_iso,
            "operator_note": note,
        }
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.patch(url, headers=headers, params={"id": f"eq.{report_id}"}, json=patch_payload)
                self._raise_for_postgrest(r, "No se pudo actualizar la verificación")
                rows = r.json()
                if not rows:
                    raise ReportNotFoundError(report_id)

                audit_url = f"{self.settings.supabase_url}/rest/v1/sentinel_report_audits"
                audit_payload = {
                    "report_id": report_id,
                    "changed_at": now_iso,
                    "operator_id": operator.user_id,
                    "operator_name": operator.display_name or operator.email or "operador",
                    "previous_status": current.verification_status,
                    "new_status": new_status,
                    "note": note,
                }
                ra = client.post(audit_url, headers=self._base_headers(access_token), json=audit_payload)
                self._raise_for_postgrest(ra, "Verificación actualizada pero falló el registro en bitácora")
        except httpx.HTTPError as exc:
            raise PersistenceError(f"Error de red actualizando verificación: {type(exc).__name__}", 503) from exc

        return _row_to_report(rows[0])

    def get_audit_log(self, report_id: str, access_token: str) -> List[Dict[str, Any]]:
        self._require_configured()
        url = f"{self.settings.supabase_url}/rest/v1/sentinel_report_audits"
        params = {"report_id": f"eq.{report_id}", "select": "*", "order": "changed_at.desc"}
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.get(url, headers=self._base_headers(access_token), params=params)
        except httpx.HTTPError as exc:
            raise PersistenceError(f"Error de red consultando bitácora: {type(exc).__name__}", 503) from exc

        self._raise_for_postgrest(r, "Error consultando bitácora")
        return r.json()


class InMemoryReportRepository:
    """Repositorio en memoria con simulación estricta de Auth + RLS para pruebas automatizadas."""

    def __init__(self, valid_tokens: Optional[Dict[str, OperatorSessionOut]] = None):
        self._lock = threading.Lock()
        self._reports: Dict[str, ReportOut] = {}
        self._audits: Dict[str, List[Dict[str, Any]]] = {}
        self._tokens: Dict[str, OperatorSessionOut] = dict(valid_tokens or {})
        self._credentials: Dict[str, tuple[str, OperatorSessionOut]] = {}

    def register_operator(self, email: str, password: str, token: str, *, is_operator: bool = True, name: str = "Operador Prueba"):
        sess = OperatorSessionOut(
            authenticated=True,
            is_operator=is_operator,
            user_id=f"uid-{uuid.uuid4().hex[:8]}",
            email=email,
            display_name=name,
            access_token=token,
            message="Sesión simulada.",
        )
        self._tokens[token] = sess
        self._credentials[email] = (password, sess)

    def is_configured(self) -> bool:
        return True

    def authenticate_operator(self, email: str, password: str) -> OperatorSessionOut:
        rec = self._credentials.get(email)
        if not rec or rec[0] != password:
            raise AuthError("Credenciales inválidas.", status_code=401)
        sess = rec[1]
        if not sess.is_operator:
            raise AuthError("Sin rol de operador.", status_code=403)
        return sess

    def verify_operator_token(self, access_token: str) -> OperatorSessionOut:
        if not access_token or access_token not in self._tokens:
            raise AuthError("Token inválido o ausente.", status_code=401)
        sess = self._tokens[access_token]
        if not sess.is_operator:
            raise AuthError("Usuario autenticado sin rol de operador (RLS).", status_code=403)
        return sess

    def create_report(self, report: ReportOut, operator: OperatorSessionOut, access_token: str) -> ReportOut:
        self.verify_operator_token(access_token)
        stored = report.model_copy(update={"verification_status": "pendiente"})
        with self._lock:
            self._reports[stored.id] = stored
        return stored

    def list_reports(
        self,
        access_token: str,
        *,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        limit: int = 50,
    ) -> List[ReportOut]:
        self.verify_operator_token(access_token)
        with self._lock:
            rows = list(self._reports.values())
        rows.sort(key=lambda r: r.created_at, reverse=True)
        if status:
            rows = [r for r in rows if r.verification_status == status]
        if date_from:
            rows = [r for r in rows if r.created_at >= date_from]
        if date_to:
            rows = [r for r in rows if r.created_at <= date_to]
        return rows[:limit]

    def get_report(self, report_id: str, access_token: str) -> Optional[ReportOut]:
        self.verify_operator_token(access_token)
        with self._lock:
            return self._reports.get(report_id)

    def list_map_reports(
        self,
        access_token: str,
        *,
        status: Optional[str] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[ReportOut]:
        rows = self.list_reports(access_token, status=status, date_from=date_from, date_to=date_to, limit=200)
        return [r for r in rows if r.location is not None]

    def update_verification(
        self,
        report_id: str,
        new_status: str,
        note: Optional[str],
        operator: OperatorSessionOut,
        access_token: str,
    ) -> ReportOut:
        self.verify_operator_token(access_token)
        with self._lock:
            cur = self._reports.get(report_id)
            if cur is None:
                raise ReportNotFoundError(report_id)
            now_iso = dt.datetime.now(dt.timezone.utc).isoformat()
            updated = cur.model_copy(
                update={
                    "verification_status": new_status,
                    "verified_by_name": operator.display_name or operator.email,
                    "verified_at": now_iso,
                    "operator_note": note,
                }
            )
            self._reports[report_id] = updated
            self._audits.setdefault(report_id, []).insert(
                0,
                {
                    "report_id": report_id,
                    "changed_at": now_iso,
                    "operator_name": operator.display_name or operator.email,
                    "previous_status": cur.verification_status,
                    "new_status": new_status,
                    "note": note,
                },
            )
            return updated

    def get_audit_log(self, report_id: str, access_token: str) -> List[Dict[str, Any]]:
        self.verify_operator_token(access_token)
        with self._lock:
            if report_id not in self._reports:
                raise ReportNotFoundError(report_id)
            return list(self._audits.get(report_id, []))
