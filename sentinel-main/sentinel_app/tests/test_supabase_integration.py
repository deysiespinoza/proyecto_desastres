"""Pruebas opcionales de integración contra Supabase real.

Desactivadas por defecto. Para ejecutarlas, define explícitamente:
  SENTINEL_RUN_SUPABASE_TESTS=1
  SENTINEL_TEST_OPERATOR_EMAIL=<correo_operador>
  SENTINEL_TEST_OPERATOR_PASSWORD=<clave_operador>
"""
from __future__ import annotations

import os
import pytest

from sentinel.persistence import AuthError, SupabaseReportRepository

RUN_REAL = os.environ.get("SENTINEL_RUN_SUPABASE_TESTS") == "1"


@pytest.mark.skipif(not RUN_REAL, reason="Requiere SENTINEL_RUN_SUPABASE_TESTS=1 y credenciales explícitas.")
def test_supabase_operator_auth_and_rls_roundtrip():
    email = os.environ.get("SENTINEL_TEST_OPERATOR_EMAIL", "")
    password = os.environ.get("SENTINEL_TEST_OPERATOR_PASSWORD", "")
    if not email or not password:
        pytest.skip("Faltan SENTINEL_TEST_OPERATOR_EMAIL o SENTINEL_TEST_OPERATOR_PASSWORD.")

    repo = SupabaseReportRepository()
    assert repo.is_configured()
    sess = repo.authenticate_operator(email, password)
    assert sess.is_operator and sess.access_token

    # Un token inválido debe ser rechazado por Auth/RLS
    with pytest.raises(AuthError):
        repo.list_reports("token-invalido")
