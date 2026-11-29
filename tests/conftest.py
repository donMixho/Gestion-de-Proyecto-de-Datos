"""
Configuración común de pytest.

Las pruebas nunca deben tocar la base real de Firestore, aunque exista firebase_credentials.json
en la raíz del proyecto: FASE2_FORZAR_LOCAL=1 hace que obtener_repositorio() use siempre el modo
local JSON. Las pruebas que validan el respaldo ante fallas de Firestore quitan esta variable.
"""
import pytest


@pytest.fixture(autouse=True)
def _sin_firestore_real(monkeypatch):
    monkeypatch.setenv("FASE2_FORZAR_LOCAL", "1")
