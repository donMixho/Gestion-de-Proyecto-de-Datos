"""
Pruebas de humo de la app Streamlit: cada vista se ejecuta sin excepciones.

Usa el AppTest de Streamlit (sin navegador). Ejecutar:  python -m pytest
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
VISTAS = ["Inicio", "Evaluación Individual", "Predicción por Lotes", "Métricas y Auditoría"]


def _abrir(vista: str) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(vista).run()
    return at


@pytest.mark.parametrize("vista", VISTAS)
def test_vista_carga_sin_errores(vista):
    at = _abrir(vista)
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_evaluacion_individual_calcula_riesgo():
    at = _abrir("Evaluación Individual")
    next(b for b in at.button if b.label == "Calcular riesgo").click().run()
    assert not at.exception, at.exception
    assert any("Diagnóstico principal" in c.value for c in at.caption)


def test_evaluacion_individual_con_diagnostico_interrogacion():
    at = _abrir("Evaluación Individual")
    next(t for t in at.text_input if "ICD-9" in t.label).set_value("?")
    next(b for b in at.button if b.label == "Calcular riesgo").click().run()
    assert not at.exception, at.exception
    assert any("Diagnóstico principal: Desconocido" in c.value for c in at.caption)


def test_prediccion_por_lotes_no_muestra_identificadores(monkeypatch):
    """RNF-03: un CSV con patient_nbr/encounter_id no los muestra en la tabla (ni en la descarga, que usa la misma tabla)."""
    import src.data_prep as data_prep
    leer_original = data_prep.leer_csv

    def leer_con_identificadores(ruta):
        df = leer_original(ruta)
        df.insert(0, "encounter_id", range(800_000_001, 800_000_001 + len(df)))
        df.insert(0, "patient_nbr", range(700_000_001, 700_000_001 + len(df)))
        return df

    monkeypatch.setattr(data_prep, "leer_csv", leer_con_identificadores)
    at = _abrir("Predicción por Lotes")
    next(b for b in at.button if "ejemplo" in b.label).click().run()
    assert not at.exception, at.exception
    tabla = at.dataframe[0].value
    assert not {"patient_nbr", "encounter_id"} & set(tabla.columns)
    assert tabla["id_anonimo"].str.fullmatch(r"Paciente_\d{3}").all()
    assert not tabla.astype(str).isin([str(v) for v in range(700_000_001, 700_000_051)]).any().any()
    assert any("RNF-03" in aviso.value for aviso in at.info)


def test_prediccion_por_lotes_con_ejemplo():
    at = _abrir("Predicción por Lotes")
    next(b for b in at.button if "ejemplo" in b.label).click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert len(at.dataframe) >= 1
