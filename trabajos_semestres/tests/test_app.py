"""
Pruebas de humo de la app Streamlit (Fase 2): cada vista de cada rol se ejecuta sin excepciones.

Usa el AppTest de Streamlit (sin navegador) y una base local temporal (FASE2_RUTA_LOCAL),
para no modificar data/fase2_pacientes.json. Ejecutar:  python -m pytest
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")
VISTAS_JEFE = ["Resumen y KPIs", "Asignación de Pacientes", "Auditoría del Equipo"]
VISTAS_TPA = ["Mis Pacientes Asignados", "Evaluar Paciente con ML", "Generar Informe PDF"]


@pytest.fixture(autouse=True)
def base_temporal(tmp_path, monkeypatch):
    monkeypatch.setenv("FASE2_RUTA_LOCAL", str(tmp_path / "fase2_pacientes.json"))


def _sin_errores(at: AppTest) -> None:
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def _boton(at: AppTest, texto: str):
    return next(b for b in at.button if texto in b.label)


def _abrir_jefe(vista: str = VISTAS_JEFE[0]) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    _boton(at, "Entrar como Jefe Clínico").click().run()
    if vista != VISTAS_JEFE[0]:
        at.radio(key="nav_jefe").set_value(vista).run()
    return at


def _abrir_trabajador(vista: str = VISTAS_TPA[0], usuario: str = "tpa-01") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    _boton(at, "Entrar como Trabajador Post-Alta").click().run()  # entra con el primer trabajador
    at.session_state["usuario_id"] = usuario
    at.run()
    if vista != VISTAS_TPA[0]:
        at.sidebar.radio(key="nav_tpa").set_value(vista).run()
    return at


def test_pantalla_de_acceso_ofrece_los_dos_roles():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    _sin_errores(at)
    etiquetas = [b.label for b in at.button]
    assert "Entrar como Jefe Clínico" in etiquetas
    assert "Entrar como Trabajador Post-Alta" in etiquetas
    assert not at.sidebar.radio  # sin menú lateral antes de elegir rol


@pytest.mark.parametrize("vista", VISTAS_JEFE)
def test_vistas_del_jefe_cargan_sin_errores(vista):
    at = _abrir_jefe(vista)
    _sin_errores(at)
    assert not at.sidebar.radio, "El jefe clínico navega con el menú superior, no con la barra lateral"
    assert at.radio(key="nav_jefe").options == VISTAS_JEFE


KPIS_JEFE = ("Total pacientes en seguimiento", "% contactados a tiempo", "Riesgo alto sin contactar",
             "Cerrados sin reingreso", "Reingresos confirmados")


def _html(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def test_jefe_ve_las_cinco_tarjetas_kpi_con_semaforo():
    at = _abrir_jefe()
    html = _html(at)
    for kpi in KPIS_JEFE:
        assert kpi in html
    # El total en seguimiento es volumen informativo: tarjeta neutra, solo texto negro y sin símbolo.
    tarjeta_total = next(m.value for m in at.markdown if "Total pacientes en seguimiento" in m.value)
    assert "kpi-neutro" in tarjeta_total
    assert "#15803D" not in tarjeta_total and "#DC2626" not in tarjeta_total
    assert "✓" not in tarjeta_total and "▲" not in tarjeta_total
    # Datos de demostración: hay riesgo alto sin contactar (rojo ▲) y cierres sin reingreso (verde ✓).
    alto = next(m.value for m in at.markdown if "Riesgo alto sin contactar" in m.value and "kpi" in m.value)
    assert "kpi-malo" in alto and "#DC2626" in alto and "▲" in alto
    cerrados = next(m.value for m in at.markdown if "Cerrados sin reingreso" in m.value)
    assert "kpi-bueno" in cerrados and "#15803D" in cerrados and "✓" in cerrados


def test_auditoria_del_modelo_usa_el_semaforo_de_kpi():
    """Regresión: vista_metricas pasaba la tupla antigua (nivel, texto) a _kpi y lanzaba KeyError."""
    at = _abrir_jefe("Auditoría del Equipo")
    _sin_errores(at)
    recall = next(m.value for m in at.markdown if "readmisiones detectadas" in m.value and "kpi" in m.value)
    assert "kpi-bueno" in recall and "Cumple la meta" in recall  # recall 77,5 % en el umbral óptimo
    for etiqueta in ("alertas que son reales", "prioriza el Recall", "falsos negativos"):
        tarjeta = next(m.value for m in at.markdown if etiqueta in m.value)
        assert "kpi-neutro" in tarjeta


def test_dashboard_jefe_tiene_tres_graficos_y_un_solo_control():
    at = _abrir_jefe()
    _sin_errores(at)
    graficos = at.get("plotly_chart")
    assert len(graficos) == 3
    # «Menos es más»: sin filtros múltiples; el único control propio de la vista es Por mes / Por semana.
    assert not at.multiselect and not at.selectbox
    controles = [r for r in at.radio if r.key != "nav_jefe"]
    assert [r.options for r in controles] == [["Por mes", "Por semana"]]


def test_selector_por_semana_recalcula_la_evolucion():
    at = _abrir_jefe()
    at.radio(key="periodo_evolucion").set_value("Por semana").run()
    _sin_errores(at)
    assert len(at.get("plotly_chart")) == 3
    assert any("semana" in m.value for m in at.markdown if "class='cs'" in m.value)


@pytest.mark.parametrize("vista", VISTAS_TPA)
def test_vistas_del_trabajador_cargan_sin_errores(vista):
    at = _abrir_trabajador(vista)
    _sin_errores(at)
    assert at.sidebar.radio(key="nav_tpa").options == VISTAS_TPA


def test_lote_de_altas_no_muestra_identificadores(monkeypatch):
    """RNF-03: un CSV con patient_nbr/encounter_id (y nombre/RUT) no los muestra en la tabla ni en la descarga."""
    import src.data_prep as data_prep
    leer_original = data_prep.leer_csv

    def leer_con_identificadores(ruta):
        df = leer_original(ruta)
        df.insert(0, "encounter_id", range(800_000_001, 800_000_001 + len(df)))
        df.insert(0, "patient_nbr", range(700_000_001, 700_000_001 + len(df)))
        return df

    monkeypatch.setattr(data_prep, "leer_csv", leer_con_identificadores)
    at = _abrir_jefe("Asignación de Pacientes")
    _boton(at, "altas de ejemplo").click().run()
    _sin_errores(at)
    tabla = at.dataframe[0].value
    assert not {"patient_nbr", "encounter_id", "nombre", "rut", "telefono"} & set(tabla.columns)
    assert tabla["id_anonimo"].str.fullmatch(r"Paciente_\d{3}").all()
    assert not tabla.astype(str).isin([str(v) for v in range(700_000_001, 700_000_051)]).any().any()
    assert any("RNF-03" in aviso.value for aviso in at.info)


def test_jefe_registra_lote_y_asigna_automaticamente():
    at = _abrir_jefe("Asignación de Pacientes")
    _boton(at, "altas de ejemplo").click().run()
    _boton(at, "Registrar 8 altas").click().run()
    _sin_errores(at)
    assert any("8 pacientes registrados" in s.value for s in at.success)
    _boton(at, "Asignar automáticamente").click().run()
    _sin_errores(at)
    assert _boton(at, "Asignar automáticamente").disabled  # ya no quedan pacientes sin responsable


def test_trabajador_registra_seguimiento():
    at = _abrir_trabajador()
    at.checkbox[0].check()  # dentro de un st.form: se envía junto con el botón, en una sola ejecución
    _boton(at, "Guardar seguimiento").click().run()
    _sin_errores(at)
    assert at.checkbox[0].value  # la llamada quedó registrada tras recargar desde la base


def test_trabajador_evalua_y_guarda_en_la_ficha():
    at = _abrir_trabajador("Evaluar Paciente con ML")
    _boton(at, "Calcular riesgo").click().run()
    _sin_errores(at)
    _boton(at, "Guardar evaluación en la ficha").click().run()
    _sin_errores(at)
    assert any("Evaluación guardada" in s.value for s in at.success)


def test_trabajador_evalua_paciente_nuevo_con_diagnostico_interrogacion():
    at = _abrir_trabajador("Evaluar Paciente con ML")
    at.radio(key="eval_origen").set_value("Paciente nuevo").run()
    next(t for t in at.text_input if "ICD-9" in t.label).set_value("?")
    _boton(at, "Calcular riesgo").click().run()
    _sin_errores(at)
    assert any("Diagnóstico principal: Desconocido" in c.value for c in at.caption)
    at.sidebar.radio(key="nav_tpa").set_value("Generar Informe PDF").run()
    _sin_errores(at)
    assert "Última evaluación sin registrar" in at.radio(key="pdf_fuente").options
