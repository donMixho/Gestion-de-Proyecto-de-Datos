"""
Pruebas del pipeline de readmisión <30 días.

    a) agrupar_icd9: grupos clínicos y datos ausentes (nulo, "?", vacío).
    b) particionar_por_paciente: 0 pacientes compartidos entre train, val y test.
    c) src.predict: predicción individual y por lotes, también con "None" y "?".

Ejecutar desde la raíz del proyecto:  python -m pytest
La prueba sobre el dataset real se omite si data/raw/diabetic_data.csv no existe.
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_prep import (
    COLUMNAS_ENTRADA, RUTA_CSV, agrupar_icd9, leer_csv, particionar_por_paciente,
    preparar_dataset,
)
from src.predict import (
    cargar_artefactos, explicar_prediccion, predecir_csv, predecir_individual, predecir_lote,
)

RAIZ = Path(__file__).resolve().parent.parent
RUTA_EJEMPLO = RAIZ / "data" / "ejemplos" / "ejemplo_lote.csv"
RIESGOS = {"Bajo", "Medio", "Alto"}


# ---------------------------------------------------------------------------
# a) Agrupación ICD-9
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("codigo, grupo", [
    # Circulatorio: 390-459 y 785
    ("390", "Circulatorio"), ("414", "Circulatorio"), ("428", "Circulatorio"),
    ("459", "Circulatorio"), ("785", "Circulatorio"),
    # Respiratorio: 460-519 y 786
    ("460", "Respiratorio"), ("486", "Respiratorio"), ("491.21", "Respiratorio"),
    ("519", "Respiratorio"), ("786", "Respiratorio"),
    # Diabetes: 250.xx
    ("250", "Diabetes"), ("250.01", "Diabetes"), ("250.83", "Diabetes"),
    # Fuera de los rangos anteriores
    ("389", "Otro"), ("V57", "Otro"), ("E888", "Otro"),
])
def test_agrupar_icd9_grupos_clinicos(codigo, grupo):
    assert agrupar_icd9(codigo) == grupo


@pytest.mark.parametrize("ausente", [None, np.nan, "?", " ? ", ""])
def test_agrupar_icd9_ausentes_son_desconocido(ausente):
    assert agrupar_icd9(ausente) == "Desconocido"


def test_leer_csv_convierte_interrogacion_en_nulo_y_conserva_none():
    texto = "diag_1,A1Cresult\n?,None\n428,>8\n"
    df = leer_csv(io.StringIO(texto))
    assert pd.isna(df.loc[0, "diag_1"])
    assert df.loc[0, "A1Cresult"] == "None"  # "None" = examen no realizado, no es nulo
    assert [agrupar_icd9(c) for c in df["diag_1"]] == ["Desconocido", "Circulatorio"]


# ---------------------------------------------------------------------------
# b) Partición agrupada por paciente
# ---------------------------------------------------------------------------
def _verificar_sin_fuga(df: pd.DataFrame, idx_train, idx_val, idx_test) -> None:
    pacientes = {n: set(df["patient_nbr"].to_numpy()[i]) for n, i in
                 [("train", idx_train), ("val", idx_val), ("test", idx_test)]}
    assert len(pacientes["train"] & pacientes["val"]) == 0
    assert len(pacientes["train"] & pacientes["test"]) == 0
    assert len(pacientes["val"] & pacientes["test"]) == 0
    # Cada fila queda en exactamente una partición.
    todos = np.concatenate([idx_train, idx_val, idx_test])
    assert len(todos) == len(df) == len(np.unique(todos))


def _dataset_sintetico(n_pacientes: int = 3000, semilla: int = 0) -> pd.DataFrame:
    """Pacientes con 1 a 4 encuentros cada uno y ~11 % de positivos, como el dataset real."""
    rng = np.random.default_rng(semilla)
    pacientes = np.repeat(np.arange(n_pacientes), rng.integers(1, 5, n_pacientes))
    return pd.DataFrame({"patient_nbr": pacientes,
                         "target_readmission": (rng.random(len(pacientes)) < 0.114).astype(int)})


def test_particion_sintetica_sin_pacientes_compartidos():
    df = _dataset_sintetico()
    idx_train, idx_val, idx_test = particionar_por_paciente(df, verbose=False)
    _verificar_sin_fuga(df, idx_train, idx_val, idx_test)
    n = len(df)
    for idx, esperado in [(idx_train, 0.6), (idx_val, 0.2), (idx_test, 0.2)]:
        assert abs(len(idx) / n - esperado) < 0.03
        # Estratificada: la prevalencia se mantiene en cada partición.
        assert abs(df["target_readmission"].to_numpy()[idx].mean() - df["target_readmission"].mean()) < 0.02


def test_particion_es_determinista():
    df = _dataset_sintetico()
    a, b = particionar_por_paciente(df, verbose=False), particionar_por_paciente(df, verbose=False)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


@pytest.fixture(scope="module")
def dataset_real() -> pd.DataFrame:
    if not RUTA_CSV.exists():
        pytest.skip("Falta data/raw/diabetic_data.csv (se descarga con: python -m src.train)")
    return preparar_dataset(leer_csv(RUTA_CSV), verbose=False)


def test_particion_dataset_real_sin_pacientes_compartidos(dataset_real):
    idx_train, idx_val, idx_test = particionar_por_paciente(dataset_real, verbose=False)
    _verificar_sin_fuga(dataset_real, idx_train, idx_val, idx_test)
    with open(RAIZ / "models" / "metrics_report.json", encoding="utf-8") as f:
        filas = json.load(f)["datos"]["filas"]
    assert (len(idx_train), len(idx_val), len(idx_test)) == (filas["train"], filas["val"], filas["test"])


# ---------------------------------------------------------------------------
# c) Predicción individual y por lotes
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def lote_ejemplo() -> pd.DataFrame:
    return leer_csv(RUTA_EJEMPLO)


@pytest.fixture
def paciente(lote_ejemplo) -> dict:
    return lote_ejemplo.iloc[0][COLUMNAS_ENTRADA].to_dict()


def _verificar_resultado(res: dict) -> None:
    assert 0.0 <= res["probabilidad"] <= 1.0
    assert res["riesgo"] in RIESGOS
    assert res["alerta"] == (res["riesgo"] == "Alto")  # alerta <=> probabilidad >= umbral


def test_prediccion_individual_valida(paciente):
    res = predecir_individual(paciente)
    _verificar_resultado(res)
    assert res["umbral"] == pytest.approx(cargar_artefactos()["umbral"])


@pytest.mark.parametrize("campo, valor", [
    ("A1Cresult", "None"), ("max_glu_serum", "None"),             # examen no realizado
    ("diag_1", "?"), ("race", "?"), ("gender", "?"), ("insulin", "?"),
    ("admission_type_id", "?"), ("discharge_disposition_id", "?"),
    ("time_in_hospital", "?"), ("number_inpatient", "?"),         # numéricas -> imputación
    ("diag_1", None), ("race", None), ("num_medications", None),
])
def test_prediccion_individual_tolera_none_e_interrogacion(paciente, campo, valor):
    _verificar_resultado(predecir_individual({**paciente, campo: valor}))


def test_prediccion_individual_con_todo_ausente(paciente):
    _verificar_resultado(predecir_individual({c: "?" for c in paciente}))


@pytest.mark.parametrize("campo", ["diag_1", "race", "time_in_hospital"])
def test_interrogacion_equivale_a_nulo(paciente, campo):
    """'?' debe tratarse igual que en entrenamiento, donde leer_csv lo convierte en nulo."""
    con_interrogacion = predecir_individual({**paciente, campo: "?"})["probabilidad"]
    con_nulo = predecir_individual({**paciente, campo: np.nan})["probabilidad"]
    assert con_interrogacion == pytest.approx(con_nulo)


def test_prediccion_lote_ejemplo(lote_ejemplo):
    res = predecir_lote(lote_ejemplo)
    assert len(res) == len(lote_ejemplo) == 50
    assert {"probabilidad_readmision", "riesgo", "alerta", "observacion"} <= set(res.columns)
    assert res["probabilidad_readmision"].between(0, 1).all()
    assert set(res["riesgo"]) <= RIESGOS
    assert (res["alerta"] == (res["riesgo"] == "Alto").astype(int)).all()


def test_prediccion_lote_csv_con_none_e_interrogacion(lote_ejemplo):
    sucio = lote_ejemplo.head(10).astype(object)  # permite mezclar "?" con números
    sucio["A1Cresult"] = "None"
    sucio.loc[[0, 1], "diag_1"] = "?"
    sucio.loc[2, "race"] = "?"
    sucio.loc[3, "time_in_hospital"] = "?"
    sucio.loc[4, ["diag_1", "race", "gender", "num_lab_procedures"]] = "?"
    # Igual que la app: el usuario sube un CSV y se lee con leer_csv.
    res = predecir_lote(leer_csv(io.StringIO(sucio.to_csv(index=False))))
    assert len(res) == 10
    assert res["probabilidad_readmision"].notna().all()
    assert res["probabilidad_readmision"].between(0, 1).all()


def test_prediccion_lote_marca_fallecidos(lote_ejemplo):
    lote = lote_ejemplo.head(3).copy()
    lote.loc[0, "discharge_disposition_id"] = 11  # 11 = fallecido
    res = predecir_lote(lote)
    assert res.loc[0, "observacion"] != ""
    assert (res.loc[1:, "observacion"] == "").all()


def test_prediccion_lote_falla_con_columnas_faltantes(lote_ejemplo):
    with pytest.raises(ValueError, match="time_in_hospital"):
        predecir_lote(lote_ejemplo.drop(columns=["time_in_hospital"]))


# ---------------------------------------------------------------------------
# RNF-03: la salida por lotes nunca expone identificadores
# ---------------------------------------------------------------------------
IDENTIFICADORES = {"patient_nbr", "encounter_id"}


def _con_identificadores(lote: pd.DataFrame, nombres=("patient_nbr", "encounter_id")) -> pd.DataFrame:
    """Agrega columnas identificadoras con valores únicos fáciles de rastrear."""
    lote = lote.head(12).copy()
    for k, nombre in enumerate(nombres):
        lote.insert(k, nombre, 900_000_000 + 100_000 * k + np.arange(len(lote)))
    return lote


def _sin_identificadores(res: pd.DataFrame, valores_id) -> None:
    assert not [c for c in res.columns if str(c).strip().lower() in IDENTIFICADORES]
    celdas = set(res.astype(str).to_numpy().ravel())
    assert not {str(v) for v in valores_id} & celdas  # ningún valor identificador en ninguna celda


@pytest.mark.parametrize("nombres", [("patient_nbr", "encounter_id"), ("Patient_Nbr", " ENCOUNTER_ID ")])
def test_prediccion_lote_no_expone_identificadores(lote_ejemplo, nombres):
    lote = _con_identificadores(lote_ejemplo, nombres)
    res = predecir_lote(lote)
    _sin_identificadores(res, lote[list(nombres)].to_numpy().ravel())
    assert list(res["id_anonimo"]) == [f"Paciente_{i:03d}" for i in range(1, 13)]
    # Quitar los identificadores no cambia las predicciones.
    sin_ids = predecir_lote(lote_ejemplo.head(12))
    assert res["probabilidad_readmision"].tolist() == sin_ids["probabilidad_readmision"].tolist()


def test_csv_descargado_no_contiene_identificadores(lote_ejemplo, tmp_path):
    entrada, salida = tmp_path / "lote.csv", tmp_path / "resultados.csv"
    lote = _con_identificadores(lote_ejemplo)
    lote.to_csv(entrada, index=False)
    predecir_csv(entrada, salida)
    texto = salida.read_text(encoding="utf-8-sig")
    assert "patient_nbr" not in texto and "encounter_id" not in texto
    assert not any(str(v) in texto for v in lote[["patient_nbr", "encounter_id"]].to_numpy().ravel())


def test_formato_original_uci_no_expone_identificadores(dataset_real):
    muestra = dataset_real.head(200)  # formato de diabetic_data.csv, con patient_nbr y encounter_id
    res = predecir_lote(muestra)
    _sin_identificadores(res, muestra[["patient_nbr", "encounter_id"]].to_numpy().ravel())
    assert res["id_anonimo"].is_unique and res["id_anonimo"].iloc[0] == "Paciente_001"


def test_explicacion_individual(paciente):
    tabla = explicar_prediccion(paciente, top=6)
    assert list(tabla.columns) == ["variable", "valor", "contribucion"]
    assert len(tabla) == 6
    assert tabla["contribucion"].abs().is_monotonic_decreasing


# ---------------------------------------------------------------------------
# Coherencia de los artefactos con el reporte oficial
# ---------------------------------------------------------------------------
def test_artefactos_coherentes_con_metrics_report():
    """Recalcula recall/precisión de test desde las probabilidades guardadas."""
    with open(RAIZ / "models" / "metrics_report.json", encoding="utf-8") as f:
        reporte = json.load(f)
    umbral = cargar_artefactos()["umbral"]
    assert umbral == pytest.approx(reporte["umbral_optimo"], abs=5e-5)

    ev = pd.read_csv(RAIZ / "models" / "eval_predictions.csv")
    test = ev[ev["split"] == "test"]
    pred = test["proba_xgboost"] >= umbral
    y = test["y_true"] == 1
    oficial = reporte["metricas_modelo_final_test"]
    assert int((pred & y).sum()) == oficial["matriz_confusion"]["TP"]
    assert int((pred & ~y).sum()) == oficial["matriz_confusion"]["FP"]
    assert (pred & y).sum() / y.sum() == pytest.approx(oficial["recall"], abs=5e-5)
