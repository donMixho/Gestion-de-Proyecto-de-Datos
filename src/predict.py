"""
Inferencia: predicción individual y por lotes (CSV) con el pipeline entrenado.

Uso desde terminal:
    python -m src.predict data/ejemplos/ejemplo_lote.csv resultados.csv

Uso desde Python:
    from src.predict import predecir_individual, predecir_lote, explicar_prediccion
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

if __package__ in (None, ""):  # permite `python src/predict.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from src.data_prep import (
    CATEGORICAS, COLUMNAS_ENTRADA, IDS_NO_READMISIBLES, RAIZ,
    agregar_features, leer_csv,
)

DIR_MODELOS = RAIZ / "models"

# Nombres legibles de las variables del modelo (para gráficos y tablas clínicas).
ETIQUETAS_VARIABLES = {
    "time_in_hospital": "Días de hospitalización",
    "num_lab_procedures": "N.º de exámenes de laboratorio",
    "num_procedures": "N.º de procedimientos",
    "num_medications": "N.º de medicamentos",
    "number_outpatient": "Visitas ambulatorias previas",
    "number_emergency": "Visitas a urgencias previas",
    "number_inpatient": "Hospitalizaciones previas",
    "number_diagnoses": "N.º de diagnósticos",
    "race": "Raza / etnia",
    "gender": "Sexo",
    "age": "Edad",
    "admission_type_id": "Tipo de ingreso",
    "discharge_disposition_id": "Destino al alta",
    "insulin": "Insulina",
    "change": "Cambio de medicación",
    "diabetesMed": "Medicación antidiabética",
    "diag_1_grupo": "Diagnóstico principal (grupo ICD-9)",
    "A1C_realizado": "HbA1c realizada",
    "glucosa_serica_realizada": "Glucosa sérica realizada",
}

# Un riesgo "Medio" empieza a la mitad del umbral optimizado.
FACTOR_RIESGO_MEDIO = 0.5

# RNF-03 (anonimización): columnas que identifican a un paciente o una atención.
# Nunca salen en los resultados; se reemplazan por un índice anónimo.
COLUMNAS_IDENTIFICADORAS = ("patient_nbr", "encounter_id")
COLUMNA_ID_ANONIMO = "id_anonimo"


class ArtefactosNoEncontrados(FileNotFoundError):
    pass


@lru_cache(maxsize=1)
def cargar_artefactos() -> dict:
    """Carga (una sola vez) el pipeline entrenado y el umbral óptimo."""
    ruta_modelo = DIR_MODELOS / "model_pipeline.joblib"
    ruta_umbral = DIR_MODELOS / "optimal_threshold.json"
    if not ruta_modelo.exists() or not ruta_umbral.exists():
        raise ArtefactosNoEncontrados(
            "No se encontró el modelo entrenado. Ejecuta primero: python -m src.train")
    with open(ruta_umbral, encoding="utf-8") as f:
        umbral = float(json.load(f)["umbral_optimo"])
    return {"pipeline": joblib.load(ruta_modelo), "umbral": umbral}


def clasificar_riesgo(prob: float, umbral: float) -> str:
    """Bajo / Medio / Alto según el umbral optimizado (F2)."""
    if prob >= umbral:
        return "Alto"
    if prob >= umbral * FACTOR_RIESGO_MEDIO:
        return "Medio"
    return "Bajo"


def columnas_identificadoras(df: pd.DataFrame) -> list[str]:
    """Columnas de `df` que identifican pacientes o atenciones (sin importar mayúsculas ni espacios)."""
    return [c for c in df.columns if str(c).strip().lower() in COLUMNAS_IDENTIFICADORAS]


def validar_entrada(df: pd.DataFrame) -> None:
    faltantes = [c for c in COLUMNAS_ENTRADA if c not in df.columns]
    if faltantes:
        raise ValueError("Faltan columnas en los datos: " + ", ".join(faltantes))


# ---------------------------------------------------------------------------
# Predicción
# ---------------------------------------------------------------------------
def predecir_lote(df: pd.DataFrame) -> pd.DataFrame:
    """
    Devuelve una copia ANONIMIZADA de `df` (RNF-03) con estas columnas nuevas:
    id_anonimo (Paciente_001, ... en el orden de las filas de entrada), probabilidad_readmision,
    riesgo (Bajo/Medio/Alto), alerta (1 si prob >= umbral) y observacion.
    `patient_nbr` y `encounter_id` se eliminan: el equipo clínico vuelve al paciente con su
    propio archivo (Paciente_007 = fila 7 del archivo cargado).
    Los pacientes fallecidos/en hospicio se marcan en `observacion`
    (no pueden ser readmitidos; el modelo no se entrenó con ellos).
    """
    validar_entrada(df)
    art = cargar_artefactos()
    prob = art["pipeline"].predict_proba(df[COLUMNAS_ENTRADA])[:, 1]

    out = df.drop(columns=columnas_identificadoras(df) + [c for c in [COLUMNA_ID_ANONIMO] if c in df])
    digitos = max(3, len(str(len(df))))
    out.insert(0, COLUMNA_ID_ANONIMO, [f"Paciente_{i:0{digitos}d}" for i in range(1, len(df) + 1)])
    out["probabilidad_readmision"] = np.round(prob, 4)
    out["riesgo"] = [clasificar_riesgo(p, art["umbral"]) for p in prob]
    out["alerta"] = (prob >= art["umbral"]).astype(int)
    no_aplica = pd.to_numeric(df["discharge_disposition_id"], errors="coerce").isin(IDS_NO_READMISIBLES)
    out["observacion"] = np.where(no_aplica, "Alta por fallecimiento/hospicio: no aplica", "")
    return out


def predecir_individual(paciente: dict) -> dict:
    """Predice un paciente (diccionario con las columnas de entrada)."""
    fila = pd.DataFrame([paciente])
    res = predecir_lote(fila).iloc[0]
    return {
        "probabilidad": float(res["probabilidad_readmision"]),
        "riesgo": res["riesgo"],
        "alerta": bool(res["alerta"]),
        "umbral": cargar_artefactos()["umbral"],
        "observacion": res["observacion"],
    }


def predecir_csv(ruta_entrada, ruta_salida=None) -> pd.DataFrame:
    """Lee un CSV de pacientes, calcula el riesgo y opcionalmente lo guarda."""
    resultado = predecir_lote(leer_csv(ruta_entrada))
    if ruta_salida is not None:
        resultado.to_csv(ruta_salida, index=False, encoding="utf-8-sig")
    return resultado


# ---------------------------------------------------------------------------
# Explicabilidad
# ---------------------------------------------------------------------------
def importancia_global() -> pd.DataFrame:
    """
    Importancia global de cada variable original (ganancia total de XGBoost,
    sumada sobre sus columnas one-hot y normalizada a 100 %).
    Columnas: variable, importancia (en %), ordenado de mayor a menor.
    """
    pipe = cargar_artefactos()["pipeline"]
    nombres = pipe.named_steps["prep"].named_steps["columnas"].get_feature_names_out()
    # Ganancia total por columna (las claves del booster son 'f0', 'f1', ...).
    ganancia = pipe.named_steps["modelo"].get_booster().get_score(importance_type="total_gain")
    por_variable: dict[str, float] = {}
    for i, nombre in enumerate(nombres):
        var = _variable_original(nombre)
        por_variable[var] = por_variable.get(var, 0.0) + float(ganancia.get(f"f{i}", 0.0))
    tabla = pd.DataFrame({"variable": list(por_variable),
                          "importancia": np.array(list(por_variable.values())) * 100})
    tabla["importancia"] /= tabla["importancia"].sum() / 100
    return tabla.sort_values("importancia", ascending=False).reset_index(drop=True)


def _variable_original(nombre_transformado: str) -> str:
    """'cat__insulin_Up' -> 'insulin' ; 'num__time_in_hospital' -> 'time_in_hospital'."""
    _, resto = nombre_transformado.split("__", 1)
    if nombre_transformado.startswith("cat__"):
        candidatas = [c for c in CATEGORICAS if resto.startswith(c + "_")]
        return max(candidatas, key=len)
    return resto


def explicar_prediccion(paciente: dict, top: int = 8) -> pd.DataFrame:
    """
    Contribución de cada variable a la predicción de UN paciente, en escala
    log-odds (valores de Shapley exactos de XGBoost, `pred_contribs`).
    Positivo = empuja hacia mayor riesgo; negativo = hacia menor riesgo.
    Devuelve columnas: variable, valor, contribucion (ordenado por |contribución|).
    """
    pipe = cargar_artefactos()["pipeline"]
    fila = pd.DataFrame([paciente])[COLUMNAS_ENTRADA]
    prep, modelo = pipe.named_steps["prep"], pipe.named_steps["modelo"]

    X = prep.transform(fila)
    contribs = modelo.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
    nombres = prep.named_steps["columnas"].get_feature_names_out()

    valores = agregar_features(fila).iloc[0]
    por_variable: dict[str, float] = {}
    for nombre, c in zip(nombres, contribs):
        var = _variable_original(nombre)
        por_variable[var] = por_variable.get(var, 0.0) + float(c)

    tabla = pd.DataFrame({
        "variable": list(por_variable),
        "valor": [str(valores[v]) for v in por_variable],
        "contribucion": list(por_variable.values()),
    })
    orden = tabla["contribucion"].abs().sort_values(ascending=False).index
    return tabla.loc[orden].head(top).reset_index(drop=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Uso: python -m src.predict entrada.csv [salida.csv]")
        sys.exit(1)
    entrada = sys.argv[1]
    salida = sys.argv[2] if len(sys.argv) > 2 else "resultados_riesgo.csv"
    res = predecir_csv(entrada, salida)
    print(res["riesgo"].value_counts().to_string())
    print(f"Resultados guardados en {salida}")
