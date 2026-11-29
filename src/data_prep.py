"""
Preparación de datos: descarga, limpieza, partición por paciente e ingeniería
de características para predecir readmisión hospitalaria <30 días
(dataset Diabetes 130-US Hospitals, UCI).

Las funciones de características viven aquí (y no en un script ejecutable) para
que `joblib` pueda cargar `models/model_pipeline.joblib` desde cualquier lugar:
el pickle guarda la referencia `src.data_prep.agregar_features`.

Uso:  python -m src.data_prep      (descarga y resume el dataset)
"""
from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Rutas y constantes
# ---------------------------------------------------------------------------
RANDOM_STATE = 42

RAIZ = Path(__file__).resolve().parent.parent
DIR_DATOS = RAIZ / "data" / "raw"
RUTA_CSV = DIR_DATOS / "diabetic_data.csv"
URL_ZIP = ("https://archive.ics.uci.edu/static/public/296/"
           "diabetes+130-us+hospitals+for+years+1999-2008.zip")

# discharge_disposition_id que NO pueden generar una readmisión:
#   11 = Fallecido | 19, 20, 21 = Fallecido (variantes)
#   13 = Hospicio en casa | 14 = Hospicio en centro médico
IDS_NO_READMISIBLES = [11, 13, 14, 19, 20, 21]

NUMERICAS = [
    "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_outpatient", "number_emergency",
    "number_inpatient", "number_diagnoses",
]
CATEGORICAS = [
    "race", "gender", "age",
    "admission_type_id", "discharge_disposition_id",
    "insulin", "change", "diabetesMed",
    "diag_1_grupo",
]
BINARIAS = ["A1C_realizado", "glucosa_serica_realizada"]

# Grupos ICD-9 de `diag_1` en lenguaje clínico: nombre -> (descripción, rango ICD-9).
GRUPOS_ICD9 = {
    "Circulatorio": ("Enfermedades circulatorias (insuficiencia cardiaca, hipertensión, infarto)", "390-459, 785"),
    "Respiratorio": ("Enfermedades respiratorias (neumonía, EPOC, asma)", "460-519, 786"),
    "Digestivo": ("Enfermedades digestivas (gastroenteritis, colecistitis, hemorragia digestiva)", "520-579, 787"),
    "Diabetes": ("Diabetes mellitus y complicaciones (cetoacidosis, neuropatía, etc.)", "250.xx"),
    "Lesiones": ("Lesiones, fracturas e intoxicaciones", "800-999"),
    "Musculoesqueletico": ("Enfermedades musculoesqueléticas (artrosis, dorsalgia)", "710-739"),
    "Genitourinario": ("Enfermedades genitourinarias (insuficiencia renal, infección urinaria)", "580-629, 788"),
    "Neoplasias": ("Tumores / cáncer", "140-239"),
    "Otro": ("Otras causas (incluye códigos V y E)", "resto"),
    "Desconocido": ("Sin diagnóstico registrado", "-"),
}

# Marcas de dato ausente fuera de leer_csv: "?" (formato UCI) o texto vacío (formularios).
# "None" NO es ausente: en A1Cresult / max_glu_serum significa "examen no realizado".
MARCAS_FALTANTE = ["?", ""]

# Columnas crudas que el modelo necesita recibir (formato del CSV original).
COLUMNAS_ENTRADA = [
    "race", "gender", "age", "admission_type_id", "discharge_disposition_id",
    "insulin", "change", "diabetesMed", "diag_1", "A1Cresult", "max_glu_serum",
] + NUMERICAS


# ---------------------------------------------------------------------------
# Descarga y carga
# ---------------------------------------------------------------------------
def descargar_datos(forzar: bool = False) -> Path:
    """Descarga y descomprime el dataset de la UCI si todavía no existe."""
    if RUTA_CSV.exists() and not forzar:
        return RUTA_CSV
    DIR_DATOS.mkdir(parents=True, exist_ok=True)
    ruta_zip = DIR_DATOS / "dataset_diabetes.zip"
    print(f"Descargando dataset desde {URL_ZIP} ...")
    urllib.request.urlretrieve(URL_ZIP, ruta_zip)
    with zipfile.ZipFile(ruta_zip) as z:
        z.extractall(DIR_DATOS)
    os.remove(ruta_zip)
    return RUTA_CSV


def leer_csv(ruta) -> pd.DataFrame:
    """
    Lee un CSV con el formato del dataset original.
    `keep_default_na=False` evita que el texto "None" (examen no realizado) se
    convierta en nulo: solo "?" se trata como dato faltante.
    """
    return pd.read_csv(ruta, na_values=["?"], keep_default_na=False, low_memory=False)


def cargar_datos() -> pd.DataFrame:
    return leer_csv(descargar_datos())


# ---------------------------------------------------------------------------
# Limpieza y prevención de leakage
# ---------------------------------------------------------------------------
def preparar_dataset(df_raw: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    - Excluye fallecidos y hospicio (no pueden ser readmitidos; dejarlos sesgaría
      el modelo hacia "no readmisión" por una razón no predecible clínicamente).
    - Crea `target_readmission` = 1 si readmitted == "<30", 0 en otro caso.
    """
    df = df_raw[~df_raw["discharge_disposition_id"].isin(IDS_NO_READMISIBLES)].copy()
    df["target_readmission"] = (df["readmitted"] == "<30").astype(int)
    if verbose:
        print(f"Excluidos por fallecimiento/hospicio: {len(df_raw) - len(df)} de {len(df_raw)}")
        print(f"Pacientes únicos: {df['patient_nbr'].nunique()} | Encuentros: {len(df)}")
        print(f"Prevalencia de readmisión <30d: {df['target_readmission'].mean():.3f}")
    return df


def particionar_por_paciente(df: pd.DataFrame, verbose: bool = True):
    """
    60 % train / 20 % val / 20 % test, estratificado por target y AGRUPADO por
    `patient_nbr`: un mismo paciente nunca cae en dos particiones.
    Devuelve tres arreglos de índices posicionales (train, val, test).
    """
    y = df["target_readmission"].values
    grupos = df["patient_nbr"].values
    idx = np.arange(len(df))

    # 5 folds -> 1 fold = 20 % para test
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    idx_trval, idx_test = next(sgkf.split(idx, y, grupos))

    # 4 folds sobre el 80 % restante -> 1 fold = 20 % del total para validación
    sgkf2 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=RANDOM_STATE)
    tr, va = next(sgkf2.split(idx_trval, y[idx_trval], grupos[idx_trval]))
    idx_train, idx_val = idx_trval[tr], idx_trval[va]

    pacientes = {n: set(grupos[i]) for n, i in
                 [("train", idx_train), ("val", idx_val), ("test", idx_test)]}
    assert not (pacientes["train"] & pacientes["val"]), "Fuga: pacientes en train y val"
    assert not (pacientes["train"] & pacientes["test"]), "Fuga: pacientes en train y test"
    assert not (pacientes["val"] & pacientes["test"]), "Fuga: pacientes en val y test"

    if verbose:
        print("OK: ningún paciente aparece en más de una partición.")
        for nombre, i in [("train", idx_train), ("val", idx_val), ("test", idx_test)]:
            print(f"  {nombre:5s}: {len(i):6d} filas | {len(pacientes[nombre]):6d} pacientes | "
                  f"prevalencia {y[i].mean():.3f}")
    return idx_train, idx_val, idx_test


# ---------------------------------------------------------------------------
# Ingeniería de características
# ---------------------------------------------------------------------------
def agrupar_icd9(codigo) -> str:
    """Agrupa un código ICD-9 en una categoría clínica amplia (Strack et al., 2014)."""
    if pd.isna(codigo) or str(codigo).strip() in MARCAS_FALTANTE:
        return "Desconocido"
    s = str(codigo).strip()
    if s.startswith("250"):
        return "Diabetes"
    if s.startswith(("V", "E")):
        return "Otro"
    try:
        n = float(s)
    except ValueError:
        return "Otro"
    if 390 <= n <= 459 or n == 785:
        return "Circulatorio"
    if 460 <= n <= 519 or n == 786:
        return "Respiratorio"
    if 520 <= n <= 579 or n == 787:
        return "Digestivo"
    if 800 <= n <= 999:
        return "Lesiones"
    if 710 <= n <= 739:
        return "Musculoesqueletico"
    if 580 <= n <= 629 or n == 788:
        return "Genitourinario"
    if 140 <= n <= 239:
        return "Neoplasias"
    return "Otro"


def _fue_realizado(serie: pd.Series) -> pd.Series:
    """1 si el examen se hizo. En el CSV 'None' (o nulo) significa 'no realizado'."""
    return (serie.notna() & (serie.astype(str) != "None")).astype(int)


def agregar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Transformación SIN estado (no aprende nada de los datos): es segura dentro
    del Pipeline porque no puede filtrar información de test hacia train.
    """
    # Datos que no pasan por leer_csv (formulario, dict, CSV ajeno) pueden traer "?"
    # o vacíos: se tratan igual que en entrenamiento (nulos). No altera los datos UCI.
    df = df.mask(df.isin(MARCAS_FALTANTE))
    out = pd.DataFrame(index=df.index)
    for c in NUMERICAS:
        out[c] = pd.to_numeric(df[c], errors="coerce")

    out["race"] = df["race"].fillna("Desconocido").astype(str)
    for c in ["gender", "age", "insulin", "change", "diabetesMed"]:
        out[c] = df[c].astype(str)

    # Los ids son códigos, no cantidades: se tratan como categorías.
    out["admission_type_id"] = df["admission_type_id"].astype(str)
    out["discharge_disposition_id"] = df["discharge_disposition_id"].astype(str)

    out["diag_1_grupo"] = df["diag_1"].map(agrupar_icd9)

    # weight / max_glu_serum / A1Cresult tienen >80 % de "no realizado":
    # se reducen a un indicador binario "examen realizado / no realizado".
    out["A1C_realizado"] = _fue_realizado(df["A1Cresult"])
    out["glucosa_serica_realizada"] = _fue_realizado(df["max_glu_serum"])
    return out


def construir_preprocesador() -> Pipeline:
    """Ingeniería de características + ColumnTransformer. Se ajusta solo con train."""
    columnas = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputar", SimpleImputer(strategy="median")),
                ("escalar", StandardScaler()),
            ]), NUMERICAS),
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=20), CATEGORICAS),
            ("bin", "passthrough", BINARIAS),
        ],
        remainder="drop",
    )
    return Pipeline([
        ("features", FunctionTransformer(agregar_features)),
        ("columnas", columnas),
    ])


if __name__ == "__main__":
    datos = preparar_dataset(cargar_datos())
    particionar_por_paciente(datos)
