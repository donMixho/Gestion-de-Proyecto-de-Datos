"""
Vocabulario clínico compartido por la app y el informe PDF.

Traduce los códigos del dataset (UCI) a texto legible en español, para que la
pantalla y el PDF digan exactamente lo mismo.
"""
from __future__ import annotations

import math

from src.data_prep import GRUPOS_ICD9, agrupar_icd9
from src.predict import ETIQUETAS_VARIABLES

TIPOS_INGRESO = {
    1: "Emergencia", 2: "Urgente", 3: "Electivo", 4: "Recién nacido",
    5: "No disponible", 6: "Sin dato", 7: "Centro de trauma", 8: "No mapeado",
}
DESTINOS_ALTA = {
    1: "Domicilio", 2: "Traslado a hospital de corta estancia",
    3: "Centro de enfermería especializada", 4: "Centro de cuidados intermedios",
    5: "Otra institución de hospitalización", 6: "Domicilio con atención domiciliaria",
    7: "Alta voluntaria (contra consejo médico)", 8: "Domicilio con terapia IV",
    18: "Sin dato", 22: "Rehabilitación", 23: "Hospital de larga estancia",
    24: "Centro de enfermería (Medicaid)", 25: "No mapeado", 28: "Hospital psiquiátrico",
}
EDADES = [f"[{a}-{a + 10})" for a in range(0, 100, 10)]
RECOMENDACION = {
    "Alto": "Seguimiento intensivo: contactar al paciente tras el alta y agendar un control temprano.",
    "Medio": "Control preventivo: programar un recordatorio y un control de seguimiento.",
    "Bajo": "Alta estándar: continuar con el seguimiento habitual.",
}
RAZAS = ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Desconocido"]

# Etiquetas de las columnas crudas de entrada (las de ETIQUETAS_VARIABLES son las transformadas).
ETIQUETAS_ENTRADA = {
    **ETIQUETAS_VARIABLES,
    "diag_1": "Diagnóstico principal (ICD-9)",
    "A1Cresult": "Resultado HbA1c",
    "max_glu_serum": "Glucosa sérica máxima",
}

_TRADUCCIONES = {
    "gender": {"Female": "Femenino", "Male": "Masculino"},
    "insulin": {"No": "No usa", "Steady": "Dosis estable", "Up": "Dosis aumentada", "Down": "Dosis reducida"},
    "change": {"No": "No", "Ch": "Sí"},
    "diabetesMed": {"Yes": "Sí", "No": "No"},
    "race": {"Caucasian": "Caucásica", "AfricanAmerican": "Afroamericana", "Hispanic": "Hispana",
             "Asian": "Asiática", "Other": "Otra"},
    "A1Cresult": {"None": "No realizada", "Norm": "Normal"},
    "max_glu_serum": {"None": "No realizada", "Norm": "Normal"},
}


def es_vacio(valor) -> bool:
    return valor is None or (isinstance(valor, float) and math.isnan(valor)) or str(valor).strip() in ("", "?", "nan")


def etiqueta(variable: str) -> str:
    return ETIQUETAS_ENTRADA.get(variable, variable)


def valor_legible(variable: str, valor) -> str:
    """Traduce el valor interno de una variable a texto clínico legible."""
    if es_vacio(valor) and variable not in ("A1Cresult", "max_glu_serum"):
        return "Sin dato"
    v = str(valor)
    try:
        if variable == "admission_type_id":
            return TIPOS_INGRESO.get(int(float(v)), v)
        if variable == "discharge_disposition_id":
            return DESTINOS_ALTA.get(int(float(v)), f"Código {v}")
    except ValueError:
        return v
    if variable == "diag_1_grupo":
        return GRUPOS_ICD9.get(v, (v,))[0].split(" (")[0]
    if variable == "diag_1":
        return f"{v} · {GRUPOS_ICD9[agrupar_icd9(v)][0].split(' (')[0]}"
    if variable in ("A1C_realizado", "glucosa_serica_realizada"):
        return "Sí" if v == "1" else "No"
    if variable == "age":
        return v.replace("[", "").replace(")", "").replace("-", " a ") + " años"
    return _TRADUCCIONES.get(variable, {}).get(v, v)
