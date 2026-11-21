"""
Interfaz web (Streamlit) para el predictor de readmisión hospitalaria <30 días.

Ejecutar desde la raíz del proyecto:
    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    average_precision_score, confusion_matrix, fbeta_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from src.data_prep import COLUMNAS_ENTRADA, GRUPOS_ICD9, agrupar_icd9, leer_csv
from src.predict import (
    ETIQUETAS_VARIABLES, ArtefactosNoEncontrados, cargar_artefactos, explicar_prediccion,
    importancia_global, predecir_individual, predecir_lote,
)

DIR_MODELOS = RAIZ / "models"
RUTA_EJEMPLO = RAIZ / "data" / "ejemplo_lote.csv"

COLOR_RIESGO = {"Alto": "#d62728", "Medio": "#ff9f0e", "Bajo": "#2ca02c"}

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

st.set_page_config(page_title="Riesgo de readmisión", page_icon="🏥", layout="wide")


# ---------------------------------------------------------------------------
# Carga cacheada
# ---------------------------------------------------------------------------
@st.cache_resource
def _artefactos():
    return cargar_artefactos()


@st.cache_data
def _predicciones_eval() -> pd.DataFrame:
    return pd.read_csv(DIR_MODELOS / "eval_predictions.csv")


@st.cache_data
def _reporte() -> dict:
    with open(DIR_MODELOS / "metrics_report.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def _importancia() -> pd.DataFrame:
    return importancia_global()


def _valor_legible(variable: str, valor) -> str:
    """Traduce el valor interno de una variable a texto clínico legible."""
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
    if variable in ("A1C_realizado", "glucosa_serica_realizada"):
        return "Sí" if v == "1" else "No"
    traducciones = {
        "gender": {"Female": "Femenino", "Male": "Masculino"},
        "insulin": {"No": "No usa", "Steady": "Dosis estable", "Up": "Dosis aumentada", "Down": "Dosis reducida"},
        "change": {"No": "No", "Ch": "Sí"},
        "diabetesMed": {"Yes": "Sí", "No": "No"},
    }
    return traducciones.get(variable, {}).get(v, v)


def _badge(riesgo: str) -> str:
    return (f"<div style='background:{COLOR_RIESGO[riesgo]};color:white;padding:14px;"
            f"border-radius:10px;text-align:center;font-size:1.6rem;font-weight:700'>"
            f"Riesgo {riesgo.upper()}</div>")


# ---------------------------------------------------------------------------
# Pestaña 1: evaluación individual
# ---------------------------------------------------------------------------
def pestana_individual(umbral: float) -> None:
    st.subheader("Evaluación clínica individual")
    st.caption("Ingrese los datos del paciente al alta hospitalaria.")

    with st.form("form_paciente"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Datos del paciente**")
            edad = st.selectbox("Edad", EDADES, index=6)
            genero = st.selectbox("Sexo", ["Female", "Male"],
                                  format_func=lambda x: {"Female": "Femenino", "Male": "Masculino"}[x])
            raza = st.selectbox("Raza / etnia",
                                ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Desconocido"])
            diag = st.text_input("Diagnóstico principal (código ICD-9)", value="428",
                                 help="Ej.: 250.83 (diabetes), 428 (insuficiencia cardiaca), 486 (neumonía).")
            with st.expander("Guía de grupos ICD-9"):
                st.caption("El modelo agrupa el código del diagnóstico principal en estas categorías clínicas.")
                st.dataframe(pd.DataFrame(
                    [{"Grupo": k, "Descripción": d, "Códigos ICD-9": r} for k, (d, r) in GRUPOS_ICD9.items()]),
                    width="stretch", hide_index=True)
        with c2:
            st.markdown("**Hospitalización**")
            tipo_ingreso = st.selectbox("Tipo de ingreso", list(TIPOS_INGRESO),
                                        format_func=lambda k: f"{k} - {TIPOS_INGRESO[k]}")
            destino = st.selectbox("Destino al alta", list(DESTINOS_ALTA),
                                   format_func=lambda k: f"{k} - {DESTINOS_ALTA[k]}")
            dias = st.number_input("Días de hospitalización", 1, 14, 4)
            n_lab = st.number_input("N.º de exámenes de laboratorio", 0, 150, 43)
            n_proc = st.number_input("N.º de procedimientos", 0, 6, 1)
            n_med = st.number_input("N.º de medicamentos", 0, 100, 16)
            n_diag = st.number_input("N.º de diagnósticos registrados", 1, 16, 7)
        with c3:
            st.markdown("**Historial y tratamiento**")
            n_amb = st.number_input("Visitas ambulatorias (último año)", 0, 50, 0)
            n_urg = st.number_input("Visitas a urgencias (último año)", 0, 50, 0)
            n_hosp = st.number_input("Hospitalizaciones previas (último año)", 0, 30, 0)
            insulina = st.selectbox("Insulina", ["No", "Steady", "Up", "Down"],
                                    format_func=lambda x: {"No": "No usa", "Steady": "Dosis estable",
                                                           "Up": "Dosis aumentada", "Down": "Dosis reducida"}[x])
            cambio = st.selectbox("¿Cambio de medicación?", ["No", "Ch"],
                                  format_func=lambda x: {"No": "No", "Ch": "Sí"}[x])
            med_dm = st.selectbox("¿Recibe medicación antidiabética?", ["Yes", "No"],
                                  format_func=lambda x: {"Yes": "Sí", "No": "No"}[x])
            a1c = st.selectbox("Resultado de HbA1c", ["None", "Norm", ">7", ">8"],
                               format_func=lambda x: "No realizada" if x == "None" else x)
            glu = st.selectbox("Glucosa sérica máxima", ["None", "Norm", ">200", ">300"],
                               format_func=lambda x: "No realizada" if x == "None" else x)
        enviado = st.form_submit_button("Calcular riesgo", type="primary", width="stretch")

    if not enviado:
        return

    paciente = {
        "race": np.nan if raza == "Desconocido" else raza, "gender": genero, "age": edad,
        "admission_type_id": tipo_ingreso, "discharge_disposition_id": destino,
        "insulin": insulina, "change": cambio, "diabetesMed": med_dm,
        "diag_1": diag.strip() or np.nan, "A1Cresult": a1c, "max_glu_serum": glu,
        "time_in_hospital": dias, "num_lab_procedures": n_lab, "num_procedures": n_proc,
        "num_medications": n_med, "number_outpatient": n_amb, "number_emergency": n_urg,
        "number_inpatient": n_hosp, "number_diagnoses": n_diag,
    }
    res = predecir_individual(paciente)

    st.divider()
    grupo_dx = agrupar_icd9(paciente["diag_1"])
    st.info(f"**Diagnóstico principal ({diag.strip() or 'sin código'}):** grupo **{grupo_dx}** — "
            f"{GRUPOS_ICD9[grupo_dx][0]}.")
    col_a, col_b, col_c = st.columns([1, 1, 2])
    col_a.metric("Probabilidad de readmisión <30 días", f"{res['probabilidad']:.1%}")
    col_b.metric("Umbral de alerta (optimizado)", f"{umbral:.1%}")
    col_c.markdown(_badge(res["riesgo"]), unsafe_allow_html=True)

    if res["riesgo"] == "Alto":
        st.error("Supera el umbral de alerta: se recomienda **seguimiento intensivo** tras el alta.")
    elif res["riesgo"] == "Medio":
        st.warning(f"Entre {umbral / 2:.1%} y {umbral:.1%}: se sugiere **control preventivo**.")
    else:
        st.success("Riesgo bajo: **alta estándar**.")
    st.caption("Bajo: < mitad del umbral · Medio: entre la mitad y el umbral · Alto: ≥ umbral. "
               "El modelo es una ayuda a la decisión, no reemplaza el juicio clínico.")

    st.markdown("#### ¿Qué variables influyeron más?")
    imp = explicar_prediccion(paciente, top=8).iloc[::-1]
    etiquetas = [f"{ETIQUETAS_VARIABLES.get(v, v)}: {_valor_legible(v, val)}"
                 for v, val in zip(imp["variable"], imp["valor"])]
    fig = go.Figure(go.Bar(
        x=imp["contribucion"], y=etiquetas, orientation="h",
        marker_color=["#d62728" if c > 0 else "#1f77b4" for c in imp["contribucion"]],
        hovertemplate="%{y}<br>Contribución: %{x:.3f}<extra></extra>"))
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Contribución al riesgo (log-odds):  ← reduce | aumenta →")
    st.plotly_chart(fig, width="stretch")
    st.caption("Rojo: aumenta el riesgo de este paciente. Azul: lo reduce. "
               "Valores de Shapley calculados por XGBoost para esta predicción.")


# ---------------------------------------------------------------------------
# Pestaña 2: lotes
# ---------------------------------------------------------------------------
def pestana_lotes() -> None:
    st.subheader("Predicción por lotes")
    st.write("Cargue un CSV con una fila por paciente. Acepta el formato original del dataset "
             "(`diabetic_data.csv`); las columnas adicionales se conservan en el resultado.")
    with st.expander("Columnas requeridas"):
        st.code(", ".join(COLUMNAS_ENTRADA))
        if RUTA_EJEMPLO.exists():
            st.download_button("Descargar CSV de ejemplo", RUTA_EJEMPLO.read_bytes(),
                               file_name="ejemplo_lote.csv", mime="text/csv")

    archivo = st.file_uploader("Archivo CSV de pacientes", type=["csv"])
    usar_ejemplo = RUTA_EJEMPLO.exists() and st.button("Probar con el CSV de ejemplo (50 pacientes)")
    if archivo is None and not usar_ejemplo:
        return

    try:
        df = leer_csv(archivo if archivo is not None else RUTA_EJEMPLO)
        res = predecir_lote(df)
    except ValueError as e:
        st.error(str(e))
        return
    except Exception as e:  # CSV corrupto, tipos inesperados, etc.
        st.error(f"No se pudo procesar el archivo: {e}")
        return

    n = len(res)
    conteo = res["riesgo"].value_counts()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pacientes", f"{n:,}")
    for col, nivel in zip((c2, c3, c4), ("Alto", "Medio", "Bajo")):
        col.metric(f"Riesgo {nivel}", f"{conteo.get(nivel, 0):,}", f"{conteo.get(nivel, 0) / n:.1%}",
                   delta_color="off")
    n_obs = int((res["observacion"] != "").sum())
    if n_obs:
        st.warning(f"{n_obs} pacientes con alta por fallecimiento/hospicio: "
                   "no pueden ser readmitidos; ignore su predicción.")

    niveles = ("Alto", "Medio", "Bajo")
    fig = go.Figure(go.Bar(x=list(niveles), y=[conteo.get(k, 0) for k in niveles],
                           marker_color=[COLOR_RIESGO[k] for k in niveles]))
    fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Pacientes")
    st.plotly_chart(fig, width="stretch")

    orden = res.sort_values("probabilidad_readmision", ascending=False)
    destacadas = ["probabilidad_readmision", "riesgo", "alerta", "observacion"]
    st.dataframe(orden[destacadas + [c for c in orden.columns if c not in destacadas]],
                 width="stretch", height=380)
    st.download_button("Descargar resultados (CSV)", orden.to_csv(index=False).encode("utf-8-sig"),
                       file_name="resultados_riesgo.csv", mime="text/csv", type="primary")


# ---------------------------------------------------------------------------
# Pestaña 3: métricas y gestión del proyecto
# ---------------------------------------------------------------------------
def _metricas_en_umbral(y, p, umbral) -> dict:
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=2, zero_division=0)}


def pestana_metricas(umbral_optimo: float) -> None:
    if not (DIR_MODELOS / "eval_predictions.csv").exists():
        st.error("Faltan las predicciones de evaluación. Ejecute: python -m src.train")
        return

    st.subheader("Métricas del modelo (conjunto de test)")
    ev = _predicciones_eval()
    test = ev[ev["split"] == "test"]
    y = test["y_true"].to_numpy()
    modelos = {"xgboost": "XGBoost (modelo final)", "logreg": "Regresión logística balanceada",
               "dummy": "DummyClassifier (base)"}

    umbral = st.slider("Umbral de decisión", 0.01, 0.99, float(round(umbral_optimo, 2)), 0.01,
                       help=f"El umbral óptimo por F2 es {umbral_optimo:.3f}.")
    m = _metricas_en_umbral(y, test["proba_xgboost"].to_numpy(), umbral)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Recall", f"{m['recall']:.1%}")
    k2.metric("Precision", f"{m['precision']:.1%}")
    k3.metric("F2", f"{m['f2']:.3f}")
    k4.metric("Falsos negativos", f"{m['fn']:,}")
    k5.metric("Falsos positivos", f"{m['fp']:,}")

    col_cm, col_pr = st.columns(2)
    with col_cm:
        st.markdown("**Matriz de confusión**")
        z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
        etiquetas = [["Verdaderos negativos", "Falsos positivos"],
                     ["Falsos negativos", "Verdaderos positivos"]]
        texto = [[f"{etiquetas[i][j]}<br><b>{z[i][j]:,}</b>" for j in range(2)] for i in range(2)]
        fig = go.Figure(go.Heatmap(z=z, x=["Pred: No readmitido", "Pred: Readmitido"],
                                   y=["Real: No readmitido", "Real: Readmitido"],
                                   text=texto, texttemplate="%{text}", colorscale="Blues",
                                   showscale=False, hoverinfo="skip"))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with col_pr:
        st.markdown("**Curva Precision-Recall**")
        fig = go.Figure()
        colores = {"xgboost": "#d62728", "logreg": "#1f77b4", "dummy": "#7f7f7f"}
        for clave, nombre in modelos.items():
            p, r, _ = precision_recall_curve(y, test[f"proba_{clave}"])
            fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name=nombre, line=dict(color=colores[clave])))
        fig.add_trace(go.Scatter(x=[m["recall"]], y=[m["precision"]], mode="markers",
                                 name=f"Umbral {umbral:.2f}",
                                 marker=dict(size=14, color="black", symbol="x")))
        fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Recall", yaxis_title="Precision",
                          legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig, width="stretch")

    st.markdown("**Comparación contra el modelo base** (al umbral seleccionado)")
    filas = []
    for clave, nombre in modelos.items():
        p = test[f"proba_{clave}"].to_numpy()
        mm = _metricas_en_umbral(y, p, umbral)
        filas.append({"Modelo": nombre, "ROC-AUC": roc_auc_score(y, p),
                      "PR-AUC": average_precision_score(y, p), "Recall": mm["recall"],
                      "Precision": mm["precision"], "F2": mm["f2"],
                      "FN": mm["fn"], "FP": mm["fp"]})
    st.dataframe(pd.DataFrame(filas).style.format(
        {"ROC-AUC": "{:.3f}", "PR-AUC": "{:.3f}", "Recall": "{:.1%}", "Precision": "{:.1%}", "F2": "{:.3f}"}),
        width="stretch", hide_index=True)
    st.caption("El Dummy devuelve la prevalencia como probabilidad constante: con umbral ≤ prevalencia "
               "alerta a todos (Recall 100 %), por encima no alerta a nadie. Es el piso que el modelo debe superar.")

    st.divider()
    st.subheader("Importancia de variables del modelo")
    imp = _importancia().head(12).iloc[::-1]
    fig = go.Figure(go.Bar(
        x=imp["importancia"], y=[ETIQUETAS_VARIABLES.get(v, v) for v in imp["variable"]],
        orientation="h", marker_color="#d62728",
        hovertemplate="%{y}<br>%{x:.1f} % de la ganancia total<extra></extra>"))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Importancia relativa (% de la ganancia total de XGBoost)")
    st.plotly_chart(fig, width="stretch")
    st.caption("Muestra qué variables usa más el modelo en general (12 principales). "
               "Importancia no implica causalidad. Para un paciente concreto, vea la pestaña individual.")

    eq = _reporte().get("auditoria_equidad")
    if eq:
        st.divider()
        st.subheader("Auditoría de equidad (test, umbral óptimo)")
        st.caption(f"Recall y tasa de falsos negativos (FNR = casos readmitidos que el modelo no alertó) por grupo. "
                   f"Recall global: {eq['global']['recall']:.1%}. Los grupos con menos de "
                   f"{eq['min_positivos_para_confiar']} casos reales se marcan como muestra pequeña (poco fiables).")
        segmento = st.radio("Segmentar por", ["Raza / etnia", "Edad"], horizontal=True)
        bloque = eq["race" if segmento.startswith("Raza") else "age"]
        tabla = pd.DataFrame(bloque["grupos"])
        graf = tabla.dropna(subset=["recall"])
        fig = go.Figure(go.Bar(
            x=graf["grupo"], y=graf["recall"],
            marker_color=["#bbbbbb" if p else "#1f77b4" for p in graf["muestra_pequena"]],
            hovertemplate="%{x}<br>Recall: %{y:.1%}<extra></extra>"))
        fig.add_hline(y=eq["global"]["recall"], line_dash="dash", line_color="#d62728",
                      annotation_text="Recall global")
        fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%",
                          yaxis_title="Recall", yaxis_range=[0, 1])
        st.plotly_chart(fig, width="stretch")
        if bloque["brecha_recall_max_min"] is not None:
            st.caption(f"Brecha de Recall entre grupos con muestra suficiente: "
                       f"**{bloque['brecha_recall_max_min'] * 100:.1f} puntos**. Barras grises: muestra pequeña.")
        mostrar = tabla.rename(columns={
            "grupo": "Grupo", "n": "Pacientes", "positivos": "Casos reales", "recall": "Recall",
            "tasa_falsos_negativos": "FNR", "tasa_alerta": "Tasa de alerta", "muestra_pequena": "Muestra pequeña"})
        st.dataframe(mostrar.style.format({"Recall": "{:.1%}", "FNR": "{:.1%}", "Tasa de alerta": "{:.1%}"},
                                          na_rep="-"),
                     width="stretch", hide_index=True)

    st.divider()
    st.subheader("Gestión del proyecto")
    rep = _reporte()
    d = rep["datos"]
    g1, g2, g3, g4 = st.columns(4)
    g1.metric("Filas train / val / test", f"{d['filas']['train']:,} / {d['filas']['val']:,} / {d['filas']['test']:,}")
    g2.metric("Excluidos (fallecidos/hospicio)", f"{d['filas_excluidas_fallecimiento_hospicio']:,}")
    g3.metric("Prevalencia readmisión <30d", f"{d['prevalencia_target']:.1%}")
    g4.metric("Semilla", rep["random_state"])

    with st.expander("Objetivo, decisiones y limitaciones", expanded=True):
        st.markdown(f"""
**Objetivo clínico:** identificar pacientes diabéticos con riesgo de readmisión en menos de 30 días
para priorizar seguimiento. Se **minimizan los falsos negativos** (prioridad: Recall).

**Decisiones técnicas**
- Se excluyen altas por fallecimiento u hospicio (no pueden ser readmitidos).
- Partición por `patient_nbr` (`StratifiedGroupKFold`): un paciente nunca está en train y test a la vez.
- Todo el preprocesamiento va dentro de un `Pipeline` de scikit-learn (sin fuga estadística).
- Desbalance tratado con `scale_pos_weight`; umbral elegido maximizando **F2** en validación
  (**{umbral_optimo:.3f}** en lugar de 0.5). El test se evaluó una sola vez.

**Limitaciones**
- Poder predictivo moderado (ROC-AUC ≈ {rep['metricas_modelo_final_test']['roc_auc']:.2f}): la señal disponible en
  datos administrativos es limitada.
- Precision baja: la mayoría de las alertas son falsos positivos. Si el seguimiento intensivo es costoso,
  suba el umbral con el control deslizante y evalúe el compromiso.
- Equidad: el Recall es similar entre razas, pero varía más por edad (menor en jóvenes y adultos de
  30-60 años); los grupos con pocos casos no permiten conclusiones firmes.
- Datos de 130 hospitales de EE. UU. (1999-2008): validar y recalibrar antes de usarlo en otro contexto.
- Herramienta de apoyo a la decisión; no sustituye el criterio clínico.
""")


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def main() -> None:
    st.title("🏥 Predicción de readmisión hospitalaria en diabetes")
    st.caption("Diabetes 130-US Hospitals · XGBoost · umbral optimizado por F2 (prioriza detectar casos)")

    try:
        umbral = _artefactos()["umbral"]
    except ArtefactosNoEncontrados as e:
        st.error(str(e))
        st.code("python -m src.train", language="bash")
        st.stop()

    t1, t2, t3 = st.tabs(["Evaluación Clínica Individual", "Predicción por Lotes",
                          "Métricas y Gestión del Proyecto"])
    with t1:
        pestana_individual(umbral)
    with t2:
        pestana_lotes()
    with t3:
        pestana_metricas(umbral)


main()
