"""
Interfaz web (Streamlit) para el predictor de readmisión hospitalaria <30 días.

Ejecutar desde la raíz del proyecto:
    streamlit run app/streamlit_app.py

El tema claro vive en .streamlit/config.toml; aquí solo hay CSS mínimo.
"""
import html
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
    COLUMNA_ID_ANONIMO, ETIQUETAS_VARIABLES, ArtefactosNoEncontrados, cargar_artefactos,
    columnas_identificadoras, explicar_prediccion, importancia_global, predecir_individual,
    predecir_lote,
)

DIR_MODELOS = RAIZ / "models"
RUTA_EJEMPLO = RAIZ / "data" / "ejemplo_lote.csv"

# ---------------------------------------------------------------------------
# Paleta semántica (3 roles)
#   TEAL  = principal / controlado
#   SLATE = neutro / referencia / muestra pequeña
#   AMBER y CORAL = SOLO alertas: umbral crítico y riesgo alto
# ---------------------------------------------------------------------------
TEAL, SLATE, AMBER, CORAL = "#0F766E", "#94A3B8", "#D97706", "#DC2626"
INK, MUTED, BORDE, TEAL_SUAVE = "#0F172A", "#64748B", "#E2E8F0", "rgba(15,118,110,0.35)"

AMBER_TXT = "#B45309"  # ámbar oscuro para TEXTO (contraste ≥ 4,5:1 sobre blanco y fondos suaves)
# Doble codificación: color + símbolo + texto (nunca solo color).
SIMBOLO = {"ok": "✓", "warn": "●", "alert": "▲"}
RIESGO_TONO = {  # nivel -> (fondo suave, color de acento, símbolo)
    "Alto": ("#FFF7F7", CORAL, SIMBOLO["alert"]),
    "Medio": ("#FFFBEB", AMBER_TXT, SIMBOLO["warn"]),
    "Bajo": ("#F0FDFA", TEAL, SIMBOLO["ok"]),
}
META_RECALL = 0.75

# Ayudas en lenguaje sencillo: qué mide el dato y por qué importa para el riesgo.
AYUDA = {
    "hosp": "Ingresos al hospital en el último año. Más ingresos previos indican una salud más frágil "
            "y son lo que más eleva el riesgo de volver.",
    "destino": "Adónde va el paciente al salir. Los traslados a otros centros o a atención domiciliaria "
               "suelen implicar más necesidad de cuidados que el alta a domicilio.",
    "lab": "Exámenes de laboratorio hechos durante la estadía. Muchos exámenes reflejan un cuadro clínico "
           "más complejo.",
    "icd9": "Código internacional del diagnóstico principal (ej.: 250.83 diabetes, 428 insuficiencia cardiaca). "
            "Se agrupa en categorías clínicas; algunas, como las cardiacas, se asocian a más reingresos.",
    "med": "Número de medicamentos distintos administrados. Más medicamentos suelen indicar más enfermedades "
           "y un tratamiento más complejo.",
    "dias": "Días que el paciente estuvo internado. Las estadías largas suelen reflejar enfermedades más graves.",
    "edad": "Tramo de edad. A mayor edad suele haber más enfermedades asociadas y más riesgo de reingreso.",
    "sexo": "Sexo registrado del paciente. Es un dato demográfico que el modelo usa junto con los demás.",
    "raza": "Dato demográfico registrado. La equidad entre grupos se revisa en Métricas y Auditoría.",
    "ingreso": "Cómo llegó el paciente (emergencia, urgente o programado). Los ingresos por emergencia "
               "suelen indicar cuadros más inestables.",
    "proc": "Procedimientos realizados en la estadía, como cirugías o intervenciones. Reflejan la "
            "complejidad de la atención.",
    "ndiag": "Cantidad de diagnósticos registrados. Más diagnósticos significan más enfermedades a la vez.",
    "amb": "Consultas ambulatorias en el último año. Pueden reflejar buen seguimiento o una enfermedad "
           "que exige controles frecuentes.",
    "urg": "Visitas a urgencias en el último año. Las visitas repetidas indican descompensaciones recientes "
           "y elevan el riesgo.",
    "insulina": "Uso de insulina y cómo cambió la dosis en la estadía. Ajustar la dosis sugiere que la "
                "glucosa aún no está bien controlada.",
    "cambio": "Indica si se modificó algún medicamento de la diabetes en la estadía. Un cambio sugiere que "
              "el tratamiento previo no controlaba bien la enfermedad.",
    "meddm": "Si recibe algún medicamento para la diabetes. Indica la intensidad del tratamiento.",
    "a1c": "HbA1c: promedio de glucosa de los últimos 2-3 meses. Valores altos (>7 o >8) indican mal control "
           "de la diabetes.",
    "glu": "Glucosa más alta medida en sangre durante la estadía. Valores muy altos (>200 o >300) indican "
           "descontrol agudo.",
}
AYUDA_CARD = {
    "recall": "De cada 100 pacientes que sí vuelven antes de 30 días, a cuántos alertó el modelo. "
              "Es la métrica prioritaria: no dejar casos sin seguimiento.",
    "precision": "De cada 100 alertas, cuántas eran readmisiones reales. Es baja a propósito: se acepta "
                 "alertar de más para no perder casos.",
    "f2": "Resumen que combina Recall y Precision dando más peso al Recall. Se usó para elegir el umbral.",
    "fn": "Pacientes que sí volvieron pero el modelo no alertó (falsos negativos). Es el error más costoso.",
    "umbral": "Probabilidad mínima desde la cual el modelo marca a un paciente como de riesgo alto.",
    "cohorte": "Atenciones hospitalarias usadas para construir y evaluar el modelo.",
    "prob": "Probabilidad estimada de que el paciente vuelva al hospital en menos de 30 días.",
    "total": "Pacientes (filas) del archivo cargado.",
    "alto": "Pacientes cuya probabilidad supera el umbral de alerta: los primeros a contactar.",
    "tasa": "Porcentaje del total evaluado que quedó en riesgo alto.",
}
RECOMENDACION = {
    "Alto": "Seguimiento intensivo: contactar al paciente tras el alta y agendar un control temprano.",
    "Medio": "Control preventivo: programar un recordatorio y un control de seguimiento.",
    "Bajo": "Alta estándar: continuar con el seguimiento habitual.",
}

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
VISTAS = ["Inicio", "Evaluación Individual", "Predicción por Lotes", "Métricas y Auditoría"]

st.set_page_config(page_title="Riesgo de readmisión", page_icon="🏥", layout="wide")

st.markdown(f"""<style>
.block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
section[data-testid="stSidebar"] {{ border-right: 1px solid {BORDE}; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
.card {{ background: #FFFFFF; border: 1px solid {BORDE}; border-radius: 14px; padding: 20px 22px; }}
.card .lbl {{ color: {MUTED}; font-size: 0.85rem; margin-bottom: 6px; }}
.card .val {{ color: {INK}; font-size: 2rem; font-weight: 700; line-height: 1.1; }}
.card .sub {{ color: {MUTED}; font-size: 0.85rem; margin-top: 6px; }}
.card-teal .val {{ color: {TEAL}; }}
.card-alerta {{ border-color: {CORAL}; }}
.card-aviso .val {{ color: {AMBER_TXT}; }}
.card-alerta .val {{ color: {CORAL}; }}
.est {{ font-weight: 600; font-size: 0.9rem; margin-top: 8px; }}
.st-ok {{ color: {TEAL}; }}
.st-warn {{ color: {AMBER_TXT}; }}
.st-alert {{ color: {CORAL}; }}
.ayuda {{ margin-left: 6px; color: {MUTED}; cursor: help; font-size: 0.9rem; }}
.lead {{ color: {MUTED}; font-size: 1.1rem; max-width: 46rem; margin-bottom: 1.6rem; }}
.ct {{ color: {INK}; font-size: 1.05rem; font-weight: 600; line-height: 1.35; margin: 0.4rem 0 0.2rem; }}
.cs {{ color: {MUTED}; font-size: 0.85rem; margin-bottom: 0.2rem; }}
.riesgo {{ border-radius: 14px; padding: 22px 26px; border: 1px solid; border-left-width: 6px; }}
.riesgo .nivel {{ font-size: 1.5rem; font-weight: 700; margin-bottom: 6px; }}
.riesgo .rec {{ color: {INK}; font-size: 1rem; }}
.paso {{ display: flex; gap: 14px; align-items: baseline; margin: 0 0 10px; color: {INK}; }}
.paso b {{ color: {TEAL}; min-width: 1.4rem; }}
.estado {{ font-size: 0.85rem; color: {MUTED}; line-height: 1.6; }}
.estado .ok {{ color: {TEAL}; font-weight: 600; }}
.estado .mal {{ color: {AMBER}; font-weight: 600; }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Carga cacheada y utilidades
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


def _n(x) -> str:
    """Entero con punto de miles: 99343 -> '99.343'."""
    return f"{int(x):,}".replace(",", ".")


def _pct(x: float, dec: int = 1) -> str:
    """Fracción a porcentaje con coma decimal: 0.775 -> '77,5 %'."""
    return f"{x * 100:.{dec}f} %".replace(".", ",")


def _dec(x: float, dec: int = 2) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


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


def _card(etiqueta: str, valor: str, detalle: str = "", tono: str = "", ayuda: str = "",
          estado: tuple | None = None) -> None:
    """Tarjeta de métrica. `estado` = (nivel, texto) con nivel ok/warn/alert: se muestra con color,
    símbolo y texto a la vez. `ayuda` aparece como tooltip (ⓘ) al pasar el mouse o enfocar."""
    clase = {"": "", "teal": " card-teal", "aviso": " card-aviso", "alerta": " card-alerta"}[tono]
    tip = ""
    if ayuda:
        a = html.escape(ayuda, quote=True)
        tip = f"<span class='ayuda' title='{a}' aria-label='{a}' tabindex='0'>ⓘ</span>"
    est = ""
    if estado:
        nivel, texto = estado
        est = f"<div class='est st-{nivel}'>{SIMBOLO[nivel]} {texto}</div>"
    st.markdown(f"<div class='card{clase}'><div class='lbl'>{etiqueta}{tip}</div>"
                f"<div class='val'>{valor}</div>{est}<div class='sub'>{detalle}</div></div>",
                unsafe_allow_html=True)


def _estado_recall(recall: float) -> tuple:
    if recall >= META_RECALL:
        return ("ok", "Cumple la meta ≥ 75 %")
    return ("alert", "Bajo la meta ≥ 75 %")


def _titulo(texto: str, sub: str = "") -> None:
    """Título de gráfico orientado a la conclusión (HTML: se ajusta al ancho)."""
    st.markdown(f"<div class='ct'>{texto}</div>" + (f"<div class='cs'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


def _estilo(fig: go.Figure, alto: int = 380, leyenda: bool = True) -> go.Figure:
    fig.update_layout(
        height=alto, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=INK, size=13), margin=dict(l=10, r=10, t=10, b=10),
        showlegend=leyenda, legend=dict(orientation="h", y=-0.2, x=0, font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#FFFFFF", font=dict(color=INK), bordercolor=BORDE))
    fig.update_xaxes(gridcolor="#EEF2F6", zeroline=False, linecolor=BORDE, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor="#EEF2F6", zeroline=False, linecolor=BORDE, tickfont=dict(color=MUTED))
    return fig


def _mostrar(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------------------
# Barra lateral
# ---------------------------------------------------------------------------
def barra_lateral(umbral) -> str:
    with st.sidebar:
        st.markdown("### Readmisión en diabetes")
        st.caption("Hospital / Telemonitoreo Post-Alta")
        vista = st.radio("Navegación", VISTAS, label_visibility="collapsed")
        st.divider()
        if umbral is None:
            st.markdown("<div class='estado'>Modelo activo<br><span class='mal'>● No entrenado</span></div>",
                        unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='estado'>Modelo activo<br><span class='ok'>● XGBoost operativo</span>"
                        f"<br>Umbral de alerta: {_dec(umbral, 3)}</div>", unsafe_allow_html=True)
    return vista


# ---------------------------------------------------------------------------
# Vista 1: Inicio
# ---------------------------------------------------------------------------
def vista_inicio(umbral: float) -> None:
    rep = _reporte()
    d = rep["datos"]
    cohorte = sum(d["filas"].values())

    st.markdown("# Priorizar el seguimiento después del alta")
    st.markdown("<p class='lead'>Estima qué pacientes diabéticos tienen mayor riesgo de volver al hospital "
                "en menos de 30 días, para dirigir el telemonitoreo preventivo donde más se necesita.</p>",
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        rec = rep["metricas_modelo_final_test"]["recall"]
        _card("Readmisiones detectadas", _pct(rec), "Recall en datos de prueba",
              "teal" if rec >= META_RECALL else "alerta", ayuda=AYUDA_CARD["recall"],
              estado=_estado_recall(rec))
    with c2:
        _card("Umbral de alerta", _dec(umbral), "Probabilidad desde la cual se alerta",
              ayuda=AYUDA_CARD["umbral"])
    with c3:
        _card("Cohorte analizada", _n(cohorte), "atenciones hospitalarias", ayuda=AYUDA_CARD["cohorte"])

    st.markdown("<div class='ct' style='margin-top:2rem'>Cómo usar las herramientas</div>",
                unsafe_allow_html=True)
    st.markdown(
        "<div class='paso'><b>1</b><span><b style='color:#0F172A'>Evaluación Individual</b> · "
        "calcule el riesgo de un paciente al alta.</span></div>"
        "<div class='paso'><b>2</b><span><b style='color:#0F172A'>Predicción por Lotes</b> · "
        "cargue un CSV y obtenga la lista de pacientes a contactar.</span></div>"
        "<div class='paso'><b>3</b><span><b style='color:#0F172A'>Métricas y Auditoría</b> · "
        "revise desempeño, variables clave y equidad.</span></div>", unsafe_allow_html=True)
    st.caption("Apoyo a la decisión clínica; no reemplaza el juicio médico.")


# ---------------------------------------------------------------------------
# Vista 2: Evaluación individual
# ---------------------------------------------------------------------------
def vista_individual(umbral: float) -> None:
    st.markdown("# Evaluación individual")
    st.caption("Datos del paciente al alta hospitalaria.")

    with st.form("form_paciente"):
        c1, c2 = st.columns(2)
        with c1:
            n_hosp = st.number_input("Hospitalizaciones previas (último año)", 0, 30, 0, help=AYUDA["hosp"])
            n_lab = st.number_input("N.º de exámenes de laboratorio", 0, 150, 43, help=AYUDA["lab"])
            n_med = st.number_input("N.º de medicamentos", 0, 100, 16, help=AYUDA["med"])
        with c2:
            destino = st.selectbox("Destino al alta", list(DESTINOS_ALTA),
                                   format_func=lambda k: f"{k} - {DESTINOS_ALTA[k]}", help=AYUDA["destino"])
            diag = st.text_input("Diagnóstico principal (código ICD-9)", value="428", help=AYUDA["icd9"])
            dias = st.number_input("Días de hospitalización", 1, 14, 4, help=AYUDA["dias"])

        with st.expander("Variables clínicas y demográficas adicionales"):
            a1, a2, a3 = st.columns(3)
            with a1:
                edad = st.selectbox("Edad", EDADES, index=6, help=AYUDA["edad"])
                genero = st.selectbox("Sexo", ["Female", "Male"],
                                      format_func=lambda x: {"Female": "Femenino", "Male": "Masculino"}[x],
                                      help=AYUDA["sexo"])
                raza = st.selectbox("Raza / etnia",
                                    ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Desconocido"],
                                    help=AYUDA["raza"])
                tipo_ingreso = st.selectbox("Tipo de ingreso", list(TIPOS_INGRESO),
                                            format_func=lambda k: f"{k} - {TIPOS_INGRESO[k]}",
                                            help=AYUDA["ingreso"])
            with a2:
                n_proc = st.number_input("N.º de procedimientos", 0, 6, 1, help=AYUDA["proc"])
                n_diag = st.number_input("N.º de diagnósticos registrados", 1, 16, 7, help=AYUDA["ndiag"])
                n_amb = st.number_input("Visitas ambulatorias (último año)", 0, 50, 0, help=AYUDA["amb"])
                n_urg = st.number_input("Visitas a urgencias (último año)", 0, 50, 0, help=AYUDA["urg"])
            with a3:
                insulina = st.selectbox("Insulina", ["No", "Steady", "Up", "Down"],
                                        format_func=lambda x: {"No": "No usa", "Steady": "Dosis estable",
                                                               "Up": "Dosis aumentada", "Down": "Dosis reducida"}[x],
                                        help=AYUDA["insulina"])
                cambio = st.selectbox("¿Cambio de medicación?", ["No", "Ch"],
                                      format_func=lambda x: {"No": "No", "Ch": "Sí"}[x], help=AYUDA["cambio"])
                med_dm = st.selectbox("¿Medicación antidiabética?", ["Yes", "No"],
                                      format_func=lambda x: {"Yes": "Sí", "No": "No"}[x], help=AYUDA["meddm"])
                a1c = st.selectbox("Resultado de HbA1c", ["None", "Norm", ">7", ">8"],
                                   format_func=lambda x: "No realizada" if x == "None" else x, help=AYUDA["a1c"])
                glu = st.selectbox("Glucosa sérica máxima", ["None", "Norm", ">200", ">300"],
                                   format_func=lambda x: "No realizada" if x == "None" else x, help=AYUDA["glu"])
        enviado = st.form_submit_button("Calcular riesgo", type="primary", width="stretch")

    with st.expander("Guía de grupos ICD-9"):
        st.dataframe(pd.DataFrame(
            [{"Grupo": k, "Descripción": d, "Códigos ICD-9": r} for k, (d, r) in GRUPOS_ICD9.items()]),
            width="stretch", hide_index=True)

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
    riesgo = res["riesgo"]
    fondo, acento, simbolo = RIESGO_TONO[riesgo]
    grupo_dx = agrupar_icd9(paciente["diag_1"])

    st.divider()
    col_a, col_b = st.columns([1, 2])
    with col_a:
        tono = {"Alto": "alerta", "Medio": "aviso", "Bajo": "teal"}[riesgo]
        estado = {"Alto": ("alert", "Sobre el umbral de alerta"), "Medio": ("warn", "Cerca del umbral"),
                  "Bajo": ("ok", "Bajo el umbral")}[riesgo]
        _card("Probabilidad de readmisión &lt;30 días", _pct(res["probabilidad"]),
              f"Umbral de alerta: {_pct(umbral)}", tono, ayuda=AYUDA_CARD["prob"], estado=estado)
    with col_b:
        st.markdown(
            f"<div class='riesgo' style='background:{fondo};border-color:{acento}'>"
            f"<div class='nivel' style='color:{acento}'>{simbolo} Riesgo {riesgo.upper()}</div>"
            f"<div class='rec'>{RECOMENDACION[riesgo]}</div></div>", unsafe_allow_html=True)
    st.caption(f"Diagnóstico principal: {grupo_dx}.")

    imp = explicar_prediccion(paciente, top=6)
    imp["etiqueta"] = [f"{ETIQUETAS_VARIABLES.get(v, v)}: {_valor_legible(v, val)}"
                       for v, val in zip(imp["variable"], imp["valor"])]
    principal = imp.iloc[0]
    verbo = "aumenta" if principal["contribucion"] > 0 else "reduce"
    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    _titulo(f"{ETIQUETAS_VARIABLES.get(principal['variable'], principal['variable'])} es lo que más pesa "
            f"en este paciente y {verbo} su riesgo",
            "Contribución de cada variable a esta predicción (valores de Shapley de XGBoost)")
    orden = imp.iloc[::-1]
    fig = go.Figure()
    for nombre, mascara, color in [("Aumenta el riesgo", orden["contribucion"] > 0, AMBER),
                                   ("Reduce el riesgo", orden["contribucion"] <= 0, TEAL)]:
        d = orden[mascara]
        if len(d):
            fig.add_trace(go.Bar(x=d["contribucion"], y=d["etiqueta"], orientation="h", name=nombre,
                                 marker_color=color,
                                 hovertemplate="%{y}<br>Contribución: %{x:.3f}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(orden["etiqueta"]), automargin=True)
    _mostrar(_estilo(fig, alto=340))


# ---------------------------------------------------------------------------
# Vista 3: Lotes
# ---------------------------------------------------------------------------
def vista_lotes() -> None:
    st.markdown("# Predicción por lotes")
    st.caption("Un CSV con una fila por paciente. Acepta el formato original del dataset (`diabetic_data.csv`).")

    archivo = st.file_uploader("Archivo CSV de pacientes", type=["csv"], label_visibility="collapsed")
    c1, c2 = st.columns([1, 3])
    usar_ejemplo = RUTA_EJEMPLO.exists() and c1.button(
        "Probar con 50 pacientes de ejemplo", help="Carga un archivo de muestra para ver cómo funciona.")
    with c2.expander("Columnas requeridas"):
        st.code(", ".join(COLUMNAS_ENTRADA))
        st.caption("Si el archivo trae patient_nbr o encounter_id, se excluyen de los resultados "
                   "y cada fila recibe un índice anónimo (Paciente_001 = primera fila).")
        if RUTA_EJEMPLO.exists():
            st.download_button("Descargar CSV de ejemplo", RUTA_EJEMPLO.read_bytes(),
                               file_name="ejemplo_lote.csv", mime="text/csv")
    if archivo is None and not usar_ejemplo:
        return

    try:
        df = leer_csv(archivo if archivo is not None else RUTA_EJEMPLO)
        excluidas = columnas_identificadoras(df)
        res = predecir_lote(df)  # devuelve los resultados ya anonimizados (RNF-03)
    except ValueError as e:
        st.error(str(e))
        return
    except Exception as e:  # CSV corrupto, tipos inesperados, etc.
        st.error(f"No se pudo procesar el archivo: {e}")
        return

    n = len(res)
    n_alto = int((res["riesgo"] == "Alto").sum())
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        _card("Total evaluados", _n(n), "pacientes", ayuda=AYUDA_CARD["total"])
    with c2:
        _card("Riesgo alto a contactar", _n(n_alto), "ordenados por probabilidad",
              "alerta" if n_alto else "teal", ayuda=AYUDA_CARD["alto"],
              estado=("alert", "Contactar primero") if n_alto else ("ok", "Sin casos de riesgo alto"))
    with c3:
        _card("Tasa de alerta", _pct(n_alto / n if n else 0), "del total evaluado", ayuda=AYUDA_CARD["tasa"])

    n_obs = int((res["observacion"] != "").sum())
    if n_obs:
        st.warning(f"{n_obs} pacientes con alta por fallecimiento/hospicio no pueden ser readmitidos; "
                   "ignore su predicción.")

    if excluidas:
        st.info(f"Anonimización (RNF-03): se excluyeron {', '.join(excluidas)} de la tabla y de la descarga. "
                "Cada fila se identifica con un índice anónimo: Paciente_001 es la primera fila del archivo.")

    orden = res.sort_values("probabilidad_readmision", ascending=False)
    destacadas = [COLUMNA_ID_ANONIMO, "probabilidad_readmision", "riesgo", "alerta", "observacion"]
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.dataframe(
        orden[destacadas + [c for c in orden.columns if c not in destacadas]],
        width="stretch", height=380, hide_index=True,
        column_config={
            COLUMNA_ID_ANONIMO: "Paciente",
            "probabilidad_readmision": st.column_config.ProgressColumn(
                "Probabilidad", min_value=0.0, max_value=1.0, format="percent"),
            "riesgo": "Riesgo", "alerta": "Alerta", "observacion": "Observación"})
    st.download_button("Descargar resultados (CSV)", orden.to_csv(index=False).encode("utf-8-sig"),
                       file_name="resultados_riesgo.csv", mime="text/csv", type="primary")


# ---------------------------------------------------------------------------
# Vista 4: Métricas y auditoría
# ---------------------------------------------------------------------------
def _metricas_en_umbral(y, p, umbral) -> dict:
    pred = (p >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "recall": recall_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "f2": fbeta_score(y, pred, beta=2, zero_division=0)}


def _grafico_confusion(m: dict) -> go.Figure:
    z = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
    nombres = [["Verdaderos negativos", "Falsos positivos"], ["No detectados", "Detectados"]]
    xs = ["Predicho: No readmitido", "Predicho: Readmitido"]
    ys = ["Real: No readmitido", "Real: Readmitido"]
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, colorscale=[[0, "#F0FDFA"], [1, TEAL]],
                               showscale=False, hoverinfo="skip", xgap=3, ygap=3))
    tope = max(max(f) for f in z) or 1
    for i in range(2):
        for j in range(2):
            color = "#FFFFFF" if z[i][j] / tope > 0.55 else INK
            fig.add_annotation(x=xs[j], y=ys[i], showarrow=False, font=dict(color=color, size=14),
                               text=f"{nombres[i][j]}<br><b style='font-size:20px'>{_n(z[i][j])}</b>")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return _estilo(fig, alto=380, leyenda=False)


def _grafico_pr(test: pd.DataFrame, y, modelos: dict, umbral: float, m: dict) -> go.Figure:
    estilos = {"xgboost": dict(color=TEAL, width=3), "logreg": dict(color=SLATE, width=2, dash="dot"),
               "dummy": dict(color=SLATE, width=2, dash="dash")}
    fig = go.Figure()
    for clave in ("dummy", "logreg", "xgboost"):
        p, r, _ = precision_recall_curve(y, test[f"proba_{clave}"])
        fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name=modelos[clave], line=estilos[clave]))
    fig.add_trace(go.Scatter(x=[m["recall"]], y=[m["precision"]], mode="markers",
                             name=f"Umbral {_dec(umbral, 3)}",
                             marker=dict(size=13, color=AMBER, symbol="diamond",
                                         line=dict(color="#FFFFFF", width=2))))
    fig.update_xaxes(title_text="Recall (sensibilidad)", range=[0, 1.02])
    fig.update_yaxes(title_text="Precision", range=[0, 1.02])
    return _estilo(fig, alto=380)


def _grafico_importancia() -> tuple[go.Figure, str]:
    imp = _importancia().head(10)
    etiquetas = [ETIQUETAS_VARIABLES.get(v, v) for v in imp["variable"]]
    colores = [TEAL if i < 2 else TEAL_SUAVE for i in range(len(imp))]
    textos = [f"{v:.0f} %" if i < 2 else "" for i, v in enumerate(imp["importancia"])]
    fig = go.Figure(go.Bar(
        x=imp["importancia"], y=etiquetas, orientation="h", marker_color=colores,
        text=textos, textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:.1f} % de la ganancia total<extra></extra>"))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(title_text="Importancia relativa (% de la ganancia total de XGBoost)")
    # Titular calculado con los datos, no escrito a mano.
    nombres = {"number_inpatient": "El historial de hospitalizaciones"}
    v1, v2 = imp["variable"].iloc[0], imp["variable"].iloc[1]
    n1 = nombres.get(v1, ETIQUETAS_VARIABLES.get(v1, v1))
    n2 = ETIQUETAS_VARIABLES.get(v2, v2).lower()
    suma = float(imp["importancia"].iloc[:2].sum())
    cifra = ">50 %" if suma > 50 else f"{suma:.0f} %"
    return _estilo(fig, alto=380, leyenda=False), f"{n1} y {n2} explican {cifra} del riesgo"


def _grafico_equidad(bloque: dict, recall_global: float) -> go.Figure:
    tabla = pd.DataFrame(bloque["grupos"]).dropna(subset=["recall"])
    def rol(f):
        if f["muestra_pequena"]:
            return "Muestra pequeña"
        return "Más de 10 pts bajo el promedio" if f["recall"] < recall_global - 0.10 else "Dentro del rango"
    tabla["rol"] = tabla.apply(rol, axis=1)
    color = {"Dentro del rango": TEAL, "Más de 10 pts bajo el promedio": AMBER, "Muestra pequeña": SLATE}
    textura = {"Más de 10 pts bajo el promedio": dict(shape="/", bgcolor=AMBER, fgcolor="#FFFFFF", size=7, solidity=0.4),
               "Muestra pequeña": dict(shape=".", bgcolor=SLATE, fgcolor="#FFFFFF", size=6, solidity=0.4)}
    fig = go.Figure()
    for nombre in ("Dentro del rango", "Más de 10 pts bajo el promedio", "Muestra pequeña"):
        d = tabla[tabla["rol"] == nombre]
        if len(d):
            fig.add_trace(go.Bar(x=d["grupo"], y=d["recall"], name=nombre,
                                 marker=dict(color=color[nombre], pattern=textura.get(nombre, {})),
                                 text=[_pct(r, 0) for r in d["recall"]], textposition="outside",
                                 cliponaxis=False,
                                 hovertemplate="%{x}<br>Recall: %{y:.1%}<extra></extra>"))
    fig.add_hline(y=recall_global, line_dash="dash", line_color=MUTED, line_width=1.5,
                  annotation_text=f"Recall global {_pct(recall_global)}", annotation_font_color=MUTED,
                  annotation_position="top left")
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
    fig.update_xaxes(categoryorder="array", categoryarray=list(pd.DataFrame(bloque["grupos"])["grupo"]))
    return _estilo(fig, alto=360)


def vista_metricas(umbral_optimo: float) -> None:
    if not (DIR_MODELOS / "eval_predictions.csv").exists():
        st.error("Faltan las predicciones de evaluación. Ejecute: python -m src.train")
        return

    st.markdown("# Métricas y auditoría")
    ev = _predicciones_eval()
    test = ev[ev["split"] == "test"]
    y = test["y_true"].to_numpy()
    modelos = {"xgboost": "XGBoost (modelo final)", "logreg": "Regresión logística",
               "dummy": "Modelo base (Dummy)"}

    umbral = st.slider("Umbral de decisión", 0.01, 0.99, float(umbral_optimo), 0.001, format="%.3f",
                       help=f"Umbral óptimo por F2 (prioriza detectar casos): {_dec(umbral_optimo, 3)}")
    m = _metricas_en_umbral(y, test["proba_xgboost"].to_numpy(), umbral)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        _card("Recall", _pct(m["recall"]), "readmisiones detectadas",
              "teal" if m["recall"] >= META_RECALL else "alerta", ayuda=AYUDA_CARD["recall"],
              estado=_estado_recall(m["recall"]))
    with k2:
        _card("Precision", _pct(m["precision"]), "alertas que son reales", ayuda=AYUDA_CARD["precision"])
    with k3:
        _card("F2", _dec(m["f2"], 3), "prioriza el Recall", ayuda=AYUDA_CARD["f2"])
    with k4:
        _card("No detectados", _n(m["fn"]), "falsos negativos", ayuda=AYUDA_CARD["fn"])

    st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
    col_cm, col_pr = st.columns(2, gap="large")
    positivos = m["tp"] + m["fn"]
    with col_cm:
        _titulo(f"Detección en prueba: {_n(m['tp'])} de {_n(positivos)} readmisiones capturadas "
                f"(Recall {m['recall'] * 100:.0f} %)")
        _mostrar(_grafico_confusion(m))
    with col_pr:
        if m["recall"] >= 0.75:
            titulo_pr = (f"Supera al modelo base manteniendo alta sensibilidad en umbral "
                         f"{_dec(umbral, 2)}")
        else:
            titulo_pr = (f"En umbral {_dec(umbral, 2)} la sensibilidad cae a {_pct(m['recall'], 0)}, "
                         "bajo la meta de 75 %")
        _titulo(titulo_pr)
        _mostrar(_grafico_pr(test, y, modelos, umbral, m))

    with st.expander("Comparación numérica con el modelo base"):
        filas = []
        for clave, nombre in modelos.items():
            p = test[f"proba_{clave}"].to_numpy()
            mm = _metricas_en_umbral(y, p, umbral)
            filas.append({"Modelo": nombre, "PR-AUC": average_precision_score(y, p),
                          "ROC-AUC": roc_auc_score(y, p), "Recall": mm["recall"],
                          "Precision": mm["precision"], "F2": mm["f2"]})
        st.dataframe(pd.DataFrame(filas).style.format(
            {"PR-AUC": "{:.3f}", "ROC-AUC": "{:.3f}", "Recall": "{:.1%}", "Precision": "{:.1%}", "F2": "{:.3f}"}),
            width="stretch", hide_index=True)
        st.caption("El modelo base devuelve la prevalencia como probabilidad constante: es el piso a superar.")

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    fig_imp, titulo_imp = _grafico_importancia()
    _titulo(titulo_imp, "Importancia relativa de las 10 variables principales; las 2 primeras destacadas")
    _mostrar(fig_imp)

    eq = _reporte().get("auditoria_equidad")
    if eq:
        st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
        segmento = st.radio("Auditoría de equidad por", ["Raza / etnia", "Edad"], horizontal=True,
                            help="Compara el Recall del modelo entre grupos para detectar desigualdades.")
        es_raza = segmento.startswith("Raza")
        bloque = eq["race" if es_raza else "age"]
        brecha = bloque["brecha_recall_max_min"]
        pts = f"{brecha * 100:.1f}".replace(".", ",") if brecha is not None else "n/d"
        if es_raza and brecha is not None and brecha <= 0.05:
            titulo_eq = f"Desempeño consistente entre grupos étnicos (brecha de {pts} pts)"
        elif es_raza:
            titulo_eq = f"Brecha de {pts} pts entre grupos étnicos: requiere revisión"
        else:
            titulo_eq = f"La detección varía {pts} pts según la edad: requiere revisión en la siguiente fase"
        _titulo(titulo_eq, f"Recall por grupo en datos de prueba. Muestra pequeña: menos de "
                           f"{eq['min_positivos_para_confiar']} casos reales.")
        _mostrar(_grafico_equidad(bloque, eq["global"]["recall"]))
        with st.expander("Ver detalle por grupo"):
            tabla = pd.DataFrame(bloque["grupos"]).rename(columns={
                "grupo": "Grupo", "n": "Pacientes", "positivos": "Casos reales", "recall": "Recall",
                "tasa_falsos_negativos": "FNR", "tasa_alerta": "Tasa de alerta",
                "muestra_pequena": "Muestra pequeña"})
            st.dataframe(tabla.style.format({"Recall": "{:.1%}", "FNR": "{:.1%}", "Tasa de alerta": "{:.1%}"},
                                            na_rep="-"), width="stretch", hide_index=True)

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    rep = _reporte()
    d = rep["datos"]
    with st.expander("Detalles metodológicos del proyecto"):
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            _card("Train / val / test", f"{_n(d['filas']['train'])}", f"{_n(d['filas']['val'])} / "
                                                                       f"{_n(d['filas']['test'])}")
        with g2:
            _card("Excluidos", _n(d["filas_excluidas_fallecimiento_hospicio"]), "fallecidos u hospicio")
        with g3:
            _card("Prevalencia", _pct(d["prevalencia_target"]), "readmisión &lt;30 días")
        with g4:
            _card("Semilla", str(rep["random_state"]), "reproducible")
        st.markdown(f"""
**Objetivo clínico:** identificar pacientes diabéticos con riesgo de readmisión en menos de 30 días para
priorizar el seguimiento. Se minimizan los falsos negativos (prioridad: Recall).

**Decisiones técnicas**
- Se excluyen altas por fallecimiento u hospicio: no pueden ser readmitidos.
- Partición por `patient_nbr` (`StratifiedGroupKFold`): ningún paciente está en entrenamiento y prueba a la vez.
- Preprocesamiento dentro de un `Pipeline` de scikit-learn, ajustado solo con entrenamiento.
- Desbalance con `scale_pos_weight`; umbral de {_dec(umbral_optimo, 3)} elegido por F2 en validación.

**Limitaciones**
- Poder predictivo moderado (ROC-AUC ≈ {_dec(rep['metricas_modelo_final_test']['roc_auc'])}) y Precision baja:
  la mayoría de las alertas son falsos positivos. Suba el umbral si el seguimiento intensivo es costoso.
- El Recall varía con la edad; los grupos con pocos casos no permiten conclusiones firmes.
- Datos de 130 hospitales de EE. UU. (1999-2008): validar antes de usarlo en otro contexto.
- Herramienta de apoyo a la decisión; no sustituye el criterio clínico.
""")


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        umbral = _artefactos()["umbral"]
    except ArtefactosNoEncontrados as e:
        barra_lateral(None)
        st.error(str(e))
        st.code("python -m src.train", language="bash")
        st.stop()

    vista = barra_lateral(umbral)
    if vista == "Inicio":
        vista_inicio(umbral)
    elif vista == "Evaluación Individual":
        vista_individual(umbral)
    elif vista == "Predicción por Lotes":
        vista_lotes()
    else:
        vista_metricas(umbral)


main()
