"""
Fase 2 · Sistema de seguimiento post-alta con riesgo de readmisión (<30 días).

Ejecutar desde la raíz del proyecto:
    streamlit run app/streamlit_app.py

Dos roles con navegación propia:
- Jefe Clínico: menú horizontal superior (sin barra lateral), 5 KPI con semáforo estricto y 3 gráficos
  de gestión (carga por trabajador, evolución de altas y cobertura por riesgo).
  Carga altas diarias, corre el modelo, asigna pacientes y audita al equipo y al modelo.
- Trabajador Post-Alta: menú lateral. Gestiona sus pacientes asignados, evalúa con el
  modelo y genera informes PDF.

Persistencia: src/firebase_service.py (Firestore si hay firebase_credentials.json; si no,
modo local en data/fase2_pacientes.json). El tema vive en .streamlit/config.toml.
"""
import hashlib
import html
import json
import os
import sys
from datetime import datetime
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

from src.clinica import (
    DESTINOS_ALTA, EDADES, RAZAS, RECOMENDACION, TIPOS_INGRESO, es_vacio, etiqueta, valor_legible,
)
from src.data_prep import COLUMNAS_ENTRADA, GRUPOS_ICD9, agrupar_icd9, leer_csv
from src.firebase_service import (
    CATEGORIAS_CARGA, ESTADOS, READMISION, RETIRO_FARMACOS, ROL_JEFE, ROL_POST_ALTA, RUTA_CREDENCIALES,
    SIN_ASIGNAR, a_fecha, ahora, calcular_kpis, carga_por_trabajador, clinico_para_modelo, cobertura_por_riesgo,
    estado_plazo, evaluar_clinico, evolucion_altas, normalizar_texto, nuevo_paciente, obtener_repositorio,
    resumen_equipo, riesgo_de,
)
try:
    from src.pdf_report import TIPOS as TIPOS_PDF, generar_informe_pdf, nombre_archivo
except ImportError as error_pdf:  # típico: se ejecutó con un Python sin fpdf2 (venv copiado de otra carpeta)
    st.error(
        f"No se pudo cargar el módulo de informes PDF ({error_pdf}).\n\n"
        f"Python en uso: `{sys.executable}`.\n\n"
        "Ejecute **1_instalar_todo.bat** (repara el entorno `venv`) y abra la app con **2_abrir_app.bat**, "
        "o instale la dependencia con `venv\\Scripts\\python.exe -m pip install -r requirements.txt`."
    )
    st.stop()
from src.predict import (
    COLUMNA_ID_ANONIMO, ETIQUETAS_VARIABLES, ArtefactosNoEncontrados, cargar_artefactos,
    columnas_identificadoras, explicar_prediccion, importancia_global, predecir_lote,
)

DIR_MODELOS = RAIZ / "models"
RUTA_EJEMPLO_ALTAS = RAIZ / "data" / "ejemplos" / "ejemplo_altas_diarias.csv"
COLUMNAS_IDENTIDAD = ["nombre", "rut", "telefono", "servicio_alta", "fecha_alta"]

# ---------------------------------------------------------------------------
# Tokens de color (fuente: brief de Fase 2; contraste verificado con design-tokens-palette)
#   Los hex del brief se usan tal cual en rellenos, bordes, símbolos y textos grandes.
#   Para texto pequeño sobre fondos tintados se usa un paso más oscuro del mismo tono:
#   PRIMARIO_TEXTO (5,7:1 sobre blanco) y ALTO_TEXTO (5,9:1 sobre su fondo).
# ---------------------------------------------------------------------------
PRIMARIO, PRIMARIO_HOVER, PRIMARIO_TEXTO = "#1F81A8", "#248ABA", "#1A6E90"
SUPERFICIE_2, FONDO, TARJETA, BORDE = "#E6EBEA", "#F8FAFC", "#FFFFFF", "#CBD5E1"
TEXTO, TEXTO_2, NEUTRO = "#0F172A", "#475569", "#94A3B8"
RIESGO_COLOR = {  # nivel -> (color, fondo, color de texto pequeño sobre el fondo)
    "Bajo": ("#15803D", "#F0FDF4", "#15803D"),
    "Medio": ("#B45309", "#FFFBEB", "#B45309"),
    "Alto": ("#DC2626", "#FEF2F2", "#B91C1C"),
}
AMBAR = RIESGO_COLOR["Medio"][0]
META_RECALL = 0.75
META_A_TIEMPO = 0.75       # % contactados a tiempo: ≥ 75 % es favorable (verde)
MINIMO_A_TIEMPO = 0.60     # bajo 60 % es crítico (rojo); entre ambos, neutro

# Semáforo estricto de los KPI: verde = bueno, rojo = malo, negro = solo informativo.
VERDE_OK, ROJO_CRITICO = "#15803D", "#DC2626"
TONO_KPI = {"bueno": (VERDE_OK, "✓"), "malo": (ROJO_CRITICO, "▲"), "neutro": (TEXTO, "")}
COLOR_CARGA = {"Riesgo alto sin contactar": ROJO_CRITICO, "Pendientes de llamada": NEUTRO,
               "Contactados": PRIMARIO, "Cerrados": VERDE_OK}

# Símbolos dibujados (SVG) para riesgo y estado: el color nunca va solo.
_SVG = {
    "Alto": "<path d='M8 1.6 15.2 14.4H.8z' fill='currentColor'/>"
            "<path d='M8 6.2v3.9M8 12.2v.2' stroke='#fff' stroke-width='1.7' stroke-linecap='round'/>",
    "Medio": "<circle cx='8' cy='8' r='6.8' fill='currentColor'/>"
             "<path d='M4.9 8h6.2' stroke='#fff' stroke-width='1.7' stroke-linecap='round'/>",
    "Bajo": "<circle cx='8' cy='8' r='6.8' fill='currentColor'/>"
            "<path d='m4.9 8.3 2.1 2.1 4.1-4.4' fill='none' stroke='#fff' stroke-width='1.7' "
            "stroke-linecap='round' stroke-linejoin='round'/>",
    "info": "<circle cx='8' cy='8' r='6.6' fill='none' stroke='currentColor' stroke-width='1.4'/>"
            "<path d='M8 7.2v4M8 4.9v.1' stroke='currentColor' stroke-width='1.6' stroke-linecap='round'/>",
}
_GLIFO = {"Alto": "▲", "Medio": "●", "Bajo": "✓"}  # en tablas, donde no se puede dibujar SVG


def _svg(nombre: str, tam: int = 16) -> str:
    return (f"<svg class='ico' width='{tam}' height='{tam}' viewBox='0 0 16 16' aria-hidden='true' "
            f"focusable='false'>{_SVG[nombre]}</svg>")


AYUDA = {
    "hosp": "Ingresos al hospital en el último año. Más ingresos previos indican una salud más frágil "
            "y son lo que más eleva el riesgo de volver.",
    "destino": "Adónde va el paciente al salir. Los traslados a otros centros o a atención domiciliaria "
               "suelen implicar más necesidad de cuidados que el alta a domicilio.",
    "lab": "Exámenes de laboratorio hechos durante la estadía. Muchos exámenes reflejan un cuadro más complejo.",
    "icd9": "Código del diagnóstico principal (ej.: 250.83 diabetes, 428 insuficiencia cardiaca).",
    "med": "Número de medicamentos distintos administrados durante la estadía.",
    "dias": "Días que el paciente estuvo internado.",
    "edad": "Tramo de edad del paciente.",
    "ingreso": "Cómo llegó el paciente: emergencia, urgente o programado.",
    "urg": "Visitas a urgencias en el último año.",
    "insulina": "Uso de insulina y cómo cambió la dosis en la estadía.",
    "a1c": "HbA1c: promedio de glucosa de los últimos 2-3 meses.",
    "glu": "Glucosa más alta medida en sangre durante la estadía.",
}
AYUDA_KPI = {
    "seguimiento": "Pacientes con seguimiento abierto (todo estado salvo Cerrado). Es volumen informativo: "
                   "no es bueno ni malo por sí solo.",
    "a_tiempo": "Pacientes contactados dentro del plazo (Alto 48 h, Medio 72 h, Bajo 7 días) sobre los "
                "que ya debían estar contactados. Verde desde 75 %, rojo bajo 60 %.",
    "alto": "Pacientes abiertos de riesgo alto que aún no reciben la llamada. Plazo de contacto: 48 h.",
    "cerrados": "Seguimientos cerrados a 30 días en que el paciente no volvió a hospitalizarse.",
    "reingresos": "Pacientes con reingreso hospitalario confirmado antes de 30 días.",
}

VISTAS_JEFE = ["Resumen y KPIs", "Asignación de Pacientes", "Auditoría del Equipo"]
VISTAS_TPA = ["Mis Pacientes Asignados", "Evaluar Paciente con ML", "Generar Informe PDF"]

st.set_page_config(page_title="Seguimiento post-alta", page_icon=":material/local_hospital:", layout="wide")

st.markdown(f"""<style>
.block-container {{ padding-top: 3.6rem; padding-bottom: 3rem; max-width: 1240px; }}
::selection {{ background: rgba(31,129,168,0.22); color: {TEXTO}; }}
:focus-visible {{ outline: 2px solid {PRIMARIO}; outline-offset: 2px; }}
h1, h2, h3 {{ letter-spacing: -0.02em; text-wrap: balance; }}
h1 {{ margin-bottom: 0.2rem; }}
[data-testid="stBaseButton-primary"]:hover {{ background: {PRIMARIO_HOVER}; border-color: {PRIMARIO_HOVER}; }}
[data-testid="stDataFrame"], .kpi .val, .num {{ font-variant-numeric: tabular-nums; }}
.ico {{ display: inline-block; vertical-align: -0.18em; flex: none; }}
/* Etiquetas de filtros: tono suave en vez del primario saturado */
[data-baseweb="tag"] {{ background-color: #EEF6FA !important; border: 1px solid #B9DCEA; }}
[data-baseweb="tag"] span {{ color: {PRIMARIO_TEXTO} !important; }}
[data-baseweb="tag"] svg {{ fill: {PRIMARIO_TEXTO} !important; }}

/* Barra superior y navegación horizontal del jefe */
.marca {{ font-size: 1.15rem; font-weight: 700; color: {TEXTO}; letter-spacing: -0.01em; }}
.marca-sub {{ font-size: 0.85rem; color: {TEXTO_2}; }}
.quien {{ text-align: right; font-size: 0.85rem; color: {TEXTO_2}; line-height: 1.35; }}
.quien b {{ color: {TEXTO}; font-weight: 600; }}
.st-key-nav_jefe, .st-key-nav_jefe [data-testid="stRadio"] {{ width: 100% !important; }}
.st-key-nav_jefe [data-testid="stRadioGroup"] {{ gap: 0.25rem; border-bottom: 1px solid {BORDE}; width: 100%; }}
.st-key-nav_jefe [data-testid="stRadioOption"] {{ margin: 0 0 -1px; padding: 0.55rem 0.95rem 0.6rem;
  border-bottom: 2px solid transparent; cursor: pointer; transition: border-color 160ms ease-out; }}
.st-key-nav_jefe [data-testid="stRadioOption"] > div > div:first-child {{ display: none; }}
.st-key-nav_jefe [data-testid="stRadioOption"] p {{ color: {TEXTO_2}; font-weight: 500; font-size: 0.97rem; }}
.st-key-nav_jefe [data-testid="stRadioOption"]:hover p {{ color: {TEXTO}; }}
.st-key-nav_jefe [data-testid="stRadioOption"][data-selected="true"] {{ border-bottom-color: {PRIMARIO}; }}
.st-key-nav_jefe [data-testid="stRadioOption"][data-selected="true"] p {{ color: {TEXTO}; font-weight: 650; }}
.st-key-nav_jefe [data-testid="stRadioOption"]:has(input:focus-visible) {{ outline: 2px solid {PRIMARIO};
  outline-offset: -2px; border-radius: 6px 6px 0 0; }}

/* Tarjetas KPI */
.kpi {{ background: {TARJETA}; border: 1px solid {BORDE}; border-radius: 12px; padding: 16px 18px 14px;
  min-height: 10.4rem; }}
.kpi .lbl {{ color: {TEXTO}; font-size: 0.86rem; font-weight: 600; display: flex; gap: 6px; align-items: center; }}
.kpi .lbl .ayuda {{ color: {TEXTO}; }}
.kpi .val {{ color: {TEXTO}; font-size: 2rem; font-weight: 700; line-height: 1.15; margin-top: 4px;
  letter-spacing: -0.02em; display: flex; gap: 8px; align-items: baseline; }}
.kpi .val .sim {{ font-size: 1.15rem; }}
.kpi .sub {{ color: {TEXTO}; font-size: 0.82rem; margin-top: 2px; }}
.kpi .est {{ font-size: 0.85rem; font-weight: 600; margin-top: 8px; display: flex; gap: 6px; align-items: center; }}
.ayuda {{ color: {TEXTO_2}; cursor: help; display: inline-flex; }}

/* Chips de riesgo y plazo */
.chip {{ display: inline-flex; align-items: center; gap: 6px; border: 1px solid; border-radius: 999px;
  padding: 2px 10px 2px 7px; font-size: 0.85rem; font-weight: 600; white-space: nowrap; }}
.plazo {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.88rem; font-weight: 600; }}
.meta {{ color: {TEXTO_2}; font-size: 0.9rem; line-height: 1.6; }}
.meta a {{ color: {PRIMARIO_TEXTO}; }}
.lead {{ color: {TEXTO_2}; font-size: 1.05rem; max-width: 44rem; margin: 0 0 1.4rem; }}
.seccion {{ color: {TEXTO}; font-size: 1.08rem; font-weight: 650; margin: 1.6rem 0 0.15rem; }}
.seccion-sub {{ color: {TEXTO_2}; font-size: 0.88rem; margin-bottom: 0.6rem; }}

/* Panel de riesgo (evaluación) */
.riesgo {{ border-radius: 12px; padding: 18px 22px; border: 1px solid; }}
.riesgo .nivel {{ font-size: 1.45rem; font-weight: 700; display: flex; gap: 10px; align-items: center; }}
.riesgo .rec {{ color: {TEXTO}; font-size: 0.98rem; margin-top: 6px; }}
.riesgo .prob {{ color: {TEXTO}; font-size: 0.9rem; margin-top: 10px; }}

/* Bitácora */
.bit {{ border-top: 1px solid {BORDE}; padding: 8px 0; font-size: 0.88rem; }}
.bit .cuando {{ color: {TEXTO_2}; font-size: 0.8rem; }}
.bit .que {{ color: {TEXTO}; }}
.lista-plana {{ margin: 0; padding-left: 1.1rem; color: {TEXTO}; font-size: 0.92rem; line-height: 1.7; }}

/* Acceso por rol */
.rol-titulo {{ font-size: 1.25rem; font-weight: 700; color: {TEXTO}; margin: 0.2rem 0 0.3rem; }}
.rol-desc {{ color: {TEXTO_2}; font-size: 0.95rem; min-height: 3rem; }}
.modo {{ display: inline-flex; gap: 8px; align-items: center; font-size: 0.85rem; color: {TEXTO_2};
  background: {SUPERFICIE_2}; border-radius: 999px; padding: 4px 12px; }}
.modo .punto {{ width: 8px; height: 8px; border-radius: 50%; background: {PRIMARIO}; }}
.ct {{ color: {TEXTO}; font-size: 1.02rem; font-weight: 600; line-height: 1.35; margin: 0.4rem 0 0.2rem; }}
.cs {{ color: {TEXTO_2}; font-size: 0.85rem; margin-bottom: 0.2rem; }}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Datos y utilidades
# ---------------------------------------------------------------------------
@st.cache_resource
def _repo_cacheado(ruta_local: str | None, hay_credenciales: bool):
    return obtener_repositorio(ruta_local)


def repo():
    return _repo_cacheado(os.environ.get("FASE2_RUTA_LOCAL"), RUTA_CREDENCIALES.exists())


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
    return f"{int(x):,}".replace(",", ".")


def _pct(x, dec: int = 1) -> str:
    return "—" if x is None else f"{x * 100:.{dec}f} %".replace(".", ",")


def _dec(x: float, dec: int = 2) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def _e(texto) -> str:
    return html.escape(str(texto or ""))


def _fecha(valor, hora: bool = True) -> str:
    dt = a_fecha(valor)
    return "—" if dt is None else dt.strftime("%d-%m-%Y %H:%M" if hora else "%d-%m-%Y")


def _usuario_actual() -> dict:
    return repo().usuario(st.session_state["usuario_id"])


def _nombres_usuarios() -> dict:
    return {u["id"]: u["nombre"] for u in repo().listar_usuarios()}


def _salir() -> None:
    for k in ("rol", "usuario_id", "evaluacion", "lote"):
        st.session_state.pop(k, None)


def _seccion(titulo: str, sub: str = "") -> None:
    st.markdown(f"<div class='seccion'>{titulo}</div>" + (f"<div class='seccion-sub'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


def _chip_riesgo(nivel: str | None) -> str:
    if not nivel:
        return f"<span class='chip' style='color:{TEXTO_2};border-color:{BORDE}'>Sin evaluar</span>"
    color, fondo, tinta = RIESGO_COLOR[nivel]
    return (f"<span class='chip' style='color:{tinta};background:{fondo};border-color:{color}'>"
            f"<span style='color:{color};display:inline-flex'>{_svg(nivel, 14)}</span>Riesgo {nivel}</span>")


def _relativo(horas: float) -> str:
    horas = abs(horas)
    if horas < 1:
        return "menos de 1 h"
    return f"{int(horas)} h" if horas < 48 else f"{int(horas // 24)} días"


def _plazo(p: dict, ref: datetime) -> tuple[str, str]:
    """(texto con glifo para tablas, HTML con símbolo para fichas)."""
    seg = p["seguimiento"]
    if seg["estado"] == "Cerrado":
        return "Cerrado", f"<span class='plazo' style='color:{TEXTO_2}'>Seguimiento cerrado</span>"
    e = estado_plazo(p, ref)
    plazo = a_fecha(seg["plazo_contacto"])
    if e == "Vencido":
        t = f"Vencido hace {_relativo((ref - plazo).total_seconds() / 3600)}"
        return f"▲ {t}", f"<span class='plazo' style='color:{RIESGO_COLOR['Alto'][2]}'>{_svg('Alto', 15)}{t}</span>"
    if e == "En plazo":
        t = f"Contactar antes de {_relativo((plazo - ref).total_seconds() / 3600)}"
        return t, f"<span class='plazo' style='color:{TEXTO}'>{t} · {_fecha(plazo)}</span>"
    if e == "A tiempo":
        return "✓ Contactado a tiempo", (f"<span class='plazo' style='color:{RIESGO_COLOR['Bajo'][2]}'>"
                                         f"{_svg('Bajo', 15)}Contactado a tiempo</span>")
    return "● Contactado con atraso", (f"<span class='plazo' style='color:{AMBAR}'>{_svg('Medio', 15)}"
                                       f"Contactado con atraso</span>")


def _urgencia(p: dict, ref: datetime) -> tuple:
    """Orden de trabajo: vencidos, luego por plazo más cercano; contactados y cerrados al final."""
    seg = p["seguimiento"]
    e = estado_plazo(p, ref)
    grupo = 3 if seg["estado"] == "Cerrado" else {"Vencido": 0, "En plazo": 1}.get(e, 2)
    orden_riesgo = {"Alto": 0, "Medio": 1, "Bajo": 2}.get(riesgo_de(p), 3)
    return grupo, seg["plazo_contacto"] or "", orden_riesgo


def _tabla_pacientes(pacientes: list[dict], ref: datetime, nombres: dict, con_responsable: bool = True) -> pd.DataFrame:
    filas = []
    for p in sorted(pacientes, key=lambda p: _urgencia(p, ref)):
        riesgo = riesgo_de(p)
        fila = {
            "ID": p["id"], "Paciente": p["nombre"], "RUT": p["rut"],
            "Riesgo": f"{_GLIFO[riesgo]} {riesgo}" if riesgo else "Sin evaluar",
            "Probabilidad": (p.get("ml") or {}).get("probabilidad"),
            "Plazo de contacto": _plazo(p, ref)[0],
            "Estado": p["seguimiento"]["estado"],
            "Fármacos": p["seguimiento"]["retiro_farmacos"],
        }
        if con_responsable:
            fila["Responsable"] = nombres.get(p["seguimiento"]["asignado_a"], "Sin asignar")
        filas.append(fila)
    return pd.DataFrame(filas)


def _estilo_riesgo(df: pd.DataFrame):
    def color(v):
        for nivel, (c, fondo, tinta) in RIESGO_COLOR.items():
            if str(v).endswith(nivel):
                return f"color: {tinta}; background-color: {fondo}; font-weight: 600"
        return ""

    def plazo(v):
        tinta = {"▲": RIESGO_COLOR["Alto"][2], "●": AMBAR, "✓": RIESGO_COLOR["Bajo"][2]}.get(str(v)[:1])
        return f"color: {tinta}; font-weight: 600" if tinta else ""

    sty = df.style.map(color, subset=["Riesgo"])
    if "Plazo de contacto" in df:
        sty = sty.map(plazo, subset=["Plazo de contacto"])
    return sty


def _config_columnas() -> dict:
    return {"Probabilidad": st.column_config.ProgressColumn("Probabilidad", min_value=0.0, max_value=1.0,
                                                            format="percent", width="small")}


def _kpi(etiqueta_txt: str, valor: str, sub: str = "", tono: str = "neutro", estado: str = "",
         ayuda: str = "") -> None:
    """Tarjeta KPI con semáforo estricto.

    tono 'neutro': solo texto negro (volumen informativo, sin símbolo ni color).
    tono 'bueno':  valor y estado en verde #15803D con ✓.
    tono 'malo':   valor y estado en rojo #DC2626 con ▲.
    """
    if tono not in TONO_KPI:
        raise ValueError(f"tono de KPI inválido: {tono!r}; use uno de {sorted(TONO_KPI)}")
    color, simbolo = TONO_KPI[tono]
    tip = ""
    if ayuda:
        a = html.escape(ayuda, quote=True)
        tip = f"<span class='ayuda' title='{a}' aria-label='{a}' tabindex='0'>{_svg('info', 14)}</span>"
    sim = f"<span class='sim' aria-hidden='true'>{simbolo}</span>" if simbolo else ""
    est = (f"<div class='est' style='color:{color}'><span aria-hidden='true'>{simbolo}</span>"
           f"<span>{estado}</span></div>") if estado and tono != "neutro" else ""
    st.markdown(f"<div class='kpi kpi-{tono}'><div class='lbl'>{etiqueta_txt}{tip}</div>"
                f"<div class='val' style='color:{color}'>{sim}<span>{valor}</span></div>"
                f"<div class='sub'>{sub}</div>{est}</div>", unsafe_allow_html=True)


def _titulo(texto: str, sub: str = "") -> None:
    st.markdown(f"<div class='ct'>{texto}</div>" + (f"<div class='cs'>{sub}</div>" if sub else ""),
                unsafe_allow_html=True)


def _estilo(fig: go.Figure, alto: int = 380, leyenda: bool = True) -> go.Figure:
    fig.update_layout(
        height=alto, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXTO, size=13), margin=dict(l=10, r=10, t=10, b=10),
        showlegend=leyenda, legend=dict(orientation="h", y=-0.2, x=0, font=dict(color=TEXTO_2)),
        hoverlabel=dict(bgcolor="#FFFFFF", font=dict(color=TEXTO), bordercolor=BORDE))
    fig.update_xaxes(gridcolor="#EEF2F6", zeroline=False, linecolor=BORDE, tickfont=dict(color=TEXTO_2))
    fig.update_yaxes(gridcolor="#EEF2F6", zeroline=False, linecolor=BORDE, tickfont=dict(color=TEXTO_2))
    return fig


def _mostrar(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _modo_datos() -> str:
    r = repo()
    return f"<span class='modo'><span class='punto'></span>{_e(r.descripcion)}</span>"


# ---------------------------------------------------------------------------
# Componentes clínicos compartidos
# ---------------------------------------------------------------------------
_CLINICO_DEFECTO = {
    "race": "Caucasian", "gender": "Female", "age": "[60-70)", "admission_type_id": 1,
    "discharge_disposition_id": 1, "insulin": "No", "change": "No", "diabetesMed": "Yes", "diag_1": "428",
    "A1Cresult": "None", "max_glu_serum": "None", "time_in_hospital": 4, "num_lab_procedures": 43,
    "num_procedures": 1, "num_medications": 16, "number_outpatient": 0, "number_emergency": 0,
    "number_inpatient": 0, "number_diagnoses": 7,
}


def _indice(opciones: list, valor, defecto: int = 0) -> int:
    try:
        return opciones.index(valor)
    except ValueError:
        return defecto


def _formulario_clinico(clave: str, base: dict | None, boton: str) -> tuple[bool, dict]:
    """Formulario con las 19 variables del modelo, precargado con `base`. Devuelve (enviado, clínico)."""
    b = {**_CLINICO_DEFECTO, **{k: v for k, v in (base or {}).items() if v is not None}}
    with st.form(f"form_{clave}"):
        c1, c2 = st.columns(2)
        with c1:
            n_hosp = st.number_input("Hospitalizaciones previas (último año)", 0, 30, int(b["number_inpatient"]),
                                     help=AYUDA["hosp"])
            n_lab = st.number_input("N.º de exámenes de laboratorio", 0, 150, int(b["num_lab_procedures"]),
                                    help=AYUDA["lab"])
            n_med = st.number_input("N.º de medicamentos", 0, 100, int(b["num_medications"]), help=AYUDA["med"])
        with c2:
            destinos = list(DESTINOS_ALTA)
            destino = st.selectbox("Destino al alta", destinos,
                                   index=_indice(destinos, int(b["discharge_disposition_id"])),
                                   format_func=lambda k: f"{k} - {DESTINOS_ALTA[k]}", help=AYUDA["destino"])
            diag = st.text_input("Diagnóstico principal (código ICD-9)", value=str(b["diag_1"]), help=AYUDA["icd9"])
            dias = st.number_input("Días de hospitalización", 1, 14, int(b["time_in_hospital"]), help=AYUDA["dias"])

        with st.expander("Variables clínicas y demográficas adicionales"):
            a1, a2, a3 = st.columns(3)
            with a1:
                edad = st.selectbox("Edad", EDADES, index=_indice(EDADES, b["age"], 6), help=AYUDA["edad"])
                genero = st.selectbox("Sexo", ["Female", "Male"], index=_indice(["Female", "Male"], b["gender"]),
                                      format_func=lambda x: valor_legible("gender", x))
                raza = st.selectbox("Raza / etnia", RAZAS, index=_indice(RAZAS, b["race"], len(RAZAS) - 1),
                                    format_func=lambda x: valor_legible("race", x))
                tipos = list(TIPOS_INGRESO)
                tipo_ingreso = st.selectbox("Tipo de ingreso", tipos,
                                            index=_indice(tipos, int(b["admission_type_id"])),
                                            format_func=lambda k: f"{k} - {TIPOS_INGRESO[k]}", help=AYUDA["ingreso"])
            with a2:
                n_proc = st.number_input("N.º de procedimientos", 0, 6, int(b["num_procedures"]))
                n_diag = st.number_input("N.º de diagnósticos registrados", 1, 16, int(b["number_diagnoses"]))
                n_amb = st.number_input("Visitas ambulatorias (último año)", 0, 50, int(b["number_outpatient"]))
                n_urg = st.number_input("Visitas a urgencias (último año)", 0, 50, int(b["number_emergency"]),
                                        help=AYUDA["urg"])
            with a3:
                ins_op = ["No", "Steady", "Up", "Down"]
                insulina = st.selectbox("Insulina", ins_op, index=_indice(ins_op, b["insulin"]),
                                        format_func=lambda x: valor_legible("insulin", x), help=AYUDA["insulina"])
                cambio = st.selectbox("¿Cambio de medicación?", ["No", "Ch"], index=_indice(["No", "Ch"], b["change"]),
                                      format_func=lambda x: valor_legible("change", x))
                med_dm = st.selectbox("¿Medicación antidiabética?", ["Yes", "No"],
                                      index=_indice(["Yes", "No"], b["diabetesMed"]),
                                      format_func=lambda x: valor_legible("diabetesMed", x))
                a1c_op = ["None", "Norm", ">7", ">8"]
                a1c = st.selectbox("Resultado de HbA1c", a1c_op, index=_indice(a1c_op, b["A1Cresult"]),
                                   format_func=lambda x: valor_legible("A1Cresult", x), help=AYUDA["a1c"])
                glu_op = ["None", "Norm", ">200", ">300"]
                glu = st.selectbox("Glucosa sérica máxima", glu_op, index=_indice(glu_op, b["max_glu_serum"]),
                                   format_func=lambda x: valor_legible("max_glu_serum", x), help=AYUDA["glu"])
        enviado = st.form_submit_button(boton, type="primary", width="stretch")

    clinico = {
        "race": None if raza == "Desconocido" else raza, "gender": genero, "age": edad,
        "admission_type_id": tipo_ingreso, "discharge_disposition_id": destino,
        "insulin": insulina, "change": cambio, "diabetesMed": med_dm,
        "diag_1": diag.strip() or None, "A1Cresult": a1c, "max_glu_serum": glu,
        "time_in_hospital": dias, "num_lab_procedures": n_lab, "num_procedures": n_proc,
        "num_medications": n_med, "number_outpatient": n_amb, "number_emergency": n_urg,
        "number_inpatient": n_hosp, "number_diagnoses": n_diag,
    }
    return enviado, clinico


def _panel_riesgo(ml: dict) -> None:
    nivel = ml["riesgo"]
    color, fondo, tinta = RIESGO_COLOR[nivel]
    st.markdown(
        f"<div class='riesgo' style='background:{fondo};border-color:{color}'>"
        f"<div class='nivel' style='color:{color}'>{_svg(nivel, 22)}Riesgo {nivel.upper()}</div>"
        f"<div class='rec'>{RECOMENDACION[nivel]}</div>"
        f"<div class='prob num'>Probabilidad de readmisión &lt;30 días: <b>{_pct(ml['probabilidad'])}</b>"
        f" · umbral de alerta {_pct(ml['umbral'])}</div></div>", unsafe_allow_html=True)
    if ml.get("observacion"):
        st.warning(ml["observacion"])


def _grafico_factores(factores: list[dict]) -> None:
    if not factores:
        return
    imp = pd.DataFrame(factores)
    imp["etiqueta"] = [f"{etiqueta(v)}: {valor_legible(v, val)}" for v, val in zip(imp["variable"], imp["valor"])]
    principal = imp.iloc[0]
    verbo = "aumenta" if principal["contribucion"] > 0 else "reduce"
    _titulo(f"{etiqueta(principal['variable'])} es lo que más pesa y {verbo} el riesgo",
            "Contribución de cada variable a esta predicción (valores de Shapley de XGBoost)")
    orden = imp.iloc[::-1]
    fig = go.Figure()
    for nombre, mascara, color in [("Aumenta el riesgo", orden["contribucion"] > 0, AMBAR),
                                   ("Reduce el riesgo", orden["contribucion"] <= 0, PRIMARIO)]:
        d = orden[mascara]
        if len(d):
            fig.add_trace(go.Bar(x=d["contribucion"], y=d["etiqueta"], orientation="h", name=nombre,
                                 marker=dict(color=color, cornerradius=4),
                                 hovertemplate="%{y}<br>Contribución: %{x:.3f}<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(orden["etiqueta"]), automargin=True)
    fig.update_layout(bargap=0.45)
    _mostrar(_estilo(fig, alto=300))


def _bitacora_html(bitacora: list[dict], limite: int = 8) -> str:
    if not bitacora:
        return f"<div class='meta'>Sin registros todavía.</div>"
    filas = []
    for b in sorted(bitacora, key=lambda b: b["fecha"], reverse=True)[:limite]:
        filas.append(f"<div class='bit'><div class='cuando num'>{_fecha(b['fecha'])} · {_e(b['autor'])}</div>"
                     f"<div class='que'><b>{_e(b['accion'])}</b> · {_e(b['detalle'])}</div></div>")
    return "".join(filas)


def _descarga_pdf(paciente: dict, tipo: str, clave: str, autor: dict | None) -> None:
    """Botón de descarga del informe; si el paciente está registrado, deja constancia en la bitácora."""
    datos = generar_informe_pdf(paciente, tipo=tipo, usuarios=repo().listar_usuarios(),
                                generado_por=(autor or {}).get("nombre", ""))

    def registrar():
        if paciente.get("id") and autor:
            try:
                repo().agregar_bitacora(paciente["id"], autor, "Informe PDF", f"{TIPOS_PDF[tipo]} generado.")
            except (KeyError, PermissionError):
                pass

    st.download_button(f"Descargar PDF · {TIPOS_PDF[tipo]}", datos, file_name=nombre_archivo(paciente, tipo),
                       mime="application/pdf", type="primary", key=f"pdf_{clave}", on_click=registrar,
                       icon=":material/download:")


# ---------------------------------------------------------------------------
# Pantalla de acceso por rol
# ---------------------------------------------------------------------------
def pantalla_acceso() -> None:
    r = repo()
    st.markdown("# Seguimiento post-alta")
    st.markdown("<p class='lead'>Priorice el contacto con pacientes diabéticos según su riesgo de volver al "
                "hospital en menos de 30 días. Elija cómo quiere entrar.</p>", unsafe_allow_html=True)

    pacientes = r.listar_pacientes()
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        jefes = [u for u in r.listar_usuarios() if u["rol"] == ROL_JEFE]
        st.markdown("<div class='rol-titulo'>Jefe Clínico</div><div class='rol-desc'>Carga las altas del día, "
                    "corre el modelo, asigna pacientes al equipo y audita el cumplimiento.</div>",
                    unsafe_allow_html=True)
        jefe = st.selectbox("Usuario", jefes, format_func=lambda u: f"{u['nombre']} · {u.get('cargo', '')}",
                            key="sel_jefe")
        if st.button("Entrar como Jefe Clínico", type="primary", width="stretch", key="entrar_jefe"):
            st.session_state.update(rol=ROL_JEFE, usuario_id=jefe["id"])
            st.rerun()
    with c2, st.container(border=True):
        trabajadores = r.trabajadores()
        carga = {t["id"]: sum(p["seguimiento"]["asignado_a"] == t["id"] and p["seguimiento"]["estado"] != "Cerrado"
                              for p in pacientes) for t in trabajadores}
        st.markdown("<div class='rol-titulo'>Trabajador Post-Alta</div><div class='rol-desc'>Contacta a sus "
                    "pacientes asignados, registra el seguimiento y genera informes clínicos.</div>",
                    unsafe_allow_html=True)
        trabajador = st.selectbox("Usuario", trabajadores, key="sel_tpa",
                                  format_func=lambda u: f"{u['nombre']} · {carga[u['id']]} pacientes abiertos")
        if st.button("Entrar como Trabajador Post-Alta", type="primary", width="stretch", key="entrar_tpa"):
            st.session_state.update(rol=ROL_POST_ALTA, usuario_id=trabajador["id"])
            st.rerun()

    st.markdown(f"<div style='margin-top:1.2rem'>{_modo_datos()}</div>", unsafe_allow_html=True)
    if getattr(r, "motivo", ""):
        st.warning(f"{r.motivo} Se usa el modo local mientras tanto.")
    elif r.modo == "local":
        st.caption("Para conectar Firestore, agregue firebase_credentials.json en la raíz del proyecto e "
                   "instale firebase-admin. Los pacientes de demostración son ficticios.")


# ---------------------------------------------------------------------------
# Jefe clínico
# ---------------------------------------------------------------------------
def encabezado_jefe(usuario: dict) -> str:
    c1, c2, c3 = st.columns([5, 3, 1.3], vertical_alignment="center")
    c1.markdown("<div class='marca'>Seguimiento post-alta</div>"
                "<div class='marca-sub'>Readmisión en diabetes · Jefatura clínica</div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='quien'><b>{_e(usuario['nombre'])}</b> · {_e(usuario.get('cargo', ''))}"
                f"<br>{_modo_datos()}</div>", unsafe_allow_html=True)
    c3.button("Cambiar de rol", on_click=_salir, key="salir_jefe", width="stretch")
    return st.radio("Navegación", VISTAS_JEFE, horizontal=True, label_visibility="collapsed", key="nav_jefe")


def tono_a_tiempo(pct: float | None) -> str:
    """Verde desde la meta (75 %), rojo bajo el mínimo (60 %), negro entre ambos o sin datos."""
    if pct is None:
        return "neutro"
    return "bueno" if pct >= META_A_TIEMPO else "malo" if pct < MINIMO_A_TIEMPO else "neutro"


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def kpis_jefe(pacientes: list[dict], ref: datetime) -> None:
    k = calcular_kpis(pacientes, ref)
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:  # volumen: neutro, solo negro
        _kpi("Total pacientes en seguimiento", _n(k["en_seguimiento"]),
             f"{_plural(k['sin_asignar'], 'sin responsable', 'sin responsable')} · {k['cerrados']} cerrados",
             ayuda=AYUDA_KPI["seguimiento"])
    with c2:
        pct, tono = k["pct_a_tiempo"], tono_a_tiempo(k["pct_a_tiempo"])
        estado = {"bueno": f"Cumple la meta de {_pct(META_A_TIEMPO, 0)}",
                  "malo": f"Bajo el mínimo de {_pct(MINIMO_A_TIEMPO, 0)}"}.get(tono, "")
        sub = (f"{k['contactados_a_tiempo']} de {k['contactos_exigibles']} con plazo exigible"
               if pct is not None else "Aún no vence ningún plazo de contacto")
        if tono == "neutro" and pct is not None:
            sub += f" · meta {_pct(META_A_TIEMPO, 0)}"
        _kpi("% contactados a tiempo", _pct(pct, 0), sub, tono, estado, AYUDA_KPI["a_tiempo"])
    with c3:
        n = k["alto_sin_contactar"]
        _kpi("Riesgo alto sin contactar", _n(n), "abiertos, plazo de contacto 48 h",
             "malo" if n else "bueno", "Llamar hoy" if n else "Todos contactados", AYUDA_KPI["alto"])
    with c4:
        n = k["cerrados_sin_reingreso"]
        _kpi("Cerrados sin reingreso", _n(n), f"de {k['cerrados']} seguimientos cerrados",
             "bueno" if n else "neutro", "30 días sin volver" if n else "", AYUDA_KPI["cerrados"])
    with c5:
        n = k["readmitidos"]
        _kpi("Reingresos confirmados", _n(n), "antes de 30 días", "malo" if n else "bueno",
             _plural(k["detectadas"], "alertado por el modelo", "alertados por el modelo") if n else "Sin reingresos",
             AYUDA_KPI["reingresos"])
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Gráficos del dashboard del jefe (Plotly, exploración solo con tooltips)
# ---------------------------------------------------------------------------
def _hallazgo_carga(filas: list[dict]) -> str:
    if not filas:
        return "Aún no hay pacientes en seguimiento"
    peor = max(filas, key=lambda f: (f["Riesgo alto sin contactar"], f["Pendientes de llamada"]))
    n = peor["Riesgo alto sin contactar"]
    if n:
        casos = _plural(n, "caso de riesgo alto sin contactar", "casos de riesgo alto sin contactar")
        if peor["trabajador"] == SIN_ASIGNAR:
            return f"Hay {casos} sin responsable: asígnelos primero"
        return f"{peor['trabajador']} acumula {casos}: evalúe reasignar"
    mayor = max(filas, key=lambda f: f["Pendientes de llamada"])
    if mayor["Pendientes de llamada"]:
        return (f"Sin riesgo alto pendiente; {mayor['trabajador']} tiene la mayor cola "
                f"({_plural(mayor['Pendientes de llamada'], 'llamada', 'llamadas')})")
    return "Sin llamadas pendientes: el equipo está al día"


def _grafico_carga(filas: list[dict]) -> go.Figure:
    nombres = [f["trabajador"] for f in filas]
    fig = go.Figure()
    for cat in CATEGORIAS_CARGA:
        valores = [f[cat] for f in filas]
        fig.add_trace(go.Bar(
            y=nombres, x=valores, name=cat, orientation="h",
            marker=dict(color=COLOR_CARGA[cat], line=dict(color=TARJETA, width=1)),
            text=[v if v else "" for v in valores], textposition="inside", insidetextanchor="middle",
            textfont=dict(color=TEXTO if cat == "Pendientes de llamada" else TARJETA, size=13),
            hovertemplate=f"{cat}: %{{x}}<extra></extra>"))
    total_max = max((f["total"] for f in filas), default=0)
    fig.add_trace(go.Scatter(  # total al final de cada barra
        y=nombres, x=[f["total"] for f in filas], mode="text", text=[f"  {f['total']}" for f in filas],
        textposition="middle right", textfont=dict(color=TEXTO_2, size=12), hoverinfo="skip", showlegend=False))
    fig.update_layout(barmode="stack", bargap=0.38, hovermode="y unified")
    fig.update_xaxes(title=dict(text="Pacientes", font=dict(color=TEXTO_2, size=12)), dtick=1 if total_max <= 10 else None,
                     range=[0, total_max * 1.15 + 0.5], showgrid=True)
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False)
    fig = _estilo(fig, alto=150 + 52 * max(len(filas), 1))
    fig.update_layout(legend=dict(orientation="h", y=-0.28, x=0, traceorder="normal"))
    return fig


def _hallazgo_evolucion(periodos: list[dict], frecuencia: str) -> str:
    if not any(p["altas"] for p in periodos):
        return "Sin altas registradas en el periodo"
    pico = max(periodos, key=lambda p: (p["altas"], p["inicio"]))
    unidad = "La semana del" if frecuencia == "semana" else "En"
    texto = (f"{unidad} {pico['etiqueta']} ingresaron {_plural(pico['altas'], 'alta', 'altas')}, "
             f"{pico['riesgo_alto']} de riesgo alto")
    reingresos = sum(p["reingresos"] for p in periodos)
    return texto + (f" · {_plural(reingresos, 'reingreso confirmado', 'reingresos confirmados')}" if reingresos else "")


def _grafico_evolucion(periodos: list[dict]) -> go.Figure:
    x = [p["etiqueta"] for p in periodos]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x, y=[p["altas"] for p in periodos], name="Altas ingresadas al seguimiento",
        marker=dict(color=PRIMARIO, cornerradius=4), width=0.55,
        customdata=[p["reingresos"] for p in periodos],
        hovertemplate="Altas: %{y}<br>Reingresos confirmados: %{customdata}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=x, y=[p["riesgo_alto"] for p in periodos], name="Riesgo alto", mode="lines+markers",
        line=dict(color=ROJO_CRITICO, width=2.5), marker=dict(size=8, symbol="triangle-up", color=ROJO_CRITICO),
        hovertemplate="Riesgo alto: %{y}<extra></extra>"))
    tope = max((max(p["altas"], p["riesgo_alto"]) for p in periodos), default=0)
    fig.update_layout(hovermode="x unified")
    fig.update_yaxes(title=dict(text="Pacientes", font=dict(color=TEXTO_2, size=12)), rangemode="tozero",
                     dtick=1 if tope <= 10 else None, range=[0, tope * 1.15 + 0.5])
    fig.update_xaxes(type="category", showgrid=False)
    return _estilo(fig, alto=330)


def _hallazgo_cobertura(filas: list[dict]) -> str:
    alto = next((f for f in filas if f["riesgo"] == "Alto"), None)
    if not alto or not alto["total"]:
        return "Aún no hay pacientes evaluados en riesgo alto"
    if alto["pendientes"]:
        return f"Riesgo alto: {alto['pendientes']} de {alto['total']} pacientes siguen sin contacto"
    return f"Los {alto['total']} pacientes de riesgo alto ya fueron contactados"


def _grafico_cobertura(filas: list[dict]) -> go.Figure:
    niveles = [f["riesgo"] for f in filas]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=niveles, y=[f["contactados"] for f in filas], name="Contactados",
        marker=dict(color=PRIMARIO, cornerradius=4), text=[f["contactados"] for f in filas],
        textposition="outside", textfont=dict(color=TEXTO),
        customdata=[f["total"] for f in filas], hovertemplate="Contactados: %{y} de %{customdata}<extra></extra>"))
    fig.add_trace(go.Bar(
        x=niveles, y=[f["pendientes"] for f in filas], name="Pendientes (rojo en riesgo alto)",
        marker=dict(color=[ROJO_CRITICO if n == "Alto" else NEUTRO for n in niveles], cornerradius=4),
        text=[f["pendientes"] for f in filas], textposition="outside", textfont=dict(color=TEXTO),
        customdata=[f["total"] for f in filas], hovertemplate="Pendientes: %{y} de %{customdata}<extra></extra>"))
    alto = next((f for f in filas if f["riesgo"] == "Alto"), None)
    tope = max((max(f["contactados"], f["pendientes"]) for f in filas), default=0)
    if alto and alto["pendientes"]:
        fig.add_annotation(x="Alto", y=max(alto["contactados"], alto["pendientes"]) + tope * 0.18 + 0.6,
                           text=f"<b>▲ Brecha: {alto['pendientes']} sin contacto</b>", showarrow=False,
                           font=dict(color=ROJO_CRITICO, size=13))
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08, hovermode="x unified")
    fig.update_yaxes(title=dict(text="Pacientes", font=dict(color=TEXTO_2, size=12)),
                     dtick=1 if tope <= 10 else None, range=[0, tope * 1.45 + 1])
    fig.update_xaxes(type="category", showgrid=False, title=dict(text="Nivel de riesgo", font=dict(color=TEXTO_2, size=12)))
    return _estilo(fig, alto=330)


def dashboard_jefe(pacientes: list[dict], ref: datetime) -> None:
    """Los 3 gráficos de gestión. Único control de la vista: Por mes / Por semana."""
    if not pacientes:
        st.info("Aún no hay pacientes registrados. Cargue las altas del día en Asignación de Pacientes.")
        return
    g1, g3 = st.columns([1.25, 1], gap="large")
    with g1:
        filas = carga_por_trabajador(pacientes, repo().listar_usuarios())
        _titulo(_hallazgo_carga(filas), "Casos por trabajador post-alta · pase el mouse para ver el detalle")
        _mostrar(_grafico_carga(filas))
    with g3:
        cobertura = cobertura_por_riesgo(pacientes)
        _titulo(_hallazgo_cobertura(cobertura), "Contactados frente a pendientes por nivel de riesgo")
        _mostrar(_grafico_cobertura(cobertura))
    periodo = st.session_state.get("periodo_evolucion", "Por mes")
    frecuencia = "semana" if periodo == "Por semana" else "mes"
    periodos = evolucion_altas(pacientes, frecuencia, ref)
    t1, t2 = st.columns([4, 1.4], vertical_alignment="bottom")
    with t1:
        _titulo(_hallazgo_evolucion(periodos, frecuencia),
                f"Altas que ingresaron al seguimiento y casos de riesgo alto, {periodo.lower()}")
    with t2:
        st.radio("Agrupar", ["Por mes", "Por semana"], horizontal=True, label_visibility="collapsed",
                 key="periodo_evolucion")
    _mostrar(_grafico_evolucion(periodos))


def vista_resumen(pacientes: list[dict], ref: datetime) -> None:
    nombres = _nombres_usuarios()
    dashboard_jefe(pacientes, ref)
    abiertos = [p for p in pacientes if p["seguimiento"]["estado"] != "Cerrado"]
    criticos = [p for p in abiertos if estado_plazo(p, ref) == "Vencido"
                or (riesgo_de(p) == "Alto" and not p["seguimiento"]["asignado_a"])]

    _seccion("Atención inmediata", "Plazos de contacto vencidos y pacientes de riesgo alto sin responsable.")
    if criticos:
        df = _tabla_pacientes(criticos, ref, nombres)
        st.dataframe(_estilo_riesgo(df), width="stretch", hide_index=True, column_config=_config_columnas())
    else:
        st.success("No hay plazos vencidos ni pacientes de riesgo alto sin responsable.")

    _seccion("Pacientes en seguimiento", "Seguimientos abiertos ordenados por urgencia de contacto. "
             "Haga clic en el encabezado de una columna para reordenar.")
    if abiertos:
        df = _tabla_pacientes(abiertos, ref, nombres)
        st.dataframe(_estilo_riesgo(df), width="stretch", hide_index=True, column_config=_config_columnas())
    else:
        st.info("No hay seguimientos abiertos.")


def _reportes(pacientes: list[dict], ref: datetime) -> None:
    nombres = _nombres_usuarios()
    reporte = pd.DataFrame([{
        "id": p["id"], "nombre": p["nombre"], "rut": p["rut"], "telefono": p["telefono"],
        "fecha_alta": p["fecha_alta"], "servicio_alta": p.get("servicio_alta", ""),
        "riesgo": riesgo_de(p), "probabilidad": (p.get("ml") or {}).get("probabilidad"),
        "responsable": nombres.get(p["seguimiento"]["asignado_a"], "Sin asignar"),
        "estado": p["seguimiento"]["estado"], "plazo_contacto": p["seguimiento"]["plazo_contacto"],
        "cumplimiento_plazo": estado_plazo(p, ref), "fecha_contacto": p["seguimiento"]["fecha_contacto"],
        "retiro_farmacos": p["seguimiento"]["retiro_farmacos"], "readmitido": p["seguimiento"]["readmitido"],
        "observaciones": p["seguimiento"]["observaciones"],
    } for p in pacientes])
    _seccion("Reportes")
    d1, d2 = st.columns([1, 2], vertical_alignment="top")
    d1.download_button("Reporte de seguimiento (CSV)", reporte.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"reporte_seguimiento_{ref:%Y%m%d}.csv", mime="text/csv",
                       icon=":material/download:", width="stretch")
    with d2.expander("Informe PDF de un paciente"):
        p = st.selectbox("Paciente", pacientes, key="pdf_jefe_paciente",
                         format_func=lambda p: f"{p['nombre']} · {p['rut']} · {p['id']}")
        tipo = st.radio("Contenido", list(TIPOS_PDF), format_func=TIPOS_PDF.get, horizontal=True, key="pdf_jefe_tipo")
        if p:
            _descarga_pdf(p, tipo, "jefe", _usuario_actual())


def _cargar_lote(fuente, nombre: str) -> None:
    contenido = fuente.getvalue() if hasattr(fuente, "getvalue") else Path(fuente).read_bytes()
    firma = hashlib.sha1(contenido).hexdigest()
    lote = st.session_state.get("lote")
    if lote and lote["firma"] == firma:
        return
    try:
        df = leer_csv(fuente)
        excluidas = columnas_identificadoras(df)
        res = predecir_lote(df.drop(columns=[c for c in COLUMNAS_IDENTIDAD if c in df]))  # RNF-03
    except ValueError as e:
        st.session_state["lote"] = {"firma": firma, "error": str(e)}
        return
    except Exception as e:  # CSV corrupto, tipos inesperados, etc.
        st.session_state["lote"] = {"firma": firma, "error": f"No se pudo procesar el archivo: {e}"}
        return
    st.session_state["lote"] = {"firma": firma, "nombre": nombre, "df": df, "res": res,
                                "excluidas": excluidas, "registrado": False, "error": None}


def _registrar_lote(lote: dict, autor: dict) -> tuple[int, int]:
    r = repo()
    df, res = lote["df"], lote["res"]
    creados = omitidos = 0
    fecha_lote = ahora()
    ruts = r.ruts_existentes()  # una sola lectura de la base para todo el lote
    for i in range(len(df)):
        fila = df.iloc[i]
        if res["observacion"].iloc[i]:  # fallecidos u hospicio: no aplica seguimiento
            omitidos += 1
            continue
        extra = {c: ("" if es_vacio(fila.get(c)) else str(fila.get(c)).strip()) for c in COLUMNAS_IDENTIDAD}
        if extra["rut"] and r.existe_rut(extra["rut"], ruts):
            omitidos += 1
            continue
        clinico = {c: fila[c] for c in COLUMNAS_ENTRADA}
        p = nuevo_paciente(
            extra["nombre"] or f"{res[COLUMNA_ID_ANONIMO].iloc[i]} · lote {fecha_lote:%d-%m}", extra["rut"],
            extra["telefono"], clinico, fecha_alta=extra["fecha_alta"] or fecha_lote,
            origen=f"lote {lote['nombre']}", servicio_alta=extra["servicio_alta"], ml=evaluar_clinico(clinico))
        r.crear_paciente(p, autor)
        ruts.add(normalizar_texto(extra["rut"]))  # evita duplicados dentro del mismo CSV
        creados += 1
    return creados, omitidos


def _asignacion_automatica(pacientes: list[dict], autor: dict) -> int:
    """Reparte los pacientes abiertos sin responsable, del más riesgoso al menos, al trabajador con menos carga."""
    r = repo()
    trabajadores = r.trabajadores()
    carga = {t["id"]: sum(p["seguimiento"]["asignado_a"] == t["id"] and p["seguimiento"]["estado"] != "Cerrado"
                          for p in pacientes) for t in trabajadores}
    pendientes = [p for p in pacientes if not p["seguimiento"]["asignado_a"] and p["seguimiento"]["estado"] != "Cerrado"]
    pendientes.sort(key=lambda p: -((p.get("ml") or {}).get("probabilidad") or 0))
    for p in pendientes:
        destino = min(carga, key=lambda t: (carga[t], t))
        r.asignar(p["id"], destino, autor)
        carga[destino] += 1
    return len(pendientes)


def vista_asignacion(pacientes: list[dict], ref: datetime) -> None:
    usuario = _usuario_actual()
    _seccion("Cargar altas del día",
             "CSV con una fila por alta y las 19 variables del modelo. Columnas opcionales para el registro: "
             "nombre, rut, telefono, servicio_alta, fecha_alta.")
    archivo = st.file_uploader("Archivo CSV de altas", type=["csv"], label_visibility="collapsed")
    c1, c2 = st.columns([1, 2])
    if RUTA_EJEMPLO_ALTAS.exists() and c1.button("Probar con altas de ejemplo", icon=":material/upload_file:"):
        _cargar_lote(RUTA_EJEMPLO_ALTAS, RUTA_EJEMPLO_ALTAS.name)
    with c2.expander("Columnas requeridas"):
        st.code(", ".join(COLUMNAS_ENTRADA))
        st.caption("Si el archivo trae patient_nbr o encounter_id, se excluyen de los resultados (RNF-03).")
        if RUTA_EJEMPLO_ALTAS.exists():
            st.download_button("Descargar CSV de ejemplo", RUTA_EJEMPLO_ALTAS.read_bytes(),
                               file_name=RUTA_EJEMPLO_ALTAS.name, mime="text/csv")
    if archivo is not None:
        _cargar_lote(archivo, archivo.name)

    lote = st.session_state.get("lote")
    if lote:
        if lote.get("error"):
            st.error(lote["error"])
        else:
            res = lote["res"]
            n, n_alto = len(res), int((res["riesgo"] == "Alto").sum())
            st.markdown(f"<div class='meta'><b style='color:{TEXTO}'>{_e(lote['nombre'])}</b> · {_n(n)} altas "
                        f"evaluadas · <span style='color:{RIESGO_COLOR['Alto'][0]}'>{_svg('Alto', 14)}</span> "
                        f"{_n(n_alto)} en riesgo alto ({_pct(n_alto / n if n else 0)})</div>", unsafe_allow_html=True)
            if lote["excluidas"]:
                st.info(f"Anonimización (RNF-03): se excluyeron {', '.join(lote['excluidas'])} de la tabla y de la "
                        "descarga. Cada fila se identifica con un índice anónimo: Paciente_001 es la primera fila.")
            n_obs = int((res["observacion"] != "").sum())
            if n_obs:
                st.warning(f"{n_obs} altas por fallecimiento u hospicio no pueden ser readmitidas: no se registran.")
            orden = res.sort_values("probabilidad_readmision", ascending=False)
            destacadas = [COLUMNA_ID_ANONIMO, "probabilidad_readmision", "riesgo", "alerta", "observacion"]
            tabla = orden[destacadas + [c for c in orden.columns if c not in destacadas]]
            vista = tabla.rename(columns={"riesgo": "Riesgo"})
            vista["Riesgo"] = [f"{_GLIFO[r]} {r}" for r in vista["Riesgo"]]
            st.dataframe(_estilo_riesgo(vista), width="stretch", height=300, hide_index=True, column_config={
                COLUMNA_ID_ANONIMO: "Paciente",
                "probabilidad_readmision": st.column_config.ProgressColumn(
                    "Probabilidad", min_value=0.0, max_value=1.0, format="percent"),
                "alerta": "Alerta", "observacion": "Observación"})
            b1, b2 = st.columns(2)
            b1.download_button("Descargar resultados (CSV)", tabla.to_csv(index=False).encode("utf-8-sig"),
                               file_name="resultados_riesgo.csv", mime="text/csv", width="stretch",
                               icon=":material/download:")
            if lote["registrado"]:
                b2.success(lote["registrado"])
            elif b2.button(f"Registrar {_n(n)} altas en seguimiento", type="primary", width="stretch"):
                with st.spinner("Evaluando y registrando pacientes…"):
                    creados, omitidos = _registrar_lote(lote, usuario)
                lote["registrado"] = (f"{creados} pacientes registrados" +
                                      (f" · {omitidos} omitidos (ya registrados o sin seguimiento)" if omitidos else ""))
                st.rerun()

    # --- Asignación ---
    trabajadores = repo().trabajadores()
    por_nombre = {t["nombre"]: t["id"] for t in trabajadores}
    nombres = _nombres_usuarios()
    abiertos = sorted([p for p in pacientes if p["seguimiento"]["estado"] != "Cerrado"],
                      key=lambda p: (bool(p["seguimiento"]["asignado_a"]), _urgencia(p, ref)))
    carga = " · ".join(f"{t['nombre']}: {sum(p['seguimiento']['asignado_a'] == t['id'] for p in abiertos)}"
                       for t in trabajadores)
    _seccion("Asignar pacientes al equipo", f"Pacientes abiertos por trabajador: {carga}")
    sin_asignar = sum(not p["seguimiento"]["asignado_a"] for p in abiertos)
    a1, a2 = st.columns([2, 1], vertical_alignment="center")
    a1.markdown(f"<div class='meta'>{sin_asignar} pacientes abiertos sin responsable. La asignación automática "
                "reparte primero a los de mayor riesgo, a quien tenga menos carga.</div>", unsafe_allow_html=True)
    if a2.button("Asignar automáticamente", disabled=not sin_asignar, width="stretch", icon=":material/group_add:"):
        n = _asignacion_automatica(pacientes, usuario)
        st.toast(f"{n} pacientes asignados")
        st.rerun()
    if not abiertos:
        st.info("No hay pacientes con seguimiento abierto. Cargue las altas del día para comenzar.")
        return
    df = _tabla_pacientes(abiertos, ref, nombres)
    df = df[["ID", "Paciente", "Riesgo", "Probabilidad", "Plazo de contacto", "Estado", "Responsable"]]
    editado = st.data_editor(
        df, width="stretch", hide_index=True, key="editor_asignacion",
        disabled=["ID", "Paciente", "Riesgo", "Probabilidad", "Plazo de contacto", "Estado"],
        column_config={**_config_columnas(), "Responsable": st.column_config.SelectboxColumn(
            "Responsable", options=["Sin asignar"] + list(por_nombre), required=True)})
    cambios = [(fila["ID"], fila["Responsable"]) for (_, fila), (_, orig) in zip(editado.iterrows(), df.iterrows())
               if fila["Responsable"] != orig["Responsable"]]
    if st.button(f"Guardar asignaciones ({len(cambios)})", type="primary", disabled=not cambios):
        for pid, nombre in cambios:
            repo().asignar(pid, por_nombre.get(nombre), usuario)
        st.toast(f"{len(cambios)} asignaciones guardadas")
        st.rerun()


def _grafico_equipo(filas: list[dict]) -> go.Figure:
    datos = [f for f in filas if f["pct_a_tiempo"] is not None]
    fig = go.Figure(go.Bar(
        x=[f["pct_a_tiempo"] for f in datos], y=[f["trabajador"] for f in datos], orientation="h",
        marker=dict(color=PRIMARIO, cornerradius=4),
        text=[f"{_pct(f['pct_a_tiempo'], 0)} · {f['a_tiempo']} de {f['a_tiempo'] + f['fuera_de_plazo'] + f['vencidos']}"
              for f in datos], textposition="outside", cliponaxis=False, textfont=dict(color=TEXTO),
        hovertemplate="%{y}<br>Contactados a tiempo: %{x:.0%}<extra></extra>", width=0.36))
    fig.add_vline(x=META_A_TIEMPO, line_dash="dash", line_color=TEXTO_2, line_width=1.5,
                  annotation_text=f"Meta {_pct(META_A_TIEMPO, 0)}", annotation_font_color=TEXTO_2,
                  annotation_position="top")
    fig.update_xaxes(range=[0, 1.25], tickformat=".0%", tickvals=[0, 0.25, 0.5, 0.75, 1])
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig = _estilo(fig, alto=110 + 56 * max(len(datos), 1), leyenda=False)
    fig.update_layout(margin=dict(l=10, r=10, t=34, b=10))
    return fig


def vista_auditoria(pacientes: list[dict], ref: datetime, umbral: float) -> None:
    tab_equipo, tab_modelo = st.tabs(["Equipo post-alta", "Modelo y equidad"])
    with tab_equipo:
        filas = resumen_equipo(pacientes, repo().listar_usuarios(), ref)
        if not any(f["asignados"] for f in filas):
            st.info("Aún no hay pacientes asignados al equipo.")
        else:
            peor = min((f for f in filas if f["pct_a_tiempo"] is not None), key=lambda f: f["pct_a_tiempo"],
                       default=None)
            if peor and peor["pct_a_tiempo"] < META_A_TIEMPO:
                titulo = (f"{peor['trabajador']} contacta a tiempo al {_pct(peor['pct_a_tiempo'], 0)} de sus "
                          f"pacientes, bajo la meta de {_pct(META_A_TIEMPO, 0)}")
            else:
                titulo = f"Todo el equipo cumple la meta de contacto a tiempo ({_pct(META_A_TIEMPO, 0)})"
            _titulo(titulo, "Pacientes contactados dentro del plazo sobre los que ya debían estar contactados")
            _mostrar(_grafico_equipo(filas))
            tabla = pd.DataFrame([{
                "Trabajador": f["trabajador"], "Cargo": f["cargo"], "Asignados": f["asignados"],
                "Abiertos": f["abiertos"], "Riesgo alto": f["riesgo_alto"], "A tiempo": f["a_tiempo"],
                "Con atraso": f["fuera_de_plazo"], "Vencidos": f["vencidos"],
                "% a tiempo": f["pct_a_tiempo"], "Fármacos retirados": f["farmacos_retirados"],
                "Última actividad": _fecha(f["ultima_actividad"]),
            } for f in filas])
            st.dataframe(tabla, width="stretch", hide_index=True, column_config={
                "% a tiempo": st.column_config.NumberColumn(format="percent")})

        _seccion("Actividad reciente del equipo", "Últimos registros de la bitácora de todos los pacientes.")
        eventos = sorted(({"Fecha": b["fecha"], "Responsable": b["autor"], "Paciente": p["nombre"],
                           "Acción": b["accion"], "Detalle": b["detalle"]}
                          for p in pacientes for b in p.get("bitacora", [])), key=lambda e: e["Fecha"], reverse=True)
        if eventos:
            df = pd.DataFrame(eventos[:20])
            df["Fecha"] = df["Fecha"].map(_fecha)
            st.dataframe(df, width="stretch", hide_index=True)
        else:
            st.info("Sin actividad registrada.")
        if pacientes:
            _reportes(pacientes, ref)
    with tab_modelo:
        vista_metricas(umbral)


# ---------------------------------------------------------------------------
# Auditoría del modelo (desempeño y equidad) — misma evidencia que la Fase 1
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
    fig = go.Figure(go.Heatmap(z=z, x=xs, y=ys, colorscale=[[0, "#EEF6FA"], [1, PRIMARIO]],
                               showscale=False, hoverinfo="skip", xgap=3, ygap=3))
    tope = max(max(f) for f in z) or 1
    for i in range(2):
        for j in range(2):
            color = "#FFFFFF" if z[i][j] / tope > 0.55 else TEXTO
            fig.add_annotation(x=xs[j], y=ys[i], showarrow=False, font=dict(color=color, size=14),
                               text=f"{nombres[i][j]}<br><b style='font-size:20px'>{_n(z[i][j])}</b>")
    fig.update_yaxes(autorange="reversed", automargin=True)
    return _estilo(fig, alto=360, leyenda=False)


def _grafico_pr(test: pd.DataFrame, y, modelos: dict, umbral: float, m: dict) -> go.Figure:
    estilos = {"xgboost": dict(color=PRIMARIO, width=3), "logreg": dict(color=NEUTRO, width=2, dash="dot"),
               "dummy": dict(color=NEUTRO, width=2, dash="dash")}
    fig = go.Figure()
    for clave in ("dummy", "logreg", "xgboost"):
        p, r, _ = precision_recall_curve(y, test[f"proba_{clave}"])
        fig.add_trace(go.Scatter(x=r, y=p, mode="lines", name=modelos[clave], line=estilos[clave]))
    fig.add_trace(go.Scatter(x=[m["recall"]], y=[m["precision"]], mode="markers",
                             name=f"Umbral {_dec(umbral, 3)}",
                             marker=dict(size=13, color=AMBAR, symbol="diamond", line=dict(color="#FFFFFF", width=2))))
    fig.update_xaxes(title_text="Recall (sensibilidad)", range=[0, 1.02])
    fig.update_yaxes(title_text="Precision", range=[0, 1.02])
    return _estilo(fig, alto=360)


def _grafico_importancia() -> tuple[go.Figure, str]:
    imp = _importancia().head(10)
    etiquetas = [ETIQUETAS_VARIABLES.get(v, v) for v in imp["variable"]]
    colores = [PRIMARIO if i < 2 else "rgba(31,129,168,0.35)" for i in range(len(imp))]
    textos = [f"{v:.0f} %" if i < 2 else "" for i, v in enumerate(imp["importancia"])]
    fig = go.Figure(go.Bar(x=imp["importancia"], y=etiquetas, orientation="h",
                           marker=dict(color=colores, cornerradius=4), text=textos, textposition="outside",
                           cliponaxis=False, hovertemplate="%{y}<br>%{x:.1f} % de la ganancia total<extra></extra>"))
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_xaxes(title_text="Importancia relativa (% de la ganancia total de XGBoost)")
    v1, v2 = imp["variable"].iloc[0], imp["variable"].iloc[1]
    n1 = {"number_inpatient": "El historial de hospitalizaciones"}.get(v1, ETIQUETAS_VARIABLES.get(v1, v1))
    n2 = ETIQUETAS_VARIABLES.get(v2, v2).lower()
    suma = float(imp["importancia"].iloc[:2].sum())
    cifra = ">50 %" if suma > 50 else f"{suma:.0f} %"
    return _estilo(fig, alto=360, leyenda=False), f"{n1} y {n2} explican {cifra} del riesgo"


def _grafico_equidad(bloque: dict, recall_global: float) -> go.Figure:
    tabla = pd.DataFrame(bloque["grupos"]).dropna(subset=["recall"])

    def rol(f):
        if f["muestra_pequena"]:
            return "Muestra pequeña"
        return "Más de 10 pts bajo el promedio" if f["recall"] < recall_global - 0.10 else "Dentro del rango"

    tabla["rol"] = tabla.apply(rol, axis=1)
    color = {"Dentro del rango": PRIMARIO, "Más de 10 pts bajo el promedio": AMBAR, "Muestra pequeña": NEUTRO}
    textura = {"Más de 10 pts bajo el promedio": dict(shape="/", bgcolor=AMBAR, fgcolor="#FFFFFF", size=7, solidity=0.4),
               "Muestra pequeña": dict(shape=".", bgcolor=NEUTRO, fgcolor="#FFFFFF", size=6, solidity=0.4)}
    fig = go.Figure()
    for nombre in ("Dentro del rango", "Más de 10 pts bajo el promedio", "Muestra pequeña"):
        d = tabla[tabla["rol"] == nombre]
        if len(d):
            fig.add_trace(go.Bar(x=d["grupo"], y=d["recall"], name=nombre,
                                 marker=dict(color=color[nombre], pattern=textura.get(nombre, {})),
                                 text=[_pct(r, 0) for r in d["recall"]], textposition="outside", cliponaxis=False,
                                 hovertemplate="%{x}<br>Recall: %{y:.1%}<extra></extra>"))
    fig.add_hline(y=recall_global, line_dash="dash", line_color=TEXTO_2, line_width=1.5,
                  annotation_text=f"Recall global {_pct(recall_global)}", annotation_font_color=TEXTO_2,
                  annotation_position="top left")
    fig.update_yaxes(range=[0, 1.1], tickformat=".0%")
    fig.update_xaxes(categoryorder="array", categoryarray=list(pd.DataFrame(bloque["grupos"])["grupo"]))
    return _estilo(fig, alto=340)


def vista_metricas(umbral_optimo: float) -> None:
    if not (DIR_MODELOS / "eval_predictions.csv").exists():
        st.error("Faltan las predicciones de evaluación. Ejecute: python -m src.train")
        return
    ev = _predicciones_eval()
    test = ev[ev["split"] == "test"]
    y = test["y_true"].to_numpy()
    modelos = {"xgboost": "XGBoost (modelo final)", "logreg": "Regresión logística", "dummy": "Modelo base (Dummy)"}

    umbral = st.slider("Umbral de decisión", 0.01, 0.99, float(umbral_optimo), 0.001, format="%.3f",
                       help=f"Umbral óptimo por F2 (prioriza detectar casos): {_dec(umbral_optimo, 3)}")
    m = _metricas_en_umbral(y, test["proba_xgboost"].to_numpy(), umbral)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        cumple = m["recall"] >= META_RECALL
        _kpi("Recall", _pct(m["recall"]), "readmisiones detectadas", "bueno" if cumple else "malo",
             f"{'Cumple' if cumple else 'Bajo'} la meta ≥ {_pct(META_RECALL, 0)}")
    with k2:
        _kpi("Precision", _pct(m["precision"]), "alertas que son reales", "neutro")
    with k3:
        _kpi("F2", _dec(m["f2"], 3), "prioriza el Recall", "neutro")
    with k4:
        _kpi("No detectados", _n(m["fn"]), "falsos negativos", "neutro")

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)
    col_cm, col_pr = st.columns(2, gap="large")
    with col_cm:
        _titulo(f"Detección en prueba: {_n(m['tp'])} de {_n(m['tp'] + m['fn'])} readmisiones capturadas")
        _mostrar(_grafico_confusion(m))
    with col_pr:
        _titulo(f"Supera al modelo base manteniendo alta sensibilidad en umbral {_dec(umbral, 2)}"
                if m["recall"] >= META_RECALL else
                f"En umbral {_dec(umbral, 2)} la sensibilidad cae a {_pct(m['recall'], 0)}, bajo la meta de 75 %")
        _mostrar(_grafico_pr(test, y, modelos, umbral, m))

    with st.expander("Comparación numérica con el modelo base"):
        filas = []
        for clave, nombre in modelos.items():
            p = test[f"proba_{clave}"].to_numpy()
            mm = _metricas_en_umbral(y, p, umbral)
            filas.append({"Modelo": nombre, "PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
                          "Recall": mm["recall"], "Precision": mm["precision"], "F2": mm["f2"]})
        st.dataframe(pd.DataFrame(filas).style.format(
            {"PR-AUC": "{:.3f}", "ROC-AUC": "{:.3f}", "Recall": "{:.1%}", "Precision": "{:.1%}", "F2": "{:.3f}"}),
            width="stretch", hide_index=True)

    fig_imp, titulo_imp = _grafico_importancia()
    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    _titulo(titulo_imp, "Importancia relativa de las 10 variables principales; las 2 primeras destacadas")
    _mostrar(fig_imp)

    eq = _reporte().get("auditoria_equidad")
    if eq:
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
            titulo_eq = f"La detección varía {pts} pts según la edad: requiere revisión"
        _titulo(titulo_eq, f"Recall por grupo en datos de prueba. Muestra pequeña: menos de "
                           f"{eq['min_positivos_para_confiar']} casos reales.")
        _mostrar(_grafico_equidad(bloque, eq["global"]["recall"]))


def app_jefe(umbral: float) -> None:
    usuario = _usuario_actual()
    vista = encabezado_jefe(usuario)
    ref = ahora()
    pacientes = repo().listar_pacientes()
    st.markdown("<div style='height:0.9rem'></div>", unsafe_allow_html=True)
    kpis_jefe(pacientes, ref)
    if not pacientes and repo().modo == "firestore":
        st.info("La base de Firestore está vacía.")
        if st.button("Cargar 12 pacientes de demostración"):
            repo().sembrar_demo()
            st.rerun()
    if vista == "Resumen y KPIs":
        vista_resumen(pacientes, ref)
    elif vista == "Asignación de Pacientes":
        vista_asignacion(pacientes, ref)
    else:
        vista_auditoria(pacientes, ref, umbral)


# ---------------------------------------------------------------------------
# Trabajador post-alta
# ---------------------------------------------------------------------------
def barra_lateral_tpa(usuario: dict, pacientes: list[dict], ref: datetime) -> str:
    vencidos = sum(estado_plazo(p, ref) == "Vencido" and p["seguimiento"]["estado"] != "Cerrado" for p in pacientes)
    with st.sidebar:
        st.markdown(f"<div class='marca'>Seguimiento post-alta</div>"
                    f"<div class='marca-sub'>{_e(usuario['nombre'])} · {_e(usuario.get('cargo', ''))}</div>",
                    unsafe_allow_html=True)
        st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
        vista = st.radio("Navegación", VISTAS_TPA, label_visibility="collapsed", key="nav_tpa")
        st.divider()
        abiertos = sum(p["seguimiento"]["estado"] != "Cerrado" for p in pacientes)
        est = (f"<span style='color:{RIESGO_COLOR['Alto'][2]};font-weight:600'>{_svg('Alto', 14)} {vencidos} con "
               f"plazo vencido</span>" if vencidos else
               f"<span style='color:{RIESGO_COLOR['Bajo'][2]};font-weight:600'>{_svg('Bajo', 14)} Sin plazos vencidos</span>")
        st.markdown(f"<div class='meta'>{abiertos} pacientes abiertos<br>{est}</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='margin:0.9rem 0'>{_modo_datos()}</div>", unsafe_allow_html=True)
        st.button("Cambiar de rol", on_click=_salir, key="salir_tpa", width="stretch")
    return vista


def _selector_paciente(pacientes: list[dict], clave: str, ref: datetime) -> dict | None:
    texto = st.text_input("Buscar por nombre, RUT o ID", key=f"buscar_{clave}", placeholder="Ej.: Contreras, 8457312 o P2-0001")
    encontrados = repo().buscar(texto, asignado_a=st.session_state["usuario_id"])
    encontrados.sort(key=lambda p: _urgencia(p, ref))
    if not encontrados:
        st.info("Ningún paciente asignado coincide con la búsqueda. Revise el nombre, el RUT o el ID.")
        return None
    return st.selectbox("Paciente", encontrados, key=f"sel_{clave}",
                        format_func=lambda p: f"{p['nombre']} · {p['rut']} · {p['id']}")


def vista_mis_pacientes(usuario: dict, pacientes: list[dict], ref: datetime) -> None:
    st.markdown("# Mis pacientes asignados")
    if not pacientes:
        st.info("Aún no tiene pacientes asignados. El jefe clínico los asigna desde Asignación de Pacientes.")
        return
    nombres = _nombres_usuarios()
    df = _tabla_pacientes(pacientes, ref, nombres, con_responsable=False)
    st.dataframe(_estilo_riesgo(df), width="stretch", hide_index=True, column_config=_config_columnas())

    _seccion("Ficha y seguimiento")
    p = _selector_paciente(pacientes, "mis", ref)
    if p is None:
        return
    seg = p["seguimiento"]
    tel = _e(p["telefono"])
    st.markdown(f"### {_e(p['nombre'])}", unsafe_allow_html=True)
    st.markdown(
        f"<div class='meta num'>RUT {_e(p['rut'])} · {_e(p['id'])} · <a href='tel:{tel.replace(' ', '')}'>{tel}</a>"
        f" · Alta {_fecha(p['fecha_alta'], hora=False)} · {_e(p.get('servicio_alta', ''))}</div>"
        f"<div style='display:flex;gap:14px;align-items:center;flex-wrap:wrap;margin:0.6rem 0 1rem'>"
        f"{_chip_riesgo(riesgo_de(p))}<span class='num meta'>{_pct((p.get('ml') or {}).get('probabilidad'))}</span>"
        f"{_plazo(p, ref)[1]}</div>", unsafe_allow_html=True)

    izq, der = st.columns([3, 2], gap="large")
    with izq:
        with st.form(f"seg_{p['id']}"):
            st.markdown("**Registrar seguimiento**")
            llamada = st.checkbox("Llamada realizada", value=bool(seg["llamada_realizada"]),
                                  help="Al marcarla por primera vez se registra la fecha y hora de contacto.")
            c1, c2, c3 = st.columns(3)
            estado = c1.selectbox("Estado", ESTADOS, index=_indice(ESTADOS, seg["estado"]))
            retiro = c2.selectbox("Retiro de fármacos", RETIRO_FARMACOS,
                                  index=_indice(RETIRO_FARMACOS, seg["retiro_farmacos"]))
            readm = c3.selectbox("Reingreso hospitalario", READMISION, index=_indice(READMISION, seg["readmitido"]))
            obs = st.text_area("Observaciones", value=seg["observaciones"], height=90,
                               placeholder="Síntomas, adherencia, red de apoyo, próximos pasos…")
            nota = st.text_input("Nota para la bitácora (opcional)", placeholder="Ej.: Se agenda control el lunes")
            guardar = st.form_submit_button("Guardar seguimiento", type="primary", width="stretch")
        if guardar:
            try:
                repo().actualizar_seguimiento(p["id"], {"llamada_realizada": llamada, "estado": estado,
                                                        "retiro_farmacos": retiro, "readmitido": readm,
                                                        "observaciones": obs}, usuario, nota)
            except PermissionError as e:
                st.error(str(e))
            else:
                st.toast("Seguimiento guardado")
                st.rerun()
        _seccion("Bitácora post-alta")
        st.markdown(_bitacora_html(p.get("bitacora", [])), unsafe_allow_html=True)
    with der:
        factores = (p.get("ml") or {}).get("top_factores") or []
        st.markdown("**Factores que más influyen**")
        if factores:
            items = "".join(
                f"<li>{_e(etiqueta(f['variable']))}: {_e(valor_legible(f['variable'], f['valor']))} · "
                f"<span style='color:{AMBAR if f['contribucion'] > 0 else PRIMARIO_TEXTO}'>"
                f"{'aumenta' if f['contribucion'] > 0 else 'reduce'}</span></li>" for f in factores)
            st.markdown(f"<ul class='lista-plana'>{items}</ul>", unsafe_allow_html=True)
        else:
            st.caption("Sin evaluación del modelo. Use Evaluar Paciente con ML.")
        st.markdown("<div style='height:0.8rem'></div><b>Fármacos al alta</b>", unsafe_allow_html=True)
        farmacos = p.get("farmacos") or []
        if farmacos:
            st.markdown("<ul class='lista-plana'>" + "".join(
                f"<li><b>{_e(f['farmaco'])}</b> · {_e(f['indicacion'])}</li>" for f in farmacos) + "</ul>",
                unsafe_allow_html=True)
        else:
            st.caption("Sin fármacos registrados.")
        ant = p.get("antecedentes") or {}
        st.markdown(f"<div style='height:0.8rem'></div><div class='meta'><b style='color:{TEXTO}'>Comorbilidades</b>"
                    f"<br>{_e(', '.join(ant.get('comorbilidades') or []) or 'Sin registro')}<br>"
                    f"<b style='color:{TEXTO}'>Alergias</b><br>{_e(ant.get('alergias') or 'Sin registro')}</div>",
                    unsafe_allow_html=True)


def vista_evaluar(usuario: dict, pacientes: list[dict], ref: datetime) -> None:
    st.markdown("# Evaluar paciente con ML")
    st.caption("Recalcule el riesgo con datos actualizados de un paciente asignado, o evalúe a un paciente nuevo.")
    origen = st.radio("Datos de", ["Paciente asignado", "Paciente nuevo"], horizontal=True, key="eval_origen")
    paciente = None
    identidad = {"nombre": "", "rut": "", "telefono": ""}
    if origen == "Paciente asignado":
        if not pacientes:
            st.info("No tiene pacientes asignados. Use Paciente nuevo para una evaluación sin registro.")
            return
        paciente = _selector_paciente(pacientes, "eval", ref)
        if paciente is None:
            return
        base, clave = paciente["clinico"], f"eval_{paciente['id']}"
    else:
        c1, c2, c3 = st.columns(3)
        identidad = {"nombre": c1.text_input("Nombre (opcional)"), "rut": c2.text_input("RUT (opcional)"),
                     "telefono": c3.text_input("Teléfono (opcional)")}
        base, clave = None, "eval_nuevo"

    enviado, clinico = _formulario_clinico(clave, base, "Calcular riesgo")
    with st.expander("Guía de grupos ICD-9"):
        st.dataframe(pd.DataFrame([{"Grupo": k, "Descripción": d, "Códigos ICD-9": r}
                                   for k, (d, r) in GRUPOS_ICD9.items()]), width="stretch", hide_index=True)
    if enviado:
        st.session_state["evaluacion"] = {"pid": paciente["id"] if paciente else None, "clinico": clinico,
                                          "ml": evaluar_clinico(clinico, top=6), "identidad": identidad,
                                          "guardada": False}
    ev = st.session_state.get("evaluacion")
    if not ev or ev["pid"] != (paciente["id"] if paciente else None):
        return

    st.divider()
    col_a, col_b = st.columns([3, 2], gap="large")
    with col_a:
        _panel_riesgo(ev["ml"])
        st.caption(f"Diagnóstico principal: {agrupar_icd9(clinico_para_modelo(ev['clinico'])['diag_1'])}.")
    with col_b:
        if paciente:
            anterior = riesgo_de(paciente)
            st.markdown(f"<div class='meta'>Evaluación registrada en la ficha: {_chip_riesgo(anterior)}</div>",
                        unsafe_allow_html=True)
            if ev["guardada"]:
                st.success("Evaluación guardada en la ficha y en la bitácora.")
            elif st.button("Guardar evaluación en la ficha", type="primary", width="stretch"):
                repo().registrar_evaluacion(paciente["id"], ev["ml"], usuario, clinico=ev["clinico"])
                ev["guardada"] = True
                st.rerun()
        else:
            st.markdown("<div class='meta'>Evaluación sin registrar. Puede descargar su informe en Generar "
                        "Informe PDF. Para iniciar el seguimiento, el jefe clínico debe cargar al paciente en el "
                        "lote de altas.</div>", unsafe_allow_html=True)
    _grafico_factores(ev["ml"]["top_factores"])


def vista_pdf(usuario: dict, pacientes: list[dict], ref: datetime) -> None:
    st.markdown("# Generar informe PDF")
    st.caption("Informe independiente por paciente, para continuidad clínica o traslado a otro hospital.")
    ev = st.session_state.get("evaluacion")
    fuentes = ["Paciente asignado"] + (["Última evaluación sin registrar"] if ev and not ev["pid"] else [])
    fuente = st.radio("Paciente", fuentes, horizontal=True, key="pdf_fuente") if len(fuentes) > 1 else fuentes[0]
    if fuente == "Paciente asignado":
        if not pacientes:
            st.info("No tiene pacientes asignados.")
            return
        paciente = _selector_paciente(pacientes, "pdf", ref)
        if paciente is None:
            return
    else:
        ident = ev["identidad"]
        paciente = nuevo_paciente(ident["nombre"] or "Paciente sin registrar", ident["rut"], ident["telefono"],
                                  ev["clinico"], ml=ev["ml"], origen="evaluación sin registrar")
        paciente["seguimiento"] = None

    tipo = st.radio("Contenido del informe", list(TIPOS_PDF), format_func=TIPOS_PDF.get, key="pdf_tipo",
                    captions=["Datos del paciente, riesgo ML, factores que influyen y bitácora post-alta.",
                              "Todo lo anterior más variables clínicas, antecedentes y fármacos registrados."])
    incluye = ["Identificación del paciente", "Probabilidad y nivel de riesgo ML", "Factores que más influyen"]
    if tipo == "completa":
        incluye += ["Variables clínicas registradas", "Antecedentes", "Tratamiento farmacológico al alta"]
    if paciente.get("seguimiento"):
        incluye += ["Plan de seguimiento", "Bitácora post-alta"]
    st.markdown(f"<div class='meta'><b style='color:{TEXTO}'>{_e(paciente['nombre'])}</b> · "
                f"{_chip_riesgo(riesgo_de(paciente))}</div><ul class='lista-plana' style='margin:0.6rem 0 1rem'>"
                + "".join(f"<li>{i}</li>" for i in incluye) + "</ul>", unsafe_allow_html=True)
    _descarga_pdf(paciente, tipo, f"tpa_{paciente.get('id') or 'nuevo'}", usuario if paciente.get("id") else None)


def app_trabajador() -> None:
    usuario = _usuario_actual()
    ref = ahora()
    # Igual que firestore.rules: solo sus pacientes asignados.
    pacientes = repo().listar_pacientes(asignado_a=usuario["id"])
    vista = barra_lateral_tpa(usuario, pacientes, ref)
    if vista == "Mis Pacientes Asignados":
        vista_mis_pacientes(usuario, pacientes, ref)
    elif vista == "Evaluar Paciente con ML":
        vista_evaluar(usuario, pacientes, ref)
    else:
        vista_pdf(usuario, pacientes, ref)


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def main() -> None:
    try:
        umbral = _artefactos()["umbral"]
    except ArtefactosNoEncontrados as e:
        st.error(str(e))
        st.code("python -m src.train", language="bash")
        st.stop()

    rol = st.session_state.get("rol")
    if rol and not repo().usuario(st.session_state.get("usuario_id", "")):
        _salir()
        rol = None
    if rol == ROL_JEFE:
        app_jefe(umbral)
    elif rol == ROL_POST_ALTA:
        app_trabajador()
    else:
        pantalla_acceso()


main()
