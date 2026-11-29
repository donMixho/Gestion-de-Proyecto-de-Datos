"""
Gráficos ejecutivos (PNG, 300 DPI, 16:9) para la presentación del proyecto de
readmisión hospitalaria <30 días. Se guardan en evidencia/graficos_ppt/.

Todas las cifras salen de artefactos reales del proyecto, nunca de constantes:
  - models/metrics_report.json y models/optimal_threshold.json
  - models/eval_predictions.csv  (probabilidades de validación y test)
  - models/model_pipeline.joblib (métricas de entrenamiento y valores SHAP)
  - data/raw/diabetic_data.csv   (embudo de datos y partición por paciente)
  - data/control_horas_semana12.json (control de horas del equipo)

Antes de dibujar, el script recalcula las métricas desde las probabilidades y
las compara con metrics_report.json: si los artefactos están desactualizados se
detiene en lugar de graficar cifras inconsistentes.

Diseño (skill dataviz, paleta validada con su validate_palette.js sobre blanco):
  - Teal  #0F766E : XGBoost, meta cumplida, valores favorables.
  - Pizarra       : referencia / plan. Las BARRAS usan #94A3B8 (un paso más claro
                    que #64748B): #64748B junto a teal da ΔE 9,3 con visión normal
                    (< 15, indistinguibles). El texto secundario usa #475569, token
                    text-muted de skills/design-tokens-palette (contraste 7,6:1).
  - Coral #DC2626 y Ámbar #B45309: alertas. Entre sí dan ΔE 2,8 en deuteranopía,
                    así que nunca son la única diferencia: siempre van con texto
                    y símbolo (▲ alerta, ● advertencia, ✓ cumple).
  - Rampa ordinal teal (#14B8A6 → #0D9488 → #0F766E) para etapas ordenadas.
  - Barras finas con extremo redondeado y base recta, rejilla de línea fina,
    sin bordes superior/derecho y etiquetas directas.

Uso:  python src/generar_graficos_ppt.py      (o: python -m src.generar_graficos_ppt)
"""
from __future__ import annotations

import json
import logging
import math
import re
import sys
from pathlib import Path

if __package__ in (None, ""):  # permite `python src/generar_graficos_ppt.py`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")  # sin ventana: solo exporta archivos

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Patch, PathPatch
from matplotlib.path import Path as Trazo
from matplotlib.ticker import FuncFormatter
from PIL import Image
from sklearn.metrics import (
    average_precision_score, confusion_matrix, fbeta_score, precision_score,
    recall_score, roc_auc_score,
)

from src.data_prep import (
    COLUMNAS_ENTRADA, RAIZ, cargar_datos, particionar_por_paciente, preparar_dataset,
)
from src.predict import ETIQUETAS_VARIABLES, _variable_original, cargar_artefactos
from src.train import umbral_optimo_f2

DIR_MODELOS = RAIZ / "models"
RUTA_HORAS = RAIZ / "data" / "control_horas_semana12.json"
DIR_SALIDA = RAIZ / "evidencia" / "graficos_ppt"

# ---------------------------------------------------------------------------
# Paleta semántica (coherente con app/streamlit_app.py)
# ---------------------------------------------------------------------------
TEAL = "#0F766E"
TEAL_MEDIO = "#0D9488"
TEAL_CLARO = "#14B8A6"
PIZARRA = "#475569"        # texto secundario: token text-muted de skills/design-tokens-palette (7,6:1)
PIZARRA_BARRA = "#94A3B8"  # barras de referencia / plan
PIZARRA_SUAVE = "#CBD5E1"  # baseline Dummy y grupos con muestra pequeña
CORAL = "#DC2626"
AMBAR = "#B45309"
TINTA = "#0F172A"
REJILLA = "#E2E8F0"
FONDO = "#FFFFFF"
TINTE_TEAL, TINTE_TEAL_SUAVE = "#CCFBF1", "#F0FDFA"
TINTE_CORAL, TINTE_AMBAR = "#FEE2E2", "#FEF3C7"
SIMBOLO_OK, SIMBOLO_ALERTA, SIMBOLO_AVISO = "✓", "▲", "●"
# Fondo blanco para etiquetas que cruzan una línea de referencia (la línea se interrumpe).
FONDO_ETIQUETA = dict(boxstyle="square,pad=0.15", facecolor=FONDO, edgecolor="none")

META_RECALL = 0.75
MIN_POSITIVOS = 30   # mismo criterio que la auditoría de equidad de src/train.py
TOLERANCIA = 5.01e-5  # metrics_report.json guarda 4 decimales

ANCHO, ALTO, DPI = 12.0, 6.75, 300  # 16:9: ocupa una diapositiva completa
MARGEN = 0.045                      # margen izquierdo del texto (fracción de figura)

NOMBRES_RAZA = {
    "AfricanAmerican": "Afroamericano", "Asian": "Asiático", "Caucasian": "Caucásico",
    "Hispanic": "Hispano", "Other": "Otra", "Desconocido": "Desconocido",
}


# ---------------------------------------------------------------------------
# Formato numérico en español: 101.766 · 0,675 · 77,5 %
# ---------------------------------------------------------------------------
def fmt_num(x: float, dec: int = 0) -> str:
    return f"{x:,.{dec}f}".replace(",", "|").replace(".", ",").replace("|", ".")


def fmt_pct(x: float, dec: int = 1) -> str:
    return f"{fmt_num(100 * x, dec)} %"


def fmt_pts(x: float) -> str:
    """Diferencia de dos proporciones expresada en puntos (×100)."""
    return f"{fmt_num(100 * x, 1)} pts"


def _etiqueta_edad(grupo: str) -> str:
    """'[30-40)' -> '30–39'."""
    a, b = map(int, re.match(r"\[(\d+)-(\d+)\)", grupo).groups())
    return f"{a}–{b - 1}"


# ---------------------------------------------------------------------------
# Carga y verificación de insumos
# ---------------------------------------------------------------------------
def _metricas(y_true, proba, umbral: float) -> dict:
    pred = (proba >= umbral).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f2": fbeta_score(y_true, pred, beta=2, zero_division=0),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
    }


def _verificar(nombre: str, calculado: float, reportado: float) -> None:
    if abs(calculado - reportado) > TOLERANCIA:
        raise SystemExit(
            f"Inconsistencia en {nombre}: recalculado {calculado:.4f} vs. metrics_report.json "
            f"{reportado}. Los artefactos están desactualizados: ejecuta python -m src.train")


def _recall_por_grupo(serie: pd.Series, y: np.ndarray, pred: np.ndarray) -> list[dict]:
    """Recall sin redondear por grupo (misma lógica que src.train.auditoria_equidad)."""
    valores = serie.fillna("Desconocido").astype(str).to_numpy()
    filas = []
    for grupo in sorted(set(valores)):
        m = valores == grupo
        pos = int(y[m].sum())
        tp = int(((pred == 1) & (y == 1) & m).sum())
        filas.append({"grupo": grupo, "n": int(m.sum()), "positivos": pos,
                      "recall": tp / pos if pos else None, "pequena": pos < MIN_POSITIVOS})
    return filas


def cargar_insumos() -> dict:
    with open(DIR_MODELOS / "metrics_report.json", encoding="utf-8") as f:
        reporte = json.load(f)
    with open(RUTA_HORAS, encoding="utf-8") as f:
        horas = json.load(f)
    artefactos = cargar_artefactos()
    pipe, umbral = artefactos["pipeline"], artefactos["umbral"]
    ev = pd.read_csv(DIR_MODELOS / "eval_predictions.csv")

    # --- Datos y partición por paciente (deterministas, RANDOM_STATE = 42) ---
    df_raw = cargar_datos()
    df = preparar_dataset(df_raw, verbose=False)
    idx = dict(zip(["train", "val", "test"], particionar_por_paciente(df, verbose=False)))
    y = df["target_readmission"].to_numpy()

    datos_rep = reporte["datos"]
    if (len(df_raw) - len(df) != datos_rep["filas_excluidas_fallecimiento_hospicio"]
            or any(len(idx[s]) != datos_rep["filas"][s] for s in idx)):
        raise SystemExit("El dataset no coincide con metrics_report.json. Ejecuta: python -m src.train")

    ev_split = {s: ev[ev["split"] == s].reset_index(drop=True) for s in ("val", "test")}
    for s, d in ev_split.items():
        if not np.array_equal(d["y_true"].to_numpy(), y[idx[s]]):
            raise SystemExit("eval_predictions.csv no coincide con la partición. Ejecuta: python -m src.train")

    # --- Comparación de modelos en test (umbral F2 de cada modelo elegido en validación) ---
    modelos = {}
    for m in ("dummy", "logreg", "xgboost"):
        u_m, _ = umbral_optimo_f2(ev_split["val"]["y_true"], ev_split["val"][f"proba_{m}"].to_numpy())
        res = _metricas(ev_split["test"]["y_true"].to_numpy(), ev_split["test"][f"proba_{m}"].to_numpy(), u_m)
        rep = reporte["comparacion_modelos"][m]["test"]
        for k in ("roc_auc", "pr_auc", "recall", "precision", "f2"):
            _verificar(f"{m}.test.{k}", res[k], rep[k])
        if any(res[k] != rep["matriz_confusion"][k] for k in ("TN", "FP", "FN", "TP")):
            raise SystemExit(f"Matriz de confusión de {m} distinta al reporte. Ejecuta: python -m src.train")
        modelos[m] = {**res, "umbral": u_m}
    # eval_predictions.csv guarda las probabilidades float32 con ~8 dígitos: tolerancia 1e-6.
    if abs(modelos["xgboost"]["umbral"] - umbral) > 1e-6:
        raise SystemExit("optimal_threshold.json no coincide con el umbral F2 de validación.")

    # --- XGBoost en train / val / test con el modelo guardado ---
    # Se usan las probabilidades exactas del modelo: el umbral coincide con una probabilidad de
    # validación y el CSV (8 dígitos) puede dejar ese caso justo por debajo del umbral.
    X = df[COLUMNAS_ENTRADA]
    proba = {s: pipe.predict_proba(X.iloc[idx[s]])[:, 1] for s in ("train", "val", "test")}
    for s in ("val", "test"):
        if np.abs(proba[s] - ev_split[s]["proba_xgboost"].to_numpy()).max() > 1e-6:
            raise SystemExit(f"El modelo guardado no reproduce las probabilidades de {s}. "
                             "Ejecuta: python -m src.train")
    por_split = {s: _metricas(y[idx[s]], proba[s], umbral) for s in ("train", "val", "test")}
    rep_xgb = reporte["comparacion_modelos"]["xgboost"]
    for s, clave in (("val", "validacion_umbral_optimo"), ("test", "test")):
        for k in ("roc_auc", "recall", "precision"):
            _verificar(f"xgboost.{s}.{k}", por_split[s][k], rep_xgb[clave][k])

    # --- Auditoría de equidad en test (recall sin redondear, verificado contra el reporte) ---
    df_test, y_test = df.iloc[idx["test"]], y[idx["test"]]
    pred_test = (proba["test"] >= umbral).astype(int)
    equidad = {}
    for col in ("race", "age"):
        filas = _recall_por_grupo(df_test[col], y_test, pred_test)
        rep = {g["grupo"]: g for g in reporte["auditoria_equidad"][col]["grupos"]}
        for f in filas:
            g = rep[f["grupo"]]
            if (f["n"], f["positivos"]) != (g["n"], g["positivos"]):
                raise SystemExit(f"Auditoría de equidad desactualizada ({col}={f['grupo']}).")
            if f["recall"] is not None:
                _verificar(f"equidad.{col}.{f['grupo']}", f["recall"], g["recall"])
        equidad[col] = filas

    # --- Importancia: magnitud media |SHAP| en test, agregada por variable original ---
    prep, modelo = pipe.named_steps["prep"], pipe.named_steps["modelo"]
    contrib = modelo.get_booster().predict(
        xgb.DMatrix(prep.transform(X.iloc[idx["test"]])), pred_contribs=True)[:, :-1]  # sin sesgo
    nombres = prep.named_steps["columnas"].get_feature_names_out()
    por_variable = pd.DataFrame(contrib, columns=nombres).T.groupby(
        [_variable_original(n) for n in nombres]).sum().T  # suma de las columnas one-hot
    impacto = por_variable.abs().mean().sort_values(ascending=False)

    return {
        "n_crudos": len(df_raw), "n_validos": len(df), "n_pacientes": int(df["patient_nbr"].nunique()),
        "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
        "n_split": {s: len(idx[s]) for s in idx},
        "umbral": umbral, "modelos": modelos, "por_split": por_split,
        "equidad": equidad, "impacto": impacto, "horas": horas,
    }


# ---------------------------------------------------------------------------
# Utilidades de dibujo
# ---------------------------------------------------------------------------
def _configurar_estilo() -> None:
    # Segoe UI Symbol no tiene negrita: matplotlib avisa al usarla de respaldo; es inocuo.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    disponibles = {f.name for f in font_manager.fontManager.ttflist}
    # Segoe UI (Windows) con respaldo de glifos ✓ ▲ ● en Segoe UI Symbol / DejaVu Sans.
    familia = [f for f in ("Segoe UI", "Segoe UI Symbol", "Arial", "Helvetica") if f in disponibles]
    plt.rcParams.update({
        "font.family": familia + ["DejaVu Sans"],
        "font.size": 12,
        "text.color": TINTA,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.labelcolor": PIZARRA,
        "xtick.color": PIZARRA,
        "ytick.color": PIZARRA,
        "xtick.labelcolor": TINTA,
        "ytick.labelcolor": PIZARRA,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11,
        "figure.facecolor": FONDO,
        "axes.facecolor": FONDO,
        "savefig.facecolor": FONDO,
        "legend.frameon": False,
    })


def _figura():
    return plt.figure(figsize=(ANCHO, ALTO), dpi=100)


def _envolver(fig, texto: str, fontsize: float, fontweight: str = "normal") -> list[str]:
    """
    Parte `texto` en líneas que caben en el ancho útil de la figura, midiendo el
    texto renderizado (no caracteres) y equilibrando las líneas para no dejar
    una palabra huérfana en la última.
    """
    render = fig.canvas.get_renderer()
    sonda = fig.text(0, 0, "", fontsize=fontsize, fontweight=fontweight)

    def ancho(t: str) -> float:
        sonda.set_text(t)
        return sonda.get_window_extent(render).width

    def partir(limite: float) -> list[str]:
        lineas, actual = [], ""
        for palabra in texto.split():
            prueba = f"{actual} {palabra}".strip()
            if actual and ancho(prueba) > limite:
                lineas.append(actual)
                actual = palabra
            else:
                actual = prueba
        return lineas + [actual]

    maximo = (1 - 2 * MARGEN) * fig.get_figwidth() * fig.dpi
    total = ancho(texto)
    n = math.ceil(total / maximo)
    lineas = partir(maximo)
    if n > 1:  # reparte el texto en n líneas de largo parecido
        equilibradas = partir(min(maximo, total / n * 1.08))
        if len(equilibradas) == len(lineas):
            lineas = equilibradas
    sonda.remove()
    return lineas


def _encabezado(fig, titulo: str, subtitulo: str, fuente: str) -> float:
    """Título del hallazgo + subtítulo + fuente al pie. Devuelve la y libre bajo el encabezado."""
    y = 0.95
    for linea in _envolver(fig, titulo, 19.5, "bold"):
        fig.text(MARGEN, y, linea, fontsize=19.5, fontweight="bold", color=TINTA, va="top")
        y -= 0.056
    y -= 0.006
    for linea in _envolver(fig, subtitulo, 12):
        fig.text(MARGEN, y, linea, fontsize=12, color=PIZARRA, va="top")
        y -= 0.038
    fig.text(MARGEN, 0.022, f"Fuente: {fuente}", fontsize=9, color=PIZARRA, va="bottom")
    return y


def _leyenda(fig, y: float, items: list[tuple[str, str]], x: float = MARGEN) -> None:
    fig.legend(handles=[Patch(facecolor=c, edgecolor="none", label=t) for t, c in items],
               loc="upper left", bbox_to_anchor=(x, y), ncol=len(items), fontsize=11.5,
               handlelength=1.0, handleheight=1.0, handletextpad=0.5, columnspacing=1.8,
               borderaxespad=0, borderpad=0)


def _ejes(fig, rect, xlim, ylim, rejilla_y: bool = False):
    """Ejes limpios: sin bordes superior/derecho; rejilla horizontal fina opcional."""
    ax = fig.add_axes(rect)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, pad=6)
    if rejilla_y:
        ax.yaxis.grid(True, color=REJILLA, linewidth=0.8)
        ax.set_axisbelow(True)
    return ax


def _radio(ax, r_pt: float = 3.0) -> tuple[float, float]:
    """Radio de esquina de r_pt puntos expresado en unidades de datos (x, y)."""
    pos, fig = ax.get_position(), ax.figure
    ancho_in, alto_in = pos.width * fig.get_figwidth(), pos.height * fig.get_figheight()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    r_in = r_pt / 72
    return r_in * abs(x1 - x0) / ancho_in, r_in * abs(y1 - y0) / alto_in


def _barra(ax, centro: float, largo: float, grosor: float, color: str,
           horizontal: bool = False, zorder: float = 2) -> None:
    """Barra con base recta y extremo de datos redondeado (spec de la skill dataviz)."""
    if largo <= 0:
        return
    rx, ry = _radio(ax)
    M, L, C, Z = Trazo.MOVETO, Trazo.LINETO, Trazo.CURVE3, Trazo.CLOSEPOLY
    if horizontal:
        y0, y1, x0, x1 = centro - grosor / 2, centro + grosor / 2, 0.0, largo
        rx, ry = min(rx, largo), min(ry, grosor / 2)
        v = [(x0, y0), (x1 - rx, y0), (x1, y0), (x1, y0 + ry), (x1, y1 - ry),
             (x1, y1), (x1 - rx, y1), (x0, y1), (x0, y0)]
    else:
        x0, x1, y0, y1 = centro - grosor / 2, centro + grosor / 2, 0.0, largo
        rx, ry = min(rx, grosor / 2), min(ry, largo)
        v = [(x0, y0), (x0, y1 - ry), (x0, y1), (x0 + rx, y1), (x1 - rx, y1),
             (x1, y1), (x1, y1 - ry), (x1, y0), (x0, y0)]
    ax.add_patch(PathPatch(Trazo(v, [M, L, C, C, L, C, C, L, Z]),
                           facecolor=color, edgecolor="none", zorder=zorder))


def _titulo_panel(fig, x: float, y: float, titulo: str, sub: str = "") -> None:
    fig.text(x, y, titulo, fontsize=14, fontweight="bold", color=TINTA, va="top")
    if sub:
        fig.text(x, y - 0.042, sub, fontsize=11, color=PIZARRA, va="top")


def _guardar(fig, nombre: str) -> Path:
    ruta = DIR_SALIDA / nombre
    fig.savefig(ruta, dpi=DPI, facecolor=FONDO)
    plt.close(fig)
    return ruta


def _fmt_eje_decimal(ax, eje: str = "y", dec: int = 1, pct: bool = False) -> None:
    eje_obj = ax.yaxis if eje == "y" else ax.xaxis
    eje_obj.set_major_formatter(
        FuncFormatter(lambda v, _: fmt_pct(v, 0) if pct else fmt_num(v, dec)))


# ---------------------------------------------------------------------------
# 1. Embudo de datos y desbalance de clases
# ---------------------------------------------------------------------------
def grafico_embudo(ins: dict) -> tuple[str, list[str]]:
    crudos, validos, pacientes = ins["n_crudos"], ins["n_validos"], ins["n_pacientes"]
    excluidos, pos, neg = crudos - validos, ins["n_pos"], ins["n_neg"]
    prev = pos / validos

    fig = _figura()
    y_top = _encabezado(
        fig,
        f"Tras depurar quedan {fmt_num(validos)} encuentros, y solo 1 de cada {round(1 / prev)} "
        f"es una readmisión en menos de 30 días",
        f"Dataset UCI Diabetes 130-US Hospitals (1999–2008) · se excluyen {fmt_num(excluidos)} altas "
        f"por fallecimiento u hospicio, que no pueden readmitirse",
        "data/raw/diabetic_data.csv · reglas de limpieza y partición en src/data_prep.py")
    alto = y_top - 0.13 - 0.11

    # Panel izquierdo: embudo (rampa ordinal teal: etapa 1 -> 3)
    _titulo_panel(fig, MARGEN, y_top - 0.02, "Depuración de datos",
                  "Del archivo original a la base de modelado")
    ax = _ejes(fig, [MARGEN, 0.11, 0.42, alto], (0, crudos * 1.22), (2.55, -0.62))
    ax.set_xticks([]), ax.set_yticks([])
    ax.spines["bottom"].set_visible(False)
    etapas = [
        ("Registros crudos (encuentros hospitalarios)", crudos, TEAL_CLARO),
        (f"Encuentros válidos (−{fmt_num(excluidos)} fallecidos u hospicio, "
         f"{fmt_pct(excluidos / crudos)})", validos, TEAL_MEDIO),
        ("Pacientes únicos: cada uno queda en una sola partición", pacientes, TEAL),
    ]
    for i, (nombre, valor, color) in enumerate(etapas):
        _barra(ax, i, valor, 0.34, color, horizontal=True)
        ax.text(0, i - 0.23, nombre, fontsize=11.5, color=TINTA, va="bottom")
        ax.text(valor + crudos * 0.015, i, fmt_num(valor), fontsize=13, fontweight="bold",
                color=TINTA, va="center")

    # Panel derecho: desbalance (énfasis: la clase de riesgo en coral, el resto en gris)
    x_der = 0.55
    _titulo_panel(fig, x_der, y_top - 0.02, "Variable objetivo muy desbalanceada",
                  f"Encuentros válidos, n = {fmt_num(validos)} · relación ≈ {round(neg / pos)} a 1")
    # Mismo rango vertical que el embudo: barras del mismo grosor y filas alineadas.
    ax2 = _ejes(fig, [x_der, 0.11, 0.40, alto], (0, 1.3), (2.55, -0.62))
    ax2.set_xticks([]), ax2.set_yticks([])
    ax2.spines["bottom"].set_visible(False)
    clases = [("No readmitido en menos de 30 días", neg, PIZARRA_BARRA),
              ("Readmitido en menos de 30 días", pos, CORAL)]
    for i, (nombre, valor, color) in enumerate(clases):
        _barra(ax2, i, valor / validos, 0.34, color, horizontal=True)
        ax2.text(0, i - 0.23, nombre, fontsize=11.5, color=TINTA, va="bottom")
        ax2.text(valor / validos + 0.02, i, f"{fmt_pct(valor / validos)}  ·  {fmt_num(valor)}",
                 fontsize=13, fontweight="bold", color=TINTA, va="center")

    nombre = "01_embudo_y_desbalance.png"
    _guardar(fig, nombre)
    return nombre, [
        f"Registros crudos: {fmt_num(crudos)}",
        f"Excluidos (fallecimiento/hospicio): {fmt_num(excluidos)} ({fmt_pct(excluidos / crudos)})",
        f"Encuentros válidos: {fmt_num(validos)}",
        f"Pacientes únicos: {fmt_num(pacientes)}",
        f"No readmitido: {fmt_num(neg)} ({fmt_pct(neg / validos)}) · Readmitido <30 d: "
        f"{fmt_num(pos)} ({fmt_pct(prev)})",
    ]


# ---------------------------------------------------------------------------
# 2. Control de horas plan vs. real (semana 12)
# ---------------------------------------------------------------------------
def grafico_horas(ins: dict) -> tuple[str, list[str]]:
    h = ins["horas"]
    acts, cont = h["actividades"], h["contingencia_h"]
    plan = np.array([a["horas_plan"] for a in acts])
    real = np.array([a["horas_real"] for a in acts])
    desv = real - plan
    total_desv = int(desv.sum())
    sobre = [(a, int(d)) for a, d in zip(acts, desv) if d > 0]

    if total_desv <= cont and len(sobre) == 1:
        a, d = sobre[0]
        titulo = (f"Semana 12: la única desviación (+{d} h en {a['actividad']}) quedó cubierta "
                  f"por la contingencia de {cont} h")
    elif total_desv <= cont:
        titulo = f"Semana 12: las desviaciones (+{total_desv} h) quedan cubiertas por la contingencia de {cont} h"
    else:
        titulo = f"Semana 12: las desviaciones (+{total_desv} h) superan la contingencia de {cont} h"

    fig = _figura()
    y_top = _encabezado(
        fig, titulo,
        f"Horas planificadas vs. reales por actividad · plan {plan.sum()} h + {cont} h de contingencia "
        f"= {plan.sum() + cont} h · real {real.sum()} h",
        f"{RUTA_HORAS.relative_to(RAIZ).as_posix()} ({h['fuente'].lower()})")
    _leyenda(fig, y_top - 0.01, [("Plan", PIZARRA_BARRA), ("Real dentro del plan", TEAL),
                                 ("Real sobre el plan", AMBAR)])

    techo = max(plan.max(), real.max()) * 1.5
    ax = _ejes(fig, [0.075, 0.15, 0.89, y_top - 0.09 - 0.15], (-0.6, len(acts) - 0.4), (0, techo),
               rejilla_y=True)
    ax.set_ylabel("Horas", fontsize=11.5)
    ax.set_yticks(np.arange(0, techo, 10))
    ax.set_xticks(range(len(acts)), [f"{a['codigo']}\n{a['actividad']}" for a in acts])
    ancho, sep = 0.26, 0.145
    for i, (p, r) in enumerate(zip(plan, real)):
        color_real = AMBAR if r > p else TEAL
        _barra(ax, i - sep, p, ancho, PIZARRA_BARRA)
        _barra(ax, i + sep, r, ancho, color_real)
        ax.text(i - sep, p + techo * 0.015, f"{p} h", ha="center", va="bottom", fontsize=11.5,
                color=TINTA)
        ax.text(i + sep, r + techo * 0.015, f"{SIMBOLO_AVISO} {r} h" if r > p else f"{r} h",
                ha="center", va="bottom", fontsize=11.5, color=TINTA,
                fontweight="bold" if r > p else "normal")

    for a, d in sobre:
        i = acts.index(a)
        holgura = cont - total_desv
        texto = (f"+{d} h de desviación cubierta por\nla contingencia de {cont} h "
                 + (f"(holgura restante: {holgura} h)" if holgura >= 0 else f"(excedida en {-holgura} h)"))
        ax.annotate(texto, xy=(i + sep + ancho / 2, real[i]), xytext=(i + 0.62, real[i] * 1.2),
                    fontsize=12, color=TINTA, va="center", ha="left",
                    bbox=dict(boxstyle="round,pad=0.55", fc="#FFFBEB", ec=AMBAR, lw=1.2),
                    arrowprops=dict(arrowstyle="-|>", color=AMBAR, lw=1.4,
                                    connectionstyle="arc3,rad=-0.2", shrinkA=4, shrinkB=4))

    nombre = "02_control_horas_semana12.png"
    _guardar(fig, nombre)
    return nombre, [f"{a['codigo']} {a['actividad']}: plan {p} h · real {r} h"
                    for a, p, r in zip(acts, plan, real)] + [
        f"Desviación total: +{total_desv} h · contingencia: {cont} h · holgura: {cont - total_desv} h",
        f"Total plan {plan.sum()} h (+{cont} h contingencia = {plan.sum() + cont} h) · real {real.sum()} h"]


# ---------------------------------------------------------------------------
# 3. Comparativa de modelos en test
# ---------------------------------------------------------------------------
def grafico_modelos(ins: dict) -> tuple[str, list[str]]:
    mod, u, n_test = ins["modelos"], ins["umbral"], ins["n_split"]["test"]
    series = [("dummy", "Baseline (Dummy)", PIZARRA_SUAVE),
              ("logreg", "Regresión logística", PIZARRA_BARRA),
              ("xgboost", f"XGBoost (umbral {fmt_num(u, 3)})", TEAL)]
    metricas = [("roc_auc", "ROC-AUC\n(discriminación global)"),
                ("pr_auc", "PR-AUC\n(precisión promedio)"),
                ("f2", "F2-Score\n(prioriza el recall)")]

    lidera = all(mod["xgboost"][k] > max(mod["dummy"][k], mod["logreg"][k]) for k, _ in metricas)
    ventaja = max(mod["xgboost"][k] - mod["logreg"][k] for k, _ in metricas)
    if lidera:
        titulo = ("XGBoost lidera las tres métricas en test, "
                  + ("con ventaja estrecha sobre la regresión logística" if ventaja < 0.03
                     else "por delante de la regresión logística"))
    else:
        titulo = "Comparativa en test: XGBoost no lidera todas las métricas"

    fig = _figura()
    y_top = _encabezado(
        fig, titulo,
        f"Conjunto de test, n = {fmt_num(n_test)} encuentros · F2 con el umbral óptimo de cada modelo "
        f"(máximo F2 en validación) · ROC-AUC de 0,5 = azar",
        "models/eval_predictions.csv · verificado contra models/metrics_report.json")
    _leyenda(fig, y_top - 0.01, [(t, c) for _, t, c in series])

    ax = _ejes(fig, [0.075, 0.15, 0.89, y_top - 0.09 - 0.15], (-0.6, 2.6), (0, 0.85), rejilla_y=True)
    ax.set_yticks(np.arange(0, 0.81, 0.2))
    _fmt_eje_decimal(ax, "y", 1)
    ax.set_xticks(range(len(metricas)), [t for _, t in metricas], fontsize=12)
    ancho, sep = 0.17, 0.195
    for j, (clave, _) in enumerate(metricas):
        for k, (m, _, color) in enumerate(series):
            x, v = j + (k - 1) * sep, mod[m][clave]
            _barra(ax, x, v, ancho, color)
            ax.text(x, v + 0.012, fmt_num(v, 3), ha="center", va="bottom", fontsize=12,
                    color=TINTA, fontweight="bold" if m == "xgboost" else "normal")

    nombre = "03_comparativa_modelos.png"
    _guardar(fig, nombre)
    return nombre, [
        f"{t.split(' (umbral')[0]}: ROC-AUC {fmt_num(mod[m]['roc_auc'], 3)} · PR-AUC "
        f"{fmt_num(mod[m]['pr_auc'], 3)} · F2 {fmt_num(mod[m]['f2'], 3)} (umbral {fmt_num(mod[m]['umbral'], 3)})"
        for m, t, _ in series]


# ---------------------------------------------------------------------------
# 4. Matriz de confusión de XGBoost en test
# ---------------------------------------------------------------------------
def grafico_matriz(ins: dict) -> tuple[str, list[str]]:
    m, u, n_test = ins["modelos"]["xgboost"], ins["umbral"], ins["n_split"]["test"]
    tp, fn, fp, tn = m["TP"], m["FN"], m["FP"], m["TN"]
    reales_pos, reales_neg = tp + fn, fp + tn
    rec, prec = m["recall"], m["precision"]
    cumple = rec >= META_RECALL

    fig = _figura()
    y_top = _encabezado(
        fig,
        f"El modelo detecta {fmt_num(tp)} de {fmt_num(reales_pos)} readmisiones ({fmt_pct(rec)}) y "
        + ("supera" if cumple else "no alcanza") + f" la meta de recall del {fmt_pct(META_RECALL, 0)}",
        f"XGBoost en test, n = {fmt_num(n_test)} encuentros · umbral {fmt_num(u, 3)} (máximo F2 en "
        f"validación) · porcentajes sobre el total real de cada fila",
        "models/eval_predictions.csv · verificado contra models/metrics_report.json")

    ax = _ejes(fig, [0.215, 0.07, 0.43, y_top - 0.13 - 0.07], (0, 2), (2, 0))
    ax.axis("off")
    rx, ry = _radio(ax, 6)
    hueco = 0.025
    celdas = [  # fila, columna, símbolo, nombre, valor, % de la fila, color, tinte
        (0, 0, SIMBOLO_OK, "Verdaderos positivos", tp, f"{fmt_pct(tp / reales_pos)} de los readmitidos", TEAL, TINTE_TEAL),
        (0, 1, SIMBOLO_ALERTA, "Falsos negativos", fn, f"{fmt_pct(fn / reales_pos)} de los readmitidos", CORAL, TINTE_CORAL),
        (1, 0, SIMBOLO_AVISO, "Falsos positivos", fp, f"{fmt_pct(fp / reales_neg)} de los no readmitidos", AMBAR, TINTE_AMBAR),
        (1, 1, SIMBOLO_OK, "Verdaderos negativos", tn, f"{fmt_pct(tn / reales_neg)} de los no readmitidos", TEAL, TINTE_TEAL_SUAVE),
    ]
    for fila, col, simbolo, nombre_c, valor, pct, color, tinte in celdas:
        ax.add_patch(FancyBboxPatch(
            (col + hueco, fila + hueco), 1 - 2 * hueco, 1 - 2 * hueco,
            boxstyle=f"round,pad=0,rounding_size={rx}", mutation_aspect=ry / rx,
            facecolor=tinte, edgecolor="none"))
        cx = col + 0.5
        ax.text(cx, fila + 0.2, simbolo, ha="center", va="center", fontsize=16, color=color)
        ax.text(cx, fila + 0.33, nombre_c, ha="center", va="center", fontsize=12.5, fontweight="bold")
        ax.text(cx, fila + 0.55, fmt_num(valor), ha="center", va="center", fontsize=30, fontweight="bold")
        ax.text(cx, fila + 0.76, pct, ha="center", va="center", fontsize=11.5, color=PIZARRA)

    for col, texto in enumerate([f"Alerta del modelo\n(probabilidad ≥ {fmt_num(u, 3)})",
                                 f"Sin alerta\n(probabilidad < {fmt_num(u, 3)})"]):
        ax.text(col + 0.5, -0.05, texto, ha="center", va="bottom", fontsize=12, fontweight="bold")
    for fila, (texto, n) in enumerate([("Readmitido\nen < 30 días", reales_pos),
                                       ("No readmitido\nen < 30 días", reales_neg)]):
        ax.text(-0.06, fila + 0.47, texto, ha="right", va="bottom", fontsize=12, fontweight="bold")
        ax.text(-0.06, fila + 0.53, f"n = {fmt_num(n)}", ha="right", va="top", fontsize=11, color=PIZARRA)
    ax.text(-0.06, -0.05, "Real ↓   Predicción →", ha="right", va="bottom", fontsize=10.5, color=PIZARRA)

    # Panel de indicadores: recall frente a la meta y costo en precisión.
    x0, y = 0.705, y_top - 0.07
    fig.text(x0, y, "Recall (sensibilidad)", fontsize=13, fontweight="bold", va="top")
    fig.text(x0, y - 0.045, fmt_pct(rec), fontsize=40, fontweight="bold", va="top")
    fig.text(x0, y - 0.165, f"{SIMBOLO_OK if cumple else SIMBOLO_ALERTA} "
             + ("Supera" if cumple else "No alcanza") + f" la meta clínica de {fmt_pct(META_RECALL, 0)}",
             fontsize=12, va="top")
    medidor = _ejes(fig, [x0, y - 0.25, 0.25, 0.035], (0, 1), (0, 1))
    medidor.axis("off")
    _barra(medidor, 0.5, 1.0, 1.0, TINTE_TEAL, horizontal=True, zorder=1)  # pista del medidor
    _barra(medidor, 0.5, rec, 1.0, TEAL if cumple else CORAL, horizontal=True)
    medidor.plot([META_RECALL] * 2, [-0.45, 1.45], color=TINTA, lw=1.4, ls=(0, (3, 2)), clip_on=False)
    medidor.text(META_RECALL, -0.7, f"meta {fmt_pct(META_RECALL, 0)}", ha="center", va="top",
                 fontsize=10, color=PIZARRA)

    y2 = y - 0.39
    fig.text(x0, y2, f"Precisión: {fmt_pct(prec)}", fontsize=13, fontweight="bold", va="top")
    fig.text(x0, y2 - 0.05, f"≈ 1 de cada {round(1 / prec)} alertas es una\nreadmisión real; "
             f"{fmt_num(fp)} falsas alarmas\nson el costo del seguimiento extra.",
             fontsize=11.5, color=PIZARRA, va="top", linespacing=1.4)

    nombre = "04_matriz_confusion_test.png"
    _guardar(fig, nombre)
    return nombre, [
        f"VP {fmt_num(tp)} · FN {fmt_num(fn)} · FP {fmt_num(fp)} · VN {fmt_num(tn)} (umbral {fmt_num(u, 4)})",
        f"Recall {fmt_pct(rec)} (meta {fmt_pct(META_RECALL, 0)}: {'cumple' if cumple else 'no cumple'}) · "
        f"Precisión {fmt_pct(prec)} · Especificidad {fmt_pct(tn / reales_neg)}",
    ]


# ---------------------------------------------------------------------------
# 5. Control de sobreajuste: train vs. validación vs. test
# ---------------------------------------------------------------------------
def grafico_sobreajuste(ins: dict) -> tuple[str, list[str]]:
    ps, u, n = ins["por_split"], ins["umbral"], ins["n_split"]
    brecha_auc = ps["train"]["roc_auc"] - ps["test"]["roc_auc"]
    brecha_rec = ps["train"]["recall"] - ps["test"]["recall"]
    splits = [("train", f"Entrenamiento (n = {fmt_num(n['train'])})", TEAL_CLARO),
              ("val", f"Validación (n = {fmt_num(n['val'])})", TEAL_MEDIO),
              ("test", f"Test (n = {fmt_num(n['test'])})", TEAL)]
    grupos = [("roc_auc", "ROC-AUC", lambda v: fmt_num(v, 3), brecha_auc),
              ("recall", f"Recall (umbral {fmt_num(u, 3)})", fmt_pct, brecha_rec)]

    titulo = (f"Sin sobreajuste relevante: el ROC-AUC baja solo {fmt_pts(brecha_auc)} de entrenamiento a test"
              if brecha_auc < 0.05 else
              f"Posible sobreajuste: el ROC-AUC baja {fmt_pts(brecha_auc)} de entrenamiento a test")
    fig = _figura()
    y_top = _encabezado(
        fig, titulo,
        "XGBoost · partición 60/20/20 agrupada por patient_nbr: ningún paciente aparece en dos conjuntos, "
        "así la brecha se mide sin fuga de información entre entrenamiento y test",
        "models/model_pipeline.joblib aplicado a cada partición (src/data_prep.py) · validación y test "
        "verificados contra models/metrics_report.json")
    _leyenda(fig, y_top - 0.01, [(t, c) for _, t, c in splits])

    ax = _ejes(fig, [0.075, 0.15, 0.89, y_top - 0.09 - 0.15], (-0.55, 2.25), (0, 1.0), rejilla_y=True)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    _fmt_eje_decimal(ax, "y", 1)
    centros = [0, 1.35]
    ax.set_xticks(centros, [g[1] for g in grupos], fontsize=12.5)
    ancho, sep = 0.15, 0.17
    for c, (clave, _, fmt, brecha) in zip(centros, grupos):
        for k, (s, _, color) in enumerate(splits):
            v = ps[s][clave]
            _barra(ax, c + (k - 1) * sep, v, ancho, color)
            ax.text(c + (k - 1) * sep, v + 0.012, fmt(v), ha="center", va="bottom", fontsize=12,
                    fontweight="bold" if s == "test" else "normal", bbox=FONDO_ETIQUETA, zorder=5)
        # Corchete de la brecha train -> test, a la derecha de la barra de test.
        v_tr, v_te = ps["train"][clave], ps["test"][clave]
        xb = c + sep + ancho / 2 + 0.07
        ax.plot([xb - 0.025, xb, xb, xb - 0.025], [v_tr, v_tr, v_te, v_te], color=TINTA, lw=1.3)
        ax.text(xb + 0.03, (v_tr + v_te) / 2, f"−{fmt_pts(brecha)}\ntrain → test", ha="left",
                va="center", fontsize=11.5, fontweight="bold", linespacing=1.3)

    # Meta de recall solo sobre el grupo de recall (línea discontinua = umbral de referencia).
    c = centros[1]
    ax.plot([c - 0.33, c + 0.33], [META_RECALL] * 2, color=TINTA, lw=1.3, ls=(0, (4, 3)), zorder=3)
    ax.text(c - 0.35, META_RECALL, f"Meta {fmt_pct(META_RECALL, 0)}", ha="right", va="center",
            fontsize=11, color=PIZARRA, fontweight="bold")

    nombre = "05_control_overfitting.png"
    _guardar(fig, nombre)
    return nombre, [
        f"ROC-AUC: train {fmt_num(ps['train']['roc_auc'], 4)} · val {fmt_num(ps['val']['roc_auc'], 4)} · "
        f"test {fmt_num(ps['test']['roc_auc'], 4)} · brecha train→test {fmt_pts(brecha_auc)}",
        f"Recall: train {fmt_pct(ps['train']['recall'])} · val {fmt_pct(ps['val']['recall'])} · "
        f"test {fmt_pct(ps['test']['recall'])} · brecha train→test {fmt_pts(brecha_rec)}",
    ]


# ---------------------------------------------------------------------------
# 6. Importancia de variables (magnitud media |SHAP| en test)
# ---------------------------------------------------------------------------
def grafico_importancia(ins: dict) -> tuple[str, list[str]]:
    impacto, n_test = ins["impacto"], ins["n_split"]["test"]
    cuota = (impacto / impacto.sum()).head(10)
    nombres = [ETIQUETAS_VARIABLES.get(v, v) for v in cuota.index]
    segundo = nombres[1][0].lower() + nombres[1][1:]

    fig = _figura()
    y_top = _encabezado(
        fig,
        f"{nombres[0]} y {segundo} concentran el {fmt_pct(cuota.iloc[:2].sum())} del impacto del modelo",
        f"Top 10 variables de XGBoost · cuota de la magnitud media de los valores SHAP en test "
        f"(n = {fmt_num(n_test)}) · el top 10 reúne el {fmt_pct(cuota.sum())} del impacto total",
        "models/model_pipeline.joblib (contribuciones SHAP exactas de XGBoost; columnas one-hot "
        "sumadas por variable original)")

    ax = _ejes(fig, [0.30, 0.07, 0.63, y_top - 0.03 - 0.07], (0, cuota.max() * 1.16), (9.6, -0.6))
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.set_yticks(range(10), nombres, fontsize=12.5)
    ax.tick_params(axis="y", labelcolor=TINTA, pad=10)
    for i, v in enumerate(cuota):
        _barra(ax, i, v, 0.56, TEAL, horizontal=True)
        ax.text(v + cuota.max() * 0.012, i, fmt_pct(v), va="center", fontsize=12,
                fontweight="bold" if i < 2 else "normal")

    nombre = "06_importancia_variables.png"
    _guardar(fig, nombre)
    return nombre, [f"{i + 1}. {n}: {fmt_pct(v)}" for i, (n, v) in enumerate(zip(nombres, cuota))]


# ---------------------------------------------------------------------------
# 7. Auditoría de equidad: recall por raza y por edad
# ---------------------------------------------------------------------------
def _brecha(filas: list[dict]) -> tuple[float, dict, dict]:
    fiables = [f for f in filas if not f["pequena"] and f["recall"] is not None]
    alto, bajo = max(fiables, key=lambda f: f["recall"]), min(fiables, key=lambda f: f["recall"])
    return alto["recall"] - bajo["recall"], alto, bajo


def _estado_equidad(f: dict) -> tuple[str, str]:
    """(color, símbolo) de un grupo: el estado nunca depende solo del color."""
    if f["pequena"]:
        return PIZARRA_SUAVE, ""
    return (TEAL, SIMBOLO_OK) if f["recall"] >= META_RECALL else (CORAL, SIMBOLO_ALERTA)


def _panel_equidad(ax, filas: list[dict], etiquetas: list[str], horizontal: bool) -> None:
    """
    Recall por grupo frente a la meta (línea discontinua). Raza va en horizontal
    (nombres largos); edad en vertical (orden natural de izquierda a derecha).
    La cifra bajo cada nombre es el n.º de readmisiones reales del grupo.
    """
    marcas = [0, 0.25, 0.5, 0.75, 1.0]
    nombres = [f"{e}\n{fmt_num(f['positivos'])}" for e, f in zip(etiquetas, filas)]
    if horizontal:
        ax.set_xticks(marcas)
        _fmt_eje_decimal(ax, "x", pct=True)
        ax.xaxis.grid(True, color=REJILLA, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_yticks(range(len(filas)), nombres, fontsize=10.5, linespacing=1.15)
        ax.tick_params(axis="y", labelcolor=TINTA)
        ax.spines["bottom"].set_visible(False)
        ax.axvline(META_RECALL, color=TINTA, lw=1.2, ls=(0, (4, 3)), zorder=3)
    else:
        ax.set_yticks(marcas)
        _fmt_eje_decimal(ax, "y", pct=True)
        ax.set_xticks(range(len(filas)), nombres, fontsize=10.5)
        ax.axhline(META_RECALL, color=TINTA, lw=1.2, ls=(0, (4, 3)), zorder=3)

    for i, f in enumerate(filas):
        r = f["recall"]
        if r is None:
            ax.text(i, 0.03, "sin\ncasos", ha="center", va="bottom", fontsize=9.5, color=PIZARRA)
            continue
        color, simbolo = _estado_equidad(f)
        _barra(ax, i, r, 0.56, color, horizontal=horizontal)
        estilo = dict(fontsize=10.5, color=PIZARRA if f["pequena"] else TINTA, bbox=FONDO_ETIQUETA,
                      zorder=5, fontweight="bold" if simbolo == SIMBOLO_ALERTA else "normal")
        if horizontal:
            ax.text(r + 0.015, i, fmt_pct(r), ha="left", va="center", **estilo)
            if simbolo:  # símbolo en la base de la barra, lejos de la línea de meta
                ax.text(0.025, i, simbolo, ha="left", va="center", fontsize=10, color=FONDO, zorder=4)
        else:
            ax.text(i, r + 0.015, fmt_pct(r), ha="center", va="bottom", **estilo)
            if simbolo:
                ax.text(i, 0.025, simbolo, ha="center", va="bottom", fontsize=10, color=FONDO, zorder=4)


def grafico_equidad(ins: dict) -> tuple[str, list[str]]:
    raza = sorted(ins["equidad"]["race"], key=lambda f: -f["n"])
    edad = sorted(ins["equidad"]["age"], key=lambda f: int(re.match(r"\[(\d+)", f["grupo"]).group(1)))
    recall_global = ins["modelos"]["xgboost"]["recall"]
    brecha_raza, alto_r, bajo_r = _brecha(raza)
    brecha_edad, alto_e, bajo_e = _brecha(edad)

    bajo_meta = [f for f in edad if not f["pequena"] and f["recall"] is not None and f["recall"] < META_RECALL]
    if bajo_meta:
        lim = [tuple(map(int, re.match(r"\[(\d+)-(\d+)\)", f["grupo"]).groups())) for f in bajo_meta]
        contiguos = all(lim[k][1] == lim[k + 1][0] for k in range(len(lim) - 1))
        rango = (f"{lim[0][0]} a {lim[-1][1] - 1} años" if contiguos
                 else ", ".join(_etiqueta_edad(f["grupo"]) for f in bajo_meta) + " años")
        titulo = (f"Equidad: recall parejo por raza (brecha {fmt_pts(brecha_raza)}), pero los adultos de "
                  f"{rango} quedan bajo la meta del {fmt_pct(META_RECALL, 0)}")
    else:
        rango = ""
        titulo = (f"Equidad: todos los grupos fiables superan la meta; brecha por raza {fmt_pts(brecha_raza)} "
                  f"y por edad {fmt_pts(brecha_edad)}")

    fig = _figura()
    y_top = _encabezado(
        fig, titulo,
        f"Recall de XGBoost en test (n = {fmt_num(ins['n_split']['test'])}) al umbral "
        f"{fmt_num(ins['umbral'], 3)} · recall global {fmt_pct(recall_global)} · bajo cada grupo: "
        f"n.º de readmisiones reales",
        "models/eval_predictions.csv + partición de test de data/raw/diabetic_data.csv · verificado "
        "contra models/metrics_report.json (auditoria_equidad)")
    _leyenda(fig, y_top - 0.01, [(f"{SIMBOLO_OK} Cumple la meta", TEAL), (f"{SIMBOLO_ALERTA} Bajo la meta", CORAL),
                                 (f"Muestra pequeña (< {MIN_POSITIVOS} readmisiones): poco fiable", PIZARRA_SUAVE)])

    y_panel = y_top - 0.085
    alto = y_panel - 0.10 - 0.14
    meta_txt = f"Meta {fmt_pct(META_RECALL, 0)}"

    _titulo_panel(fig, MARGEN, y_panel, "Por raza / etnia",
                  f"Brecha entre grupos fiables: {fmt_pts(brecha_raza)}")
    ax1 = _ejes(fig, [MARGEN + 0.105, 0.14, 0.24, alto], (0, 1.12), (len(raza) - 0.4, -1.0))
    _panel_equidad(ax1, raza, [NOMBRES_RAZA.get(f["grupo"], f["grupo"]) for f in raza], True)
    ax1.text(META_RECALL + 0.015, -0.62, meta_txt, ha="left", va="center", fontsize=10.5,
             color=PIZARRA, fontweight="bold")

    x_edad = 0.475
    _titulo_panel(fig, x_edad, y_panel, "Por grupo de edad (años)",
                  f"Brecha entre grupos fiables: {fmt_pts(brecha_edad)} "
                  f"({_etiqueta_edad(alto_e['grupo'])} vs. {_etiqueta_edad(bajo_e['grupo'])} años)")
    ax2 = _ejes(fig, [x_edad + 0.035, 0.14, 0.95 - x_edad - 0.035, alto], (-0.6, len(edad) - 0.4),
                (0, 1.12), rejilla_y=True)
    _panel_equidad(ax2, edad, [_etiqueta_edad(f["grupo"]) for f in edad], False)
    ax2.text(-0.55, META_RECALL + 0.015, meta_txt, ha="left", va="bottom", fontsize=10.5,
             color=PIZARRA, fontweight="bold")
    if bajo_meta:  # corchete sobre los grupos bajo la meta, por encima de todas las etiquetas
        i0, i1 = edad.index(bajo_meta[0]), edad.index(bajo_meta[-1])
        yb = 0.975
        ax2.plot([i0 - 0.3, i0 - 0.3, i1 + 0.3, i1 + 0.3], [yb - 0.03, yb, yb, yb - 0.03],
                 color=CORAL, lw=1.4)
        ax2.text((i0 + i1) / 2, yb + 0.015, f"{SIMBOLO_ALERTA} {rango}: bajo la meta", ha="center",
                 va="bottom", fontsize=11, fontweight="bold")

    nombre = "07_auditoria_equidad.png"
    _guardar(fig, nombre)

    def resumen(filas, etiqueta):
        return " · ".join(
            f"{etiqueta(f['grupo'])} {fmt_pct(f['recall']) if f['recall'] is not None else 'sin casos'}"
            + (" (muestra pequeña)" if f["pequena"] else "") for f in filas)
    return nombre, [
        f"Raza: {resumen(raza, lambda g: NOMBRES_RAZA.get(g, g))}",
        f"Brecha raza (grupos fiables): {fmt_pts(brecha_raza)} "
        f"({NOMBRES_RAZA.get(alto_r['grupo'])} vs. {NOMBRES_RAZA.get(bajo_r['grupo'])})",
        f"Edad: {resumen(edad, _etiqueta_edad)}",
        f"Brecha edad (grupos fiables): {fmt_pts(brecha_edad)} "
        f"({_etiqueta_edad(alto_e['grupo'])} vs. {_etiqueta_edad(bajo_e['grupo'])})",
    ]


GRAFICOS = [grafico_embudo, grafico_horas, grafico_modelos, grafico_matriz,
            grafico_sobreajuste, grafico_importancia, grafico_equidad]


def main() -> None:
    try:  # la consola de Windows (cp1252) no imprime ✓ ▲ ●
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    _configurar_estilo()
    print("Cargando y verificando artefactos (models/ y data/)...")
    insumos = cargar_insumos()
    DIR_SALIDA.mkdir(parents=True, exist_ok=True)

    for generar in GRAFICOS:
        nombre, valores = generar(insumos)
        with Image.open(DIR_SALIDA / nombre) as img:
            ancho, alto = img.size
            dpi = round(img.info.get("dpi", (0, 0))[0])
        print(f"\n[OK] {nombre}  ({ancho}x{alto} px, {dpi} DPI)")
        for v in valores:
            print(f"     - {v}")
    print(f"\n{len(GRAFICOS)} gráficos guardados en {DIR_SALIDA}")


if __name__ == "__main__":
    main()
