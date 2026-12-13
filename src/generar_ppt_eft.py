"""
Presentación ejecutiva de la Evaluación Final Transversal (SCY1102) en PowerPoint.

Genera evidencia/Presentacion_EFT_SCY1102.pptx (16:9, 13 diapositivas: portada + 12 de contenido,
3 por integrante) con python-pptx. Las cifras del modelo se leen de models/metrics_report.json;
las de gestión, finanzas y riesgos provienen de docs/guia_defensa_eft.md (§0, §1, §2 y §6); los
gráficos son los 7 PNG de evidencia/graficos_ppt/ (src/generar_graficos_ppt.py).

Cada diapositiva de contenido muestra una insignia «Expositor: …». Las notas del orador se leen de
docs/guion_presentacion_eft.md: el texto se edita allí y luego se vuelve a generar la presentación.

Ejecutar desde la raíz del proyecto:
    python src/generar_ppt_eft.py
Requiere: pip install python-pptx
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
import re
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

RAIZ = Path(__file__).resolve().parent.parent
DIR_GRAFICOS = RAIZ / "evidencia" / "graficos_ppt"
RUTA_METRICAS = RAIZ / "models" / "metrics_report.json"
RUTA_SALIDA = RAIZ / "evidencia" / "Presentacion_EFT_SCY1102.pptx"
RUTA_GUION = RAIZ / "docs" / "guion_presentacion_eft.md"

# --- Paleta clínica (misma estética de la app, sin saturación) ---------------
FONDO = RGBColor(0xF8, 0xFA, 0xFC)
TARJETA = RGBColor(0xFF, 0xFF, 0xFF)
BORDE = RGBColor(0xCB, 0xD5, 0xE1)
AZUL = RGBColor(0x1F, 0x81, 0xA8)
TEAL = RGBColor(0x0F, 0x76, 0x6E)
GRIS = RGBColor(0x47, 0x55, 0x69)
GRIS_CLARO = RGBColor(0xE6, 0xEB, 0xEA)
TEXTO = RGBColor(0x0F, 0x17, 0x2A)
AMBAR = RGBColor(0xB4, 0x53, 0x09)
CORAL = RGBColor(0xDC, 0x26, 0x26)
TEAL_SUAVE = RGBColor(0xE6, 0xF4, 0xF2)
AMBAR_SUAVE = RGBColor(0xFF, 0xF7, 0xED)

FUENTE = "Calibri"
ANCHO, ALTO = 13.333, 7.5
MARGEN = 0.6
TOTAL = 13
MAX_PALABRAS = 45

EXPOSITORES = ["Rafa", "Miguel", "Francis", "Maicol"]


# --- Cifras ------------------------------------------------------------------
def _num(x: float, dec: int = 0) -> str:
    # Redondeo comercial (0,6755 → 0,676), igual que los gráficos y la guía; f"{x:.3f}" daría 0,675.
    q = Decimal(str(x)).quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP)
    s = f"{q:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def _pct(x: float, dec: int = 1) -> str:
    return f"{_num(float(Decimal(str(x)) * 100), dec)} %"


def cargar_cifras() -> dict:
    with open(RUTA_METRICAS, encoding="utf-8") as f:
        rep = json.load(f)
    m = rep["metricas_modelo_final_test"]
    cm = m["matriz_confusion"]
    comp = rep["comparacion_modelos"]
    return {
        "umbral": _num(rep["umbral_optimo"], 3),
        "recall": _pct(m["recall"]), "precision": _pct(m["precision"]),
        "roc_auc": _num(m["roc_auc"], 3), "pr_auc": _num(m["pr_auc"], 3), "f2": _num(m["f2"], 3),
        "tp": _num(cm["TP"]), "fn": _num(cm["FN"]), "fp": _num(cm["FP"]), "tn": _num(cm["TN"]),
        "readmitidos_test": _num(cm["TP"] + cm["FN"]),
        "excluidos": _num(rep["datos"]["filas_excluidas_fallecimiento_hospicio"]),
        "train": _num(rep["datos"]["filas"]["train"]), "val": _num(rep["datos"]["filas"]["val"]),
        "test": _num(rep["datos"]["filas"]["test"]),
        "prevalencia": _pct(rep["datos"]["prevalencia_target"]),
        "logreg_auc": _num(comp["logreg"]["test"]["roc_auc"], 3),
        "logreg_f2": _num(comp["logreg"]["test"]["f2"], 3),
    }


def cargar_guion() -> dict[int, str]:
    """Notas del orador por diapositiva, tomadas de la tabla de turnos y las citas del guion."""
    md = RUTA_GUION.read_text(encoding="utf-8")
    segundos = dict(re.findall(r"^\| (\d+) \| [\d:]+ \| (\d+) \|", md, re.M))
    notas = {}
    for bloque in re.split(r"^## ", md, flags=re.M)[1:]:
        cab = re.match(r"(\d+) · [^\n]*? · (\w+) · [\d:]+\n", bloque)
        if not cab:
            continue
        texto = " ".join(linea[2:] for linea in bloque.splitlines()
                         if linea.startswith("> ") and not linea.startswith("> **"))
        entrega = re.search(r'\*\*Entrega:\*\* "([^"]+)"', bloque)
        notas[int(cab[1])] = (f'{cab[2]}, {segundos[cab[1]]} segundos. "{texto}"'
                              + (f' Al terminar: "{entrega[1]}"' if entrega else ""))
    return notas


def contar_palabras(txt: str) -> int:
    """Palabras visibles: secuencias con al menos una letra o dígito (ignora «·», «→», «+»)."""
    return sum(1 for t in txt.split() if re.search(r"[\w$%]", t))


# --- Utilidades de dibujo ----------------------------------------------------
class Lamina:
    """Envuelve una diapositiva y cuenta las palabras visibles."""

    def __init__(self, prs: Presentation, numero: int):
        self.prs = prs
        self.slide = prs.slides.add_slide(prs.slide_layouts[6])  # en blanco
        self.numero = numero
        self.palabras = 0
        fondo = self.slide.background.fill
        fondo.solid()
        fondo.fore_color.rgb = FONDO

    # Texto
    def texto(self, x, y, w, h, parrafos, tam=16, color=TEXTO, negrita=False, alinear=PP_ALIGN.LEFT,
              anclaje=MSO_ANCHOR.TOP, nombre="Texto", espacio=6, contar=True):
        """`parrafos`: str o lista de str / lista de listas de (texto, {opciones}) por párrafo."""
        caja = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        caja.name = nombre
        tf = caja.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = anclaje
        for lado in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, lado, 0)
        if isinstance(parrafos, str):
            parrafos = [parrafos]
        for i, par in enumerate(parrafos):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.alignment = alinear
            p.space_after = Pt(espacio)
            trozos = [(par, {})] if isinstance(par, str) else par
            for txt, op in trozos:
                r = p.add_run()
                r.text = txt
                f = r.font
                f.name = FUENTE
                f.size = Pt(op.get("tam", tam))
                f.bold = op.get("negrita", negrita)
                f.italic = op.get("cursiva", False)
                f.color.rgb = op.get("color", color)
                if contar:
                    self.palabras += contar_palabras(txt)
        return caja

    # Formas
    def tarjeta(self, x, y, w, h, relleno=TARJETA, borde=BORDE, radio=0.06, nombre="Tarjeta"):
        s = self.slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        s.name = nombre
        s.adjustments[0] = radio
        s.fill.solid()
        s.fill.fore_color.rgb = relleno
        if borde is None:
            s.line.fill.background()
        else:
            s.line.color.rgb = borde
            s.line.width = Pt(1)
        s.shadow.inherit = False
        s.text_frame.text = ""
        return s

    def circulo(self, x, y, d, relleno, texto, color=TARJETA, tam=14, nombre="Circulo", contar=False):
        s = self.slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
        s.name = nombre
        s.fill.solid()
        s.fill.fore_color.rgb = relleno
        s.line.fill.background()
        s.shadow.inherit = False
        tf = s.text_frame
        for lado in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
            setattr(tf, lado, 0)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = texto
        r.font.name, r.font.size, r.font.bold, r.font.color.rgb = FUENTE, Pt(tam), True, color
        if contar:  # los ordinales (1, 2, ✓) son iconos; las puntuaciones P×I sí cuentan
            self.palabras += 1
        return s

    def flecha(self, x, y, w, h, color=BORDE):
        s = self.slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
        s.name = "Flecha"
        s.fill.solid()
        s.fill.fore_color.rgb = color
        s.line.fill.background()
        s.shadow.inherit = False
        return s

    def imagen(self, nombre_png, x, y, w, nombre="Grafico"):
        """Inserta el PNG con su proporción original (solo se fija el ancho) dentro de una tarjeta."""
        ruta = DIR_GRAFICOS / nombre_png
        if not ruta.exists():
            raise FileNotFoundError(f"Falta el gráfico {ruta}. Ejecute: python src/generar_graficos_ppt.py")
        from PIL import Image
        with Image.open(ruta) as im:
            proporcion = im.height / im.width
        h = w * proporcion
        pad = 0.12
        self.tarjeta(x - pad, y - pad, w + 2 * pad, h + 2 * pad, radio=0.03, nombre=f"Marco {nombre}")
        pic = self.slide.shapes.add_picture(str(ruta), Inches(x), Inches(y), width=Inches(w))
        pic.name = nombre
        return h

    # Elementos fijos
    def titulo(self, texto, subtitulo=None):
        self.texto(MARGEN, 0.45, 9.9, 0.6, [[(texto, {"negrita": True})]], tam=30, nombre="Titulo")
        if subtitulo:
            self.texto(MARGEN, 1.08, 9.9, 0.4, subtitulo, tam=15, color=GRIS, nombre="Subtitulo")

    def expositor(self, nombre):
        x, w, h = ANCHO - MARGEN - 2.05, 2.05, 0.44
        insignia = self.tarjeta(x, 0.5, w, h, relleno=TARJETA, borde=TEAL, radio=0.5, nombre="Insignia expositor")
        insignia.line.width = Pt(1.25)
        self.texto(x, 0.5, w, h, [[("Expositor: ", {"color": GRIS}), (nombre, {"negrita": True, "color": TEAL})]],
                   tam=13, alinear=PP_ALIGN.CENTER, anclaje=MSO_ANCHOR.MIDDLE, nombre="Expositor", contar=False)

    def numero_pagina(self):
        self.texto(ANCHO - MARGEN - 1.0, ALTO - 0.42, 1.0, 0.25, f"{self.numero} / {TOTAL}", tam=10, color=GRIS,
                   alinear=PP_ALIGN.RIGHT, nombre="Numero", contar=False)

    def notas(self, texto):
        self.slide.notes_slide.notes_text_frame.text = " ".join(texto.split())

    def estadistica(self, x, y, w, valor, etiqueta, color=TEAL, tam_valor=40, alto=1.35, relleno=TARJETA):
        self.tarjeta(x, y, w, alto, relleno=relleno)
        self.texto(x + 0.25, y + 0.14, w - 0.5, 0.72, [[(valor, {"negrita": True, "color": color})]],
                   tam=tam_valor, nombre="Cifra")
        self.texto(x + 0.25, y + alto - 0.5, w - 0.5, 0.4, etiqueta, tam=14, color=GRIS, nombre="Etiqueta cifra")


def vineta(texto, color=TEXTO, negrita_inicio: str | None = None, tam=16):
    if negrita_inicio:
        return [(negrita_inicio, {"negrita": True, "color": color, "tam": tam}), (texto, {"tam": tam})]
    return [(texto, {"tam": tam, "color": color})]


# --- Diapositivas ------------------------------------------------------------
def portada(prs, c):
    s = Lamina(prs, 1)
    s.tarjeta(MARGEN, 0.6, ANCHO - 2 * MARGEN, ALTO - 1.2, radio=0.03, nombre="Panel portada")
    s.texto(1.1, 1.05, 7.6, 0.4, [[("Caso 5 · SCY1102 · Evaluación Final Transversal", {"negrita": True})]],
            tam=16, color=AZUL, nombre="Curso")
    s.texto(1.1, 1.6, 7.4, 2.6, [[("Predicción de Readmisión Hospitalaria Temprana (<30 días) en Pacientes "
                                    "Diabéticos", {"negrita": True})]], tam=38, nombre="Titulo")
    s.texto(1.1, 4.45, 7.0, 0.35, "Integrantes", tam=14, color=GRIS, nombre="Rotulo integrantes")
    nombres = ["Rafa (Leandro)", "Miguel", "Francis", "Maicol"]
    x = 1.1
    for n in nombres:
        w = 0.32 + 0.105 * len(n)
        s.tarjeta(x, 4.9, w, 0.5, relleno=GRIS_CLARO, borde=None, radio=0.5, nombre="Integrante")
        s.texto(x, 4.9, w, 0.5, [[(n, {"negrita": True})]], tam=15, alinear=PP_ALIGN.CENTER,
                anclaje=MSO_ANCHOR.MIDDLE, nombre="Nombre integrante")
        x += w + 0.2
    s.texto(1.1, 5.85, 7.2, 0.4, "Modelo XGBoost + app de priorización post-alta", tam=15, color=GRIS,
            nombre="Bajada")
    # Cifras clave a la derecha
    s.estadistica(9.05, 1.25, 3.1, "1 de 9", "vuelve antes de 30 días", color=CORAL, tam_valor=44, alto=1.55,
                  relleno=FONDO)
    s.estadistica(9.05, 3.05, 3.1, c["recall"], "readmisiones detectadas", color=TEAL, tam_valor=44, alto=1.55,
                  relleno=FONDO)
    s.estadistica(9.05, 4.85, 3.1, "$0", "en licencias e infraestructura", color=AZUL, tam_valor=44, alto=1.55,
                  relleno=FONDO)
    return s


def d02_contexto(prs, c):
    s = Lamina(prs, 2)
    s.titulo("Contexto, problema y decisión", "Las camas se saturan con reingresos evitables")
    s.expositor("Rafa")
    y = 1.75
    filas = [("Dolor clínico", "camas ocupadas por reingresos evitables", CORAL),
             ("Costo", "4,4 días-cama por cada reingreso", AMBAR),
             ("Decisión", "priorizar el triaje post-alta", TEAL)]
    for etiqueta_, texto_, color in filas:
        s.tarjeta(MARGEN, y, 3.75, 1.35)
        s.texto(MARGEN + 0.25, y + 0.2, 3.3, 0.35, [[(etiqueta_, {"negrita": True, "color": color})]], tam=16)
        s.texto(MARGEN + 0.25, y + 0.62, 3.3, 0.65, texto_, tam=16)
        y += 1.6
    s.imagen("01_embudo_y_desbalance.png", 4.75, 1.75, 7.86)
    s.numero_pagina()
    return s


def d03_requerimientos(prs, c):
    s = Lamina(prs, 3)
    s.titulo("Stakeholders y requerimientos (MoSCoW)")
    s.expositor("Miguel")
    # Actores
    s.tarjeta(MARGEN, 1.5, 4.3, 4.55)
    s.texto(MARGEN + 0.3, 1.7, 3.8, 0.4, [[("5 actores", {"negrita": True, "color": AZUL})]], tam=17)
    actores = ["Jefatura clínica", "Equipo post-alta", "Pacientes", "Dirección/finanzas",
               "Equipo de datos"]
    for i, a in enumerate(actores):
        yy = 2.3 + i * 0.72
        s.circulo(MARGEN + 0.3, yy, 0.46, AZUL if i < 2 else GRIS, str(i + 1), tam=14)
        s.texto(MARGEN + 0.95, yy + 0.06, 3.0, 0.4, a, tam=16)
    # MoSCoW
    s.tarjeta(5.2, 1.5, 7.53, 4.55)
    s.texto(5.5, 1.7, 7.0, 0.4, [[("MoSCoW", {"negrita": True, "color": AZUL})]], tam=17)
    reqs = [("Must", "RF-01 Predicción", TEAL), ("Must", "RF-02 Limpieza", TEAL),
            ("Must", "RNF-01 Recall mínimo", TEAL), ("Must", "RNF-03 Anonimización", TEAL),
            ("Should", "RF-03 ICD-9 + desbalance", AZUL), ("Should", "RNF-02 ETL < 5 min", AZUL)]
    for i, (prio, txt, color) in enumerate(reqs):
        col, fila = i % 2, i // 2
        xx, yy = 5.5 + col * 3.6, 2.3 + fila * 1.2
        s.tarjeta(xx, yy, 3.4, 0.95, relleno=TEAL_SUAVE if prio == "Must" else GRIS_CLARO, borde=None)
        s.texto(xx + 0.2, yy + 0.1, 3.0, 0.3, [[(prio, {"negrita": True, "color": color})]], tam=13)
        s.texto(xx + 0.2, yy + 0.43, 3.05, 0.45, txt, tam=15)
    # Metas críticas
    s.texto(MARGEN, 6.3, 2.2, 0.5, [[("Metas", {"negrita": True})]], tam=16, color=GRIS,
            anclaje=MSO_ANCHOR.MIDDLE)
    for i, meta in enumerate(["Recall ≥ 75 %", "0 identificadores expuestos"]):
        xx = 2.6 + i * 3.4
        s.tarjeta(xx, 6.3, 3.15, 0.5, relleno=TEAL, borde=None, radio=0.5)
        s.texto(xx, 6.3, 3.15, 0.5, [[(meta, {"negrita": True, "color": TARJETA})]], tam=16,
                alinear=PP_ALIGN.CENTER, anclaje=MSO_ANCHOR.MIDDLE)
    s.numero_pagina()
    return s


def d04_alcance(prs, c):
    s = Lamina(prs, 4)
    s.titulo("Alcance y metodología")
    s.expositor("Francis")
    columnas = [("Incluye (MVP)", TEAL, TEAL_SUAVE, ["XGBoost + umbral F2", "App web Streamlit",
                                                     "Lotes CSV", "Auditoría de equidad"]),
                ("Fuera de alcance", GRIS, GRIS_CLARO, ["EHR 24/7", "Producción",
                                                        "Datos chilenos"])]
    for i, (cab, color, relleno, items) in enumerate(columnas):
        xx = MARGEN + i * 3.75
        s.tarjeta(xx, 1.5, 3.55, 3.4)
        s.tarjeta(xx, 1.5, 3.55, 0.6, relleno=relleno, borde=None, radio=0.12)
        s.texto(xx + 0.25, 1.5, 3.1, 0.6, [[(cab, {"negrita": True, "color": color})]], tam=17,
                anclaje=MSO_ANCHOR.MIDDLE)
        s.texto(xx + 0.25, 2.35, 3.1, 2.4, [vineta(t, tam=15) for t in items], espacio=10)
    s.tarjeta(MARGEN, 5.15, 7.3, 1.45, relleno=FONDO)
    s.texto(MARGEN + 0.25, 5.3, 6.9, 0.35, [[("Supuestos", {"negrita": True, "color": GRIS})]],
            tam=15)
    s.texto(MARGEN + 0.25, 5.75, 6.9, 0.75, "Datos UCI · 115 HH · $0",
            tam=15)
    # Metodología
    s.tarjeta(8.25, 1.5, 4.48, 5.1)
    for i, (nom, desc) in enumerate([("CRISP-DM", "datos y modelo"), ("PMBOK", "costo, plazo, riesgo")]):
        yy = 1.8 + i * 1.05
        s.tarjeta(8.5, yy, 3.98, 0.85, relleno=TEAL_SUAVE, borde=None)
        s.texto(8.7, yy + 0.08, 3.6, 0.35, [[(nom, {"negrita": True, "color": TEAL})]], tam=16)
        s.texto(8.7, yy + 0.44, 3.6, 0.35, desc, tam=14, color=GRIS)
    for i, (nom, desc) in enumerate([("Scrum", "sin cliente"), ("MLOps", "sin producción")]):
        yy = 4.05 + i * 1.05
        s.tarjeta(8.5, yy, 3.98, 0.85, relleno=GRIS_CLARO, borde=None)
        s.texto(8.7, yy, 3.6, 0.85, [[("✗ ", {"color": GRIS}), (nom, {"negrita": True, "color": GRIS}),
                                     (f"  {desc}", {"color": GRIS})]], tam=15, anclaje=MSO_ANCHOR.MIDDLE)
    s.numero_pagina()
    return s


def d05_finanzas(prs, c):
    s = Lamina(prs, 5)
    s.titulo("Evaluación financiera y costo-beneficio")
    s.expositor("Maicol")
    s.estadistica(MARGEN, 1.5, 3.9, "$3.306.250", "115 HH + 15 % de contingencia", color=AZUL, tam_valor=36)
    s.estadistica(MARGEN, 3.05, 3.9, "$0", "licencias, infraestructura y agentes", color=TEAL, tam_valor=36)
    s.estadistica(MARGEN, 4.6, 3.9, "5,2 %", "efectividad mínima de llamadas", color=AMBAR, tam_valor=36)
    # Gráfico nativo: costo año 1 de las 3 alternativas (millones CLP)
    s.tarjeta(4.85, 1.5, 7.88, 4.45)
    s.texto(5.15, 1.68, 7.3, 0.4, [[("Costo año 1 por alternativa (millones CLP)", {"negrita": True})]], tam=16)
    datos = CategoryChartData()
    datos.categories = ["A. MVP local (elegida)", "B. Cloud SaaS", "C. Triaje manual"]
    datos.add_series("Costo año 1", (3.31, 5.47, 0.0))
    marco = s.slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(5.1), Inches(2.15), Inches(7.4),
                                     Inches(3.0), datos)
    marco.name = "Grafico alternativas"
    g = marco.chart
    g.has_legend = False
    g.has_title = False
    g.font.name, g.font.size, g.font.color.rgb = FUENTE, Pt(13), GRIS
    plot = g.plots[0]
    plot.gap_width = 70
    plot.has_data_labels = True
    etq = plot.data_labels
    etq.position = XL_LABEL_POSITION.OUTSIDE_END
    etq.font.size, etq.font.bold, etq.font.color.rgb = Pt(14), True, TEXTO
    serie = plot.series[0]
    for i, (color, rotulo) in enumerate([(TEAL, "$3,31 M"), (GRIS, "≥ $5,47 M"), (BORDE, "$0")]):
        punto = serie.points[i]
        tf = punto.data_label.text_frame
        tf.text = rotulo
        f = tf.paragraphs[0].runs[0].font
        f.name, f.size, f.bold, f.color.rgb = FUENTE, Pt(14), True, TEXTO
        punto.data_label.position = XL_LABEL_POSITION.OUTSIDE_END
        punto.format.fill.solid()
        punto.format.fill.fore_color.rgb = color
    g.category_axis.reverse_order = True
    g.category_axis.format.line.color.rgb = BORDE
    g.category_axis.tick_labels.font.size = Pt(14)
    g.value_axis.visible = False
    g.value_axis.has_major_gridlines = False
    g.value_axis.maximum_scale = 6.6
    g.value_axis.minimum_scale = 0
    s.texto(5.15, 5.25, 7.3, 0.55, "B suma ≥ $2,16 M al año · C no prioriza a nadie", tam=14, color=GRIS)
    s.texto(MARGEN, 6.25, 12.1, 0.4, [[("Ejecutado: ", {"negrita": True}),
                                       ("$3.250.000 · holgura $56.250", {})]], tam=15, color=GRIS)
    s.numero_pagina()
    return s


def d06_riesgos(prs, c):
    s = Lamina(prs, 6)
    s.titulo("Clasificación y mitigación de riesgos", "Probabilidad × Impacto, 1-5 · Alto ≥ 15")
    s.expositor("Rafa")
    cuadrantes = [
        ("Técnico", [("20", "Desbalance de clases", "Mitigado", TEAL), ("15", "Nulos masivos", "Mitigado", TEAL)]),
        ("Legal", [("15", "Privacidad: Ley 19.628/21.719, HIPAA", "Implementado", TEAL)]),
        ("Financiero", [("10", "+15 HH en Limpieza", "Cerrado", TEAL), ("16", "Falsas alarmas", "Parcial", AMBAR)]),
        ("Ético", [("16", "Sesgo etario", "Abierto", CORAL)]),
    ]
    for i, (dim, riesgos) in enumerate(cuadrantes):
        col, fila = i % 2, i // 2
        xx, yy = MARGEN + col * 6.13, 1.65 + fila * 2.5
        s.tarjeta(xx, yy, 5.93, 2.3)
        s.texto(xx + 0.3, yy + 0.18, 5.3, 0.4, [[(dim, {"negrita": True, "color": AZUL})]], tam=17)
        for j, (pxi, nombre, estado, color) in enumerate(riesgos):
            ry = yy + 0.75 + j * 0.72
            s.circulo(xx + 0.3, ry, 0.55, color, pxi, tam=15, contar=True)
            s.texto(xx + 1.05, ry + 0.1, 3.4, 0.4, nombre, tam=15)
            s.texto(xx + 4.35, ry + 0.1, 1.35, 0.4, [[(estado, {"negrita": True, "color": color})]], tam=14,
                    alinear=PP_ALIGN.RIGHT)
    s.numero_pagina()
    return s


def d07_control(prs, c):
    s = Lamina(prs, 7)
    s.titulo("Ejecución, monitoreo y control", "Corte de la semana 12: plan vs. real por actividad")
    s.expositor("Miguel")
    s.imagen("02_control_horas_semana12.png", MARGEN + 0.12, 1.75, 7.98)
    x0, w = 9.05, 3.68
    s.estadistica(x0, 1.63, w, "+15 h", "Limpieza (T2): 40 → 55 h", color=AMBAR, tam_valor=40)
    s.tarjeta(x0, 3.18, w, 2.95)
    s.texto(x0 + 0.25, 3.35, w - 0.5, 2.7, [
        vineta("nulos y códigos especiales", negrita_inicio="Causa: ", tam=15),
        vineta("Francis apoya a Maicol", negrita_inicio="Acción: ", tam=15),
        vineta("contingencia de 17 h", negrita_inicio="Respaldo: ", tam=15),
        vineta("130 h · $3.250.000", negrita_inicio="Cierre: ", tam=15)], espacio=12)
    s.numero_pagina()
    return s


def d08_datos(prs, c):
    s = Lamina(prs, 8)
    s.titulo("Ingeniería de datos sin data leakage")
    s.expositor("Francis")
    pasos = [("1", "Excluir", f"{c['excluidos']} fallecidos u hospicio"),
             ("2", "Particionar", "60/20/20 por patient_nbr"),
             ("3", "Aislar", "Pipeline ajustado solo con train"),
             ("4", "Agrupar", "ICD-9 en 10 grupos clínicos")]
    w, gap = 2.65, 0.5
    for i, (n, cab, desc) in enumerate(pasos):
        xx = MARGEN + i * (w + gap)
        s.tarjeta(xx, 1.75, w, 2.6)
        s.circulo(xx + 0.25, 1.98, 0.6, TEAL, n, tam=18)
        s.texto(xx + 0.25, 2.75, w - 0.5, 0.4, [[(cab, {"negrita": True})]], tam=18)
        s.texto(xx + 0.25, 3.2, w - 0.5, 1.0, desc, tam=15, color=GRIS)
        if i < 3:
            s.flecha(xx + w + 0.1, 2.9, gap - 0.2, 0.3)
    # Partición
    s.texto(MARGEN, 4.7, 6.0, 0.4, [[("Partición agrupada por paciente", {"negrita": True, "color": GRIS})]],
            tam=15)
    for i, (nom, n) in enumerate([("Entrenamiento", c["train"]), ("Validación", c["val"]), ("Prueba", c["test"])]):
        xx = MARGEN + i * 2.65
        s.tarjeta(xx, 5.15, 2.45, 1.3)
        s.texto(xx + 0.2, 5.27, 2.1, 0.55, [[(n, {"negrita": True, "color": AZUL})]], tam=26)
        s.texto(xx + 0.2, 5.88, 2.1, 0.4, nom, tam=14, color=GRIS)
    s.tarjeta(8.75, 5.15, 3.98, 1.3, relleno=TEAL_SUAVE, borde=None)
    s.texto(9.0, 5.27, 3.5, 0.55, [[("assert = 0", {"negrita": True, "color": TEAL})]], tam=26)
    s.texto(9.0, 5.88, 3.5, 0.4, "pacientes compartidos", tam=14, color=GRIS)
    s.numero_pagina()
    return s


def d09_modelos(prs, c):
    s = Lamina(prs, 9)
    s.titulo("Optimización y control de overfitting", "XGBoost lidera F2 y ROC-AUC con una brecha controlada")
    s.expositor("Maicol")
    w = 5.8
    s.imagen("03_comparativa_modelos.png", MARGEN + 0.12, 1.75, w, nombre="Comparativa")
    s.imagen("05_control_overfitting.png", ANCHO - MARGEN - 0.12 - w, 1.75, w, nombre="Overfitting")
    stats = [(c["f2"], "F2 en prueba", TEAL), (c["roc_auc"], "ROC-AUC", TEAL), (c["umbral"], "umbral F2", AZUL),
             ("3,3 pts", "brecha train → test", AMBAR)]
    sw = (ANCHO - 2 * MARGEN - 3 * 0.3) / 4
    for i, (v, et, color) in enumerate(stats):
        s.estadistica(MARGEN + i * (sw + 0.3), 5.45, sw, v, et, color=color, tam_valor=30, alto=1.25)
    s.numero_pagina()
    return s


def d10_resultados(prs, c):
    s = Lamina(prs, 10)
    s.titulo("Resultados en prueba y trade-off clínico", "Conjunto de prueba usado una sola vez")
    s.expositor("Rafa")
    s.estadistica(MARGEN, 1.63, 3.7, c["recall"], f"recall · {c['tp']} detectadas", color=TEAL, tam_valor=44,
                  alto=1.5)
    s.texto(MARGEN + 2.35, 1.8, 1.2, 0.4, [[("✓ meta 75 %", {"negrita": True, "color": TEAL})]], tam=12,
            alinear=PP_ALIGN.RIGHT)
    s.estadistica(MARGEN, 3.33, 3.7, c["precision"], "precisión · 1 de 7 alertas", color=AMBAR, tam_valor=44,
                  alto=1.5)
    s.tarjeta(MARGEN, 5.03, 3.7, 1.15, relleno=FONDO)
    s.texto(MARGEN + 0.25, 5.15, 3.2, 0.95, [[("Llamada: ", {"negrita": True}), ("$10.000", {})],
                                             [("Reingreso: ", {"negrita": True}), ("4,4 días-cama", {})]],
            tam=15, espacio=4)
    s.imagen("04_matriz_confusion_test.png", 4.75, 1.75, 7.86)
    s.numero_pagina()
    return s


def d11_shap(prs, c):
    s = Lamina(prs, 11)
    s.titulo("Explicabilidad clínica (SHAP) y demo", "Cada predicción se explica variable por variable")
    s.expositor("Miguel")
    s.imagen("06_importancia_variables.png", MARGEN + 0.12, 1.75, 7.98)
    x0, w = 9.05, 3.68
    s.estadistica(x0, 1.63, w, "47,2 %", "hospitalizaciones previas + destino", color=TEAL, tam_valor=40)
    s.tarjeta(x0, 3.18, w, 2.95)
    s.texto(x0 + 0.25, 3.33, w - 0.5, 0.4, [[("App Streamlit · 2 roles", {"negrita": True, "color": AZUL})]],
            tam=15)
    roles = [("Jefe Clínico", "Altas del día · KPIs · asignación · auditoría"),
             ("Trabajador Post-Alta", "Sus pacientes · riesgo · informe PDF")]
    for i, (rol, tareas) in enumerate(roles):
        yy = 3.88 + i * 1.08
        s.circulo(x0 + 0.25, yy, 0.36, AZUL, str(i + 1), tam=12)
        s.texto(x0 + 0.75, yy + 0.04, w - 1.0, 0.3, [[(rol, {"negrita": True})]], tam=15)
        s.texto(x0 + 0.75, yy + 0.37, w - 0.95, 0.55, tareas, tam=13, color=GRIS)
    s.numero_pagina()
    return s


def d12_sesgos(prs, c):
    s = Lamina(prs, 12)
    s.titulo("Análisis de sesgos e impactos éticos", "Recall por grupo en prueba frente a la meta de 75 %")
    s.expositor("Francis")
    s.estadistica(MARGEN, 1.63, 3.7, "2,0 pts", "brecha por raza: pareja", color=TEAL, tam_valor=40, alto=1.5)
    s.estadistica(MARGEN, 3.33, 3.7, "26,0 pts", "brecha por edad: 30-59 años", color=CORAL, tam_valor=40,
                  alto=1.5)
    s.tarjeta(MARGEN, 5.03, 3.7, 1.15, relleno=AMBAR_SUAVE, borde=None)
    s.texto(MARGEN + 0.25, 5.15, 3.2, 0.95, [[("Sesgo de supervivencia: ", {"negrita": True, "color": AMBAR}),
                                             ("reingresos fuera de la red no se ven", {})]], tam=14)
    s.imagen("07_auditoria_equidad.png", 4.75, 1.75, 7.86)
    s.numero_pagina()
    return s


def d13_cierre(prs, c):
    s = Lamina(prs, 13)
    s.titulo("Conclusiones y Fase 2")
    s.expositor("Maicol")
    columnas = [
        ("Cumplimos", TEAL, TEAL_SUAVE, [f"Recall {c['recall']} ≥ 75 %", "$3,25 M, en plan",
                                          "Lotes sin identificadores"]),
        ("Aprendimos", AZUL, GRIS_CLARO, ["Contingencia para datos", "Comunicar precisión", "Sesgo etario pendiente"]),
        ("Fase 2", AMBAR, AMBAR_SUAVE, ["Roles Jefe y Post-Alta", "Firebase + PDF",
                                        "Pendiente: umbral por edad", "Pendiente: historial"]),
    ]
    w = (ANCHO - 2 * MARGEN - 2 * 0.3) / 3
    for i, (cab, color, relleno, items) in enumerate(columnas):
        xx = MARGEN + i * (w + 0.3)
        s.tarjeta(xx, 1.5, w, 4.2)
        s.tarjeta(xx, 1.5, w, 0.65, relleno=relleno, borde=None, radio=0.12)
        s.texto(xx + 0.3, 1.5, w - 0.6, 0.65, [[(cab, {"negrita": True, "color": color})]], tam=18,
                anclaje=MSO_ANCHOR.MIDDLE)
        for j, item in enumerate(items):
            yy = 2.45 + j * 0.78
            pendiente = item.startswith("Pendiente")
            s.circulo(xx + 0.3, yy + 0.04, 0.3, color if pendiente or i < 2 else TEAL,
                      "…" if pendiente else "✓", tam=11)
            s.texto(xx + 0.8, yy, w - 1.1, 0.45, item, tam=16)
    s.tarjeta(MARGEN, 6.0, ANCHO - 2 * MARGEN, 0.75, relleno=TEAL, borde=None, radio=0.3)
    s.texto(MARGEN, 6.0, ANCHO - 2 * MARGEN, 0.75, [[("Piloto controlado de 3 meses",
                                                     {"negrita": True, "color": TARJETA})]], tam=18,
            alinear=PP_ALIGN.CENTER, anclaje=MSO_ANCHOR.MIDDLE)
    s.numero_pagina()
    return s


DIAPOSITIVAS = [portada, d02_contexto, d03_requerimientos, d04_alcance, d05_finanzas, d06_riesgos, d07_control,
                d08_datos, d09_modelos, d10_resultados, d11_shap, d12_sesgos, d13_cierre]
ASIGNACION = {2: "Rafa", 3: "Miguel", 4: "Francis", 5: "Maicol", 6: "Rafa", 7: "Miguel", 8: "Francis",
              9: "Maicol", 10: "Rafa", 11: "Miguel", 12: "Francis", 13: "Maicol"}


def generar(ruta_salida: Path = RUTA_SALIDA) -> Path:
    cifras = cargar_cifras()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(ANCHO), Inches(ALTO)
    prs.core_properties.title = "Predicción de readmisión hospitalaria temprana · EFT SCY1102"
    prs.core_properties.author = "Rafa (Leandro), Miguel, Francis y Maicol"
    laminas = [f(prs, cifras) for f in DIAPOSITIVAS]
    guion = cargar_guion()
    for lam in laminas:
        lam.notas(guion.get(lam.numero, ""))

    # Verificaciones de la pauta
    assert len(prs.slides) == TOTAL, len(prs.slides)
    conteo = {n: list(ASIGNACION.values()).count(n) for n in EXPOSITORES}
    assert all(v == 3 for v in conteo.values()), conteo
    errores = []
    for lam in laminas:
        notas = lam.slide.notes_slide.notes_text_frame.text
        quien = ASIGNACION.get(lam.numero, "Equipo")
        print(f"  {lam.numero:>2}. {quien:<8} {lam.palabras:>2} palabras visibles · notas {len(notas.split())} palabras")
        if not notas.strip():
            errores.append(f"diapositiva {lam.numero} sin notas del orador")
        elif lam.numero in ASIGNACION and not notas.startswith(f"{quien},"):
            errores.append(f"diapositiva {lam.numero}: el guion no coincide con el expositor {quien}")
        if lam.palabras > MAX_PALABRAS:
            errores.append(f"diapositiva {lam.numero}: {lam.palabras} palabras visibles (máx. {MAX_PALABRAS})")
    if errores:
        raise SystemExit("No se guardó la presentación: " + "; ".join(errores))
    ruta_salida.parent.mkdir(parents=True, exist_ok=True)
    prs.save(ruta_salida)
    return ruta_salida


if __name__ == "__main__":
    salida = generar(Path(sys.argv[1]) if len(sys.argv) > 1 else RUTA_SALIDA)
    print(f"Presentación generada: {salida}")
