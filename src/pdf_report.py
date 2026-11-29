"""
Fase 2 · Informe clínico PDF independiente por paciente (fpdf2).

Pensado para la continuidad clínica o el traslado a otro hospital. Dos formatos con
formato editorial clínico estandarizado:

- "resumen": Resumen ejecutivo, **máximo 1 página**. Encabezado con fecha y código de caso,
  identificación del paciente, resultado del modelo ML, explicación de los 3 factores
  clínicos principales y las últimas notas del seguimiento post-alta.
- "completa": Ficha completa, **máximo 2 páginas**. Variables clínicas, demográficas y
  farmacológicas en una tabla de 2 pares columna-valor por fila, seguida de la bitácora.

Norma tipográfica (igual en ambos formatos):
- Fuente Arial con soporte UTF-8 (tildes, ñ, ü, ≥, —), cargada desde las fuentes del sistema.
  En Linux sin Arial se usa Liberation Sans, que tiene las mismas métricas (mismo largo de
  línea y mismo número de páginas). Si no hay ninguna, Helvetica (latin-1).
- Toda la tipografía en negro (#000000); el único acento institucional es la franja superior,
  y los códigos ICD-9 de la nota inicial van en negrita y naranjo suave.
- Título principal 16 pt negrita · títulos de sección 14 pt negrita · texto 11 pt justificado
  con interlineado de 5,8 mm · tablas 10 pt (9,5 pt en la bitácora).

El límite de páginas se garantiza construyendo el informe con niveles de compactación
crecientes (menos notas y textos más cortos) hasta que cabe; el informe indica cuántas
entradas de la bitácora se omitieron.

Uso:
    from src.pdf_report import generar_informe_pdf
    pdf_bytes = generar_informe_pdf(paciente, tipo="resumen", usuarios=repo.listar_usuarios())
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from fpdf import FPDF
from fpdf.fonts import FontFace

from src.clinica import RECOMENDACION, etiqueta, valor_legible
from src.data_prep import COLUMNAS_ENTRADA, RAIZ
from src.firebase_service import a_fecha, estado_plazo

TIPOS = {"resumen": "Resumen ejecutivo", "completa": "Ficha completa"}
MAX_PAGINAS = {"resumen": 1, "completa": 2}

# --- Norma editorial ---------------------------------------------------------
NEGRO = (0, 0, 0)
ACENTO = (0x1F, 0x81, 0xA8)          # azul institucional: solo franja superior
LINEA = (0x9C, 0xA3, 0xAF)           # gris neutro para divisiones de tabla
FONDO_ETIQUETA = (0xF2, 0xF2, 0xF2)  # fondo neutro de las celdas de etiqueta
NARANJO_SUAVE = (0xA8, 0x5C, 0x24)   # solo para los códigos ICD-9 de la nota inicial

# Nota inicial: qué significa el número que acompaña al diagnóstico principal.
CODIGOS_EJEMPLO = [("410", "infarto agudo al miocardio"), ("401", "hipertensión esencial"),
                   ("428", "insuficiencia cardiaca"), ("250.xx", "diabetes")]

TAM_TITULO, TAM_SECCION, TAM_TEXTO = 16, 14, 11
TAM_TABLA, TAM_BITACORA, TAM_META = 10, 9.5, 8.5
ALTO_LINEA = 5.8      # interlineado del texto de 11 pt (mm)
ALTO_LINEA_TABLA = 5.0
MARGEN = 15

# Caracteres que Arial no trae (o que conviene normalizar en cualquier fuente).
_REEMPLAZOS = {"→": "->", "▲": "", "●": "", "✓": "", "\u00a0": " ", "\u202f": " "}
# Además, para la fuente de respaldo latin-1 (Helvetica).
_REEMPLAZOS_LATIN1 = {"≥": ">=", "≤": "<=", "–": "-", "—": "-", "“": '"', "”": '"', "‘": "'",
                      "’": "'", "…": "...", "•": "-", "«": '"', "»": '"'}


# --- Fuente Arial ------------------------------------------------------------
def _candidatos_fuente() -> list[tuple[str, Path, dict[str, tuple[str, ...]]]]:
    """(origen, carpeta, {estilo: nombres de archivo posibles}) en orden de preferencia."""
    arial_win = {"": ("arial.ttf", "Arial.ttf"), "B": ("arialbd.ttf", "Arial Bold.ttf", "Arial_Bold.ttf"),
                 "I": ("ariali.ttf", "Arial Italic.ttf", "Arial_Italic.ttf"),
                 "BI": ("arialbi.ttf", "Arial Bold Italic.ttf", "Arial_Bold_Italic.ttf")}
    liberation = {"": ("LiberationSans-Regular.ttf",), "B": ("LiberationSans-Bold.ttf",),
                  "I": ("LiberationSans-Italic.ttf",), "BI": ("LiberationSans-BoldItalic.ttf",)}
    carpetas_arial = [
        RAIZ / "assets" / "fonts",                                   # copia propia del proyecto (opcional)
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",     # Windows
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts",  # Windows (usuario)
        Path("/Library/Fonts"), Path("/System/Library/Fonts/Supplemental"),            # macOS
        Path("/usr/share/fonts/truetype/msttcorefonts"), Path("/usr/share/fonts/msttcore"),  # Linux
        Path.home() / ".fonts", Path.home() / ".local" / "share" / "fonts",
    ]
    carpetas_liberation = [Path("/usr/share/fonts/truetype/liberation"),
                           Path("/usr/share/fonts/truetype/liberation2"),
                           Path("/usr/share/fonts/liberation-sans"), Path("/usr/share/fonts/liberation")]
    return ([("Arial", c, arial_win) for c in carpetas_arial]
            + [("Liberation Sans (métricas de Arial)", c, liberation) for c in carpetas_liberation])


@lru_cache(maxsize=1)
def _rutas_fuente() -> tuple[str, dict[str, Path]] | None:
    """Archivos TTF a usar como familia «Arial», o None si no hay ninguno (se usará Helvetica)."""
    for origen, carpeta, estilos in _candidatos_fuente():
        try:
            if not carpeta.is_dir():
                continue
        except OSError:
            continue
        rutas = {}
        for estilo, nombres in estilos.items():
            ruta = next((carpeta / n for n in nombres if (carpeta / n).is_file()), None)
            if ruta:
                rutas[estilo] = ruta
        if "" in rutas and "B" in rutas:
            rutas.setdefault("I", rutas[""])
            rutas.setdefault("BI", rutas["B"])
            return origen, rutas
    return None


def fuente_informe() -> dict:
    """Qué fuente usa el informe: {'familia', 'origen', 'unicode', 'archivos'}."""
    encontrada = _rutas_fuente()
    if encontrada is None:
        return {"familia": "Helvetica", "origen": "Helvetica (respaldo latin-1)", "unicode": False, "archivos": {}}
    origen, rutas = encontrada
    return {"familia": "Arial", "origen": origen, "unicode": True,
            "archivos": {k: str(v) for k, v in rutas.items()}}


# --- Utilidades de texto -----------------------------------------------------
def _fecha(valor, con_hora: bool = True) -> str:
    dt = a_fecha(valor)
    if dt is None:
        return "-"
    return dt.strftime("%d-%m-%Y %H:%M" if con_hora else "%d-%m-%Y")


def _pct(x) -> str:
    return "-" if x is None else f"{x * 100:.1f} %".replace(".", ",")


def _recortar(texto, largo: int | None) -> str:
    s = " ".join(str(texto or "").split())
    if largo is None or len(s) <= largo:
        return s
    corte = s[:largo].rsplit(" ", 1)[0].rstrip(" ,;:.")
    return corte + "…"


# --- Documento ---------------------------------------------------------------
class _Informe(FPDF):
    def __init__(self, subtitulo: str, codigo: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.subtitulo, self.codigo = subtitulo, codigo
        self.fuente = fuente_informe()
        if self.fuente["unicode"]:
            for estilo, ruta in self.fuente["archivos"].items():
                self.add_font("Arial", estilo, ruta)
        self.familia = self.fuente["familia"]
        self.set_margins(MARGEN, MARGEN + 6, MARGEN)
        self.set_auto_page_break(auto=True, margin=MARGEN + 6)
        self.alias_nb_pages()
        self.set_title(self.t("Informe clínico de seguimiento post-alta"))
        self.set_author(self.t("Sistema de seguimiento post-alta · Fase 2"))
        self.set_creator(self.t("Sistema de seguimiento post-alta · Fase 2"))
        self.set_text_color(*NEGRO)

    # Texto seguro para la fuente activa.
    def t(self, texto) -> str:
        s = "" if texto is None else str(texto)
        for a, b in _REEMPLAZOS.items():
            s = s.replace(a, b)
        if not self.fuente["unicode"]:
            for a, b in _REEMPLAZOS_LATIN1.items():
                s = s.replace(a, b)
            s = s.encode("latin-1", "replace").decode("latin-1")
        return s

    def fuente_(self, estilo: str = "", tam: float = TAM_TEXTO) -> None:
        self.set_font(self.familia, estilo, tam)
        self.set_text_color(*NEGRO)

    def header(self):
        self.set_fill_color(*ACENTO)
        self.rect(0, 0, self.w, 2.2, "F")
        self.set_xy(self.l_margin, 8)
        self.fuente_("", TAM_META)
        ancho = self.w - self.l_margin - self.r_margin
        self.cell(ancho * 0.6, 4, self.t("Seguimiento post-alta · Readmisión en diabetes"))
        self.cell(ancho * 0.4, 4, self.t(f"Caso {self.codigo}"), align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*NEGRO)
        self.set_line_width(0.3)
        self.line(self.l_margin, 13.5, self.w - self.r_margin, 13.5)
        self.set_line_width(0.2)
        self.set_y(MARGEN + 6)

    def footer(self):
        self.set_y(-MARGEN - 1)
        self.set_draw_color(*LINEA)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_y(-MARGEN + 0.5)
        self.fuente_("", TAM_META - 1)
        self.multi_cell(145, 3.4, self.t(
            "Documento de apoyo a la decisión clínica; no reemplaza el juicio médico. Contiene datos "
            "personales de salud (Ley 19.628 y Ley 20.584): manejar con confidencialidad."))
        self.set_xy(self.w - self.r_margin - 30, -MARGEN + 0.5)
        self.cell(30, 3.4, f"Página {self.page_no()} de {{nb}}", align="R")

    # --- bloques ---
    def titulo(self, texto: str, linea_meta: str) -> None:
        self.fuente_("B", TAM_TITULO)
        self.multi_cell(0, 7.5, self.t(texto), align="L", new_x="LMARGIN", new_y="NEXT")
        self.fuente_("", TAM_TEXTO)
        self.multi_cell(0, ALTO_LINEA, self.t(linea_meta), align="L", new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def nota_codigos(self) -> None:
        """Explica qué es el código del diagnóstico principal, con los códigos en negrita y naranjo suave."""
        tam, alto = TAM_TABLA, 5.0
        self.fuente_("B", tam)
        self.write(alto, self.t("Código de diagnóstico: "))
        self.fuente_("", tam)
        self.write(alto, self.t("el número que acompaña al diagnóstico principal es "
                                "su código ICD-9-CM (clasificación internacional de enfermedades), y el texto "
                                "que lo sigue es el grupo clínico que usa el modelo. Ejemplos: "))
        for i, (codigo, significado) in enumerate(CODIGOS_EJEMPLO):
            self.set_font(self.familia, "B", tam)
            self.set_text_color(*NARANJO_SUAVE)
            self.write(alto, self.t(codigo))
            self.fuente_("", tam)
            fin = "." if i == len(CODIGOS_EJEMPLO) - 1 else " · "
            self.write(alto, self.t(f" = {significado}{fin}"))
        self.ln(alto)
        self.ln(0.5)

    def seccion(self, texto: str) -> None:
        if self.get_y() > self.h - self.b_margin - 22:  # no dejar un título huérfano al pie
            self.add_page()
        self.ln(2.2)
        self.fuente_("B", TAM_SECCION)
        self.cell(0, 7, self.t(texto), new_x="LMARGIN", new_y="NEXT")
        self.ln(0.8)

    def parrafo(self, texto: str, estilo: str = "") -> None:
        self.fuente_(estilo, TAM_TEXTO)
        self.multi_cell(0, ALTO_LINEA, self.t(texto), align="J", new_x="LMARGIN", new_y="NEXT")

    def parrafo_rotulado(self, rotulo: str, texto: str) -> None:
        """Párrafo justificado que empieza con un rótulo en negrita."""
        self.fuente_("", TAM_TEXTO)
        for marca, simple in (("**", "*"), ("__", "_"), ("--", "–"), ("~~", "~")):  # sin markdown accidental
            texto = str(texto).replace(marca, simple)
        self.multi_cell(0, ALTO_LINEA, self.t(f"**{rotulo}** {texto}"), align="J",
                        markdown=True, new_x="LMARGIN", new_y="NEXT")

    def tabla_pares(self, pares: list[tuple[str, str]], tam: float = TAM_TABLA) -> None:
        """Tabla de 4 columnas: 2 pares etiqueta-valor por fila."""
        if len(pares) % 2:
            pares = pares + [("", "")]
        ancho = self.w - self.l_margin - self.r_margin
        self.fuente_("", tam)
        self.set_draw_color(*LINEA)
        etiqueta_ = FontFace(emphasis="BOLD", color=NEGRO, fill_color=FONDO_ETIQUETA, size_pt=tam)
        with self.table(col_widths=(0.22, 0.28, 0.22, 0.28), width=ancho, first_row_as_headings=False,
                        line_height=ALTO_LINEA_TABLA, borders_layout="HORIZONTAL_LINES", text_align="LEFT",
                        padding=(1.0, 1.6), v_align="TOP") as t:
            for i in range(0, len(pares), 2):
                fila = t.row()
                for lbl, val in pares[i:i + 2]:
                    fila.cell(self.t(lbl), style=etiqueta_)
                    fila.cell(self.t(val))

    def tabla(self, encabezados: list[str], filas: list[list[str]], anchos: tuple, vacio: str,
              tam: float = TAM_BITACORA) -> None:
        if not filas:
            self.parrafo(vacio, "I")
            return
        self.fuente_("", tam)
        self.set_draw_color(*LINEA)
        enc = FontFace(emphasis="BOLD", color=NEGRO, fill_color=FONDO_ETIQUETA, size_pt=tam)
        with self.table(col_widths=anchos, width=self.w - self.l_margin - self.r_margin, headings_style=enc,
                        line_height=ALTO_LINEA_TABLA - 0.4, borders_layout="HORIZONTAL_LINES",
                        text_align="LEFT", padding=(0.8, 1.4), first_row_as_headings=True,
                        repeat_headings=1) as tb:
            fila = tb.row()
            for e in encabezados:
                fila.cell(self.t(e))
            for datos in filas:
                fila = tb.row()
                for d in datos:
                    fila.cell(self.t(d))


# --- Contenido compartido ----------------------------------------------------
def _identificacion(p: dict) -> list[tuple[str, str]]:
    clin = p.get("clinico") or {}
    return [
        ("Nombre", p.get("nombre") or "Paciente sin registrar"),
        ("RUT", p.get("rut") or "-"),
        ("Teléfono", p.get("telefono") or "-"),
        ("Fecha de alta", _fecha(p.get("fecha_alta"), con_hora=False)),
        ("Servicio de alta", p.get("servicio_alta") or "-"),
        ("Edad / sexo", f"{valor_legible('age', clin.get('age'))} · {valor_legible('gender', clin.get('gender'))}"),
        ("Diagnóstico principal", valor_legible("diag_1", clin.get("diag_1"))),
        ("Destino al alta", valor_legible("discharge_disposition_id", clin.get("discharge_disposition_id"))),
    ]


def _texto_resultado(ml: dict | None) -> tuple[str, str] | None:
    """(frase principal, recomendación) del resultado ML, o None si no hay evaluación."""
    if not ml:
        return None
    nivel = ml.get("riesgo") or "-"
    alerta = "supera" if ml.get("alerta") else "no supera"
    frase = (f"El modelo XGBoost estima una probabilidad de readmisión en menos de 30 días de "
             f"{_pct(ml.get('probabilidad'))} (score del modelo), que {alerta} el umbral de alerta de "
             f"{_pct(ml.get('umbral'))}. Nivel de riesgo asignado: {nivel.upper()}. "
             f"Evaluación realizada el {_fecha(ml.get('fecha_evaluacion'))}.")
    if ml.get("observacion"):
        frase += f" Observación: {ml['observacion']}"
    return frase, RECOMENDACION.get(nivel, "")


def _frase_factor(i: int, f: dict) -> str:
    sube = f["contribucion"] > 0
    efecto = "aumenta" if sube else "reduce"
    aporte = f"{'+' if sube else '−'}{abs(f['contribucion']):.3f}".replace(".", ",")
    return (f"{i}. {etiqueta(f['variable'])}: {valor_legible(f['variable'], f['valor'])}. "
            f"Este valor {efecto} el riesgo estimado del paciente (contribución SHAP {aporte}).")


def _pares_seguimiento(p: dict, nombres: dict) -> list[tuple[str, str]]:
    seg = p["seguimiento"]
    return [
        ("Estado", seg["estado"]),
        ("Responsable", nombres.get(seg["asignado_a"], "Sin asignar") if seg["asignado_a"] else "Sin asignar"),
        ("Plazo de primer contacto", f"{_fecha(seg['plazo_contacto'])} · {estado_plazo(p)}"),
        ("Contacto realizado", _fecha(seg["fecha_contacto"]) if seg["llamada_realizada"] else "No"),
        ("Retiro de fármacos", seg["retiro_farmacos"]),
        ("Reingreso hospitalario", seg["readmitido"]),
    ]


def _bitacora_ordenada(p: dict) -> list[dict]:
    return sorted(p.get("bitacora") or [], key=lambda b: b["fecha"])


# --- Formato 1: Resumen ejecutivo (1 página) ---------------------------------
# Niveles de compactación: (notas mostradas, largo de observaciones, largo de cada nota)
_NIVELES_RESUMEN = [(4, 420, 260), (3, 280, 180), (2, 180, 130), (1, 110, 90), (1, 0, 60)]


def _construir_resumen(pdf: _Informe, p: dict, nombres: dict, nivel: tuple) -> None:
    n_notas, largo_obs, largo_nota = nivel
    ml = p.get("ml")

    pdf.seccion("1. Identificación del paciente")
    pdf.tabla_pares(_identificacion(p))

    pdf.seccion("2. Resultado del modelo predictivo")
    resultado = _texto_resultado(ml)
    if resultado is None:
        pdf.parrafo("El paciente aún no tiene una evaluación del modelo registrada.", "I")
    else:
        pdf.parrafo(resultado[0])
        pdf.parrafo_rotulado("Recomendación:", resultado[1])

    pdf.seccion("3. Factores clínicos principales")
    factores = ((ml or {}).get("top_factores") or [])[:3]
    if not factores:
        pdf.parrafo("Sin factores calculados.", "I")
    else:
        pdf.parrafo("Variables que más pesaron en esta predicción, según los valores de Shapley de XGBoost "
                    "(magnitud del aporte de cada variable al riesgo estimado):")
        for i, f in enumerate(factores, start=1):
            pdf.parrafo(_frase_factor(i, f))

    pdf.seccion("4. Seguimiento post-alta")
    seg = p.get("seguimiento")
    if not seg:
        pdf.parrafo("Paciente sin seguimiento registrado (evaluación fuera del sistema).", "I")
        return
    estado = dict(_pares_seguimiento(p, nombres))
    pdf.parrafo(
        f"Estado: {estado['Estado']}. Responsable: {estado['Responsable']}. Plazo de primer contacto: "
        f"{estado['Plazo de primer contacto']}. Contacto realizado: {estado['Contacto realizado']}. "
        f"Retiro de fármacos: {estado['Retiro de fármacos']}. Reingreso: {estado['Reingreso hospitalario']}.")
    if seg.get("observaciones") and largo_obs:
        pdf.parrafo_rotulado("Observaciones:", _recortar(seg["observaciones"], largo_obs))
    bitacora = _bitacora_ordenada(p)
    if bitacora:
        ultimas = bitacora[-n_notas:][::-1]  # la más reciente primero
        pdf.ln(0.8)
        pdf.fuente_("B", TAM_TEXTO)
        omitidas = len(bitacora) - len(ultimas)
        pdf.cell(0, ALTO_LINEA, pdf.t("Últimas notas de seguimiento"
                                       + (f" ({len(ultimas)} de {len(bitacora)})" if omitidas else "")),
                 new_x="LMARGIN", new_y="NEXT")
        for b in ultimas:
            pdf.parrafo(f"{_fecha(b['fecha'])} · {b['autor']} · {b['accion']}: {_recortar(b['detalle'], largo_nota)}")


# --- Formato 2: Ficha completa (2 páginas) -----------------------------------
# Niveles: (máx. entradas de bitácora, largo del detalle, máx. fármacos, largo de observaciones)
_NIVELES_FICHA = [(None, None, None, None), (14, 160, 12, 400), (10, 120, 10, 260),
                  (6, 90, 8, 160), (3, 70, 6, 90), (1, 50, 4, 0)]


def _construir_ficha(pdf: _Informe, p: dict, nombres: dict, nivel: tuple) -> None:
    max_bit, largo_det, max_farm, largo_obs = nivel
    ml = p.get("ml")
    clin = p.get("clinico") or {}

    pdf.seccion("1. Identificación del paciente")
    pdf.tabla_pares(_identificacion(p))

    pdf.seccion("2. Resultado del modelo predictivo")
    resultado = _texto_resultado(ml)
    if resultado is None:
        pdf.parrafo("El paciente aún no tiene una evaluación del modelo registrada.", "I")
    else:
        pdf.parrafo(resultado[0])
        pdf.parrafo_rotulado("Recomendación:", resultado[1])
        factores = (ml.get("top_factores") or [])[:5]
        if factores:
            pdf.ln(1)
            pdf.tabla(["Factor (SHAP)", "Valor del paciente", "Efecto", "Contribución"],
                      [[etiqueta(f["variable"]), valor_legible(f["variable"], f["valor"]),
                        "Aumenta el riesgo" if f["contribucion"] > 0 else "Reduce el riesgo",
                        f"{f['contribucion']:+.3f}".replace("-", "−").replace(".", ",")] for f in factores],
                      (0.36, 0.30, 0.20, 0.14), "", tam=TAM_TABLA)

    pdf.seccion("3. Variables clínicas, demográficas y farmacológicas")
    ant = p.get("antecedentes") or {}
    farmacos = p.get("farmacos") or []
    visibles = farmacos if max_farm is None else farmacos[:max_farm]
    pares = [(etiqueta(c), valor_legible(c, clin.get(c))) for c in COLUMNAS_ENTRADA]
    pares += [("Comorbilidades", ", ".join(ant.get("comorbilidades") or []) or "Sin registro"),
              ("Alergias", ant.get("alergias") or "Sin registro")]
    pares += [(f"Fármaco {i}: {f['farmaco']}", f["indicacion"]) for i, f in enumerate(visibles, start=1)]
    if not farmacos:
        pares.append(("Fármacos al alta", "Sin fármacos registrados"))
    elif len(visibles) < len(farmacos):
        pares.append(("Otros fármacos", f"{len(farmacos) - len(visibles)} más en la ficha electrónica"))
    pdf.tabla_pares(pares)

    seg = p.get("seguimiento")
    if not seg:
        return
    pdf.seccion("4. Seguimiento y bitácora post-alta")
    pdf.tabla_pares(_pares_seguimiento(p, nombres))
    if seg.get("observaciones") and largo_obs != 0:
        pdf.ln(1)
        pdf.parrafo_rotulado("Observaciones:", _recortar(seg["observaciones"], largo_obs))
    bitacora = _bitacora_ordenada(p)
    visibles_b = bitacora if max_bit is None else bitacora[-max_bit:]
    pdf.ln(1.2)
    if len(visibles_b) < len(bitacora):
        pdf.parrafo(f"Se muestran las {len(visibles_b)} entradas más recientes de {len(bitacora)}; el registro "
                    f"completo está en el sistema.", "I")
    pdf.tabla(["Fecha", "Responsable", "Acción", "Detalle"],
              [[_fecha(b["fecha"]), b["autor"], b["accion"], _recortar(b["detalle"], largo_det)]
               for b in visibles_b],
              (0.17, 0.20, 0.14, 0.49), "Sin registros en la bitácora.")


# --- API pública -------------------------------------------------------------
def _construir(p: dict, tipo: str, nombres: dict, generado_por: str, nivel: tuple) -> _Informe:
    emision = datetime.now().strftime("%d-%m-%Y %H:%M")
    codigo = p.get("id") or "sin registrar"
    pdf = _Informe(TIPOS[tipo], codigo)
    pdf.add_page()
    pdf.titulo(f"Informe clínico de seguimiento post-alta · {TIPOS[tipo]}",
               f"Código de caso: {codigo} · Fecha de emisión: {emision}"
               + (f" · Emitido por: {generado_por}" if generado_por else ""))
    pdf.nota_codigos()
    (_construir_resumen if tipo == "resumen" else _construir_ficha)(pdf, p, nombres, nivel)
    return pdf


def generar_informe_pdf(paciente: dict, tipo: str = "resumen", usuarios: list[dict] | None = None,
                        generado_por: str = "") -> bytes:
    """PDF del paciente. `tipo`: 'resumen' (1 página como máximo) o 'completa' (2 páginas como máximo)."""
    if tipo not in TIPOS:
        raise ValueError(f"tipo debe ser uno de {list(TIPOS)}")
    nombres = {u["id"]: u["nombre"] for u in (usuarios or [])}
    niveles = _NIVELES_RESUMEN if tipo == "resumen" else _NIVELES_FICHA
    pdf = None
    for nivel in niveles:
        pdf = _construir(paciente, tipo, nombres, generado_por, nivel)
        if pdf.pages_count <= MAX_PAGINAS[tipo]:
            break
    return bytes(pdf.output())


def nombre_archivo(paciente: dict, tipo: str) -> str:
    base = (paciente.get("id") or "evaluacion").replace(" ", "_")
    return f"informe_{'resumen' if tipo == 'resumen' else 'ficha_completa'}_{base}.pdf"
