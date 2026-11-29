"""
Fase 2 · Informe clínico PDF independiente por paciente (fpdf2).

Pensado para la continuidad clínica o el traslado a otro hospital. Dos formatos:

- "resumen": Resumen ejecutivo. Datos del paciente, probabilidad y nivel de riesgo ML,
  factores que más influyen y bitácora post-alta.
- "completa": Ficha completa. Lo anterior más todos los campos clínicos, antecedentes y
  el tratamiento farmacológico registrados en la base de datos.

Uso:
    from src.pdf_report import generar_informe_pdf
    pdf_bytes = generar_informe_pdf(paciente, tipo="resumen", usuarios=repo.listar_usuarios())
"""
from __future__ import annotations

from datetime import datetime

from fpdf import FPDF
from fpdf.fonts import FontFace

from src.clinica import RECOMENDACION, etiqueta, valor_legible
from src.data_prep import COLUMNAS_ENTRADA
from src.firebase_service import a_fecha, estado_plazo

TIPOS = {"resumen": "Resumen ejecutivo", "completa": "Ficha completa"}

# Paleta institucional (misma que la app).
PRIMARIO = (0x1F, 0x81, 0xA8)
PRIMARIO_TEXTO = (0x1A, 0x6E, 0x90)
SUPERFICIE_2 = (0xE6, 0xEB, 0xEA)
BORDE = (0xCB, 0xD5, 0xE1)
TEXTO = (0x0F, 0x17, 0x2A)
TEXTO_2 = (0x47, 0x55, 0x69)
AMBAR = (0xB4, 0x53, 0x09)
RIESGO = {  # nivel -> (color, fondo)
    "Alto": ((0xDC, 0x26, 0x26), (0xFE, 0xF2, 0xF2)),
    "Medio": ((0xB4, 0x53, 0x09), (0xFF, 0xFB, 0xEB)),
    "Bajo": ((0x15, 0x80, 0x3D), (0xF0, 0xFD, 0xF4)),
}
_REEMPLAZOS = {"≥": ">=", "≤": "<=", "–": "-", "—": "-", "“": '"', "”": '"', "‘": "'", "’": "'",
               "…": "...", "•": "-", "→": "->", " ": " ", " ": " "}


def _t(texto) -> str:
    """Texto compatible con la fuente base del PDF (latin-1): tildes y ñ sí; símbolos raros, no."""
    s = "" if texto is None else str(texto)
    for a, b in _REEMPLAZOS.items():
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def _fecha(valor, con_hora: bool = True) -> str:
    dt = a_fecha(valor)
    if dt is None:
        return "-"
    return dt.strftime("%d-%m-%Y %H:%M" if con_hora else "%d-%m-%Y")


def _pct(x) -> str:
    return "-" if x is None else f"{x * 100:.1f} %".replace(".", ",")


class _Informe(FPDF):
    def __init__(self, titulo: str, subtitulo: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.titulo, self.subtitulo = titulo, subtitulo
        self.set_margins(16, 16, 16)
        self.set_auto_page_break(auto=True, margin=22)
        self.alias_nb_pages()
        self.set_title(_t(titulo))
        self.set_creator("Sistema de seguimiento post-alta · Fase 2")

    def header(self):
        self.set_fill_color(*PRIMARIO)
        self.rect(0, 0, self.w, 3, "F")
        self.set_y(9)
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(*PRIMARIO_TEXTO)
        self.cell(0, 5, _t("Seguimiento post-alta · Readmisión en diabetes"), new_x="LMARGIN", new_y="NEXT")
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*TEXTO_2)
        self.cell(0, 4, _t(self.subtitulo), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*BORDE)
        self.line(self.l_margin, self.get_y() + 2, self.w - self.r_margin, self.get_y() + 2)
        self.set_y(self.get_y() + 6)

    def footer(self):
        self.set_y(-16)
        self.set_draw_color(*BORDE)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.set_y(-14)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(*TEXTO_2)
        self.multi_cell(150, 3.4, _t(
            "Documento de apoyo a la decisión clínica; no reemplaza el juicio médico. Contiene datos "
            "personales de salud (Ley 19.628 y Ley 20.584): manejar con confidencialidad."))
        self.set_xy(-36, -14)
        self.cell(20, 3.4, f"Página {self.page_no()} de {{nb}}", align="R")

    # --- bloques ---
    def seccion(self, texto: str):
        if self.get_y() > self.h - 50:
            self.add_page()
        self.ln(3)
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(*TEXTO)
        self.cell(0, 7, _t(texto), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def pares(self, filas: list[tuple[str, str]], columnas: int = 2):
        """Grilla etiqueta/valor en `columnas` columnas."""
        ancho = (self.w - self.l_margin - self.r_margin) / columnas
        for i in range(0, len(filas), columnas):
            y0 = self.get_y()
            alto = 0
            for j, (lbl, val) in enumerate(filas[i:i + columnas]):
                x = self.l_margin + j * ancho
                self.set_xy(x, y0)
                self.set_font("Helvetica", "", 7.5)
                self.set_text_color(*TEXTO_2)
                self.cell(ancho - 4, 4, _t(lbl), new_x="LEFT", new_y="NEXT")
                self.set_font("Helvetica", "", 9.5)
                self.set_text_color(*TEXTO)
                self.multi_cell(ancho - 4, 4.6, _t(val), align="L", new_x="LEFT", new_y="NEXT")
                alto = max(alto, self.get_y() - y0)
            self.set_xy(self.l_margin, y0 + alto + 2)

    def tabla(self, encabezados: list[str], filas: list[list[str]], anchos: tuple, vacio: str):
        if not filas:
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(*TEXTO_2)
            self.cell(0, 6, _t(vacio), new_x="LMARGIN", new_y="NEXT")
            return
        self.set_font("Helvetica", "", 8.5)
        self.set_text_color(*TEXTO)
        self.set_draw_color(*BORDE)
        self.set_fill_color(255, 255, 255)  # sin relleno heredado de otros bloques
        estilo_enc = FontFace(emphasis="BOLD", color=TEXTO, fill_color=SUPERFICIE_2, size_pt=8)
        with self.table(col_widths=anchos, headings_style=estilo_enc, line_height=4.6,
                        borders_layout="HORIZONTAL_LINES", text_align="LEFT", padding=1.6,
                        first_row_as_headings=True) as t:
            fila = t.row()
            for e in encabezados:
                fila.cell(_t(e))
            for datos in filas:
                fila = t.row()
                for d in datos:
                    fila.cell(_t(d))

    def simbolo(self, nivel: str, x: float, y: float, s: float = 6):
        """Símbolo dibujado del nivel de riesgo (no depende de la fuente): ▲ alto, ● medio, ✓ bajo."""
        color = RIESGO[nivel][0]
        self.set_fill_color(*color)
        self.set_draw_color(*color)
        if nivel == "Alto":
            self.polygon([(x + s / 2, y), (x + s, y + s), (x, y + s)], style="F")
            self.set_draw_color(255, 255, 255)
            self.set_line_width(0.5)
            self.line(x + s / 2, y + s * 0.35, x + s / 2, y + s * 0.68)
            self.line(x + s / 2, y + s * 0.8, x + s / 2, y + s * 0.84)
        elif nivel == "Medio":
            self.ellipse(x, y, s, s, style="F")
        else:
            self.set_line_width(0.9)
            self.line(x + s * 0.1, y + s * 0.55, x + s * 0.4, y + s * 0.85)
            self.line(x + s * 0.4, y + s * 0.85, x + s * 0.95, y + s * 0.15)
        self.set_line_width(0.2)


def _bloque_riesgo(pdf: _Informe, ml: dict | None) -> None:
    pdf.seccion("Riesgo de readmisión en menos de 30 días (modelo ML)")
    if not ml:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(*TEXTO_2)
        pdf.multi_cell(0, 5, _t("El paciente aún no tiene una evaluación del modelo registrada."))
        return
    nivel = ml["riesgo"]
    color, fondo = RIESGO[nivel]
    x, y = pdf.l_margin, pdf.get_y()
    ancho = pdf.w - pdf.l_margin - pdf.r_margin
    alto = 30
    pdf.set_fill_color(*fondo)
    pdf.set_draw_color(*color)
    pdf.set_line_width(0.4)
    pdf.rect(x, y, ancho, alto, style="DF", round_corners=True, corner_radius=2.5)
    pdf.set_line_width(0.2)
    pdf.simbolo(nivel, x + 6, y + 6.5, 6.5)
    pdf.set_xy(x + 15, y + 5)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*color)
    pdf.cell(70, 9, _t(f"Riesgo {nivel.upper()}"))
    pdf.set_xy(x + 15, y + 14)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(*TEXTO)
    pdf.multi_cell(95, 4.4, _t(RECOMENDACION[nivel]))
    # Cifras a la derecha
    pdf.set_xy(x + ancho - 62, y + 5)
    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(*TEXTO_2)
    pdf.cell(58, 4, _t("Probabilidad de readmisión"), align="R", new_x="LEFT", new_y="NEXT")
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(*TEXTO)
    pdf.cell(58, 9, _t(_pct(ml["probabilidad"])), align="R", new_x="LEFT", new_y="NEXT")
    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(*TEXTO_2)
    pdf.cell(58, 4, _t(f"Umbral de alerta {_pct(ml['umbral'])}"), align="R", new_x="LEFT", new_y="NEXT")
    pdf.cell(58, 4, _t(f"Evaluado el {_fecha(ml.get('fecha_evaluacion'))}"), align="R")
    pdf.set_xy(pdf.l_margin, y + alto + 2)
    if ml.get("observacion"):
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_text_color(*AMBAR)
        pdf.multi_cell(0, 5, _t(ml["observacion"]))


def _bloque_factores(pdf: _Informe, ml: dict | None) -> None:
    factores = (ml or {}).get("top_factores") or []
    pdf.seccion("Factores que más influyen en esta predicción")
    if not factores:
        pdf.tabla([], [], (1,), "Sin factores calculados.")
        return
    pdf.set_font("Helvetica", "", 7.5)
    pdf.set_text_color(*TEXTO_2)
    pdf.multi_cell(0, 4, _t("Contribución de cada variable (valores de Shapley de XGBoost). La barra indica "
                            "cuánto pesa; ámbar aumenta el riesgo y azul lo reduce."))
    pdf.ln(1.5)
    tope = max(abs(f["contribucion"]) for f in factores) or 1
    ancho_total = pdf.w - pdf.l_margin - pdf.r_margin
    for f in factores:
        y = pdf.get_y()
        sube = f["contribucion"] > 0
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(*TEXTO)
        pdf.set_x(pdf.l_margin)
        pdf.cell(62, 6, _t(etiqueta(f["variable"])))
        pdf.set_text_color(*TEXTO_2)
        pdf.cell(58, 6, _t(valor_legible(f["variable"], f["valor"])))
        largo = max(1.5, 34 * abs(f["contribucion"]) / tope)
        pdf.set_fill_color(*(AMBAR if sube else PRIMARIO))
        pdf.rect(pdf.l_margin + 122, y + 1.6, largo, 2.8, style="F")
        pdf.set_xy(pdf.l_margin + 156, y)
        pdf.set_text_color(*TEXTO)
        pdf.cell(ancho_total - 156, 6, _t("Aumenta" if sube else "Reduce"), align="R",
                 new_x="LMARGIN", new_y="NEXT")
        pdf.set_draw_color(*BORDE)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + ancho_total, pdf.get_y())


def _bloque_seguimiento(pdf: _Informe, p: dict, nombres: dict) -> None:
    seg = p["seguimiento"]
    pdf.seccion("Plan de seguimiento post-alta")
    pdf.pares([
        ("Estado", seg["estado"]),
        ("Responsable", nombres.get(seg["asignado_a"], "Sin asignar") if seg["asignado_a"] else "Sin asignar"),
        ("Plazo de primer contacto", f"{_fecha(seg['plazo_contacto'])} · {estado_plazo(p)}"),
        ("Contacto realizado", _fecha(seg["fecha_contacto"]) if seg["llamada_realizada"] else "No"),
        ("Retiro de fármacos", seg["retiro_farmacos"]),
        ("Reingreso hospitalario", seg["readmitido"]),
    ], columnas=3)
    if seg.get("observaciones"):
        pdf.set_font("Helvetica", "", 7.5)
        pdf.set_text_color(*TEXTO_2)
        pdf.cell(0, 4, "Observaciones", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*TEXTO)
        pdf.multi_cell(0, 4.8, _t(seg["observaciones"]), align="L", new_x="LMARGIN", new_y="NEXT")


def _bloque_bitacora(pdf: _Informe, p: dict) -> None:
    pdf.seccion("Bitácora post-alta")
    filas = [[_fecha(b["fecha"]), b["autor"], b["accion"], b["detalle"]]
             for b in sorted(p.get("bitacora", []), key=lambda b: b["fecha"])]
    pdf.tabla(["Fecha", "Responsable", "Acción", "Detalle"], filas, (30, 36, 24, 88),
              "Sin registros en la bitácora.")


def generar_informe_pdf(paciente: dict, tipo: str = "resumen", usuarios: list[dict] | None = None,
                        generado_por: str = "") -> bytes:
    """PDF del paciente. `tipo`: 'resumen' (Resumen ejecutivo) o 'completa' (Ficha completa)."""
    if tipo not in TIPOS:
        raise ValueError(f"tipo debe ser uno de {list(TIPOS)}")
    p = paciente
    nombres = {u["id"]: u["nombre"] for u in (usuarios or [])}
    ahora_txt = datetime.now().strftime("%d-%m-%Y %H:%M")
    pdf = _Informe("Informe clínico de seguimiento post-alta",
                   f"{TIPOS[tipo]} · Generado el {ahora_txt}" + (f" por {generado_por}" if generado_por else ""))
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 17)
    pdf.set_text_color(*TEXTO)
    pdf.multi_cell(0, 8, _t(p.get("nombre") or "Paciente sin registrar"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_text_color(*TEXTO_2)
    pdf.cell(0, 5, _t("Informe clínico para continuidad de la atención"), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    clin = p.get("clinico", {})
    pdf.seccion("Identificación")
    pdf.pares([
        ("RUT / ID", f"{p.get('rut') or '-'} · {p.get('id') or 'sin registrar'}"),
        ("Teléfono de contacto", p.get("telefono") or "-"),
        ("Fecha de alta", _fecha(p.get("fecha_alta"), con_hora=False)),
        ("Servicio de alta", p.get("servicio_alta") or "-"),
        ("Edad", valor_legible("age", clin.get("age"))),
        ("Sexo", valor_legible("gender", clin.get("gender"))),
        ("Diagnóstico principal", valor_legible("diag_1", clin.get("diag_1"))),
        ("Destino al alta", valor_legible("discharge_disposition_id", clin.get("discharge_disposition_id"))),
    ], columnas=2)

    _bloque_riesgo(pdf, p.get("ml"))
    _bloque_factores(pdf, p.get("ml"))

    if tipo == "completa":
        pdf.seccion("Variables clínicas registradas")
        pdf.pares([(etiqueta(c), valor_legible(c, clin.get(c))) for c in COLUMNAS_ENTRADA], columnas=3)
        ant = p.get("antecedentes") or {}
        pdf.seccion("Antecedentes")
        pdf.pares([("Comorbilidades", ", ".join(ant.get("comorbilidades") or []) or "Sin registro"),
                   ("Alergias", ant.get("alergias") or "Sin registro")], columnas=2)
        pdf.seccion("Tratamiento farmacológico al alta")
        pdf.tabla(["Fármaco", "Indicación"],
                  [[f["farmaco"], f["indicacion"]] for f in p.get("farmacos") or []], (70, 108),
                  "Sin fármacos registrados.")

    if p.get("seguimiento"):
        _bloque_seguimiento(pdf, p, nombres)
        _bloque_bitacora(pdf, p)
    return bytes(pdf.output())


def nombre_archivo(paciente: dict, tipo: str) -> str:
    base = (paciente.get("id") or "evaluacion").replace(" ", "_")
    return f"informe_{'resumen' if tipo == 'resumen' else 'ficha_completa'}_{base}.pdf"
