"""
Fase 2 · Persistencia de pacientes y seguimientos post-alta.

Elige el almacenamiento automáticamente:

- **Firestore** si existe `firebase_credentials.json` en la raíz del proyecto y está
  instalado `firebase-admin` (`pip install firebase-admin`).
- **Local** en cualquier otro caso: `data/fase2_pacientes.json`. Si el archivo no
  existe se crea precargado con 12 pacientes de demostración (datos ficticios), para
  poder probar el sistema de inmediato.

La ruta local puede cambiarse con la variable de entorno `FASE2_RUTA_LOCAL` (las
pruebas automáticas la usan para no tocar los datos de demostración).

Uso:
    from src.firebase_service import obtener_repositorio
    repo = obtener_repositorio()
    repo.listar_pacientes(asignado_a="tpa-01")

Seguridad: el SDK de administración (`firebase-admin`) ignora `firestore.rules`.
Por eso la app aplica también las restricciones de rol en el código; las reglas
protegen a cualquier cliente web o móvil que use Firebase Authentication.
"""
from __future__ import annotations

import copy
import json
import logging
import math
import os
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

from src.data_prep import COLUMNAS_ENTRADA, RAIZ

LOGGER = logging.getLogger(__name__)

RUTA_CREDENCIALES = RAIZ / "firebase_credentials.json"
RUTA_LOCAL_POR_DEFECTO = RAIZ / "data" / "fase2_pacientes.json"

ROL_JEFE, ROL_POST_ALTA = "jefe", "post_alta"
ESTADOS = ["Pendiente", "Contactado", "No contesta", "Cerrado"]
RETIRO_FARMACOS = ["Pendiente", "Retirado", "Retiro parcial", "No aplica"]
READMISION = ["Sin información", "No", "Sí"]
# Plazo máximo para el primer contacto después del alta, según el riesgo del modelo.
PLAZO_CONTACTO_DIAS = {"Alto": 2, "Medio": 3, "Bajo": 7}
# Segundos máximos para la consulta de prueba a Firestore al iniciar (sin red no se queda colgada).
TIMEOUT_FIRESTORE = 10
# Formatos de fecha aceptados en los CSV de altas, además de ISO (aaaa-mm-dd).
FORMATOS_FECHA = ("%d-%m-%Y %H:%M", "%d-%m-%Y", "%d/%m/%Y %H:%M", "%d/%m/%Y",
                  "%Y/%m/%d %H:%M", "%Y/%m/%d")

USUARIOS_DEMO = [
    {"id": "jefe-01", "nombre": "Dra. Carolina Fuentes", "rol": ROL_JEFE, "cargo": "Jefa clínica"},
    {"id": "tpa-01", "nombre": "Javiera Rojas", "rol": ROL_POST_ALTA, "cargo": "Enfermera post-alta"},
    {"id": "tpa-02", "nombre": "Matías Soto", "rol": ROL_POST_ALTA, "cargo": "TENS post-alta"},
    {"id": "tpa-03", "nombre": "Camila Herrera", "rol": ROL_POST_ALTA, "cargo": "Enfermera post-alta"},
]


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------
def ahora() -> datetime:
    return datetime.now().replace(second=0, microsecond=0)


def _iso(dt: datetime | date | None) -> str | None:
    if dt is None:
        return None
    return dt.isoformat(timespec="minutes") if isinstance(dt, datetime) else dt.isoformat()


def a_fecha(valor) -> datetime | None:
    """Convierte a datetime sin zona horaria. Acepta datetime/date, ISO (aaaa-mm-dd[Thh:mm]) y el formato
    chileno dd-mm-aaaa o dd/mm/aaaa (con hora opcional). Un valor vacío o irreconocible devuelve None."""
    if valor is None or (isinstance(valor, float) and math.isnan(valor)):
        return None
    if isinstance(valor, datetime):  # incluye pandas.Timestamp
        return valor.replace(tzinfo=None)
    if isinstance(valor, date):
        return datetime(valor.year, valor.month, valor.day)
    texto = " ".join(str(valor).strip().split())
    if not texto or texto.lower() in ("nan", "nat", "none", "?"):
        return None
    try:
        return datetime.fromisoformat(texto).replace(tzinfo=None)
    except ValueError:
        pass
    for formato in FORMATOS_FECHA:
        try:
            return datetime.strptime(texto, formato)
        except ValueError:
            continue
    LOGGER.warning("Fecha no reconocida: %r (formatos válidos: aaaa-mm-dd, dd-mm-aaaa, dd/mm/aaaa)", texto)
    return None


def digito_verificador(cuerpo: int) -> str:
    """Dígito verificador de un RUT chileno (módulo 11)."""
    suma, factor = 0, 2
    for d in reversed(str(cuerpo)):
        suma += int(d) * factor
        factor = 2 if factor == 7 else factor + 1
    resto = 11 - suma % 11
    return {11: "0", 10: "K"}.get(resto, str(resto))


def formatear_rut(cuerpo: int) -> str:
    return f"{cuerpo:,}".replace(",", ".") + "-" + digito_verificador(cuerpo)


def normalizar_texto(texto: str) -> str:
    """Minúsculas, sin tildes, sin puntos ni guiones: para buscar por nombre, RUT o ID."""
    t = str(texto).lower().strip()
    for a, b in zip("áéíóúüñ", "aeiouun"):
        t = t.replace(a, b)
    return t.replace(".", "").replace("-", "").replace(" ", "")


def _limpiar(valor):
    """Convierte tipos de numpy/pandas y NaN a tipos JSON."""
    if valor is None:
        return None
    if hasattr(valor, "item"):  # numpy scalar
        valor = valor.item()
    if isinstance(valor, float) and math.isnan(valor):
        return None
    return valor


def clinico_para_modelo(clinico: dict) -> dict:
    """Las 19 columnas de entrada del modelo; los vacíos pasan a NaN (los imputa el pipeline)."""
    return {c: (float("nan") if clinico.get(c) in (None, "") else clinico.get(c)) for c in COLUMNAS_ENTRADA}


def evaluar_clinico(clinico: dict, top: int = 5) -> dict:
    """Corre el modelo ML actual (src/predict.py) y devuelve el bloque `ml` del paciente."""
    from src.predict import explicar_prediccion, predecir_individual  # import diferido: carga el modelo

    entrada = clinico_para_modelo(clinico)
    res = predecir_individual(entrada)
    factores = explicar_prediccion(entrada, top=top)
    return {
        "probabilidad": round(float(res["probabilidad"]), 4),
        "riesgo": res["riesgo"],
        "alerta": bool(res["alerta"]),
        "umbral": round(float(res["umbral"]), 4),
        "observacion": res["observacion"],
        "fecha_evaluacion": _iso(ahora()),
        "top_factores": [
            {"variable": f.variable, "valor": str(f.valor), "contribucion": round(float(f.contribucion), 4)}
            for f in factores.itertuples()
        ],
    }


def plazo_contacto(fecha_alta, riesgo: str | None) -> str:
    dias = PLAZO_CONTACTO_DIAS.get(riesgo or "Bajo", PLAZO_CONTACTO_DIAS["Bajo"])
    return _iso(a_fecha(fecha_alta) + timedelta(days=dias))


def estado_plazo(paciente: dict, referencia: datetime | None = None) -> str:
    """'A tiempo', 'Fuera de plazo' (contactado tarde), 'Vencido' (sin contacto y plazo pasado) o 'En plazo'."""
    ref = referencia or ahora()
    seg = paciente.get("seguimiento", {})
    plazo = a_fecha(seg.get("plazo_contacto"))
    contacto = a_fecha(seg.get("fecha_contacto"))
    if contacto:
        return "A tiempo" if plazo is None or contacto <= plazo else "Fuera de plazo"
    if plazo and ref > plazo:
        return "Vencido"
    return "En plazo"


def riesgo_de(paciente: dict) -> str | None:
    return (paciente.get("ml") or {}).get("riesgo")


def calcular_kpis(pacientes: list[dict], referencia: datetime | None = None) -> dict:
    """KPI ejecutivos del jefe clínico."""
    abiertos = [p for p in pacientes if p["seguimiento"]["estado"] != "Cerrado"]
    estados = [estado_plazo(p, referencia) for p in pacientes]
    exigibles = [e for e in estados if e in ("A tiempo", "Fuera de plazo", "Vencido")]
    a_tiempo = sum(e == "A tiempo" for e in exigibles)
    alto = [p for p in pacientes if riesgo_de(p) == "Alto"]
    alto_cerrado_sin_reingreso = sum(
        p["seguimiento"]["estado"] == "Cerrado" and p["seguimiento"]["readmitido"] == "No" for p in alto)
    readmitidos = [p for p in pacientes if p["seguimiento"]["readmitido"] == "Sí"]
    cerrados = [p for p in pacientes if p["seguimiento"]["estado"] == "Cerrado"]
    return {
        "en_seguimiento": len(abiertos),
        "riesgo_alto": sum(riesgo_de(p) == "Alto" for p in abiertos),
        "sin_asignar": sum(not p["seguimiento"]["asignado_a"] for p in abiertos),
        "contactados_a_tiempo": a_tiempo,
        "contactos_exigibles": len(exigibles),
        "pct_a_tiempo": a_tiempo / len(exigibles) if exigibles else None,
        "vencidos": sum(e == "Vencido" for e in estados),
        "evitadas": alto_cerrado_sin_reingreso,
        "detectadas": sum(riesgo_de(p) == "Alto" for p in readmitidos),
        "readmitidos": len(readmitidos),
        "alto_sin_contactar": sum(riesgo_de(p) == "Alto" and not contactado(p) for p in abiertos),
        "cerrados": len(cerrados),
        "cerrados_sin_reingreso": sum(p["seguimiento"]["readmitido"] == "No" for p in cerrados),
    }


# ---------------------------------------------------------------------------
# Agregados para los gráficos del jefe clínico (sin Streamlit, para poder probarlos)
# ---------------------------------------------------------------------------
CATEGORIAS_CARGA = ["Riesgo alto sin contactar", "Pendientes de llamada", "Contactados", "Cerrados"]
NIVELES_RIESGO = ["Bajo", "Medio", "Alto"]
MESES_CORTOS = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
SIN_ASIGNAR = "Sin asignar"


def contactado(paciente: dict) -> bool:
    """El paciente ya recibió la llamada de seguimiento (o su seguimiento está cerrado)."""
    seg = paciente["seguimiento"]
    return bool(seg.get("fecha_contacto")) or seg["estado"] == "Cerrado"


def categoria_seguimiento(paciente: dict) -> str:
    """Una de CATEGORIAS_CARGA: en qué punto del seguimiento está el paciente."""
    if paciente["seguimiento"]["estado"] == "Cerrado":
        return "Cerrados"
    if contactado(paciente):
        return "Contactados"
    return "Riesgo alto sin contactar" if riesgo_de(paciente) == "Alto" else "Pendientes de llamada"


def carga_por_trabajador(pacientes: list[dict], usuarios: list[dict]) -> list[dict]:
    """Casos por categoría para cada trabajador post-alta, más una fila «Sin asignar» si hay casos sin responsable."""
    filas = []
    responsables = [(u["id"], u["nombre"]) for u in usuarios if u["rol"] == ROL_POST_ALTA]
    if any(not p["seguimiento"]["asignado_a"] for p in pacientes):
        responsables.append((None, SIN_ASIGNAR))
    for uid, nombre in responsables:
        propios = [p for p in pacientes if (p["seguimiento"]["asignado_a"] or None) == uid]
        fila = {"trabajador_id": uid, "trabajador": nombre, "total": len(propios)}
        fila.update({c: sum(categoria_seguimiento(p) == c for p in propios) for c in CATEGORIAS_CARGA})
        filas.append(fila)
    return filas


def _inicio_periodo(dt: datetime, frecuencia: str) -> date:
    d = dt.date()
    return d.replace(day=1) if frecuencia == "mes" else d - timedelta(days=d.weekday())


def _siguiente_periodo(d: date, frecuencia: str) -> date:
    if frecuencia == "semana":
        return d + timedelta(days=7)
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def evolucion_altas(pacientes: list[dict], frecuencia: str = "mes",
                    referencia: datetime | None = None) -> list[dict]:
    """Altas que ingresaron al seguimiento por mes o semana (lunes), con riesgo alto y reingresos.

    Incluye los periodos sin altas entre la primera alta y la fecha de referencia, para que la serie
    temporal no salte meses o semanas vacíos.
    """
    if frecuencia not in ("mes", "semana"):
        raise ValueError("frecuencia debe ser 'mes' o 'semana'")
    fechas = [(a_fecha(p["fecha_alta"]), p) for p in pacientes]
    fechas = [(f, p) for f, p in fechas if f is not None]
    if not fechas:
        return []
    ref = referencia or ahora()
    inicio = min(_inicio_periodo(f, frecuencia) for f, _ in fechas)
    fin = max(_inicio_periodo(ref, frecuencia), max(_inicio_periodo(f, frecuencia) for f, _ in fechas))
    filas, actual = [], inicio
    while actual <= fin:
        del_periodo = [p for f, p in fechas if _inicio_periodo(f, frecuencia) == actual]
        etiqueta_ = (f"{MESES_CORTOS[actual.month - 1]} {actual.year}" if frecuencia == "mes"
                     else f"{actual.day} {MESES_CORTOS[actual.month - 1]}")
        filas.append({
            "inicio": actual, "etiqueta": etiqueta_, "altas": len(del_periodo),
            "riesgo_alto": sum(riesgo_de(p) == "Alto" for p in del_periodo),
            "reingresos": sum(p["seguimiento"]["readmitido"] == "Sí" for p in del_periodo),
        })
        actual = _siguiente_periodo(actual, frecuencia)
    return filas


def cobertura_por_riesgo(pacientes: list[dict]) -> list[dict]:
    """Contactados frente a pendientes por nivel de riesgo (pacientes sin evaluar quedan fuera)."""
    filas = []
    for nivel in NIVELES_RIESGO:
        del_nivel = [p for p in pacientes if riesgo_de(p) == nivel]
        hechos = sum(contactado(p) for p in del_nivel)
        filas.append({"riesgo": nivel, "total": len(del_nivel), "contactados": hechos,
                      "pendientes": len(del_nivel) - hechos})
    return filas


def resumen_equipo(pacientes: list[dict], usuarios: list[dict], referencia: datetime | None = None) -> list[dict]:
    """Una fila por trabajador post-alta con su carga y cumplimiento de plazos."""
    filas = []
    for u in usuarios:
        if u["rol"] != ROL_POST_ALTA:
            continue
        propios = [p for p in pacientes if p["seguimiento"]["asignado_a"] == u["id"]]
        estados = [estado_plazo(p, referencia) for p in propios]
        exigibles = [e for e in estados if e != "En plazo"]
        ultimas = [a_fecha(b["fecha"]) for p in propios for b in p.get("bitacora", []) if b["autor_id"] == u["id"]]
        filas.append({
            "trabajador_id": u["id"], "trabajador": u["nombre"], "cargo": u.get("cargo", ""),
            "asignados": len(propios),
            "abiertos": sum(p["seguimiento"]["estado"] != "Cerrado" for p in propios),
            "riesgo_alto": sum(riesgo_de(p) == "Alto" for p in propios),
            "a_tiempo": sum(e == "A tiempo" for e in estados),
            "fuera_de_plazo": sum(e == "Fuera de plazo" for e in estados),
            "vencidos": sum(e == "Vencido" for e in estados),
            "pct_a_tiempo": (sum(e == "A tiempo" for e in exigibles) / len(exigibles)) if exigibles else None,
            "farmacos_retirados": sum(p["seguimiento"]["retiro_farmacos"] == "Retirado" for p in propios),
            "ultima_actividad": _iso(max(ultimas)) if ultimas else None,
        })
    return filas


def nuevo_paciente(nombre: str, rut: str, telefono: str, clinico: dict, *, fecha_alta=None,
                   origen: str = "manual", servicio_alta: str = "", farmacos: list | None = None,
                   antecedentes: dict | None = None, ml: dict | None = None) -> dict:
    """Documento de paciente con la estructura estándar (sin id: lo asigna el repositorio)."""
    alta = a_fecha(fecha_alta) or ahora()
    return {
        "nombre": nombre.strip(), "rut": rut.strip(), "telefono": telefono.strip(),
        "fecha_alta": _iso(alta), "servicio_alta": servicio_alta, "origen": origen,
        "clinico": {c: _limpiar(clinico.get(c)) for c in COLUMNAS_ENTRADA},
        "antecedentes": antecedentes or {"comorbilidades": [], "alergias": "Sin registro"},
        "farmacos": farmacos or [],
        "ml": ml,
        "seguimiento": {
            "estado": "Pendiente", "asignado_a": None, "fecha_asignacion": None,
            "plazo_contacto": plazo_contacto(alta, (ml or {}).get("riesgo")),
            "fecha_contacto": None, "llamada_realizada": False,
            "retiro_farmacos": "Pendiente", "readmitido": "Sin información", "observaciones": "",
        },
        "bitacora": [],
    }


# ---------------------------------------------------------------------------
# Repositorio (interfaz común) y sus dos implementaciones
# ---------------------------------------------------------------------------
class Repositorio:
    """Operaciones de negocio sobre pacientes. Las subclases implementan solo el acceso a datos."""

    modo = "base"
    descripcion = ""

    # --- acceso a datos (lo implementa cada backend) ---
    def listar_usuarios(self) -> list[dict]:
        raise NotImplementedError

    def _todos(self) -> list[dict]:
        raise NotImplementedError

    def obtener_paciente(self, pid: str) -> dict | None:
        raise NotImplementedError

    def _escribir(self, paciente: dict) -> None:
        raise NotImplementedError

    def _nuevo_id(self) -> str:
        raise NotImplementedError

    # --- operaciones comunes ---
    def usuario(self, uid: str) -> dict | None:
        return next((u for u in self.listar_usuarios() if u["id"] == uid), None)

    def trabajadores(self) -> list[dict]:
        return [u for u in self.listar_usuarios() if u["rol"] == ROL_POST_ALTA]

    def listar_pacientes(self, asignado_a: str | None = None) -> list[dict]:
        pacientes = self._todos()
        if asignado_a is not None:
            pacientes = [p for p in pacientes if p["seguimiento"]["asignado_a"] == asignado_a]
        return sorted(pacientes, key=lambda p: p["id"])

    def buscar(self, texto: str, asignado_a: str | None = None) -> list[dict]:
        """Coincidencia parcial por nombre, RUT o ID (sin tildes, puntos ni guiones)."""
        q = normalizar_texto(texto)
        candidatos = self.listar_pacientes(asignado_a)
        if not q:
            return candidatos
        return [p for p in candidatos
                if q in normalizar_texto(p["nombre"]) or q in normalizar_texto(p["rut"])
                or q in normalizar_texto(p["id"])]

    def crear_paciente(self, paciente: dict, autor: dict | None = None) -> dict:
        p = copy.deepcopy(paciente)
        p["id"] = p.get("id") or self._nuevo_id()
        p["creado_en"] = p["actualizado_en"] = _iso(ahora())
        if autor:
            p["bitacora"].append(self._entrada(autor, "Registro", f"Paciente registrado ({p['origen']})."))
        self._escribir(p)
        return p

    def ruts_existentes(self) -> set[str]:
        """RUT ya registrados (normalizados), leídos de una sola vez. Úselo al procesar un lote."""
        return {normalizar_texto(p.get("rut") or "") for p in self._todos()} - {""}

    def existe_rut(self, rut: str, ruts: set[str] | None = None) -> bool:
        """¿Ya hay un paciente con ese RUT? Con `ruts` (de `ruts_existentes()`) no consulta la base."""
        q = normalizar_texto(rut)
        if not q:
            return False
        return q in (ruts if ruts is not None else self.ruts_existentes())

    def asignar(self, pid: str, trabajador_id: str | None, autor: dict) -> dict:
        p = self._requerir(pid)
        anterior = p["seguimiento"]["asignado_a"]
        if anterior == trabajador_id:
            return p
        p["seguimiento"]["asignado_a"] = trabajador_id
        p["seguimiento"]["fecha_asignacion"] = _iso(ahora()) if trabajador_id else None
        destino = (self.usuario(trabajador_id) or {}).get("nombre", "sin asignar") if trabajador_id else "sin asignar"
        p["bitacora"].append(self._entrada(autor, "Asignación", f"Asignado a {destino}."))
        return self._guardar(p)

    def actualizar_seguimiento(self, pid: str, cambios: dict, autor: dict, nota: str = "") -> dict:
        """Actualiza el seguimiento (estado, llamada, retiro de fármacos, observaciones…) y deja bitácora."""
        p = self._requerir(pid)
        self._exigir_permiso(p, autor)
        seg = p["seguimiento"]
        permitidos = {"estado", "llamada_realizada", "retiro_farmacos", "readmitido", "observaciones"}
        detalle = []
        for clave, valor in cambios.items():
            if clave not in permitidos or seg.get(clave) == valor:
                continue
            detalle.append(_describir_cambio(clave, valor))
            seg[clave] = valor
        if cambios.get("llamada_realizada") and not seg.get("fecha_contacto"):
            seg["fecha_contacto"] = _iso(ahora())
            if seg["estado"] == "Pendiente":
                seg["estado"] = "Contactado"
        if nota.strip():
            detalle.append(f"Nota: {nota.strip()}")
        if detalle:
            p["bitacora"].append(self._entrada(autor, "Seguimiento", " · ".join(detalle)))
        return self._guardar(p)

    def registrar_evaluacion(self, pid: str, ml: dict, autor: dict, clinico: dict | None = None) -> dict:
        p = self._requerir(pid)
        self._exigir_permiso(p, autor)
        anterior = riesgo_de(p)
        if clinico:
            p["clinico"] = {c: _limpiar(clinico.get(c)) for c in COLUMNAS_ENTRADA}
        p["ml"] = ml
        if not p["seguimiento"]["fecha_contacto"]:
            p["seguimiento"]["plazo_contacto"] = plazo_contacto(p["fecha_alta"], ml["riesgo"])
        cambio = f" (antes: {anterior})" if anterior and anterior != ml["riesgo"] else ""
        p["bitacora"].append(self._entrada(
            autor, "Evaluación ML",
            f"Riesgo {ml['riesgo']}{cambio}, probabilidad {ml['probabilidad'] * 100:.1f} %".replace(".", ",")))
        return self._guardar(p)

    def agregar_bitacora(self, pid: str, autor: dict, accion: str, detalle: str) -> dict:
        p = self._requerir(pid)
        self._exigir_permiso(p, autor)
        p["bitacora"].append(self._entrada(autor, accion, detalle))
        return self._guardar(p)

    def sembrar_demo(self) -> int:
        """Carga los 12 pacientes de demostración que aún no existan. Devuelve cuántos agregó."""
        existentes = {p["id"] for p in self._todos()}
        nuevos = [p for p in pacientes_demo() if p["id"] not in existentes]
        for p in nuevos:
            self._escribir(p)
        return len(nuevos)

    # --- internos ---
    def _requerir(self, pid: str) -> dict:
        p = self.obtener_paciente(pid)
        if p is None:
            raise KeyError(f"No existe el paciente {pid}")
        return p

    @staticmethod
    def _exigir_permiso(p: dict, autor: dict) -> None:
        """Misma regla que firestore.rules: post-alta solo modifica a sus pacientes asignados."""
        if autor["rol"] == ROL_POST_ALTA and p["seguimiento"]["asignado_a"] != autor["id"]:
            raise PermissionError("Este paciente no está asignado a usted.")

    def _guardar(self, p: dict) -> dict:
        p["actualizado_en"] = _iso(ahora())
        self._escribir(p)
        return p

    @staticmethod
    def _entrada(autor: dict, accion: str, detalle: str) -> dict:
        return {"fecha": _iso(ahora()), "autor_id": autor["id"], "autor": autor["nombre"],
                "accion": accion, "detalle": detalle}


def _describir_cambio(clave: str, valor) -> str:
    if clave == "llamada_realizada":
        return "Llamada realizada" if valor else "Llamada marcada como no realizada"
    if clave == "observaciones":
        return "Observaciones actualizadas"
    nombres = {"estado": "Estado", "retiro_farmacos": "Retiro de fármacos", "readmitido": "Reingreso"}
    return f"{nombres[clave]}: {valor}"


class RepositorioLocal(Repositorio):
    """JSON en disco. Lee en cada operación (pocos registros) y escribe de forma atómica."""

    modo = "local"

    def __init__(self, ruta: Path):
        self.ruta = Path(ruta)
        self.descripcion = f"Modo local · {self.ruta.name}"
        if not self.ruta.exists():
            self._volcar({"version": 1, "usuarios": USUARIOS_DEMO,
                          "pacientes": {p["id"]: p for p in pacientes_demo()}})

    def _leer(self) -> dict:
        with open(self.ruta, encoding="utf-8") as f:
            return json.load(f)

    def _volcar(self, datos: dict) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ruta.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        os.replace(tmp, self.ruta)

    def listar_usuarios(self) -> list[dict]:
        return self._leer().get("usuarios") or USUARIOS_DEMO

    def _todos(self) -> list[dict]:
        return list(self._leer()["pacientes"].values())

    def obtener_paciente(self, pid: str) -> dict | None:
        return self._leer()["pacientes"].get(pid)

    def _escribir(self, paciente: dict) -> None:
        datos = self._leer()
        datos["pacientes"][paciente["id"]] = paciente
        self._volcar(datos)

    def _nuevo_id(self) -> str:
        numeros = [int(i.split("-")[1]) for i in self._leer()["pacientes"] if i.startswith("P2-")]
        return f"P2-{max(numeros, default=0) + 1:04d}"


class RepositorioFirestore(Repositorio):
    """Colecciones `pacientes` (un documento por paciente) y `usuarios` (uid = id del trabajador).

    Si una consulta a Firestore falla (sin internet, cuota agotada, permisos, credenciales revocadas),
    registra una advertencia y cambia de forma permanente, para el resto de la sesión, al modo local
    JSON: la aplicación sigue funcionando y `modo`, `descripcion` y `motivo` reflejan el cambio.
    """

    modo = "firestore"

    def __init__(self, ruta_credenciales: Path | None = None, *, db=None, ruta_respaldo: Path | None = None,
                 probar_conexion: bool = True):
        self.motivo = ""
        self._respaldo: RepositorioLocal | None = None
        self._ruta_respaldo = Path(ruta_respaldo or os.environ.get("FASE2_RUTA_LOCAL") or RUTA_LOCAL_POR_DEFECTO)
        if db is None:
            import firebase_admin
            from firebase_admin import credentials, firestore

            if not firebase_admin._apps:
                firebase_admin.initialize_app(credentials.Certificate(str(ruta_credenciales)))
            db = firestore.client()
        self.db = db
        proyecto = ""
        if ruta_credenciales:
            try:
                proyecto = json.loads(Path(ruta_credenciales).read_text(encoding="utf-8")).get("project_id", "")
            except (OSError, ValueError):
                pass
        self.descripcion = f"Firestore conectado · {proyecto}".rstrip(" ·")
        if probar_conexion:
            # firestore.client() no se conecta: esta lectura mínima detecta temprano credenciales
            # inválidas, falta de red o de base creada. Si falla, lanza la excepción a obtener_repositorio().
            self.db.collection("pacientes").limit(1).get(timeout=TIMEOUT_FIRESTORE)

    # --- respaldo local ---
    def _activar_respaldo(self, error: Exception) -> RepositorioLocal:
        if self._respaldo is None:
            self.motivo = f"Firestore dejó de responder ({type(error).__name__})."
            LOGGER.warning("Firestore falló (%s: %s). Se cambia al modo local %s.",
                           type(error).__name__, error, self._ruta_respaldo)
            self._respaldo = RepositorioLocal(self._ruta_respaldo)
            self.modo = "local"
            self.descripcion = self._respaldo.descripcion
        return self._respaldo

    def _seguro(self, nombre: str, consulta, *args):
        """Ejecuta `consulta` en Firestore; si falla (o ya se cambió al modo local) usa el respaldo."""
        if self._respaldo is None:
            try:
                return consulta()
            except Exception as e:  # red, cuota, permisos, credenciales…
                self._activar_respaldo(e)
        return getattr(self._respaldo, nombre)(*args)

    # --- acceso a datos ---
    def listar_usuarios(self) -> list[dict]:
        def consulta():
            usuarios = [d.to_dict() | {"id": d.id} for d in self.db.collection("usuarios").stream()]
            return usuarios or USUARIOS_DEMO
        return self._seguro("listar_usuarios", consulta)

    def _todos(self) -> list[dict]:
        return self._seguro("_todos", lambda: [d.to_dict() for d in self.db.collection("pacientes").stream()])

    def listar_pacientes(self, asignado_a: str | None = None) -> list[dict]:
        if asignado_a is None:
            return super().listar_pacientes()  # usa _todos(), que ya tiene respaldo

        def consulta():
            from google.cloud.firestore_v1.base_query import FieldFilter
            q = self.db.collection("pacientes").where(filter=FieldFilter("seguimiento.asignado_a", "==", asignado_a))
            return sorted((d.to_dict() for d in q.stream()), key=lambda p: p["id"])
        return self._seguro("listar_pacientes", consulta, asignado_a)

    def obtener_paciente(self, pid: str) -> dict | None:
        def consulta():
            doc = self.db.collection("pacientes").document(pid).get()
            return doc.to_dict() if doc.exists else None
        return self._seguro("obtener_paciente", consulta, pid)

    def _escribir(self, paciente: dict) -> None:
        return self._seguro("_escribir", lambda: self.db.collection("pacientes").document(paciente["id"]).set(paciente),
                            paciente)

    def _nuevo_id(self) -> str:
        if self._respaldo is not None:
            return self._respaldo._nuevo_id()
        return f"P2-{uuid.uuid4().hex[:8].upper()}"


def obtener_repositorio(ruta_local: str | Path | None = None) -> Repositorio:
    """Firestore si hay credenciales válidas, `firebase-admin` y conexión; si no, modo local JSON.

    Nunca lanza por problemas de Firestore: registra una advertencia y deja el motivo en `repo.motivo`
    (la app lo muestra). Si Firestore falla más tarde, el propio repositorio cambia al modo local.
    """
    ruta = Path(ruta_local or os.environ.get("FASE2_RUTA_LOCAL") or RUTA_LOCAL_POR_DEFECTO)
    motivo = ""
    # FASE2_FORZAR_LOCAL=1 ignora Firestore aunque haya credenciales (las pruebas lo usan para no
    # leer ni escribir en la base real).
    if RUTA_CREDENCIALES.exists() and os.environ.get("FASE2_FORZAR_LOCAL") != "1":
        try:
            return RepositorioFirestore(RUTA_CREDENCIALES, ruta_respaldo=ruta)
        except ImportError:
            motivo = "Hay credenciales, pero falta instalar firebase-admin."
        except Exception as e:  # credenciales inválidas, sin red, sin base creada, cuota, etc.
            motivo = f"No se pudo conectar a Firestore ({type(e).__name__})."
        LOGGER.warning("%s Se usa el modo local %s.", motivo, ruta)
    repo = RepositorioLocal(ruta)
    repo.motivo = motivo
    return repo


# ---------------------------------------------------------------------------
# Pacientes de demostración (datos ficticios)
# ---------------------------------------------------------------------------
def _clinico(race, gender, age, ingreso, destino, insulin, change, med, diag, a1c, glu,
             dias, lab, proc, nmed, amb, urg, hosp, ndiag) -> dict:
    return dict(zip(COLUMNAS_ENTRADA, [race, gender, age, ingreso, destino, insulin, change, med, diag,
                                        a1c, glu, dias, lab, proc, nmed, amb, urg, hosp, ndiag]))


MET = ("Metformina", "850 mg cada 12 h")
INS_NPH = ("Insulina NPH", "18 UI por la noche")
INS_RAP = ("Insulina rápida", "según glicemia capilar")
GLI = ("Glibenclamida", "5 mg al desayuno")
ENA = ("Enalapril", "10 mg cada 12 h")
FUR = ("Furosemida", "40 mg al día")
ATO = ("Atorvastatina", "20 mg por la noche")
AAS = ("Ácido acetilsalicílico", "100 mg al día")
CAR = ("Carvedilol", "6,25 mg cada 12 h")
LOS = ("Losartán", "50 mg al día")

# (nombre, rut, teléfono, días desde el alta, servicio, clínico, comorbilidades, alergias, fármacos,
#  asignado_a, estado, horas hasta el contacto (None = sin contacto), retiro, readmitido, observaciones)
_DEMO = [
    ("María Elena Contreras Vidal", 8_457_312, "+56 9 0812 4471", 1, "Medicina Interna",
     _clinico("Hispanic", "Female", "[70-80)", 1, 3, "Up", "Ch", "Yes", "428", ">8", ">300",
              9, 68, 1, 24, 1, 2, 4, 9),
     ["Insuficiencia cardiaca", "Hipertensión arterial", "Enfermedad renal crónica etapa 3"],
     "Sin alergias conocidas", [INS_NPH, INS_RAP, FUR, CAR, ATO], "tpa-01", "Pendiente", None,
     "Pendiente", "Sin información", ""),
    ("José Luis Muñoz Pérez", 6_234_918, "+56 9 0745 2290", 3, "Cardiología",
     _clinico("Caucasian", "Male", "[80-90)", 1, 22, "Steady", "Ch", "Yes", "410", ">7", "None",
              7, 55, 2, 21, 0, 1, 3, 9),
     ["Infarto agudo al miocardio reciente", "Hipertensión arterial"], "Penicilina",
     [INS_NPH, MET, ENA, AAS, ATO, CAR], "tpa-01", "Contactado", 20, "Retirado", "Sin información",
     "Familiar a cargo de la medicación. Control con cardiología agendado."),
    ("Rosa Inés Aravena Castro", 9_871_045, "+56 9 0634 8812", 5, "Medicina Interna",
     _clinico("Caucasian", "Female", "[60-70)", 1, 6, "Down", "Ch", "Yes", "250.13", ">8", ">200",
              6, 61, 0, 19, 2, 3, 2, 8),
     ["Diabetes con cetoacidosis previa", "Depresión"], "Sin alergias conocidas",
     [INS_NPH, INS_RAP, MET], "tpa-02", "No contesta", None, "Pendiente", "Sin información",
     "Dos llamadas sin respuesta. Probar teléfono de un familiar."),
    ("Juan Carlos Soto Medina", 11_502_763, "+56 9 0921 3307", 16, "Neumología",
     _clinico("AfricanAmerican", "Male", "[60-70)", 1, 1, "Steady", "No", "Yes", "486", "None", "None",
              3, 41, 1, 14, 0, 0, 0, 7),
     ["EPOC", "Hipertensión arterial"], "Sulfas", [INS_NPH, MET, LOS, ("Salbutamol", "2 puff cada 6 h SOS")],
     "tpa-02", "Contactado", 90, "Retirado", "Sin información", "Contactado fuera de plazo por sobrecarga del turno."),
    ("Gladys del Carmen Tapia Flores", 7_119_604, "+56 9 0587 1946", 48, "Medicina Interna",
     _clinico("Caucasian", "Female", "[70-80)", 1, 3, "Up", "Ch", "Yes", "428", ">7", "None",
              8, 59, 1, 22, 1, 1, 3, 9),
     ["Insuficiencia cardiaca", "Fibrilación auricular"], "Sin alergias conocidas",
     [INS_NPH, FUR, CAR, ("Acenocumarol", "según INR")], "tpa-03", "Cerrado", 18, "Retirado", "No",
     "Completa 30 días sin reingreso. Adherente a tratamiento."),
    ("Luis Alberto Navarro Reyes", 10_388_217, "+56 9 0473 6658", 72, "Cirugía",
     _clinico("Hispanic", "Male", "[50-60)", 2, 1, "No", "No", "Yes", "715", "Norm", "None",
              3, 38, 3, 12, 0, 0, 0, 5),
     ["Artrosis de rodilla"], "Sin alergias conocidas", [MET, ("Paracetamol", "1 g cada 8 h SOS")],
     "tpa-03", "Cerrado", 30, "Retirado", "No", "Recuperación sin complicaciones."),
    ("Patricia Andrea González Silva", 13_604_552, "+56 9 0316 5524", 58, "Medicina Interna",
     _clinico("Caucasian", "Female", "[60-70)", 1, 6, "Up", "Ch", "Yes", "584", ">8", ">300",
              10, 72, 1, 26, 3, 2, 5, 9),
     ["Insuficiencia renal aguda", "Diabetes mal controlada"], "Contraste yodado",
     [INS_NPH, INS_RAP, ("Bicarbonato de sodio", "1 g cada 8 h")], "tpa-01", "Cerrado", 30,
     "Retiro parcial", "Sí", "Reingresa al día 12 por descompensación. Alerta activada a tiempo."),
    ("Héctor Manuel Bravo Cáceres", 5_872_390, "+56 9 0258 7713", 2, "Medicina Interna",
     _clinico("Caucasian", "Male", "[80-90)", 1, 3, "Steady", "No", "Yes", "414", "None", ">200",
              6, 52, 2, 18, 0, 0, 2, 9),
     ["Cardiopatía coronaria", "Deterioro cognitivo leve"], "Sin alergias conocidas",
     [INS_NPH, MET, AAS, ATO, ENA], None, "Pendiente", None, "Pendiente", "Sin información", ""),
    ("Ana María Espinoza Lagos", 12_047_689, "+56 9 0194 0385", 86, "Ginecología",
     _clinico("Hispanic", "Female", "[30-40)", 3, 1, "No", "No", "No", "218", "Norm", "None",
              1, 15, 1, 6, 0, 0, 0, 2),
     ["Miomatosis uterina"], "Sin alergias conocidas", [("Ketoprofeno", "100 mg cada 12 h por 5 días")],
     "tpa-02", "Cerrado", 70, "Retirado", "No", "Completa 30 días sin reingreso. Control ginecológico al día."),
    ("Ricardo Esteban Morales Olivares", 9_215_830, "+56 9 0681 9047", 4, "Medicina Interna",
     _clinico("Caucasian", "Male", "[60-70)", 2, 1, "Steady", "No", "Yes", "682", ">7", "None",
              3, 40, 1, 13, 0, 0, 0, 7),
     ["Celulitis en pie diabético", "Neuropatía diabética"], "Sin alergias conocidas",
     [INS_NPH, MET, ("Amoxicilina/ácido clavulánico", "875/125 mg cada 12 h por 10 días")],
     "tpa-03", "Contactado", 30, "Retiro parcial", "Sin información",
     "Faltó retirar el antibiótico: farmacia sin stock. Se coordina retiro."),
    ("Carmen Gloria Riquelme Díaz", 14_730_261, "+56 9 0427 3318", 0, "Medicina Interna",
     _clinico("Other", "Female", "[40-50)", 3, 1, "No", "No", "Yes", "250.02", "Norm", "None",
              2, 30, 0, 8, 0, 0, 0, 4),
     ["Obesidad", "Hipotiroidismo"], "Sin alergias conocidas",
     [MET, ("Levotiroxina", "75 mcg en ayunas")], "tpa-03", "Pendiente", None, "Pendiente",
     "Sin información", ""),
    ("Sergio Antonio Valdés Pino", 7_904_115, "+56 9 0369 2251", 12, "Nefrología",
     _clinico(None, "Male", "[60-70)", 2, 1, "Steady", "No", "Yes", "403", ">7", "None",
              4, 45, 1, 16, 0, 0, 0, 8),
     ["Enfermedad renal crónica etapa 4", "Hipertensión arterial"], "AINE",
     [INS_NPH, LOS, FUR, ("Eritropoyetina", "4.000 UI dos veces por semana")], "tpa-02", "Pendiente", None,
     "Pendiente", "Sin información", ""),
]


def pacientes_demo(referencia: datetime | None = None) -> list[dict]:
    """12 pacientes ficticios con fechas relativas a hoy, para probar el flujo completo.

    Las altas se reparten en los últimos 3 meses (0 a 86 días): los seguimientos de más de 30 días ya
    están cerrados y los recientes quedan en estados variados, para que los gráficos mensuales y por
    trabajador del jefe clínico se vean completos desde el primer arranque.
    """
    hoy = (referencia or ahora()).replace(hour=11, minute=0)
    jefe = USUARIOS_DEMO[0]
    por_id = {u["id"]: u for u in USUARIOS_DEMO}
    pacientes = []
    for i, (nombre, rut, tel, dias_alta, servicio, clinico, comorb, alergias, farmacos, asignado,
            estado, horas_contacto, retiro, readmitido, obs) in enumerate(_DEMO, start=1):
        alta = hoy - timedelta(days=dias_alta)
        try:
            ml = evaluar_clinico(clinico)
            ml["fecha_evaluacion"] = _iso(alta)
        except Exception:  # sin modelo entrenado: el paciente queda sin evaluación
            ml = None
        p = nuevo_paciente(
            nombre, formatear_rut(rut), tel, clinico, fecha_alta=alta, origen="demostración",
            servicio_alta=servicio, ml=ml,
            antecedentes={"comorbilidades": comorb, "alergias": alergias},
            farmacos=[{"farmaco": f, "indicacion": d} for f, d in farmacos])
        p["id"] = f"P2-{i:04d}"
        p["creado_en"] = _iso(alta)
        seg = p["seguimiento"]
        seg.update(estado=estado, retiro_farmacos=retiro, readmitido=readmitido, observaciones=obs)
        bitacora = [Repositorio._entrada(jefe, "Registro", "Paciente registrado desde el lote de altas.")]
        bitacora[0]["fecha"] = _iso(alta + timedelta(hours=1))
        if asignado:
            seg["asignado_a"] = asignado
            seg["fecha_asignacion"] = _iso(alta + timedelta(hours=2))
            entrada = Repositorio._entrada(jefe, "Asignación", f"Asignado a {por_id[asignado]['nombre']}.")
            entrada["fecha"] = seg["fecha_asignacion"]
            bitacora.append(entrada)
        if horas_contacto is not None:
            contacto = alta + timedelta(hours=horas_contacto)
            seg["fecha_contacto"] = _iso(contacto)
            seg["llamada_realizada"] = True
            entrada = Repositorio._entrada(por_id[asignado], "Seguimiento",
                                           f"Llamada realizada · Retiro de fármacos: {retiro}")
            entrada["fecha"] = _iso(contacto)
            bitacora.append(entrada)
        elif estado == "No contesta":
            entrada = Repositorio._entrada(por_id[asignado], "Seguimiento", "Estado: No contesta")
            entrada["fecha"] = _iso(alta + timedelta(hours=26))
            bitacora.append(entrada)
        if estado == "Cerrado":
            entrada = Repositorio._entrada(por_id[asignado], "Cierre",
                                           f"Seguimiento cerrado a 30 días · Reingreso: {readmitido}")
            entrada["fecha"] = _iso(alta + timedelta(days=min(dias_alta, 30)))
            bitacora.append(entrada)
        p["bitacora"] = bitacora
        p["actualizado_en"] = bitacora[-1]["fecha"]
        pacientes.append(p)
    return pacientes
