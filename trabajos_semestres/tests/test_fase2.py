"""
Pruebas de la Fase 2: persistencia (src/firebase_service.py) e informe PDF (src/pdf_report.py).

Todas usan una base local temporal; no tocan data/fase2_pacientes.json ni Firestore.
"""
import copy
import logging
import re
import sys
from datetime import datetime, timedelta

import pytest

import src.firebase_service as fs
from src.firebase_service import (
    USUARIOS_DEMO, RepositorioFirestore, RepositorioLocal, a_fecha, calcular_kpis, digito_verificador,
    estado_plazo, nuevo_paciente, obtener_repositorio, pacientes_demo, resumen_equipo,
)
from src.pdf_report import MAX_PAGINAS, TIPOS, fuente_informe, generar_informe_pdf

JEFE = USUARIOS_DEMO[0]
TPA_1, TPA_2 = USUARIOS_DEMO[1], USUARIOS_DEMO[2]


@pytest.fixture
def repo(tmp_path):
    return RepositorioLocal(tmp_path / "fase2.json")


def test_modo_local_se_crea_con_12_pacientes_de_demostracion(repo):
    pacientes = repo.listar_pacientes()
    assert len(pacientes) == 12
    for p in pacientes:
        assert p["nombre"] and p["rut"] and p["telefono"]
        assert p["ml"]["riesgo"] in ("Bajo", "Medio", "Alto")
        assert len(p["clinico"]) == 19
    assert {riesgo for riesgo in (p["ml"]["riesgo"] for p in pacientes)} == {"Bajo", "Medio", "Alto"}


def test_sin_credenciales_usa_modo_local(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "RUTA_CREDENCIALES", tmp_path / "no_existe.json")
    monkeypatch.delenv("FASE2_FORZAR_LOCAL", raising=False)
    r = obtener_repositorio(tmp_path / "otra.json")
    assert r.modo == "local" and (tmp_path / "otra.json").exists()


def test_ruts_de_demostracion_tienen_digito_verificador_valido(repo):
    for p in repo.listar_pacientes():
        cuerpo, dv = p["rut"].replace(".", "").split("-")
        assert digito_verificador(int(cuerpo)) == dv


def test_buscar_por_nombre_sin_tildes_rut_e_id(repo):
    assert [p["id"] for p in repo.buscar("munoz")] == ["P2-0002"]
    assert [p["id"] for p in repo.buscar("6234918")] == ["P2-0002"]
    assert [p["id"] for p in repo.buscar("p2-0002")] == ["P2-0002"]
    assert repo.buscar("contreras", asignado_a=TPA_2["id"]) == []  # solo dentro de sus asignados


def test_asignar_y_actualizar_seguimiento_deja_bitacora(repo):
    p = repo.asignar("P2-0008", TPA_1["id"], JEFE)
    assert p["seguimiento"]["asignado_a"] == TPA_1["id"]
    p = repo.actualizar_seguimiento("P2-0008", {"llamada_realizada": True, "retiro_farmacos": "Retirado",
                                                "observaciones": "Sin síntomas"}, TPA_1, "Control el lunes")
    seg = p["seguimiento"]
    assert seg["fecha_contacto"] and seg["estado"] == "Contactado" and seg["retiro_farmacos"] == "Retirado"
    ultima = p["bitacora"][-1]
    assert ultima["autor_id"] == TPA_1["id"] and "Control el lunes" in ultima["detalle"]
    assert repo.obtener_paciente("P2-0008")["seguimiento"]["observaciones"] == "Sin síntomas"  # persistido


def test_post_alta_no_modifica_pacientes_ajenos(repo):
    with pytest.raises(PermissionError):
        repo.actualizar_seguimiento("P2-0001", {"estado": "Cerrado"}, TPA_2)  # asignado a tpa-01


def test_crear_paciente_y_registrar_evaluacion(repo):
    clinico = repo.obtener_paciente("P2-0006")["clinico"]
    p = repo.crear_paciente(nuevo_paciente("Paciente Prueba", "1-9", "+56 9 0000 0000", clinico), JEFE)
    assert p["id"] == "P2-0013" and repo.existe_rut("1-9")
    repo.asignar(p["id"], TPA_1["id"], JEFE)
    ml = {"probabilidad": 0.5, "riesgo": "Alto", "alerta": True, "umbral": 0.414, "observacion": "",
          "fecha_evaluacion": "2026-11-29T10:00", "top_factores": []}
    p = repo.registrar_evaluacion(p["id"], ml, TPA_1)
    assert p["ml"]["riesgo"] == "Alto" and p["bitacora"][-1]["accion"] == "Evaluación ML"


def test_estado_de_plazo():
    alta = datetime(2026, 11, 1, 10, 0)
    p = nuevo_paciente("X", "", "", {}, fecha_alta=alta, ml={"riesgo": "Alto"})
    assert estado_plazo(p, alta + timedelta(hours=10)) == "En plazo"
    assert estado_plazo(p, alta + timedelta(days=3)) == "Vencido"
    p["seguimiento"]["fecha_contacto"] = (alta + timedelta(hours=20)).isoformat()
    assert estado_plazo(p) == "A tiempo"
    p["seguimiento"]["fecha_contacto"] = (alta + timedelta(days=4)).isoformat()
    assert estado_plazo(p) == "Fuera de plazo"


def test_kpis_y_resumen_del_equipo_cuadran():
    pacientes = pacientes_demo()
    k = calcular_kpis(pacientes)
    assert k["en_seguimiento"] == sum(p["seguimiento"]["estado"] != "Cerrado" for p in pacientes)
    assert 0 <= k["pct_a_tiempo"] <= 1
    assert k["contactados_a_tiempo"] <= k["contactos_exigibles"]
    equipo = resumen_equipo(pacientes, USUARIOS_DEMO)
    assert [f["trabajador_id"] for f in equipo] == ["tpa-01", "tpa-02", "tpa-03"]
    assert sum(f["asignados"] for f in equipo) == sum(bool(p["seguimiento"]["asignado_a"]) for p in pacientes)


def test_demo_reparte_altas_en_los_ultimos_tres_meses_con_estados_variados():
    ref = datetime(2026, 11, 29, 15, 0)
    pacientes = pacientes_demo(ref)
    dias = [(ref - a_fecha(p["fecha_alta"])).days for p in pacientes]
    assert min(dias) == 0 and 80 <= max(dias) <= 92          # cubre ~3 meses hacia atrás
    meses = {a_fecha(p["fecha_alta"]).strftime("%Y-%m") for p in pacientes}
    assert len(meses) >= 3
    assert {p["seguimiento"]["estado"] for p in pacientes} == set(fs.ESTADOS)
    for p, d in zip(pacientes, dias):  # un seguimiento de más de 30 días ya debe estar cerrado
        if d > 30:
            assert p["seguimiento"]["estado"] == "Cerrado"
    # cada trabajador tiene casos y hay al menos un paciente sin responsable
    asignados = {p["seguimiento"]["asignado_a"] for p in pacientes}
    assert {"tpa-01", "tpa-02", "tpa-03", None} <= asignados


def _paciente_prueba(riesgo, estado="Pendiente", contacto=False, asignado=None, readmitido="Sin información",
                     alta="2026-11-20T10:00:00"):
    p = nuevo_paciente("Paciente Prueba", "1-9", "+56 9 0000 0000", {}, fecha_alta=alta,
                       ml={"riesgo": riesgo, "probabilidad": 0.5} if riesgo else None)
    p["seguimiento"].update(estado=estado, asignado_a=asignado, readmitido=readmitido,
                            fecha_contacto="2026-11-21T10:00:00" if contacto else None)
    return p


def test_kpis_del_semaforo():
    pacientes = [
        _paciente_prueba("Alto"),                                        # riesgo alto sin contactar
        _paciente_prueba("Alto", "Contactado", contacto=True),
        _paciente_prueba("Medio", "Cerrado", contacto=True, readmitido="No"),
        _paciente_prueba("Alto", "Cerrado", contacto=True, readmitido="Sí"),
    ]
    k = calcular_kpis(pacientes, datetime(2026, 11, 29))
    assert k["alto_sin_contactar"] == 1
    assert k["cerrados"] == 2 and k["cerrados_sin_reingreso"] == 1
    assert k["readmitidos"] == 1
    k0 = calcular_kpis(pacientes[1:], datetime(2026, 11, 29))
    assert k0["alto_sin_contactar"] == 0


def test_carga_por_trabajador_clasifica_cada_caso_una_vez():
    pacientes = [
        _paciente_prueba("Alto", asignado="tpa-01"),
        _paciente_prueba("Bajo", asignado="tpa-01"),
        _paciente_prueba("Medio", "Contactado", contacto=True, asignado="tpa-02"),
        _paciente_prueba("Bajo", "Cerrado", contacto=True, asignado="tpa-02", readmitido="No"),
        _paciente_prueba("Alto"),
    ]
    filas = {f["trabajador"]: f for f in fs.carga_por_trabajador(pacientes, USUARIOS_DEMO)}
    assert list(filas) == ["Javiera Rojas", "Matías Soto", "Camila Herrera", fs.SIN_ASIGNAR]
    assert filas["Javiera Rojas"]["Riesgo alto sin contactar"] == 1
    assert filas["Javiera Rojas"]["Pendientes de llamada"] == 1
    assert filas["Matías Soto"]["Contactados"] == 1 and filas["Matías Soto"]["Cerrados"] == 1
    assert filas[fs.SIN_ASIGNAR]["Riesgo alto sin contactar"] == 1
    for f in filas.values():
        assert sum(f[c] for c in fs.CATEGORIAS_CARGA) == f["total"]
    assert sum(f["total"] for f in filas.values()) == len(pacientes)
    sin_huérfanos = fs.carga_por_trabajador(pacientes[:4], USUARIOS_DEMO)
    assert fs.SIN_ASIGNAR not in [f["trabajador"] for f in sin_huérfanos]


def test_evolucion_altas_por_mes_y_semana_rellena_periodos_vacios():
    pacientes = [
        _paciente_prueba("Alto", alta="2026-09-03T10:00:00", readmitido="Sí"),
        _paciente_prueba("Bajo", alta="2026-11-24T10:00:00"),
        _paciente_prueba("Alto", alta="2026-11-27T10:00:00"),
    ]
    ref = datetime(2026, 11, 29, 12, 0)
    meses = fs.evolucion_altas(pacientes, "mes", ref)
    assert [m["etiqueta"] for m in meses] == ["sep 2026", "oct 2026", "nov 2026"]
    assert [m["altas"] for m in meses] == [1, 0, 2]
    assert [m["riesgo_alto"] for m in meses] == [1, 0, 1]
    assert [m["reingresos"] for m in meses] == [1, 0, 0]
    semanas = fs.evolucion_altas(pacientes, "semana", ref)
    assert semanas[0]["inicio"].weekday() == 0 and semanas[0]["etiqueta"] == "31 ago"
    assert semanas[-1]["etiqueta"] == "23 nov" and semanas[-1]["altas"] == 2
    assert sum(s["altas"] for s in semanas) == 3
    assert all((b["inicio"] - a["inicio"]).days == 7 for a, b in zip(semanas, semanas[1:]))
    assert fs.evolucion_altas([], "mes", ref) == []
    with pytest.raises(ValueError):
        fs.evolucion_altas(pacientes, "dia", ref)


def test_cobertura_por_riesgo_separa_contactados_y_pendientes():
    pacientes = [
        _paciente_prueba("Alto"), _paciente_prueba("Alto"),
        _paciente_prueba("Alto", "Contactado", contacto=True),
        _paciente_prueba("Medio", "Cerrado"),          # cerrado cuenta como contactado
        _paciente_prueba(None),                         # sin evaluar: fuera del gráfico
    ]
    filas = {f["riesgo"]: f for f in fs.cobertura_por_riesgo(pacientes)}
    assert list(filas) == ["Bajo", "Medio", "Alto"]
    assert (filas["Alto"]["contactados"], filas["Alto"]["pendientes"]) == (1, 2)
    assert (filas["Medio"]["contactados"], filas["Medio"]["pendientes"]) == (1, 0)
    assert filas["Bajo"]["total"] == 0


@pytest.mark.parametrize("tipo", list(TIPOS))
def test_pdf_se_genera_para_cada_tipo(repo, tipo):
    datos = generar_informe_pdf(repo.obtener_paciente("P2-0001"), tipo=tipo, usuarios=USUARIOS_DEMO)
    assert datos.startswith(b"%PDF") and len(datos) > 2000


def test_ficha_completa_incluye_mas_que_el_resumen(repo):
    p = repo.obtener_paciente("P2-0001")
    resumen = generar_informe_pdf(p, "resumen", USUARIOS_DEMO)
    completa = generar_informe_pdf(p, "completa", USUARIOS_DEMO)
    assert len(completa) > len(resumen)


def test_pdf_de_paciente_sin_registro_ni_evaluacion():
    p = nuevo_paciente("", "", "", {})
    p["seguimiento"] = None
    assert generar_informe_pdf(p, "completa").startswith(b"%PDF")


def test_pdf_rechaza_tipo_desconocido(repo):
    with pytest.raises(ValueError):
        generar_informe_pdf(repo.obtener_paciente("P2-0001"), tipo="otro")


# ---------------------------------------------------------------------------
# Formato editorial del informe PDF: límite de páginas y fuente Arial UTF-8
# ---------------------------------------------------------------------------
TEXTO_ESPECIAL = "Íñigo Peña Muñoz — Ñuñoa · pingüino «glicemia ≥ 200 mg/dl» “control” ‘lunes’…"


def _paginas(pdf: bytes) -> int:
    """Número de páginas leído del árbol /Pages del PDF."""
    conteos = re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", pdf, flags=re.S)
    conteos += re.findall(rb"/Count\s+(\d+)[^>]*?/Type\s*/Pages\b", pdf, flags=re.S)
    assert conteos, "no se encontró el árbol de páginas en el PDF"
    return max(int(c) for c in conteos)


def _ml_demo() -> dict:
    """Evaluación fija para que las pruebas no dependan de que el modelo esté entrenado."""
    return {"probabilidad": 0.5234, "riesgo": "Alto", "alerta": True, "umbral": 0.414,
            "observacion": "", "fecha_evaluacion": "2026-11-29T10:00",
            "top_factores": [
                {"variable": "number_inpatient", "valor": "4", "contribucion": 0.4123},
                {"variable": "discharge_disposition_id", "valor": "3", "contribucion": 0.2210},
                {"variable": "number_emergency", "valor": "2", "contribucion": 0.1302},
                {"variable": "age", "valor": "[70-80)", "contribucion": -0.0811},
                {"variable": "time_in_hospital", "valor": "9", "contribucion": 0.0604},
                {"variable": "num_medications", "valor": "24", "contribucion": 0.0412}]}


def _paciente_extremo(repo) -> dict:
    """Peor caso: textos largos con caracteres especiales, muchos fármacos y bitácora extensa."""
    p = copy.deepcopy(repo.obtener_paciente("P2-0001"))
    p["ml"] = p.get("ml") or _ml_demo()
    p["nombre"] = TEXTO_ESPECIAL[:40]
    p["servicio_alta"] = "Medicina Interna · Unidad de Paciente Crónico Complejo de Ñuñoa"
    p["antecedentes"]["comorbilidades"] = [f"Comorbilidad crónica número {i} con descripción extensa"
                                           for i in range(1, 9)]
    p["farmacos"] = [{"farmaco": f"Fármaco de prueba {i}", "indicacion": "1 comprimido cada 12 h por 10 días"}
                     for i in range(1, 16)]
    p["seguimiento"]["observaciones"] = (TEXTO_ESPECIAL + " ") * 12
    base = datetime(2026, 11, 1, 9, 0)
    p["bitacora"] = [{"fecha": (base + timedelta(hours=6 * i)).isoformat(timespec="minutes"),
                      "autor_id": "tpa-01", "autor": "Javiera Rojas", "accion": "Seguimiento",
                      "detalle": f"Llamada {i}: " + TEXTO_ESPECIAL * 3} for i in range(40)]
    return p


@pytest.mark.parametrize("tipo", list(TIPOS))
def test_pdf_respeta_el_limite_de_paginas_en_pacientes_demo(repo, tipo):
    limite = MAX_PAGINAS[tipo]
    assert limite == {"resumen": 1, "completa": 2}[tipo]
    for p in repo.listar_pacientes():
        p["ml"] = p.get("ml") or _ml_demo()
        assert _paginas(generar_informe_pdf(p, tipo, USUARIOS_DEMO)) <= limite, (p["id"], tipo)


@pytest.mark.parametrize("tipo", list(TIPOS))
def test_pdf_respeta_el_limite_de_paginas_en_el_peor_caso(repo, tipo):
    datos = generar_informe_pdf(_paciente_extremo(repo), tipo, USUARIOS_DEMO, generado_por="Dra. Núñez")
    assert _paginas(datos) <= MAX_PAGINAS[tipo]


def test_resumen_ocupa_una_pagina_y_ficha_completa_mas_contenido(repo):
    p = _paciente_extremo(repo)
    assert _paginas(generar_informe_pdf(p, "resumen", USUARIOS_DEMO)) == 1
    assert _paginas(generar_informe_pdf(p, "completa", USUARIOS_DEMO)) == 2


def test_fuente_arial_unicode_disponible():
    info = fuente_informe()
    if sys.platform == "win32":  # Windows trae arial.ttf, arialbd.ttf y ariali.ttf en C:\\Windows\\Fonts
        assert info["origen"] == "Arial" and info["unicode"]
    if not info["unicode"]:
        pytest.skip("Sin Arial ni Liberation Sans en este equipo: el informe usa Helvetica (latin-1)")
    assert info["familia"] == "Arial"
    assert {"", "B", "I"} <= set(info["archivos"])


@pytest.mark.parametrize("tipo", list(TIPOS))
def test_pdf_usa_arial_sin_errores_de_caracteres_especiales(repo, tipo, caplog):
    info = fuente_informe()
    if not info["unicode"]:
        pytest.skip("Sin fuente TrueType Arial/Liberation en este equipo")
    with caplog.at_level(logging.WARNING):
        datos = generar_informe_pdf(_paciente_extremo(repo), tipo, USUARIOS_DEMO, generado_por="Dra. Núñez")
    faltantes = [r.getMessage() for r in caplog.records if "missing" in r.getMessage().lower()]
    assert not faltantes, faltantes                     # todos los glifos (tildes, ñ, ü, ≥, —) existen
    assert b"/FontFile2" in datos                        # fuente TrueType incrustada (UTF-8), no Helvetica
    assert b"/Helvetica" not in datos
    if info["origen"] == "Arial":
        assert b"Arial" in datos


# ---------------------------------------------------------------------------
# Robustez: respaldo local si falla Firestore, RUT en lote y fechas chilenas
# ---------------------------------------------------------------------------
class _FirestoreCaido:
    """Imita un cliente de Firestore sin red / sin cuota: toda consulta lanza una excepción."""

    def collection(self, *_a, **_k):
        raise ConnectionError("sin conexión a Firestore")


def test_credenciales_invalidas_usan_modo_local_sin_error(tmp_path, monkeypatch, caplog):
    monkeypatch.delenv("FASE2_FORZAR_LOCAL", raising=False)  # probar el camino de Firestore
    falsas = tmp_path / "firebase_credentials.json"
    falsas.write_text('{"type": "service_account", "project_id": "x"}', encoding="utf-8")  # incompletas
    monkeypatch.setattr(fs, "RUTA_CREDENCIALES", falsas)
    with caplog.at_level(logging.WARNING):
        r = obtener_repositorio(tmp_path / "respaldo.json")
    assert r.modo == "local" and r.motivo
    assert len(r.listar_pacientes()) == 12
    assert any("modo local" in m.getMessage() for m in caplog.records)


def test_firestore_que_falla_al_iniciar_no_bota_la_app(tmp_path, monkeypatch):
    monkeypatch.delenv("FASE2_FORZAR_LOCAL", raising=False)  # probar el camino de Firestore
    monkeypatch.setattr(fs, "RUTA_CREDENCIALES", tmp_path / "firebase_credentials.json")
    fs.RUTA_CREDENCIALES.write_text("{}", encoding="utf-8")

    def iniciar_caido(*_a, **_k):
        raise TimeoutError("sin internet")
    monkeypatch.setattr(fs, "RepositorioFirestore", iniciar_caido)
    r = obtener_repositorio(tmp_path / "respaldo.json")
    assert r.modo == "local" and "TimeoutError" in r.motivo


def test_firestore_que_falla_en_plena_sesion_cambia_a_local(tmp_path, caplog):
    r = RepositorioFirestore(db=_FirestoreCaido(), ruta_respaldo=tmp_path / "respaldo.json",
                             probar_conexion=False)
    assert r.modo == "firestore"
    with caplog.at_level(logging.WARNING):
        pacientes = r.listar_pacientes()            # la consulta falla -> respaldo local
    assert len(pacientes) == 12 and r.modo == "local" and "ConnectionError" in r.motivo
    assert any("modo local" in m.getMessage() for m in caplog.records)
    # El resto de operaciones sigue funcionando sobre el JSON local.
    assert r.obtener_paciente("P2-0001")["id"] == "P2-0001"
    assert len(r.listar_pacientes(asignado_a=TPA_1["id"])) >= 1
    p = r.asignar("P2-0008", TPA_1["id"], JEFE)
    assert RepositorioLocal(tmp_path / "respaldo.json").obtener_paciente("P2-0008")["seguimiento"][
        "asignado_a"] == TPA_1["id"] == p["seguimiento"]["asignado_a"]


def test_ruts_de_un_lote_se_leen_una_sola_vez(repo, monkeypatch):
    lecturas = []
    original = repo._todos
    monkeypatch.setattr(repo, "_todos", lambda: lecturas.append(1) or original())
    ruts = repo.ruts_existentes()
    assert len(lecturas) == 1
    rut_demo = repo.obtener_paciente("P2-0002")["rut"]
    lecturas.clear()
    for consulta in [rut_demo, rut_demo.replace(".", ""), "1-9", "", "11.111.111-1"] * 20:  # 100 filas
        repo.existe_rut(consulta, ruts)
    assert lecturas == []                            # ninguna lectura extra durante el lote
    assert repo.existe_rut(rut_demo, ruts) and repo.existe_rut(rut_demo.replace(".", "").replace("-", ""), ruts)
    assert not repo.existe_rut("1-9", ruts) and not repo.existe_rut("", ruts)
    assert repo.existe_rut(rut_demo)                 # sin el conjunto sigue funcionando (una lectura)


@pytest.mark.parametrize("texto", ["2026-11-03", "03-11-2026", "03/11/2026", " 03-11-2026 ",
                                   "2026/11/03", "2026-11-03T00:00"])
def test_fechas_iso_y_formato_chileno(texto):
    assert a_fecha(texto) == datetime(2026, 11, 3)


def test_fechas_chilenas_con_hora_y_valores_invalidos():
    assert a_fecha("03-11-2026 14:30") == datetime(2026, 11, 3, 14, 30)
    assert a_fecha("03/11/2026 14:30") == datetime(2026, 11, 3, 14, 30)
    for malo in ("", None, float("nan"), "31-02-2026", "mañana", "?"):
        assert a_fecha(malo) is None                 # sin lanzar error


def test_paciente_de_lote_con_fecha_chilena(repo):
    clinico = repo.obtener_paciente("P2-0006")["clinico"]
    p = nuevo_paciente("Lote", "2-7", "", clinico, fecha_alta="05-11-2026", ml={"riesgo": "Alto"})
    assert p["fecha_alta"] == "2026-11-05T00:00"
    assert p["seguimiento"]["plazo_contacto"] == "2026-11-07T00:00"  # riesgo alto: 2 días
    p = nuevo_paciente("Lote", "3-5", "", clinico, fecha_alta="05/11/2026")
    assert p["fecha_alta"] == "2026-11-05T00:00"


def test_las_pruebas_no_usan_firestore_real_aunque_haya_credenciales(tmp_path, monkeypatch):
    credenciales = tmp_path / "firebase_credentials.json"
    credenciales.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(fs, "RUTA_CREDENCIALES", credenciales)
    llamado = []
    monkeypatch.setattr(fs, "RepositorioFirestore", lambda *a, **k: llamado.append(1))
    r = obtener_repositorio(tmp_path / "local.json")   # conftest.py fija FASE2_FORZAR_LOCAL=1
    assert r.modo == "local" and not llamado
