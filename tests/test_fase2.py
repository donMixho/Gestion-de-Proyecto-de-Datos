"""
Pruebas de la Fase 2: persistencia (src/firebase_service.py) e informe PDF (src/pdf_report.py).

Todas usan una base local temporal; no tocan data/fase2_pacientes.json ni Firestore.
"""
from datetime import datetime, timedelta

import pytest

from src.firebase_service import (
    USUARIOS_DEMO, RepositorioLocal, calcular_kpis, digito_verificador, estado_plazo,
    nuevo_paciente, obtener_repositorio, pacientes_demo, resumen_equipo,
)
from src.pdf_report import TIPOS, generar_informe_pdf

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


def test_sin_credenciales_usa_modo_local(tmp_path):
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
    p = repo.asignar("P2-0009", TPA_1["id"], JEFE)
    assert p["seguimiento"]["asignado_a"] == TPA_1["id"]
    p = repo.actualizar_seguimiento("P2-0009", {"llamada_realizada": True, "retiro_farmacos": "Retirado",
                                                "observaciones": "Sin síntomas"}, TPA_1, "Control el lunes")
    seg = p["seguimiento"]
    assert seg["fecha_contacto"] and seg["estado"] == "Contactado" and seg["retiro_farmacos"] == "Retirado"
    ultima = p["bitacora"][-1]
    assert ultima["autor_id"] == TPA_1["id"] and "Control el lunes" in ultima["detalle"]
    assert repo.obtener_paciente("P2-0009")["seguimiento"]["observaciones"] == "Sin síntomas"  # persistido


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
