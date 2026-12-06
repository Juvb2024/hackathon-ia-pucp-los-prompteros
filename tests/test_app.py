"""Prueba de humo de la app completa (Streamlit) con pesos y pronóstico falsos: carga, calcula y cambia de ruta."""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import test_modelo_v2

notebook_y_modelos = test_modelo_v2.notebook_y_modelos      # fixture compartida: modelos v2 generados con el notebook

APP = str(Path(__file__).resolve().parent.parent / "app" / "app.py")


@pytest.fixture(autouse=True)
def sin_cache():
    """Cada prueba arranca la app desde cero (Streamlit guarda el modelo y el pronóstico entre ejecuciones)."""
    st.cache_resource.clear(); st.cache_data.clear()
    yield
    st.cache_resource.clear(); st.cache_data.clear()


def test_app_corre_de_punta_a_punta(entorno):
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value.startswith("🏔️ Ruta Segura")
    assert len(at.metric) == 3
    for nombre in at.selectbox[0].options:
        at.selectbox[0].select(nombre).run()
        assert not at.exception, (nombre, [e.value for e in at.exception])


def test_sin_pesos_muestra_error_amigable(entorno):
    for f in entorno["models"].glob("*.pt"):
        f.unlink()
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.error and "no puede arrancar" in at.error[0].value


def test_app_usa_la_mezcla_v2_si_estan_sus_pesos(entorno, monkeypatch, request):
    """Con los archivos v2 en models/, la app carga la mezcla final y muestra la confianza sin errores."""
    d = request.getfixturevalue("notebook_y_modelos")
    import shutil
    for f in d["models"].iterdir():
        if f.name.startswith("v2_"):
            shutil.copy(f, entorno["models"] / f.name)
    shutil.copy(d["models"] / "grid.npz", entorno["models"] / "grid.npz")
    at = AppTest.from_file(APP, default_timeout=240).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("v2" in c.value for c in at.caption)
