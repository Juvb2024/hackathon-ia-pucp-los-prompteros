"""
Pruebas de estrés: le damos a propósito datos malos o raros para comprobar que el producto
nunca muestra un pronóstico falso sin avisar.
"""
import os
import time
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import modelo

APP = str(Path(__file__).resolve().parent.parent / "app" / "app.py")
T = [f"20261207{h:02d}" for h in range(6)]


def gfs(n=6, seed=0):
    return (np.random.default_rng(seed).normal(size=(n, 17, 13, 4)) * [5, 2, 2, 2] + [70, 280, 2, 1]).astype(np.float32)


# ---------------- Control de calidad del GFS ----------------
def test_hora_con_dato_vacio_se_omite_y_avisa():
    X = gfs(); X[3, 5, 5, 1] = np.nan
    X2, t2, avisos = modelo.validar_gfs(X, T)
    assert len(X2) == 5 and T[3] not in t2 and np.isfinite(X2).all()
    assert any("incompletos" in a for a in avisos)


def test_temperatura_en_celsius_se_rechaza():
    X = gfs(); X[..., 1] -= 273.15
    with pytest.raises(modelo.DatosInvalidos, match="°C"):
        modelo.validar_gfs(X, T)


def test_viento_absurdo_se_rechaza():
    X = gfs(); X[..., 2] = 80.0
    with pytest.raises(modelo.DatosInvalidos, match="U"):
        modelo.validar_gfs(X, T)


def test_pocos_valores_fuera_de_rango_se_recortan_con_aviso():
    X = gfs(); X[0, 0, 0, 0] = 104.0                # humedad apenas imposible en un punto
    X2, _, avisos = modelo.validar_gfs(X, T)
    assert X2[..., 0].max() <= 100 and any("RH" in a for a in avisos)


def test_horas_desordenadas_y_repetidas():
    X = gfs(); Xr = np.concatenate([X[::-1], X[-1:] + 1])
    tr = T[::-1] + [T[-1]]
    X2, t2, avisos = modelo.validar_gfs(Xr, tr)
    assert list(t2) == T                             # ordenadas y sin repetir
    assert np.allclose(X2[-1], X[-1] + 1)            # de la hora repetida queda la última versión
    assert any("repetida" in a for a in avisos)


@pytest.mark.parametrize("X, t", [(np.zeros((0, 17, 13, 4), np.float32), []),
                                  (np.zeros((3, 17, 12, 4), np.float32), T[:3]),
                                  (np.full((2, 17, 13, 4), np.nan, np.float32), T[:2])])
def test_entradas_imposibles_se_rechazan(X, t):
    with pytest.raises(modelo.DatosInvalidos):
        modelo.validar_gfs(X, t)


def test_prediccion_siempre_finita_tras_el_control(entorno):
    X = gfs(); X[2, 0, 0, 3] = np.inf
    Xv, tv, _ = modelo.validar_gfs(X, T)
    Y = modelo.Downscaler().predecir(modelo.ventanas(Xv, tv), tv)
    assert np.isfinite(Y).all()


# ---------------- La app frente a fallas del mundo real ----------------
@pytest.fixture(autouse=True)
def sin_cache():
    st.cache_resource.clear(); st.cache_data.clear()
    yield
    st.cache_resource.clear(); st.cache_data.clear()


@pytest.fixture()
def sin_internet(monkeypatch):
    import gfs_forecast
    def caido(*a, **k):
        raise ConnectionError("Open-Meteo no responde")
    monkeypatch.setattr(gfs_forecast, "_fetch_chunk", caido)


def _cache(entorno, X, t, viejo=False):
    np.savez_compressed(entorno["cache"], X=X, times=np.asarray(t))
    if viejo:
        antes = time.time() - 10 * 3600
        os.utime(entorno["cache"], (antes, antes))


def test_sin_internet_usa_la_cache_vieja_y_avisa(entorno, sin_internet):
    d = np.load(entorno["cache"]); _cache(entorno, d["X"], d["times"], viejo=True)
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert any("última descarga" in w.value for w in at.warning)


def test_cache_danada_y_sin_internet_da_error_claro(entorno, sin_internet):
    Path(entorno["cache"]).write_bytes(b"esto no es un npz")
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.error and "No pudimos obtener" in at.error[0].value
    assert not Path(entorno["cache"]).exists()       # la caché dañada se borra para la próxima vez


def test_pronostico_en_celsius_no_se_muestra(entorno, sin_internet):
    d = np.load(entorno["cache"]); X = d["X"].copy(); X[..., 1] -= 273.15
    _cache(entorno, X, d["times"])
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert at.error and "control de calidad" in at.error[0].value


def test_pronostico_de_pocas_horas_no_rompe_la_app(entorno, sin_internet):
    d = np.load(entorno["cache"])
    _cache(entorno, d["X"][:4], d["times"][:4])      # 2 de historia + 2 horas de pronóstico
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]


def test_horas_con_huecos_en_la_cache(entorno, sin_internet):
    d = np.load(entorno["cache"]); X = d["X"].copy(); X[10:13, 3, 3, 0] = np.nan
    _cache(entorno, X, d["times"])
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception
    assert any("incompletos" in w.value for w in at.warning)


def test_todo_en_rojo_no_rompe_el_veredicto(entorno, sin_internet):
    d = np.load(entorno["cache"]); X = d["X"].copy(); X[..., 2] = 25.0   # viento fuerte en todas partes
    _cache(entorno, X, d["times"])
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
