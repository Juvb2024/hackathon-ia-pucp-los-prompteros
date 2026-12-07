"""Reglas de negocio del semáforo: valores de referencia y casos borde."""
import numpy as np
import pandas as pd
import pytest

import montana as M


def test_sensacion_termica_valor_de_tabla():
    # Tabla de Environment Canada: −10 °C con viento de 30 km/h ≈ −19.5 °C
    assert M.sensacion_termica(-10.0, 30 / 3.6) == pytest.approx(-19.5, abs=0.1)


@pytest.mark.parametrize("t, v", [(15.0, 10.0), (0.0, 1.0)])
def test_sensacion_termica_fuera_de_validez_devuelve_la_temperatura(t, v):
    assert M.sensacion_termica(t, v) == pytest.approx(t)    # T > 10 °C o viento ≤ 4.8 km/h


@pytest.mark.parametrize("viento, st, rh, nivel", [
    (7.9, 0, 50, "verde"), (8.0, 0, 50, "ámbar"), (12.0, 0, 50, "rojo"),
    (2, -10.0, 50, "ámbar"), (2, -20.0, 50, "rojo"), (2, 0, 95, "ámbar"),
    (12.0, -25, 99, "rojo"),                                # manda el peor criterio
])
def test_semaforo_umbrales(viento, st, rh, nivel):
    assert M.semaforo(5.0, viento, st, rh)[0] == nivel


def test_helada_avisa_sin_cambiar_el_nivel():
    nivel, motivo = M.semaforo(-1.0, 1.0, -1.0, 50)
    assert nivel == "verde" and "hielo" in motivo


def test_ajuste_altitud_enfria_y_humedece():
    t, rh = M.ajustar_altitud(5.0, 60.0, alt_celda=4000, alt_punto=4500)
    assert t == pytest.approx(5.0 - 3.25)
    assert 60 < rh <= 100


def test_ajuste_altitud_tiene_tope():
    t, _ = M.ajustar_altitud(0.0, 50.0, alt_celda=2000, alt_punto=6000)
    assert t == pytest.approx(-6.5)                         # máximo 1 km de desnivel


def test_a_lima_resta_5_horas():
    assert M.a_lima("2026120612").hour == 7


def _df(niveles, inicio="2026-12-07 00:00", huecos=()):
    horas = [h for h in range(len(niveles) + len(huecos)) if h not in huecos][:len(niveles)]
    return pd.DataFrame(dict(hora=pd.to_datetime(inicio) + pd.to_timedelta(horas, "h"), nivel=niveles))


def test_mejores_ventanas_bloque_continuo():
    df = _df(["rojo"] * 5 + ["verde"] * 4 + ["rojo"] * 3)          # verde de 5:00 a 8:59
    (a, b), = M.mejores_ventanas(df, desde=3, hasta=15)
    assert (a.hour, b.hour) == (5, 8)


def test_mejores_ventanas_un_hueco_corta_el_bloque():
    df = _df(["verde"] * 6, inicio="2026-12-07 04:00", huecos=(3,))  # falta la hora 7:00
    assert [(a.hour, b.hour) for a, b in M.mejores_ventanas(df, min_horas=3)] == [(4, 6), (8, 10)]


def test_mejores_ventanas_vacio_y_sin_verde():
    assert M.mejores_ventanas(pd.DataFrame(columns=["hora", "nivel"])) == []
    assert M.mejores_ventanas(_df(["ámbar"] * 10)) == []


def test_horario_de_salida_por_tipo():
    assert M.horario_salida(dict(tipo="Alta montaña")) == (0, 13)
    assert M.horario_salida(dict(tipo="Trekking de un día")) == (4, 15)


def test_celda_de_dentro_y_fuera():
    g = dict(wrf_lats=np.linspace(-10, -9, 70), wrf_lons=np.linspace(-78, -77, 35))
    assert M.celda_de(dict(lat=-9.5, lon=-77.5), g)[2]
    assert not M.celda_de(dict(lat=-8.0, lon=-77.5), g)[2]


def test_tabla_ruta_columnas_y_ajuste():
    Y = np.zeros((3, 70, 35, 4), np.float32); Y[..., 0] = 50; Y[..., 1] = 278.15
    t = ["2026120700", "2026120701", "2026120702"]
    df0 = M.tabla_ruta(Y, Y, t, 10, 10)
    df1 = M.tabla_ruta(Y, Y, t, 10, 10, alt_ruta=4500, alt_celda=4000)
    assert {"hora", "temp_c", "sensacion_c", "viento_kmh", "humedad", "temp_gfs_c", "nivel", "motivo"} <= set(df0.columns)
    assert df1["temp_c"].iloc[0] == pytest.approx(df0["temp_c"].iloc[0] - 3.2, abs=0.1)


def test_confianza_por_discrepancia_y_novedad():
    assert list(M.confianza([0.5, 1.5, 3.0], [1.0, 2.0, 1.0], [0, 0, 0])) == ["alta", "media", "baja"]
    assert list(M.confianza([0.5], [1.0], [3.0])) == ["media"]            # condiciones poco vistas: nunca "alta"


def test_fecha_y_miles_en_espanol():
    assert M.fecha_es(pd.Timestamp("2026-12-09 05:00")) == "mié 09/12 05:00"
    assert M.fecha_es(pd.Timestamp("2026-12-06"), hora=False) == "dom 06/12"
    assert M.miles(4703.4) == "4.703"


def test_grados_sin_menos_cero():
    assert M.grados(-0.3) == "0" and M.grados(-0.6) == "-1" and M.grados(4.5) in ("4", "5")


def test_resumen_whatsapp_corto_y_con_aviso():
    import pandas as pd
    g = pd.DataFrame({"temp_c": [2.0, -3.0], "sensacion_c": [-1.0, -9.0], "viento_kmh": [10, 25]})
    peor = {"hora": pd.Timestamp("2026-12-07 05:00"), "motivo": "bajo 0 °C: hielo en el camino"}
    linea = M.linea_dia("lun 7 dic", "✅ mejor ventana 05:00–09:59", g, peor)
    texto = M.resumen_whatsapp({"nombre": "Laguna 69", "alt": 4600}, [linea])
    assert "Laguna 69" in texto and "-3 °C" in texto and "SENAMHI" in texto and len(texto) < 600
    url = M.link_whatsapp(texto)
    assert url.startswith("https://wa.me/?text=") and " " not in url
