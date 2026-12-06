"""
Lógica de negocio para guías y andinistas: rutas, sensación térmica y semáforo por hora.
Umbrales ORIENTATIVOS (no reemplazan el criterio del guía).
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Coordenadas y altitudes APROXIMADAS de puntos clave de cada ruta (verificar antes de publicar).
RUTAS = [
    dict(nombre="Laguna 69", lat=-9.012, lon=-77.613, alt=4600, tipo="Trekking de un día"),
    dict(nombre="Lagunas de Llanganuco", lat=-9.074, lon=-77.647, alt=3850, tipo="Paseo / trekking"),
    dict(nombre="Laguna Parón", lat=-8.997, lon=-77.685, alt=4150, tipo="Paseo / trekking"),
    dict(nombre="Campo base Huascarán", lat=-9.130, lon=-77.580, alt=4200, tipo="Alta montaña"),
    dict(nombre="Laguna Churup", lat=-9.487, lon=-77.428, alt=4450, tipo="Trekking de un día"),
    dict(nombre="Quebrada Ishinca (campo base)", lat=-9.384, lon=-77.452, alt=4350, tipo="Alta montaña"),
    dict(nombre="Nevado Pastoruri", lat=-9.906, lon=-77.183, alt=5000, tipo="Glaciar / turismo"),
]

# Umbrales orientativos para salir a la montaña
VIENTO_AMBAR, VIENTO_ROJO = 8.0, 12.0          # m/s (≈ 29 y 43 km/h)
ST_AMBAR, ST_ROJO = -10.0, -20.0               # °C de sensación térmica
COLORES = {"verde": "#2e9e5b", "ámbar": "#e0a106", "rojo": "#d64541"}


def a_lima(t_utc):
    return datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)


def sensacion_termica(t_c, v_ms):
    """Índice de enfriamiento por viento (fórmula de Environment Canada / NWS); válido con T ≤ 10 °C y viento > 4.8 km/h."""
    v_kmh = np.asarray(v_ms) * 3.6
    wc = 13.12 + 0.6215 * t_c - 11.37 * v_kmh ** 0.16 + 0.3965 * t_c * v_kmh ** 0.16
    return np.where((t_c <= 10) & (v_kmh > 4.8), wc, t_c)


def semaforo(t_c, viento, st, rh):
    nivel, motivos = "verde", []
    def sube(n, m):
        nonlocal nivel
        orden = ["verde", "ámbar", "rojo"]
        if orden.index(n) > orden.index(nivel): nivel = n
        motivos.append(m)
    if viento >= VIENTO_ROJO: sube("rojo", f"viento fuerte {viento*3.6:.0f} km/h")
    elif viento >= VIENTO_AMBAR: sube("ámbar", f"viento {viento*3.6:.0f} km/h")
    if st <= ST_ROJO: sube("rojo", f"sensación térmica {st:.0f} °C")
    elif st <= ST_AMBAR: sube("ámbar", f"sensación térmica {st:.0f} °C")
    if t_c < 0: motivos.append("bajo 0 °C: hielo en el camino")
    if rh >= 95: sube("ámbar", "humedad muy alta: posible neblina")
    return nivel, "; ".join(motivos) if motivos else "condiciones favorables"


def celda_de(ruta, grid):
    i = int(np.abs(grid["wrf_lats"] - ruta["lat"]).argmin())
    j = int(np.abs(grid["wrf_lons"] - ruta["lon"]).argmin())
    dentro = (grid["wrf_lats"].min() <= ruta["lat"] <= grid["wrf_lats"].max()
              and grid["wrf_lons"].min() <= ruta["lon"] <= grid["wrf_lons"].max())
    return i, j, dentro


LAPSE = 0.0065   # K/m: tasa estándar de enfriamiento con la altura


def tabla_ruta(Y_mod, Y_gfs, times, i, j, alt_ruta=None, alt_celda=None):
    """Serie horaria en el punto de la ruta: modelo (3 km) vs GFS interpolado (27 km).
    La celda de 3 km representa una altura promedio; si el punto clave de la ruta está más alto
    (p. ej. un paso a 4600 m en una celda de 4200 m), se ajusta la temperatura por altitud."""
    ajuste = 0.0 if alt_ruta is None or alt_celda is None else -LAPSE * (alt_ruta - alt_celda)
    rows = []
    for k, t in enumerate(times):
        rh, T, u, v = Y_mod[k, i, j]
        t_c = T - 273.15 + ajuste; vel = float(np.hypot(u, v)); st = float(sensacion_termica(t_c, vel))
        nivel, motivo = semaforo(t_c, vel, st, rh)
        rows.append(dict(hora=a_lima(t), temp_c=round(float(t_c), 1), sensacion_c=round(st, 1),
                         viento_kmh=round(vel * 3.6), humedad=round(float(rh)),
                         temp_gfs_c=round(float(Y_gfs[k, i, j, 1] - 273.15), 1),
                         viento_gfs_kmh=round(float(np.hypot(*Y_gfs[k, i, j, 2:])) * 3.6),
                         nivel=nivel, motivo=motivo))
    return pd.DataFrame(rows)


def horario_salida(ruta):
    """Alta montaña: se sale de madrugada (desde la medianoche); trekking: desde las 4 a. m."""
    return (0, 13) if ruta["tipo"] == "Alta montaña" else (4, 15)


def mejores_ventanas(df, desde=3, hasta=15, min_horas=3):
    """Bloques de horas seguidas en verde dentro del horario típico de salida (hora de Lima)."""
    ok = (df["nivel"] == "verde") & df["hora"].dt.hour.between(desde, hasta)
    bloques, ini = [], None
    for k, flag in enumerate(ok.tolist() + [False]):
        if flag and ini is None: ini = k
        if not flag and ini is not None:
            if k - ini >= min_horas: bloques.append((df["hora"].iloc[ini], df["hora"].iloc[k - 1]))
            ini = None
    return bloques
