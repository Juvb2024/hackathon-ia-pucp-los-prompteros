"""
Lógica de negocio para guías y andinistas: rutas, ajuste a la altitud del punto clave,
sensación térmica y semáforo por hora. Umbrales ORIENTATIVOS: no reemplazan el criterio del guía.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

# Coordenadas y altitudes APROXIMADAS del punto clave de cada ruta (verificar antes de publicar).
RUTAS = [
    dict(nombre="Laguna 69", lat=-9.012, lon=-77.613, alt=4600, tipo="Trekking de un día"),
    dict(nombre="Lagunas de Llanganuco", lat=-9.074, lon=-77.647, alt=3850, tipo="Paseo / trekking"),
    dict(nombre="Laguna Parón", lat=-8.997, lon=-77.685, alt=4150, tipo="Paseo / trekking"),
    dict(nombre="Campo base Huascarán", lat=-9.130, lon=-77.580, alt=4200, tipo="Alta montaña"),
    dict(nombre="Laguna Churup", lat=-9.487, lon=-77.428, alt=4450, tipo="Trekking de un día"),
    dict(nombre="Quebrada Ishinca (campo base)", lat=-9.384, lon=-77.452, alt=4350, tipo="Alta montaña"),
    dict(nombre="Nevado Pastoruri", lat=-9.906, lon=-77.183, alt=5000, tipo="Glaciar / turismo"),
]

# Umbrales orientativos
VIENTO_AMBAR, VIENTO_ROJO = 8.0, 12.0          # m/s (≈ 29 y 43 km/h)
ST_AMBAR, ST_ROJO = -10.0, -20.0               # °C de sensación térmica
RH_NEBLINA = 95.0                              # % de humedad relativa
LAPSE = -0.0065                                # K por metro (atmósfera estándar) para ir de la celda de 3 km al punto clave
MAX_AJUSTE_M = 1000                            # no extrapolamos más de 1 km de desnivel
NIVELES = ["verde", "ámbar", "rojo"]
COLORES = {"verde": "#2e9e5b", "ámbar": "#e0a106", "rojo": "#d64541"}


def a_lima(t_utc):
    """'YYYYMMDDHH' en UTC -> datetime en hora de Lima (UTC-5; Perú no usa horario de verano)."""
    return datetime.strptime(str(t_utc), "%Y%m%d%H") - timedelta(hours=5)


DIAS = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]


def fecha_es(dt, hora=True):
    """'mié 09/12 05:00' (o sin hora): no depende del idioma del servidor."""
    dt = pd.Timestamp(dt)
    return f"{DIAS[dt.weekday()]} {dt:%d/%m}" + (f" {dt:%H}:00" if hora else "")


def grados(x):
    """Redondea sin mostrar '-0' (−0.3 °C se muestra como 0 °C)."""
    return f"{int(round(float(x))) or 0}"


def miles(n):
    """4703 -> '4.703' (separador de miles peruano, sin tocar el resto del texto)."""
    return f"{n:,.0f}".replace(",", ".")


def esat(t_c):
    """Presión de vapor de saturación (hPa), fórmula de Magnus."""
    return 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))


def ajustar_altitud(t_c, rh, alt_celda, alt_punto):
    """
    La celda de 3 km tiene una altitud media; el punto clave de la ruta puede estar más arriba o más abajo.
    Corrige la temperatura con la tasa estándar (−6.5 °C/km) y recalcula la humedad relativa conservando
    el vapor de agua (si el aire se enfría sin perder agua, su humedad relativa sube).
    """
    dz = float(np.clip(alt_punto - alt_celda, -MAX_AJUSTE_M, MAX_AJUSTE_M))
    t2 = t_c + LAPSE * dz
    rh2 = np.clip(rh * esat(t_c) / esat(t2), 0, 100)
    return t2, rh2


def sensacion_termica(t_c, v_ms):
    """Índice de enfriamiento por viento (Environment Canada / NWS). Solo vale con T ≤ 10 °C y viento > 4.8 km/h."""
    t_c = np.asarray(t_c, dtype=float)
    v_kmh = np.asarray(v_ms, dtype=float) * 3.6
    wc = 13.12 + 0.6215 * t_c - 11.37 * v_kmh ** 0.16 + 0.3965 * t_c * v_kmh ** 0.16
    return np.where((t_c <= 10) & (v_kmh > 4.8), wc, t_c)


def semaforo(t_c, viento, st, rh):
    """Nivel (verde/ámbar/rojo) y motivos legibles. Manda el peor criterio."""
    nivel, motivos = "verde", []

    def sube(n, m):
        nonlocal nivel
        if NIVELES.index(n) > NIVELES.index(nivel):
            nivel = n
        motivos.append(m)

    if viento >= VIENTO_ROJO: sube("rojo", f"viento fuerte {viento * 3.6:.0f} km/h")
    elif viento >= VIENTO_AMBAR: sube("ámbar", f"viento {viento * 3.6:.0f} km/h")
    if st <= ST_ROJO: sube("rojo", f"sensación térmica {st:.0f} °C")
    elif st <= ST_AMBAR: sube("ámbar", f"sensación térmica {st:.0f} °C")
    if rh >= RH_NEBLINA: sube("ámbar", "humedad muy alta: posible neblina")
    if t_c < 0: motivos.append("bajo 0 °C: hielo en el camino")
    return nivel, "; ".join(motivos) if motivos else "condiciones favorables"


NOVEDAD_UMBRAL = 2.5          # desvíos del promedio del dominio respecto de lo visto al entrenar


def confianza(dif_T, dif_V, novedad):
    """
    Confianza por hora a partir de cuánto discrepan los 3 modelos de la mezcla (temperatura en K, viento en m/s)
    y de si el GFS trae condiciones poco vistas en el entrenamiento. Orientativo.
    """
    dif_T, dif_V, novedad = (np.asarray(a, dtype=float) for a in (dif_T, dif_V, novedad))
    nivel = np.where((dif_T < 1.0) & (dif_V < 1.5), 2, np.where((dif_T < 2.0) & (dif_V < 3.0), 1, 0))
    nivel = np.where(novedad > NOVEDAD_UMBRAL, np.minimum(nivel, 1), nivel)
    return np.array(["baja", "media", "alta"])[nivel]


def celda_de(ruta, grid):
    """Celda de 3 km más cercana al punto clave y si cae dentro del dominio del modelo."""
    i = int(np.abs(grid["wrf_lats"] - ruta["lat"]).argmin())
    j = int(np.abs(grid["wrf_lons"] - ruta["lon"]).argmin())
    dentro = (grid["wrf_lats"].min() <= ruta["lat"] <= grid["wrf_lats"].max()
              and grid["wrf_lons"].min() <= ruta["lon"] <= grid["wrf_lons"].max())
    return i, j, dentro


def tabla_ruta(Y_mod, Y_gfs, times, i, j, alt_ruta=None, alt_celda=None):
    """Serie horaria en el punto clave: modelo (3 km, ajustado a la altitud del punto) vs GFS (27 km).
    La celda de 3 km representa una altura promedio; si el punto clave de la ruta está más alto
    (p. ej. un paso a 4600 m en una celda de 4200 m), se ajustan temperatura y humedad."""
    rows = []
    for k, t in enumerate(times):
        rh, T, u, v = (float(a) for a in Y_mod[k, i, j])
        t_c = T - 273.15
        if alt_ruta is not None and alt_celda is not None:
            t_c, rh = ajustar_altitud(t_c, rh, alt_celda, alt_ruta)
            t_c, rh = float(t_c), float(rh)
        vel = float(np.hypot(u, v)); st = float(sensacion_termica(t_c, vel))
        nivel, motivo = semaforo(t_c, vel, st, rh)
        rows.append(dict(hora=a_lima(t), temp_c=round(t_c, 1), sensacion_c=round(st, 1),
                         viento_kmh=round(vel * 3.6), humedad=round(float(rh)),
                         temp_gfs_c=round(float(Y_gfs[k, i, j, 1] - 273.15), 1),
                         viento_gfs_kmh=round(float(np.hypot(*Y_gfs[k, i, j, 2:])) * 3.6),
                         nivel=nivel, motivo=motivo))
    return pd.DataFrame(rows)


def horario_salida(ruta):
    """Alta montaña: se sale de madrugada (desde la medianoche); trekking: desde las 4 a. m."""
    return (0, 13) if ruta["tipo"] == "Alta montaña" else (4, 15)


def mejores_ventanas(df, desde=3, hasta=15, min_horas=3):
    """Bloques de horas SEGUIDAS en verde dentro del horario típico de salida (hora de Lima)."""
    if df.empty:
        return []
    ok = (df["nivel"] == "verde") & df["hora"].dt.hour.between(desde, hasta)
    seguidas = df["hora"].diff().dt.total_seconds().fillna(3600).eq(3600)   # un hueco de horas corta el bloque
    bloques, ini = [], None
    for k in range(len(df) + 1):
        flag = k < len(df) and bool(ok.iloc[k]) and (ini is None or bool(seguidas.iloc[k]))
        if flag and ini is None:
            ini = k
        elif not flag and ini is not None:
            if k - ini >= min_horas:
                bloques.append((df["hora"].iloc[ini], df["hora"].iloc[k - 1]))
            ini = k if (k < len(df) and bool(ok.iloc[k])) else None
    return bloques


# ---------------- Resumen para compartir (WhatsApp) ----------------
def linea_dia(fecha, estado, g, peor):
    """Una línea por día: veredicto + mínimos/máximos + peor momento."""
    return (f"• {fecha}: {estado}. Mín. {grados(g['temp_c'].min())} °C, sensación {grados(g['sensacion_c'].min())} °C, "
            f"viento máx. {g['viento_kmh'].max()} km/h. Peor: {peor['hora']:%H}:00 ({peor['motivo']}).")


def resumen_whatsapp(ruta, lineas):
    """Texto plano y corto para copiar o mandar por WhatsApp antes de perder señal."""
    return "\n".join([f"🏔️ Ruta Segura · {ruta['nombre']} (~{miles(ruta['alt'])} m)", *lineas,
                      "⚠️ No incluye lluvia ni tormentas: revisa el SENAMHI. La decisión es del guía."])


def link_whatsapp(texto):
    from urllib.parse import quote
    return "https://wa.me/?text=" + quote(texto)
