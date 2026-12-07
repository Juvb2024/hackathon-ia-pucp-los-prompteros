"""
Los Prompteros · Hackathon IA PUCP 2026
"Ruta Segura": ¿subo mañana y a qué hora? Pronóstico a 3 km para guías y andinistas de la Cordillera Blanca.

    streamlit run app/app.py
"""
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import streamlit as st
import altair as alt

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))
from gfs_forecast import get_gfs_forecast                                    # noqa: E402
from modelo import Downscaler, interpolar_gfs, cargar_grilla, ventanas, validar_gfs, DatosInvalidos  # noqa: E402
from modelo_v2 import DownscalerV2                                                          # noqa: E402
import montana as M                                              # noqa: E402

CACHE = Path(os.environ.get("RUTA_SEGURA_CACHE", APP / "cache" / "gfs_cache.npz"))
st.set_page_config(page_title="Ruta Segura · Cordillera Blanca", page_icon="🏔️", layout="wide")


@st.cache_resource
def modelo():
    """El modelo final (mezcla v2, el mismo del envío de Kaggle) si sus pesos están en models/; si no, la v1."""
    return DownscalerV2() if DownscalerV2.disponible() else Downscaler("unet_v1")


@st.cache_data(ttl=3 * 3600, show_spinner="Descargando el pronóstico GFS y corriendo nuestro modelo…")
def pronostico():
    avisos = []
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    try:
        X, t = get_gfs_forecast(forecast_hours=72, past_hours=2, cache_path=str(CACHE), cache_max_age_h=3)
    except Exception as e:                      # Open-Meteo caído o caché dañada
        try:
            d = np.load(CACHE); X, t = d["X"], d["times"]
            avisos.append(f"No pudimos actualizar el pronóstico ({type(e).__name__}); mostramos la última descarga guardada.")
        except Exception:
            CACHE.unlink(missing_ok=True)       # caché dañada: se borra para que la próxima vez se descargue limpia
            raise e
    X, t, av = validar_gfs(X, t)                # control de calidad: nunca mostrar un pronóstico físicamente imposible
    avisos += av
    aviso = " ".join(avisos) or None
    t = np.asarray(t)
    sel = np.arange(len(t)) >= 2                # desde la hora actual: las 2 primeras solo sirven de historia
    ahora = datetime.now(timezone.utc).strftime("%Y%m%d%H")
    if (sel & (t >= ahora)).any():              # con una caché vieja, no mostramos horas que ya pasaron
        sel &= t >= ahora
    m = modelo()
    if isinstance(m, DownscalerV2):
        Y, partes = m.predecir_detalle(X, t)    # ventanas [t-2, t-1, t] por hora real, dentro del modelo
        P = np.stack(list(partes.values()))     # (3 modelos, n, 70, 35, 4)
        dif_T = P[..., 1].std(0)                # cuánto discrepan los 3 modelos en temperatura (K)
        dif_V = np.hypot(P[..., 2], P[..., 3]).std(0)     # y en velocidad del viento (m/s)
        nov = m.novedad(X).max(1)               # condiciones lejanas a lo que vio al entrenar
        extra = dict(dif_T=dif_T[sel], dif_V=dif_V[sel], novedad=nov[sel])
    else:
        Y = m.predecir(ventanas(X, t), t); extra = None
    G = interpolar_gfs(X[sel], m.grid)
    return Y[sel], G, t[sel], aviso, extra


try:
    grid = cargar_grilla()
    modelo()
except FileNotFoundError as e:                 # incluye ModeloNoDisponible: el mensaje dice qué falta
    st.error(f"La app no puede arrancar todavía: {e}")
    st.stop()
rutas = [r for r in M.RUTAS if M.celda_de(r, grid)[2]]
if not rutas:
    st.error("Ninguna ruta cae dentro de la zona del modelo. Revisa las coordenadas en app/montana.py.")
    st.stop()

st.title("🏔️ Ruta Segura · Cordillera Blanca")
st.caption("¿Subo mañana y a qué hora? Pronóstico hora por hora a **3 km** con IA, para guías y andinistas.")
st.warning("**No pronostica lluvia, nieve ni tormentas eléctricas**: revisa también los avisos del SENAMHI. "
           "Es una herramienta de apoyo: la decisión final es del guía.", icon="⚠️")

with st.sidebar:
    st.header("Tu ruta")
    nombres = [r["nombre"] for r in rutas]
    pedida = st.query_params.get("ruta")                      # link directo: ?ruta=Laguna 69
    nombre = st.selectbox("Elige la ruta", nombres, index=nombres.index(pedida) if pedida in nombres else 0)
    st.query_params["ruta"] = nombre
    ruta = next(r for r in rutas if r["nombre"] == nombre)
    st.write(f"**{ruta['tipo']}** · punto clave a ~{M.miles(ruta['alt'])} m")
    horas = st.slider("Horas a mostrar", 24, 72, 48, step=12)
    st.divider()
    st.caption("Umbrales orientativos: viento ámbar ≥ 29 km/h, rojo ≥ 43 km/h · sensación térmica ámbar ≤ −10 °C, rojo ≤ −20 °C. "
               "No reemplazan el criterio del guía ni los avisos oficiales.")

try:
    Y, G, tw, aviso, extra = pronostico()
except Exception as e:                          # sin internet y sin caché, o pronóstico vacío
    if isinstance(e, DatosInvalidos):           # el pronóstico llegó, pero no es creíble
        st.error(f"El pronóstico recibido no pasó el control de calidad ({e}). Intenta en unos minutos.")
    else:
        st.error(f"No pudimos obtener el pronóstico ({type(e).__name__}). Revisa tu conexión e intenta en unos minutos.")
    st.stop()
if aviso: st.warning(aviso)
st.caption(f"Pronóstico GFS de {M.fecha_es(M.a_lima(tw[0]))} a {M.fecha_es(M.a_lima(tw[-1]))} (hora de Lima).")
i, j, _ = M.celda_de(ruta, grid)
alt_celda = float(grid["dem"][i, j])
df = M.tabla_ruta(Y, G, tw, i, j, alt_ruta=ruta["alt"], alt_celda=alt_celda)
if extra is not None:
    df["confianza"] = M.confianza(extra["dif_T"][:, i, j], extra["dif_V"][:, i, j], extra["novedad"])
    if (extra["novedad"][:horas] > M.NOVEDAD_UMBRAL).any():
        st.info("En algunas horas el pronóstico global trae condiciones poco comunes respecto de lo que vio nuestro modelo "
                "al entrenar (febrero–junio). Ahí la confianza es menor: tómalo con más cautela.")
df = df.head(horas)
desde, hasta = M.horario_salida(ruta)

# ---------------- Veredicto ----------------
st.subheader(f"Veredicto para {ruta['nombre']}")
cols = st.columns(3); lineas = []
for k, (dia, g) in enumerate(df.groupby(df["hora"].dt.date)):
    if k >= 3: break
    v = M.mejores_ventanas(g.reset_index(drop=True), desde=desde, hasta=hasta)
    peor = g.loc[g["nivel"].map({"verde": 0, "ámbar": 1, "rojo": 2}).idxmax()]
    with cols[k]:
        st.markdown(f"**{M.fecha_es(dia, hora=False)}**")
        if v:
            a, b = v[0]
            conf = ""
            if "confianza" in g:
                vent = g[(g["hora"] >= a) & (g["hora"] <= b)]["confianza"]
                conf = f" · confianza {'baja' if (vent == 'baja').any() else 'media' if (vent == 'media').any() else 'alta'}"
            st.success(f"Mejor ventana: **{a:%H}:00 – {b:%H}:59**{conf}")
            estado = f"✅ mejor ventana {a:%H}:00–{b:%H}:59{conf}"
        elif not g["hora"].dt.hour.between(desde, hasta).any():
            st.info(f"Fuera del horario de salida ({desde}:00–{hasta}:00): mira el día siguiente.")
            estado = None
        else:
            st.error(f"Sin ventana segura entre {desde}:00 y {hasta}:00")
            estado = f"⛔ sin ventana segura entre {desde}:00 y {hasta}:00"
        if estado:
            lineas.append(M.linea_dia(M.fecha_es(dia, hora=False), estado, g, peor))
        st.caption(f"Mín. {M.grados(g['temp_c'].min())} °C · sensación mín. {M.grados(g['sensacion_c'].min())} °C · "
                   f"viento máx. {g['viento_kmh'].max()} km/h. Peor momento: {peor['hora']:%H}:00 ({peor['motivo']}).")

if lineas:
    texto = M.resumen_whatsapp(ruta, lineas)
    with st.expander("📲 Compartir por WhatsApp (para leerlo sin señal en la montaña)"):
        st.code(texto, language=None)                       # el ícono de la esquina lo copia
        st.link_button("Enviar por WhatsApp", M.link_whatsapp(texto))

# ---------------- Semáforo hora por hora ----------------
st.subheader("Hora por hora")
base = alt.Chart(df).encode(x=alt.X("hora:T", title="Hora (Lima)"))
semaf = base.mark_rect(height=14).encode(
    color=alt.Color("nivel:N", scale=alt.Scale(domain=list(M.COLORES), range=list(M.COLORES.values())), title="Nivel"),
    tooltip=["hora:T", "nivel", "motivo", "temp_c", "sensacion_c", "viento_kmh"]
            + (["confianza"] if "confianza" in df else [])).properties(height=30)
temp = base.mark_line(point=True).encode(y=alt.Y("temp_c:Q", title="°C"), color=alt.value("#1f6fb2"),
                                         tooltip=["hora:T", "temp_c", "sensacion_c"])
stl = base.mark_line(strokeDash=[4, 3]).encode(y="sensacion_c:Q", color=alt.value("#7a3fb2"))
gfs = base.mark_line(strokeDash=[2, 2], opacity=0.6).encode(y="temp_gfs_c:Q", color=alt.value("#999999"))
st.altair_chart(alt.vconcat(semaf, (temp + stl + gfs).properties(height=230,
                title="Temperatura (azul), sensación térmica (morado) y lo que dice el GFS global (gris)")),
                width='stretch')
viento = base.mark_area(opacity=0.5).encode(y=alt.Y("viento_kmh:Q", title="Viento (km/h)"), color=alt.value("#e0a106"))
st.altair_chart(viento.properties(height=150), width='stretch')

with st.expander("Ver tabla completa"):
    st.dataframe(df.assign(hora=df["hora"].map(M.fecha_es)), hide_index=True, width='stretch')

# ---------------- Por qué 3 km importa ----------------
st.subheader("¿Por qué no basta con el pronóstico global?")
dif = (df["temp_c"] - df["temp_gfs_c"])
c1, c2, c3 = st.columns(3)
c1.metric("Diferencia media de temperatura", f"{dif.mean():+.1f} °C", help="Nuestro modelo (3 km) menos el GFS global (27 km) en tu ruta")
c2.metric("Mínima según GFS global", f"{M.grados(df['temp_gfs_c'].min())} °C")
c3.metric("Mínima según nuestro modelo", f"{M.grados(df['temp_c'].min())} °C")
st.caption(f"El GFS ve celdas de ~27 km que mezclan valle, puna y nevado. Nuestro modelo baja a celdas de 3 km "
           f"(la celda de tu ruta está a ~{M.miles(alt_celda)} m) y luego ajustamos la temperatura a la altitud del punto "
           f"clave (~{M.miles(ruta['alt'])} m) con la tasa estándar de 6.5 °C por km.")

# ---------------- Mapa ----------------
st.subheader("Mapa a 3 km")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
k = st.slider("Hora del mapa", 0, len(df) - 1, 0, format="%d h desde ahora") if len(df) > 1 else 0
var = st.radio("Variable", ["Temperatura", "Viento", "Humedad"], horizontal=True)
lats, lons = grid["wrf_lats"], grid["wrf_lons"]
ext = [lons.min(), lons.max(), lats.min(), lats.max()]
campo = {"Temperatura": Y[k, ..., 1] - 273.15, "Viento": np.hypot(Y[k, ..., 2], Y[k, ..., 3]) * 3.6,
         "Humedad": Y[k, ..., 0]}[var]
cmap = {"Temperatura": "coolwarm", "Viento": "YlOrRd", "Humedad": "Blues"}[var]
fig, ax = plt.subplots(figsize=(5, 8))
im = ax.imshow(campo, origin="lower", extent=ext, cmap=cmap)
ax.contour(np.linspace(ext[0], ext[1], 35), np.linspace(ext[2], ext[3], 70), grid["dem"], levels=[3000, 4000, 5000],
           colors="k", linewidths=0.4, alpha=0.5)
for r in rutas:
    ax.plot(r["lon"], r["lat"], "k^" if r is not ruta else "r^", ms=7 if r is not ruta else 11)
ax.set_title(f"{var} · {M.fecha_es(df['hora'].iloc[k])} (Lima)")
fig.colorbar(im, ax=ax, shrink=0.6, label={"Temperatura": "°C", "Viento": "km/h", "Humedad": "%"}[var])
st.pyplot(fig, width='content')

st.divider()
st.caption(f"Fuente: pronóstico GFS (NOAA) vía Open-Meteo, actualizado cada ~6 h · Downscaling: modelo {modelo().version} "
           "entrenado solo con la data oficial de la Hackathon IA PUCP 2026 (simulaciones WRF, proyecto AIRE-ANDINO). "
           "Herramienta de apoyo: la decisión final es del guía.")
