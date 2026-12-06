"""
Pruebas de falsación del modelo final (metamórficas): le damos datos "tentadores" para ver si se contradice.
Necesita la data oficial en data/ (test.npz y train.npz) y los pesos en models/. Corre en CPU en ~2 min.

    python tools/falsacion.py
"""
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "app"))
import modelo_v2  # noqa: E402

D = modelo_v2.DownscalerV2()
te = np.load(RAIZ / "data" / "test.npz"); tr = np.load(RAIZ / "data" / "train.npz")
N = 48
X0, t0 = te["X"][:N].astype(np.float32), te["times"][:N].astype(str)
dem = D.grid["dem"]
res = []


def P(X, t=t0):
    return D.predecir(X, t)


def chequeo(nombre, ok, detalle):
    res.append((nombre, ok, detalle))
    print(f"{'✅' if ok else '❌'} {nombre}: {detalle}")


base = P(X0)

# 1. Metamórfica: si el GFS se calienta +1 K en todas partes, la predicción debe subir algo razonable (ni 0 ni >2 K)
X = X0.copy(); X[..., 1] += 1.0
d = float((P(X)[..., 1] - base[..., 1]).mean())
chequeo("GFS +1 K → T sube", 0.3 <= d <= 1.7, f"sube {d:+.2f} K")

# 2. Metamórfica: GFS más húmedo (+10 %) → humedad predicha sube y nunca pasa de 100
X = X0.copy(); X[..., 0] = np.clip(X[..., 0] + 10, 0, 100)
Pr = P(X); d = float((Pr[..., 0] - base[..., 0]).mean())
chequeo("GFS +10 % humedad → RH sube", d > 1 and Pr[..., 0].max() <= 100, f"sube {d:+.1f} %, máx {Pr[..., 0].max():.1f} %")

# 3. Metamórfica: viento del GFS ×2 → viento predicho más fuerte
X = X0.copy(); X[..., 2:] *= 2
v0 = np.hypot(base[..., 2], base[..., 3]).mean(); v1 = np.hypot(*np.moveaxis(P(X)[..., 2:], -1, 0)).mean()
chequeo("GFS viento ×2 → viento sube", v1 > v0 * 1.2, f"{v0:.2f} → {v1:.2f} m/s")

# 4. Física: a más altura, más frío (correlación T predicha vs altura, en cada hora)
r = np.mean([np.corrcoef(base[k, ..., 1].ravel(), dem.ravel())[0, 1] for k in range(N)])
pend = np.polyfit(dem.ravel(), base[..., 1].mean(0).ravel(), 1)[0] * 1000
chequeo("Más alto = más frío", r < -0.7 and -9 < pend < -3, f"correlación {r:.2f}, {pend:.1f} °C por km")

# 5. Consistencia: el orden en que llegan las horas no cambia nada
idx = np.random.default_rng(0).permutation(N)
Pp = P(X0[idx], t0[idx]); inv = np.argsort(idx)
chequeo("Horas desordenadas = mismo resultado", np.abs(Pp[inv] - base).max() < 1e-3, f"dif máx {np.abs(Pp[inv] - base).max():.1e}")

# 6. Estabilidad: ruido diminuto en el GFS (0.05 K, 0.2 %, 0.05 m/s) → cambio diminuto
X = X0 + np.random.default_rng(1).normal(size=X0.shape).astype(np.float32) * [0.2, 0.05, 0.05, 0.05]
d = np.abs(P(X) - base).mean((0, 1, 2))
chequeo("Ruido mínimo → cambio mínimo", bool((d < [1.0, 0.2, 0.2, 0.2]).all()), "cambio medio " + ", ".join(f"{v}={x:.3f}" for v, x in zip("RH T U V".split(), d)))

# 7. Ciclo diario: con el mismo día, la madrugada (10-11 UTC) debe ser más fría que la tarde (19-20 UTC)
h = np.array([int(k[-2:]) for k in t0])
Tm = base[np.isin(h, [10, 11]), ..., 1].mean(); Tt = base[np.isin(h, [19, 20]), ..., 1].mean()
chequeo("Madrugada más fría que la tarde", Tm < Tt - 1, f"madrugada {Tm - 273.15:.1f} °C · tarde {Tt - 273.15:.1f} °C")

# 8. Tentación: GFS IGUAL en todas las horas, solo cambia la etiqueta de hora → ¿cuánto pesa la hora sola?
Xc = np.repeat(X0[:1], 24, 0); tc = np.array([t0[0][:8] + f"{k:02d}" for k in range(24)])
Pc = P(Xc, tc)[..., 1].mean((1, 2)); amp = float(Pc.max() - Pc.min())
chequeo("Con el GFS fijo, la hora sola no inventa clima", amp < 6, f"amplitud de T solo por la hora: {amp:.1f} K")

# 9. Época seca: en el test (jul-ago) el modelo debe predecir más seco que en junio, como dice su propio GFS
hum_te, hum_jun_gfs = te["X"][..., 0].mean(), tr["X"][-720:, ..., 0].mean()
pred_te = P(te["X"][:96].astype(np.float32), te["times"][:96].astype(str))[..., 0].mean()
y_jun = tr["Y"][-720:, ..., 0].mean()
chequeo("Sigue al GFS hacia la época seca", (hum_te < hum_jun_gfs) == (pred_te < y_jun),
        f"GFS: jun {hum_jun_gfs:.0f}% → test {hum_te:.0f}% · real jun {y_jun:.0f}% → predicho test {pred_te:.0f}%")

# 10. Imposibles: GFS con humedad 100 % y viento 0 en todas partes → salida física (RH ≤ 100, viento bajo)
X = X0.copy(); X[..., 0] = 100; X[..., 2:] = 0
Pr = P(X); vmax = float(np.hypot(Pr[..., 2], Pr[..., 3]).max())
chequeo("GFS en calma total → no inventa vendaval", Pr[..., 0].max() <= 100 and vmax < 15, f"RH máx {Pr[..., 0].max():.0f} %, viento máx {vmax:.1f} m/s")

print(f"\n=== REPORTE_FALSACION === {sum(ok for _, ok, _ in res)}/{len(res)} pruebas pasadas")
