"""
Los Prompteros · Hackathon IA PUCP 2026
Núcleo del producto: EL MISMO modelo de downscaling que enviamos a Kaggle.

    Downscaler().predecir(Xw, times) -> (N, 70, 35, 4)  mapas a 3 km de RH (%), T (K), U, V (m/s)
                                                         fila 0 = sur, columna 0 = oeste (como en Kaggle)

Carga los pesos y las estadísticas de normalización que guarda el notebook de
entrenamiento en models/. La carpeta se puede cambiar con la variable de entorno
RUTA_SEGURA_MODELS (la usan los tests).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

RAIZ = Path(__file__).resolve().parent.parent
VARS = ["RH", "T", "U", "V"]


def carpeta_modelos():
    return Path(os.environ.get("RUTA_SEGURA_MODELS", RAIZ / "models"))


class ModeloNoDisponible(FileNotFoundError):
    """Faltan pesos, estadísticas o grilla: el mensaje dice qué hacer."""


def cargar_grilla():
    """Coordenadas de ambas grillas y relieve: models/grid.npz o, si no existe, data/static.npz."""
    for ruta in [carpeta_modelos() / "grid.npz", RAIZ / "data" / "static.npz"]:
        if ruta.exists():
            d = np.load(ruta)
            return {k: d[k] for k in ["dem", "gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"]}
    raise ModeloNoDisponible("Falta la grilla: pon static.npz (de Kaggle) en data/ y corre "
                             "`python app/preparar_grilla.py`. Ver README.")


# --------------------------------------------------------------------------
# Control de calidad del GFS antes de pasarlo al modelo
# --------------------------------------------------------------------------
class DatosInvalidos(ValueError):
    """El pronóstico no tiene sentido físico: mejor no mostrar nada que mostrar algo falso."""


RANGOS = {"RH": (0.0, 100.0), "T": (180.0, 330.0), "U": (-60.0, 60.0), "V": (-60.0, 60.0)}   # unidades: %, K, m/s


def validar_gfs(X, times):
    """
    Ordena por hora, quita horas repetidas y horas con datos vacíos, y revisa rangos físicos.
    Devuelve (X, times, avisos). Lanza DatosInvalidos si los datos no son creíbles (p. ej. temperatura en °C).
    """
    X = np.asarray(X, dtype=np.float32); t = np.asarray(times).astype(str)
    if X.ndim != 4 or X.shape[1:] != (17, 13, 4) or len(X) != len(t):
        raise DatosInvalidos(f"forma inesperada del GFS: {X.shape} con {len(t)} horas")
    avisos = []
    orden = np.argsort(t, kind="stable")
    X, t = X[orden], t[orden]
    _, ult = np.unique(t[::-1], return_index=True)              # si una hora viene repetida, queda la última
    keep = np.sort(len(t) - 1 - ult)
    if len(keep) < len(t):
        avisos.append(f"{len(t) - len(keep)} hora(s) repetida(s) en el pronóstico: se usó la última versión.")
    X, t = X[keep], t[keep]
    ok = np.isfinite(X).all(axis=(1, 2, 3))
    if (~ok).any():
        avisos.append(f"{int((~ok).sum())} hora(s) con datos incompletos: se omitieron.")
    X, t = X[ok], t[ok]
    if len(X) == 0:
        raise DatosInvalidos("el pronóstico no trae ninguna hora completa")
    if np.median(X[..., 1]) < 100:
        raise DatosInvalidos("la temperatura parece estar en °C y el modelo espera Kelvin")
    for v, (lo, hi) in RANGOS.items():
        k = VARS.index(v); fuera = (X[..., k] < lo - (1 if v == "RH" else 0)) | (X[..., k] > hi + (1 if v == "RH" else 0))
        if fuera.mean() > 0.01:
            raise DatosInvalidos(f"{v} fuera de rango físico en {fuera.mean():.0%} de los datos")
        if fuera.any():
            avisos.append(f"{v}: {int(fuera.sum())} valor(es) fuera de rango se recortaron al límite físico.")
        X[..., k] = np.clip(X[..., k], lo, hi)
    return X, t, avisos


# --------------------------------------------------------------------------
# Ventanas [t-2, t-1, t] por HORA REAL (no por posición en el arreglo)
# --------------------------------------------------------------------------
def ventanas(X, times, lags=(2, 1, 0)):
    """
    Igual que en el entrenamiento: para cada hora t toma t-2, t-1 y t buscando por fecha
    (con lags=(2, 1, 0, -1, -2) también t+1 y t+2, como E4F).
    Si falta una hora (Open-Meteo a veces devuelve horas incompletas y se descartan),
    usa la propia hora t, que es lo mismo que hizo el notebook con los huecos del train.
    """
    ts = pd.to_datetime(np.asarray(times).astype(str), format="%Y%m%d%H")
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), len(lags)) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate(lags):
            idx = pos.get(k - pd.Timedelta(hours=lag))
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


# --------------------------------------------------------------------------
# Arquitectura v1 (idéntica a la del notebook de entrenamiento)
# --------------------------------------------------------------------------
def _block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())


class NetV1(nn.Module):
    def __init__(self, grid, static, w=64):
        super().__init__()
        self.register_buffer("GRID", grid)
        self.register_buffer("STATIC_T", static)
        self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        cin = w + 12 + 5 + 8 + 2
        self.d0 = _block(cin, w); self.d1 = _block(w, 2 * w); self.d2 = _block(2 * w, 3 * w); self.mid = _block(3 * w, 4 * w)
        self.u2 = _block(7 * w, 3 * w); self.u1 = _block(5 * w, 2 * w); self.u0 = _block(3 * w, w)
        self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x, h):
        B = x.shape[0]
        x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        ang = 2 * np.pi * h / 24
        hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        f = self.enc(torch.cat([x, hh.expand(B, 2, 17, 13)], 1))
        g = self.GRID.expand(B, -1, -1, -1)
        f = F.grid_sample(f, g, align_corners=True)
        xr = F.grid_sample(x, g, align_corners=True)
        f = torch.cat([f, xr, self.STATIC_T.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1),
                       hh.expand(B, 2, 70, 35)], 1)
        f = F.pad(f, (0, 5, 0, 2), mode="replicate")
        e0 = self.d0(f); e1 = self.d1(F.avg_pool2d(e0, 2)); e2 = self.d2(F.avg_pool2d(e1, 2))
        m = self.mid(F.avg_pool2d(e2, 2))
        up = lambda a, r: F.interpolate(a, size=r.shape[-2:], mode="bilinear", align_corners=False)
        d = self.u2(torch.cat([up(m, e2), e2], 1)); d = self.u1(torch.cat([up(d, e1), e1], 1))
        d = self.u0(torch.cat([up(d, e0), e0], 1))
        return self.out(d)[..., :70, :35].permute(0, 2, 3, 1)


class Downscaler:
    """Carga el ensamble guardado en models/ y predice mapas a 3 km."""

    def __init__(self, version="unet_v1"):
        M = carpeta_modelos()
        faltan = [p.name for p in [M / f"{version}_config.json", M / f"{version}_stats.npz"] if not p.exists()]
        if faltan:
            raise ModeloNoDisponible(f"Faltan {', '.join(faltan)} en models/. Descomprime ahí los pesos "
                                     "que genera el notebook de entrenamiento (ver models/README.md).")
        self.grid = cargar_grilla()
        cfg = json.loads((M / f"{version}_config.json").read_text())
        S = np.load(M / f"{version}_stats.npz")
        self.S = {k: S[k] for k in S.files}
        glat, glon = self.grid["gfs_lats"], self.grid["gfs_lons"]
        LAT, LON = np.meshgrid(self.grid["wrf_lats"], self.grid["wrf_lons"], indexing="ij")
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
        gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        G = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
        ST = torch.tensor(self.S["static"], dtype=torch.float32)[None]
        self.models = []
        for s in cfg["seeds"]:
            ruta = M / f"{version}_seed{s}.pt"
            if not ruta.exists():
                raise ModeloNoDisponible(f"Falta {ruta.name} en models/.")
            m = NetV1(G, ST, cfg["width"])
            sd = torch.load(ruta, map_location="cpu", weights_only=True)   # solo tensores: no ejecuta código del archivo
            r = m.load_state_dict(sd, strict=False)
            if r.unexpected_keys or not set(r.missing_keys) <= {"GRID", "STATIC_T"}:
                raise ModeloNoDisponible(f"{ruta.name} no coincide con la arquitectura v1: {r}")
            m.eval(); self.models.append(m)
        self.version = version

    @torch.no_grad()
    def predecir(self, Xw, times, bs=24):
        h_all = np.array([int(str(t)[-2:]) for t in times])          # hora UTC, igual que en el entrenamiento
        out = []
        for s in range(0, len(Xw), bs):
            x = torch.tensor((Xw[s:s + bs] - self.S["mu_x"]) / self.S["sd_x"], dtype=torch.float32)
            h = torch.tensor(h_all[s:s + bs], dtype=torch.float32)
            a = torch.stack([m(x, h) for m in self.models]).mean(0).numpy()
            out.append(self.S["clim"][h_all[s:s + bs]] + a * self.S["anom_sd"])
        Y = np.concatenate(out).astype(np.float32)
        Y[..., 0] = np.clip(Y[..., 0], 0, 100)
        return Y


def interpolar_gfs(Xt, grid):
    """GFS (N,17,13,4) -> grilla WRF (N,70,35,4) por interpolación bilineal: 'lo que dice el GFS'."""
    lat_g = grid["gfs_lats"][::-1]; Xs = Xt[:, ::-1]
    lon_g = grid["gfs_lons"]
    fi = np.interp(grid["wrf_lats"], lat_g, np.arange(len(lat_g)))
    fj = np.interp(grid["wrf_lons"], lon_g, np.arange(len(lon_g)))
    i0 = np.clip(np.floor(fi).astype(int), 0, len(lat_g) - 2); di = (fi - i0)[None, :, None, None]
    j0 = np.clip(np.floor(fj).astype(int), 0, len(lon_g) - 2); dj = (fj - j0)[None, None, :, None]
    A = Xs[:, i0][:, :, j0]; B = Xs[:, i0][:, :, j0 + 1]
    C = Xs[:, i0 + 1][:, :, j0]; D = Xs[:, i0 + 1][:, :, j0 + 1]
    return ((A * (1 - dj) + B * dj) * (1 - di) + (C * (1 - dj) + D * dj) * di).astype(np.float32)
