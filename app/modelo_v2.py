"""
Los Prompteros · Hackathon IA PUCP 2026
Modelo FINAL del producto: la misma mezcla que el envío de Kaggle (train/final.ipynb).

    mezcla por variable de  R2  (encoder del GFS + U-Net a 3 km, anclada en la climatología por hora, 5 semillas)
                            E4  (U-Net a 3 km que corrige el cálculo físico del GFS del día, 3 semillas)
                            E2  (regresión por píxel)

Cada pieza replica el código del notebook línea por línea; tests/test_modelo_v2.py lo comprueba
ejecutando el propio notebook y comparando las predicciones.

Además de la predicción devuelve dos señales para el usuario:
  - dispersión entre los 3 modelos (si no se ponen de acuerdo, la confianza es menor)
  - "condiciones nunca vistas": el GFS de hoy está lejos de lo que el modelo vio al entrenar
"""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import map_coordinates

from modelo import ModeloNoDisponible, carpeta_modelos, cargar_grilla, ventanas

VARS = ["RH", "T", "U", "V"]
ARCHIVOS = ["v2_config.json", "v2_stats.npz", "v2_E4_stats.npz", "v2_E2_ridge.npz"]


def _hour(t):
    return np.array([int(str(k)[-2:]) for k in t])


def _esat(Tk):
    Tc = Tk - 273.15
    return 6.112 * np.exp(17.67 * Tc / (Tc + 243.5))


def _first_guess(I, g, DZ):
    Tf = I[..., 1] + g * DZ[None]
    e = np.clip(I[..., 0], 0, 100) / 100 * _esat(I[..., 1])
    return np.stack([np.clip(100 * e / _esat(Tf), 0, 100), Tf], -1).astype(np.float32)


def _block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU(),
                         nn.Conv2d(co, co, 3, padding=1), nn.GroupNorm(8, co), nn.GELU())


class NetR2(nn.Module):
    """Igual a `Net` del notebook; GRID va como buffer en lugar de variable global."""

    def __init__(self, n_fine, grid, w=64):
        super().__init__()
        self.register_buffer("GRID", grid, persistent=False)
        self.enc = nn.Sequential(nn.Conv2d(14, w, 3, padding=1), nn.GELU(), nn.Conv2d(w, w, 3, padding=1), nn.GELU(),
                                 nn.Conv2d(w, w, 3, padding=1), nn.GELU())
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        cin = w + 12 + n_fine + 8 + 2
        self.d0 = _block(cin, w); self.d1 = _block(w, 2 * w); self.d2 = _block(2 * w, 3 * w); self.mid = _block(3 * w, 4 * w)
        self.u2 = _block(7 * w, 3 * w); self.u1 = _block(5 * w, 2 * w); self.u0 = _block(3 * w, w); self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x, h, fine):
        B = x.shape[0]; x = x.permute(0, 1, 4, 2, 3).reshape(B, 12, 17, 13)
        ang = 2 * np.pi * h / 24; hh = torch.stack([torch.sin(ang), torch.cos(ang)], 1)[..., None, None]
        f = self.enc(torch.cat([x, hh.expand(B, 2, 17, 13)], 1)); g = self.GRID.expand(B, -1, -1, -1)
        f = torch.cat([F.grid_sample(f, g, align_corners=True), F.grid_sample(x, g, align_corners=True), fine,
                       self.static.expand(B, -1, -1, -1), hh.expand(B, 2, 70, 35)], 1)
        f = F.pad(f, (0, 5, 0, 2), mode="replicate")
        e0 = self.d0(f); e1 = self.d1(F.avg_pool2d(e0, 2)); e2 = self.d2(F.avg_pool2d(e1, 2)); m = self.mid(F.avg_pool2d(e2, 2))
        up = lambda a, r: F.interpolate(a, size=r.shape[-2:], mode="bilinear", align_corners=False)
        d = self.u2(torch.cat([up(m, e2), e2], 1)); d = self.u1(torch.cat([up(d, e1), e1], 1)); d = self.u0(torch.cat([up(d, e0), e0], 1))
        return self.out(d)[..., :70, :35].permute(0, 2, 3, 1)


class UNet4(nn.Module):
    def __init__(self, cin, w=64):
        super().__init__()
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        self.d0 = _block(cin + 8, w); self.d1 = _block(w, 2 * w); self.d2 = _block(2 * w, 3 * w); self.mid = _block(3 * w, 4 * w)
        self.u2 = _block(7 * w, 3 * w); self.u1 = _block(5 * w, 2 * w); self.u0 = _block(3 * w, w); self.out = nn.Conv2d(w, 4, 1)

    def forward(self, x):
        B = x.shape[0]; f = F.pad(torch.cat([x, self.static.expand(B, -1, -1, -1)], 1), (0, 5, 0, 2), mode="replicate")
        e0 = self.d0(f); e1 = self.d1(F.avg_pool2d(e0, 2)); e2 = self.d2(F.avg_pool2d(e1, 2)); m = self.mid(F.avg_pool2d(e2, 2))
        up = lambda a, r: F.interpolate(a, size=r.shape[-2:], mode="bilinear", align_corners=False)
        d = self.u2(torch.cat([up(m, e2), e2], 1)); d = self.u1(torch.cat([up(d, e1), e1], 1)); d = self.u0(torch.cat([up(d, e0), e0], 1))
        return self.out(d)[..., :70, :35]


def _cargar_pesos(modelo, ruta):
    if not ruta.exists():
        raise ModeloNoDisponible(f"Falta {ruta.name} en models/.")
    sd = torch.load(ruta, map_location="cpu", weights_only=True)        # solo tensores: no ejecuta código
    modelo.load_state_dict(sd, strict=True)
    modelo.eval()
    return modelo


class DownscalerV2:
    """Mezcla final R2 + E4 + E2, idéntica al envío de Kaggle."""

    version = "v2 · mezcla R2 + E4 + E2"

    @staticmethod
    def disponible():
        M = carpeta_modelos()
        return all((M / f).exists() for f in ARCHIVOS)

    def __init__(self):
        M = carpeta_modelos()
        faltan = [f for f in ARCHIVOS if not (M / f).exists()]
        if faltan:
            raise ModeloNoDisponible(f"Faltan {', '.join(faltan)} en models/. Descomprime ahí models_final.zip (ver models/README.md).")
        self.grid = g = cargar_grilla()
        cfg = json.loads((M / "v2_config.json").read_text())
        self.mix, self.bw = cfg["mix"], cfg["blend_w"]
        S = np.load(M / "v2_stats.npz"); self.S = {k: S[k] for k in S.files}
        S4 = np.load(M / "v2_E4_stats.npz"); self.S4 = {k: S4[k] for k in S4.files}
        R = np.load(M / "v2_E2_ridge.npz"); self.R = {k: R[k] for k in R.files}
        self.DZ = self.S["DZ"]; self.gamma = float(self.S["gamma"]); self.gamma4 = float(self.S4["gamma"])
        self.FINE = np.concatenate([self.S["STATIC5"], self.S["EXTRA"]]).astype(np.float32)
        glat, glon = g["gfs_lats"], g["gfs_lons"]
        LAT, LON = np.meshgrid(g["wrf_lats"], g["wrf_lons"], indexing="ij")
        gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1; gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
        GRID = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)
        self.COORDS = np.stack([((LAT - glat[0]) / (glat[1] - glat[0])).ravel(), ((LON - glon[0]) / (glon[1] - glon[0])).ravel()])
        w = cfg["width"]
        self.r2 = [_cargar_pesos(NetR2(self.FINE.shape[0], GRID, w), M / f"v2_R2_seed{s}.pt") for s in cfg["seeds_r2"]]
        cin4 = 12 + 4 + self.S4["STATIC11"].shape[0] + 2
        self.e4 = [_cargar_pesos(UNet4(cin4, w), M / f"v2_E4_seed{s}.pt") for s in cfg["seeds_e4"]]

    # ---------- piezas (mismo código que el notebook) ----------
    def _interp(self, A):            # (n,17,13,4) -> (n,70,35,4), bilineal con map_coordinates como en el entrenamiento
        out = np.empty((len(A), 70, 35, 4), np.float32)
        for i in range(len(A)):
            for v in range(4):
                out[i, ..., v] = map_coordinates(A[i, ..., v], self.COORDS, order=1, mode="nearest").reshape(70, 35)
        return out

    @torch.no_grad()
    def _pred_r2(self, W, I, h, bs=48):
        S = self.S; out = []
        for s in range(0, len(W), bs):
            x = torch.tensor((W[s:s + bs] - S["mu_x"]) / S["sd_x"], dtype=torch.float32)
            hh = torch.tensor(h[s:s + bs], dtype=torch.float32)
            fi = torch.tensor(np.ascontiguousarray(np.broadcast_to(self.FINE[None], (len(x),) + self.FINE.shape)))
            a = torch.stack([m(x, hh, fi) for m in self.r2]).mean(0).numpy()
            out.append(S["clim"][h[s:s + bs]] + a * S["anom_sd"])
        P = np.concatenate(out).astype(np.float32); P[..., 0] = np.clip(P[..., 0], 0, 100); return P

    def _fg4(self, I3):
        return np.concatenate([_first_guess(I3[:, 2], self.gamma4, self.DZ), I3[:, 2, ..., 2:]], -1)

    @torch.no_grad()
    def _pred_e4(self, I3, h, bs=32):
        S = self.S4; out = []
        for s in range(0, len(I3), bs):
            blk = I3[s:s + bs]; n = len(blk); ang = 2 * np.pi * h[s:s + bs] / 24
            hh = np.broadcast_to(np.stack([np.sin(ang), np.cos(ang)], 1)[:, :, None, None], (n, 2, 70, 35))
            gg = ((blk - S["mu_i"]) / S["sd_i"]).transpose(0, 1, 4, 2, 3).reshape(n, 12, 70, 35)
            fgn = ((self._fg4(blk) - S["mu_y"]) / S["sd_y"]).transpose(0, 3, 1, 2)
            x = np.concatenate([gg, fgn, np.broadcast_to(S["STATIC11"][None], (n,) + S["STATIC11"].shape), hh], 1).astype(np.float32)
            out.append(torch.stack([m(torch.tensor(x)) for m in self.e4]).mean(0).permute(0, 2, 3, 1).numpy())
        P = self._fg4(I3) + np.concatenate(out) * S["res_sd"]; P[..., 0] = np.clip(P[..., 0], 0, 100); return P.astype(np.float32)

    def _pred_e2(self, I, h):
        n = len(I); ang = 2 * np.pi * h / 24
        hs = np.broadcast_to(np.stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang)], -1)[:, None, None, :], (n, 70, 35, 4))
        X = np.concatenate([np.ones((n, 70, 35, 1), np.float32), self.S["clim"][h], _first_guess(I, self.gamma, self.DZ),
                            I[..., 2:], hs], -1).astype(np.float32)
        P = np.einsum("nijf,ijfv->nijv", (X - self.R["mu"]) / self.R["sd"], self.R["beta"]).astype(np.float32)
        P[..., 0] = np.clip(P[..., 0], 0, 100); return P

    # ---------- API del producto ----------
    def predecir_detalle(self, X, times):
        """X: GFS crudo (n,17,13,4) con sus horas. Devuelve (mezcla, {modelo: predicción})."""
        W = ventanas(X, times); h = _hour(times)
        I3 = np.stack([self._interp(W[:, j]) for j in range(3)], 1); I = I3[:, 2]
        partes = {"R2": self._pred_r2(W, I, h), "E4": self._pred_e4(I3, h), "E2": self._pred_e2(I, h)}
        P = np.stack([sum(self.bw[n][q] * partes[e][..., v] for q, e in enumerate(self.mix)) for v, n in enumerate(VARS)], -1)
        P[..., 0] = np.clip(P[..., 0], 0, 100)
        return P.astype(np.float32), partes

    def predecir(self, X, times):
        return self.predecir_detalle(X, times)[0]

    def novedad(self, X):
        """z-score del promedio del dominio por variable frente a lo visto al entrenar (aprox. con media y desvío del GFS)."""
        m = np.asarray(X, np.float32).mean(axis=(1, 2))                   # (n,4)
        return np.abs((m - self.S["mu_x"]) / self.S["sd_x"])
