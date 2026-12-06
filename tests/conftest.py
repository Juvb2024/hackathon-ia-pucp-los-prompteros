"""Datos y pesos FALSOS (mismas formas que los reales) para probar el producto sin la data de Kaggle."""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "app"))

GFS_LATS = np.round(np.arange(-7.25, -11.25 - 1e-9, -0.25), 2)
GFS_LONS = np.round(np.arange(-79.0, -76.0 + 1e-9, 0.25), 2)
WRF_LATS = np.linspace(-10.37, -8.40, 70)        # dominio aproximado: Callejón de Huaylas y Cordillera Blanca
WRF_LONS = np.linspace(-78.10, -77.10, 35)


def grid_falsa():
    rng = np.random.default_rng(0)
    dem = (2500 + 2500 * rng.random((70, 35))).astype(np.float32)
    return dict(dem=dem, gfs_lats=GFS_LATS, gfs_lons=GFS_LONS, wrf_lats=WRF_LATS, wrf_lons=WRF_LONS)


@pytest.fixture()
def entorno(tmp_path, monkeypatch):
    """models/ falso con el ensamble v1 (ancho 16 para que sea rápido) y una caché GFS reciente."""
    from modelo import NetV1
    M = tmp_path / "models"; M.mkdir()
    g = grid_falsa(); np.savez(M / "grid.npz", **g)
    clim = (np.zeros((24, 70, 35, 4)) + [70, 278, 1, 0.5]).astype(np.float32)
    np.savez(M / "unet_v1_stats.npz", static=np.zeros((5, 70, 35), np.float32),
             mu_x=np.array([70, 285, 2, 1], np.float32), sd_x=np.array([15, 5, 3, 3], np.float32),
             clim=clim, anom_sd=np.array([10, 3, 2, 2], np.float32))
    (M / "unet_v1_config.json").write_text(json.dumps(dict(version="unet_v1", width=16, epochs=1, seeds=[0, 1])))
    for s in [0, 1]:
        torch.manual_seed(s)
        m = NetV1(torch.zeros(1, 70, 35, 2), torch.zeros(1, 5, 70, 35), 16)
        torch.save({k: v for k, v in m.state_dict().items() if k not in ("GRID", "STATIC_T")}, M / f"unet_v1_seed{s}.pt")
    cache = tmp_path / "gfs_cache.npz"
    ahora = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=2)
    t = np.array([(ahora + timedelta(hours=h)).strftime("%Y%m%d%H") for h in range(74)])
    X = (np.random.default_rng(1).normal(size=(74, 17, 13, 4)) * [5, 2, 2, 2] + [70, 280, 2, 1]).astype(np.float32)
    np.savez_compressed(cache, X=X, times=t)
    monkeypatch.setenv("RUTA_SEGURA_MODELS", str(M))
    monkeypatch.setenv("RUTA_SEGURA_CACHE", str(cache))
    return dict(models=M, cache=cache, grid=g)
