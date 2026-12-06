"""Copia las coordenadas y el relieve de data/static.npz a models/grid.npz (lo que necesita la app)."""
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parent.parent
st = np.load(RAIZ / "data" / "static.npz")
np.savez(RAIZ / "models" / "grid.npz", **{k: st[k] for k in ["dem", "gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons"]})
print("OK -> models/grid.npz")
