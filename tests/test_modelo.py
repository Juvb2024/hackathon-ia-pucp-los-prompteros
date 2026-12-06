"""El producto usa EXACTAMENTE la arquitectura del notebook de entrenamiento y maneja bien los casos raros."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import modelo
from conftest import grid_falsa

RAIZ = Path(__file__).resolve().parent.parent


def test_ventanas_valores_exactos():
    X = np.arange(4, dtype=np.float32)[:, None, None, None] * np.ones((4, 17, 13, 4), np.float32)
    t = ["2026120700", "2026120701", "2026120702", "2026120704"]
    W = modelo.ventanas(X, t)[..., 0, 0, 0]
    assert W[2].tolist() == [0, 1, 2]                   # 02h: 00h, 01h, 02h
    assert W[3].tolist() == [2, 3, 3]                   # 04h: 02h existe, 03h falta → la propia hora, 04h


def test_interpolar_gfs_exacta_en_un_campo_lineal():
    g = grid_falsa()
    LA, LO = np.meshgrid(g["gfs_lats"], g["gfs_lons"], indexing="ij")
    X = np.stack([LA, LO, LA + LO, 2 * LA], -1)[None].astype(np.float32)
    Y = modelo.interpolar_gfs(X, g)[0]
    WLA, WLO = np.meshgrid(g["wrf_lats"], g["wrf_lons"], indexing="ij")
    assert np.allclose(Y[..., 0], WLA, atol=1e-4) and np.allclose(Y[..., 1], WLO, atol=1e-4)


def test_downscaler_predice_formas_y_rangos(entorno):
    m = modelo.Downscaler("unet_v1")
    X = np.random.default_rng(0).normal(size=(6, 17, 13, 4)).astype(np.float32) * [5, 2, 2, 2] + [70, 280, 2, 1]
    t = [f"20261207{h:02d}" for h in range(6)]
    Y = m.predecir(modelo.ventanas(X, t), t)
    assert Y.shape == (6, 70, 35, 4) and np.isfinite(Y).all()
    assert Y[..., 0].min() >= 0 and Y[..., 0].max() <= 100


def test_faltan_pesos_da_mensaje_claro(entorno):
    (entorno["models"] / "unet_v1_seed1.pt").unlink()
    with pytest.raises(modelo.ModeloNoDisponible, match="seed1"):
        modelo.Downscaler("unet_v1")


def test_pesos_de_otra_arquitectura_se_rechazan(entorno):
    torch.save({"capa_rara.weight": torch.zeros(1)}, entorno["models"] / "unet_v1_seed0.pt")
    with pytest.raises(modelo.ModeloNoDisponible):
        modelo.Downscaler("unet_v1")


def test_arquitectura_identica_a_la_del_notebook(entorno):
    """Toma la clase Net TAL CUAL del notebook v1, guarda sus pesos y los carga en la app: deben calzar todas las capas."""
    nb = json.loads((RAIZ / "train" / "submission_notebook.ipynb").read_text())
    src = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "class Net" in "".join(c["source"]))
    ns = dict(np=np, torch=torch, nn=nn, F=F)
    exec(src, ns)
    net = ns["Net"](16)
    sd = net.state_dict()
    for s in [0, 1]:
        torch.save(sd, entorno["models"] / f"unet_v1_seed{s}.pt")
    m = modelo.Downscaler("unet_v1")
    for k, v in sd.items():
        assert torch.equal(m.models[0].state_dict()[k], v)
