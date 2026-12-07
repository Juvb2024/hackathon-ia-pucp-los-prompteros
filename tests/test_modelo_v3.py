"""
La app corre EXACTAMENTE la mezcla v3 del envío de Kaggle (público 0.49960): ejecutamos el propio
notebook train/ronda3.ipynb sobre datos falsos (hasta las definiciones de E4F), guardamos sus modelos
como lo hace su celda final y comparamos con app/modelo_v2.py sobre el mismo GFS.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

RAIZ = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def notebook_v3(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nb3")
    (tmp / "data").mkdir()
    rng = np.random.default_rng(1)
    horas = pd.date_range("2024-05-20", periods=20, freq="h").append(pd.date_range("2024-06-20", periods=20, freq="h"))
    ttr = np.array(horas.strftime("%Y%m%d%H")).astype("U10")
    # test con un hueco de 3 h: obliga a usar el respaldo "propia hora t" en t+1 / t+2
    tte = np.array(pd.date_range("2024-07-02", periods=6, freq="h").append(pd.date_range("2024-07-02 09:00", periods=4, freq="h"))
                   .strftime("%Y%m%d%H")).astype("U10")
    mk = lambda n: (rng.normal(size=(n, 17, 13, 4)) * [10, 3, 2, 2] + [70, 285, 2, 1]).astype("f4")
    dem = rng.uniform(100, 5800, (70, 35)).astype("f4")
    Y = (rng.normal(size=(40, 70, 35, 4)) * [10, 3, 2, 2] + [70, 285, 2, 1]).astype("f4")
    np.savez(tmp / "data/train.npz", X=mk(40), Y=Y, times=ttr)
    np.savez(tmp / "data/test.npz", X=mk(len(tte)), times=tte)
    st = dict(dem=dem, gfs_lats=np.arange(-7.25, -11.26, -0.25), gfs_lons=np.arange(-79, -75.99, 0.25),
              wrf_lats=np.linspace(-10.5, -8.4, 70), wrf_lons=np.linspace(-78.5, -77.3, 35))
    np.savez(tmp / "data/static.npz", **st)

    nb = json.loads((RAIZ / "train" / "ronda3.ipynb").read_text())
    celdas = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert "def windows5" in celdas[6] and "FOLDS.items()" in celdas[7]       # si el notebook cambia, que el test lo note
    antes = os.getcwd(); os.chdir(tmp); os.environ["QUICK"] = "1"
    try:
        ns = {}
        for src in celdas[:7]:                       # hasta E4F; sin validación ni entrenamiento largo
            exec(src, ns)
    finally:
        os.chdir(antes); os.environ.pop("QUICK", None)

    allm = np.ones(len(ns["Ytr"]), bool); S_all = ns["make_stats"](allm, ns["SPEC"]["R3"]); S5 = ns["stats5"](allm)
    torch.manual_seed(1)
    r2 = [ns["Net"](ns["n_fine"](ns["SPEC"]["R2"]), 16).eval() for _ in range(2)]
    cin5 = ns["inputs5"](ns["I5tr"][:1], ns["ttr"][:1], S5).shape[1]
    e4f = [ns["UNet4"](cin5, 16).eval() for _ in range(2)]
    with torch.no_grad():
        for m in r2 + e4f:
            m.static.normal_(0, 0.1)
    BW = {"RH": [0.355, 0.486, 0.159], "T": [0.404, 0.440, 0.157], "U": [0.419, 0.385, 0.196], "V": [0.335, 0.415, 0.250]}
    P_r2 = ns["predict"](r2, ns["SPEC"]["R2"], S_all, ns["Wte"], ns["Ite"], ns["tte"])
    P_e4f = ns["predict5"](e4f, ns["I5te"], ns["tte"], S5)
    P_e2 = ns["ridge"](ns["ridge_feats"](ns["Itr"], ns["ttr"], S_all), ns["Ytr"], ns["ridge_feats"](ns["Ite"], ns["tte"], S_all))
    P_e2[..., 0] = np.clip(P_e2[..., 0], 0, 100)
    MIX = ["R2", "E4F", "E2"]; TP = {"R2": P_r2, "E4F": P_e4f, "E2": P_e2}
    P = np.stack([sum(BW[n][q] * TP[e][..., v] for q, e in enumerate(MIX)) for v, n in enumerate(["RH", "T", "U", "V"])], -1)
    P[..., 0] = np.clip(P[..., 0], 0, 100)

    M = tmp / "models"; M.mkdir()
    for s, m in enumerate(r2): torch.save(m.state_dict(), M / f"v3_R2_seed{s}.pt")
    for s, m in enumerate(e4f): torch.save(m.state_dict(), M / f"v3_E4F_seed{s}.pt")
    np.savez(M / "v3_stats.npz", STATIC5=ns["STATIC5"], EXTRA=ns["EXTRA"], DZ=ns["DZ"], **{k: np.asarray(v) for k, v in S_all.items()})
    np.savez(M / "v3_E4F_stats.npz", STATIC11=ns["STATIC11"], **{k: np.asarray(v) for k, v in S5.items()})
    json.dump(dict(mix=MIX, width=16, seeds_r2=[0, 1], seeds_e4f=[0, 1], blend_w=BW), open(M / "v3_config.json", "w"))
    Xf = ns["ridge_feats"](ns["Itr"], ns["ttr"], S_all)
    mu = Xf.mean(0, keepdims=True); sd = Xf.std(0, keepdims=True) + 1e-6; mu[..., 0] = 0; sd[..., 0] = 1
    A = (Xf - mu) / sd
    beta = np.linalg.solve(np.einsum("nijf,nijg->ijfg", A, A) + 10.0 * np.eye(A.shape[-1])[None, None], np.einsum("nijf,nijv->ijfv", A, ns["Ytr"]))
    np.savez(M / "v3_E2_ridge.npz", mu=mu[0].astype("f4"), sd=sd[0].astype("f4"), beta=beta.astype("f4"))
    np.savez(M / "grid.npz", **st)
    return dict(models=M, ns=ns, P=P, partes=TP)


@pytest.fixture()
def app_v3(notebook_v3, monkeypatch):
    monkeypatch.setenv("RUTA_SEGURA_MODELS", str(notebook_v3["models"]))
    import modelo_v2
    return modelo_v2.DownscalerV2()


def test_elige_v3_y_usa_cinco_horas(app_v3):
    assert app_v3.prefijo == "v3" and app_v3.e4_nombre == "E4F" and app_v3.lags4 == (2, 1, 0, -1, -2)
    assert "E4F" in app_v3.version


def test_cada_pieza_v3_igual_al_notebook(notebook_v3, app_v3):
    ns = notebook_v3["ns"]
    _, partes = app_v3.predecir_detalle(ns["Xte"], ns["tte"])
    for k in ["R2", "E4F", "E2"]:
        assert np.allclose(partes[k], notebook_v3["partes"][k], atol=2e-3), k


def test_mezcla_v3_igual_al_envio(notebook_v3, app_v3):
    ns = notebook_v3["ns"]
    P = app_v3.predecir(ns["Xte"], ns["tte"])
    assert np.abs(P - notebook_v3["P"]).max() < 2e-3


def test_v3_tiene_prioridad_sobre_v2(notebook_v3, tmp_path, monkeypatch):
    """Si en models/ están v2 y v3 completos, la app usa v3 (el envío más reciente)."""
    import shutil
    for f in notebook_v3["models"].iterdir():
        shutil.copy(f, tmp_path / f.name)
    for f in ["v2_config.json", "v2_stats.npz", "v2_E4_stats.npz", "v2_E2_ridge.npz"]:
        (tmp_path / f).write_bytes(b"x")
    monkeypatch.setenv("RUTA_SEGURA_MODELS", str(tmp_path))
    import modelo_v2
    assert modelo_v2._version_disponible() == "v3"


def test_v4_mismo_codigo_mas_semillas(notebook_v3, tmp_path, monkeypatch):
    """v4 = mismo código que v3 (train/ronda4.ipynb reutiliza sus celdas), con otro prefijo y otras semillas: la app lo prefiere."""
    import shutil
    nb3 = json.loads((RAIZ / "train" / "ronda3.ipynb").read_text()); nb4 = json.loads((RAIZ / "train" / "ronda4.ipynb").read_text())
    c3 = ["".join(c["source"]) for c in nb3["cells"] if c["cell_type"] == "code"][:7]
    c4 = ["".join(c["source"]) for c in nb4["cells"] if c["cell_type"] == "code"][:7]
    assert c3 == c4                                   # mismas definiciones de R2, E4F y E2
    for f in notebook_v3["models"].iterdir():
        shutil.copy(f, tmp_path / f.name.replace("v3_", "v4_"))
    monkeypatch.setenv("RUTA_SEGURA_MODELS", str(tmp_path))
    import modelo_v2
    D = modelo_v2.DownscalerV2()
    assert D.prefijo == "v4"
    ns = notebook_v3["ns"]
    assert np.abs(D.predecir(ns["Xte"], ns["tte"]) - notebook_v3["P"]).max() < 2e-3
