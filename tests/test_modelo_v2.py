"""
La app corre EXACTAMENTE la mezcla del envío de Kaggle: ejecutamos el propio notebook train/final.ipynb
sobre datos falsos, guardamos sus modelos como lo hace el notebook y comparamos sus predicciones
con las de app/modelo_v2.py sobre el mismo GFS.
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
def notebook_y_modelos(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("nb")
    (tmp / "data").mkdir()
    rng = np.random.default_rng(0)
    horas = pd.date_range("2024-05-20", periods=20, freq="h").append(pd.date_range("2024-06-20", periods=20, freq="h"))
    ttr = np.array(horas.strftime("%Y%m%d%H")).astype("U10")      # con horas en los dos cortes de validación
    tte = np.array(pd.date_range("2024-07-02", periods=8, freq="h").strftime("%Y%m%d%H")).astype("U10")
    mk = lambda n: (rng.normal(size=(n, 17, 13, 4)) * [10, 3, 2, 2] + [70, 285, 2, 1]).astype("f4")
    dem = rng.uniform(100, 5800, (70, 35)).astype("f4")
    Y = (rng.normal(size=(40, 70, 35, 4)) * [10, 3, 2, 2] + [70, 285, 2, 1]).astype("f4")
    np.savez(tmp / "data/train.npz", X=mk(40), Y=Y, times=ttr)
    np.savez(tmp / "data/test.npz", X=mk(8), times=tte)
    st = dict(dem=dem, gfs_lats=np.arange(-7.25, -11.26, -0.25), gfs_lons=np.arange(-79, -75.99, 0.25),
              wrf_lats=np.linspace(-10.5, -8.4, 70), wrf_lons=np.linspace(-78.5, -77.3, 35))
    np.savez(tmp / "data/static.npz", **st)

    nb = json.loads((RAIZ / "train" / "final.ipynb").read_text())
    celdas = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    antes = os.getcwd(); os.chdir(tmp); os.environ["QUICK"] = "1"
    try:
        ns = {}
        for src in celdas[:-1]:                      # todo menos la celda final de entrenamiento largo
            exec(src, ns)
    finally:
        os.chdir(antes); os.environ.pop("QUICK", None)

    # modelos "entrenados" = pesos aleatorios con la arquitectura del notebook
    allm = np.ones(len(ns["Ytr"]), bool); S_all = ns["make_stats"](allm, ns["SPEC"]["R3"]); S4 = ns["stats4"](allm)
    torch.manual_seed(0)
    r2 = [ns["Net"](ns["n_fine"](ns["SPEC"]["R2"]), 16).eval() for _ in range(2)]
    cin4 = ns["inputs4"](ns["I3tr"][:1], ns["ttr"][:1], S4).shape[1]
    e4 = [ns["UNet4"](cin4, 16).eval() for _ in range(2)]
    with torch.no_grad():
        for m in r2 + e4:
            m.static.normal_(0, 0.1)                 # que el mapa aprendido no sea cero
    BW = {"RH": [0.334, 0.506, 0.159], "T": [0.391, 0.434, 0.175], "U": [0.416, 0.389, 0.196], "V": [0.346, 0.389, 0.265]}
    BW = {n: (np.array(w) / sum(w)).tolist() for n, w in BW.items()}
    P_r2 = ns["predict"](r2, ns["SPEC"]["R2"], S_all, ns["Wte"], ns["Ite"], ns["tte"])
    P_e4 = ns["predict4"](e4, ns["I3te"], ns["tte"], S4)
    P_e2 = ns["ridge"](ns["ridge_feats"](ns["Itr"], ns["ttr"], S_all), ns["Ytr"], ns["ridge_feats"](ns["Ite"], ns["tte"], S_all))
    P_e2[..., 0] = np.clip(P_e2[..., 0], 0, 100)
    MIX = ["R2", "E4", "E2"]; TP = {"R2": P_r2, "E4": P_e4, "E2": P_e2}
    P = np.stack([sum(BW[n][q] * TP[e][..., v] for q, e in enumerate(MIX)) for v, n in enumerate(["RH", "T", "U", "V"])], -1)
    P[..., 0] = np.clip(P[..., 0], 0, 100)

    # guardar como lo hace la celda final del notebook (+ la celda de la regresión)
    M = tmp / "models"; M.mkdir()
    for s, m in enumerate(r2): torch.save(m.state_dict(), M / f"v2_R2_seed{s}.pt")
    for s, m in enumerate(e4): torch.save(m.state_dict(), M / f"v2_E4_seed{s}.pt")
    np.savez(M / "v2_stats.npz", STATIC5=ns["STATIC5"], EXTRA=ns["EXTRA"], DZ=ns["DZ"], **{k: np.asarray(v) for k, v in S_all.items()})
    np.savez(M / "v2_E4_stats.npz", STATIC11=ns["STATIC11"], **{k: np.asarray(v) for k, v in S4.items()})
    json.dump(dict(mix=MIX, best="R2", width=16, seeds_r2=[0, 1], seeds_e4=[0, 1], blend_w=BW), open(M / "v2_config.json", "w"))
    Xf = ns["ridge_feats"](ns["Itr"], ns["ttr"], S_all)
    mu = Xf.mean(0, keepdims=True); sd = Xf.std(0, keepdims=True) + 1e-6; mu[..., 0] = 0; sd[..., 0] = 1
    A = (Xf - mu) / sd
    beta = np.linalg.solve(np.einsum("nijf,nijg->ijfg", A, A) + 10.0 * np.eye(A.shape[-1])[None, None], np.einsum("nijf,nijv->ijfv", A, ns["Ytr"]))
    np.savez(M / "v2_E2_ridge.npz", mu=mu[0].astype("f4"), sd=sd[0].astype("f4"), beta=beta.astype("f4"))
    np.savez(M / "grid.npz", **st)
    return dict(models=M, ns=ns, P=P, partes=TP)


@pytest.fixture()
def app_v2(notebook_y_modelos, monkeypatch):
    monkeypatch.setenv("RUTA_SEGURA_MODELS", str(notebook_y_modelos["models"]))
    import modelo_v2
    return modelo_v2.DownscalerV2()


def test_cada_pieza_igual_al_notebook(notebook_y_modelos, app_v2):
    ns = notebook_y_modelos["ns"]
    P, partes = app_v2.predecir_detalle(ns["Xte"], ns["tte"])
    for k in ["R2", "E4", "E2"]:
        assert np.allclose(partes[k], notebook_y_modelos["partes"][k], atol=2e-3), k


def test_mezcla_igual_al_envio(notebook_y_modelos, app_v2):
    ns = notebook_y_modelos["ns"]
    P = app_v2.predecir(ns["Xte"], ns["tte"])
    assert P.shape == notebook_y_modelos["P"].shape
    assert np.abs(P - notebook_y_modelos["P"]).max() < 2e-3


def test_faltan_archivos_v2_mensaje_claro(notebook_y_modelos, tmp_path, monkeypatch):
    monkeypatch.setenv("RUTA_SEGURA_MODELS", str(tmp_path))
    import modelo, modelo_v2
    assert not modelo_v2.DownscalerV2.disponible()
    with pytest.raises(modelo.ModeloNoDisponible, match="v2_config.json"):
        modelo_v2.DownscalerV2()


def test_novedad_detecta_condiciones_lejanas(app_v2):
    X = np.broadcast_to(app_v2.S["mu_x"], (3, 17, 13, 4)).copy()
    assert app_v2.novedad(X).max() < 1e-3
    X[1, ..., 1] -= 4 * app_v2.S["sd_x"][1]                  # 4 desvíos más frío
    assert app_v2.novedad(X)[1, 1] == pytest.approx(4, rel=1e-3)
