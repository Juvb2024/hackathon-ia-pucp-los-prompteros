# models/

Aquí van los **pesos de tu modelo final**: los mismos que generaron tu submission de Kaggle y que carga tu producto.

- Guarda solo los pesos, sin el estado del optimizador. Por ejemplo, en PyTorch: `torch.save(model.state_dict(), "models/modelo.pt")`.
- Si aun así pasan de **100 MB** (el límite de GitHub), súbelos a Google Drive o Hugging Face, con acceso para cualquiera con el link, y pon el link en el README principal y aquí.

## Modelo final (mezcla v3 · público 0.49960)

Ya están en esta carpeta (salen de `models_v3.zip`, generado por `train/ronda3.ipynb`):

```
v3_config.json      v3_stats.npz      v3_E4F_stats.npz      v3_E2_ridge.npz
v3_R2_seed0.pt … v3_R2_seed4.pt       v3_E4F_seed0.pt … v3_E4F_seed2.pt
grid.npz (relieve y coordenadas)
```

La app usa la primera mezcla completa que encuentre: v3, luego v2 (`v2_*`, de `train/final.ipynb`); si no hay ninguna, la v1 (`unet_v1_*`).
Los pesos se guardaron en GPU; la app los carga en CPU (`map_location="cpu"`, `weights_only=True`).

Link a los pesos (solo si no están en esta carpeta): [pegar link]
