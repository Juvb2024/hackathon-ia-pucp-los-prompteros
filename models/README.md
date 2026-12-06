# models/

Aquí van los **pesos de tu modelo final**: los mismos que generaron tu submission de Kaggle y que carga tu producto.

- Guarda solo los pesos, sin el estado del optimizador. Por ejemplo, en PyTorch: `torch.save(model.state_dict(), "models/modelo.pt")`.
- Si aun así pasan de **100 MB** (el límite de GitHub), súbelos a Google Drive o Hugging Face, con acceso para cualquiera con el link, y pon el link en el README principal y aquí.

## Modelo final (mezcla v2)

Descomprime aquí `models_final.zip` (sale de `train/final.ipynb`). Debe quedar:

```
v2_config.json      v2_stats.npz      v2_E4_stats.npz      v2_E2_ridge.npz
v2_R2_seed0.pt … v2_R2_seed4.pt       v2_E4_seed0.pt … v2_E4_seed2.pt
```

Con esos archivos la app usa la mezcla final; si faltan, usa la v1 (`unet_v1_*`).

Link a los pesos (solo si no están en esta carpeta): [pegar link]
