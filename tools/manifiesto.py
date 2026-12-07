"""
Trazabilidad: huella (SHA-256) de cada pieza que va del dato al producto.
Si alguien cambia un peso, un notebook o la app, la huella cambia y se nota.

    python tools/manifiesto.py            # escribe MANIFIESTO.json
    python tools/manifiesto.py --check    # verifica que nada cambió
"""
import hashlib
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
PIEZAS = {
    "1_notebook_validacion_y_final": ["train/ronda4.ipynb", "train/ronda3.ipynb"],
    "3_pesos_y_estadisticas": sorted(str(p.relative_to(RAIZ)) for p in (RAIZ / "models").glob("v4_*")) + ["models/grid.npz"],
    "4_producto": ["app/app.py", "app/modelo_v2.py", "app/modelo.py", "app/montana.py", "app/gfs_forecast.py"],
}


def sha(p):
    return hashlib.sha256((RAIZ / p).read_bytes()).hexdigest()


def construir():
    return {etapa: {p: sha(p) for p in archivos} for etapa, archivos in PIEZAS.items()}


if __name__ == "__main__":
    actual = construir()
    ruta = RAIZ / "MANIFIESTO.json"
    if "--check" in sys.argv:
        guardado = json.loads(ruta.read_text())
        cambios = [p for e in actual for p, h in guardado.get(e, {}).items() if actual[e].get(p) != h]
        print("Sin cambios ✅" if not cambios else f"Cambiaron: {cambios}")
        sys.exit(1 if cambios else 0)
    ruta.write_text(json.dumps(dict(envio_kaggle="submission R4.csv · público 0.50104 · ronda4 BLEND R2x8+E4Fx5+E2 · cruce 0.3584 · confianza calibrada",
                                    flujo="GFS (Open-Meteo) → app/modelo_v2.py (pesos models/v4_*) → app/montana.py → app/app.py",
                                    **actual), indent=2, ensure_ascii=False))
    print("MANIFIESTO.json escrito")
