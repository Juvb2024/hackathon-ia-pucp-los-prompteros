# 🏔️ Ruta Segura · Cordillera Blanca

**Los Prompteros** · Hackathon IA PUCP 2026 (DSC PUCP × Grupo IA-PUCP)

> **¿Subo mañana y a qué hora?** Pronóstico hora por hora a **3 km** para guías y andinistas de la Cordillera Blanca, hecho con nuestro modelo de downscaling (GFS 27 km → 3 km).

> **App en vivo: https://ruta-segura-cordillera.streamlit.app** · Falta: link del video.

## Para quién y qué resuelve

Un guía en Huaraz decide cada día si sube con su grupo y a qué hora sale. Las apps de clima comunes usan el pronóstico global (celdas de ~27 km), que mezcla valle, puna y nevado en un solo número: en la Laguna 69 puede decir 5 °C cuando arriba hay −5 °C y viento fuerte.

**Ruta Segura** baja ese pronóstico a celdas de 3 km con IA y lo traduce en una decisión:

1. **Eliges tu ruta** (Laguna 69, Llanganuco, Parón, campo base del Huascarán, Churup, Ishinca…).
2. **Veredicto por día:** la mejor ventana para salir, o "sin ventana segura" con el motivo.
3. **Semáforo hora por hora** (verde / ámbar / rojo) por viento, sensación térmica, helada y neblina.
4. **"¿Por qué no basta con el pronóstico global?"**: lo que dice el GFS frente a lo que dice nuestro modelo en tu ruta.
5. **Mapa a 3 km** de temperatura, viento y humedad con las rutas.

## El modelo

| | |
|---|---|
| Tarea | Downscaling GFS (17×13, ~27 km) → WRF (70×35, 3 km) de RH, T, U, V en la Cordillera Blanca |
| Mejor resultado hasta hoy | Mezcla por variable R2 + E4F + E2 (U-Net con terreno, U-Net sobre cálculo físico con GFS de t−2 a t+2, regresión por píxel; 8 + 5 semillas) · **0.50104** público |
| Validación | 2 cortes temporales (2.ª quincena de junio y de mayo), métrica oficial |
| Notebook final | [`train/ronda4.ipynb`](train/ronda4.ipynb): valida en 2 cortes, ajusta los pesos de la mezcla en un corte y los mide en el otro, hace bootstrap por días, comprueba la confianza y los umbrales del semáforo, entrena la mezcla R2 + E4F + E2 y genera el `submission.csv` y los pesos de `models/` |

Proceso completo, con cada técnica medida igual:

- [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb) — v1: U-Net con relieve, 3 horas del GFS, ensamble de 3 semillas (0.466 público).
- [`train/lab_tecnicas.ipynb`](train/lab_tecnicas.ipynb) — laboratorio: 6 técnicas en los mismos 2 cortes y mezcla por variable (0.486 público).
- [`train/estres_modelo.ipynb`](train/estres_modelo.ipynb) — prueba de estrés del modelo (red team).
- [`train/ronda3.ipynb`](train/ronda3.ipynb) — ronda 3: E4F (GFS de t−2 a t+2), regla "gana en los dos cortes o no se envía" (0.49960 público).
- [`train/final.ipynb`](train/final.ipynb) — mezcla v2 R2 + E4 + E2 (0.49874 público), respaldo.
- [`train/ronda2.ipynb`](train/ronda2.ipynb) — ronda 2: arquitectura v1 + EMA + variables del terreno + primer cálculo físico, mezclada con las mejores del laboratorio.

Ingeniería de variables con criterio de montaña: altura relativa al terreno que "ve" el GFS, pendientes, orientación de la ladera, curvatura, posición valle/cresta a 2 escalas, temperatura corregida por altura y humedad recalculada conservando el vapor de agua. Solo se usa la data oficial de la competencia para entrenar.

## Cómo correrlo en local

```bash
git clone https://github.com/Juvb2024/hackathon-ia-pucp-los-prompteros
cd hackathon-ia-pucp-los-prompteros
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1) Data oficial (desde Kaggle) en data/  → ver data/README.md
# 2) Pesos del modelo en models/          → ver models/README.md
python app/preparar_grilla.py               # coordenadas y relieve para la app
streamlit run app/app.py
```

La app descarga el GFS actual de Open-Meteo, lo guarda en caché por 3 horas y, si Open-Meteo falla, usa la última descarga guardada y lo avisa.

## Calidad, pruebas y seguridad

```bash
pip install -r requirements-dev.txt
python -m pytest -q tests        # 49 pruebas, sin necesitar la data de Kaggle (usan datos falsos con las mismas formas)
```

Qué se verifica:

- **Mismo modelo que en Kaggle:** una prueba ejecuta el propio notebook de la ronda 3 (`train/ronda3.ipynb`, cuyas definiciones reutiliza tal cual `train/ronda4.ipynb`) sobre datos falsos, guarda sus modelos igual que el notebook y comprueba que la app da **la misma predicción** pieza por pieza (R2, E4F, E2) y en la mezcla, incluso con horas faltantes en t+1 / t+2. Lo mismo para la mezcla v2 (`train/final.ipynb`).
- **Confianza honesta:** la app muestra confianza alta, media o baja por hora según cuánto discrepan los 3 modelos de la mezcla, y avisa cuando el GFS trae condiciones poco vistas en el entrenamiento (feb–jun), como puede pasar en la época seca.
- **Casos raros del pronóstico:** si Open-Meteo devuelve horas incompletas, las ventanas `[t-2, t-1, t]` se arman por hora real (no por posición), igual que en el entrenamiento.
- **Reglas de montaña:** sensación térmica contra la tabla de Environment Canada, umbrales del semáforo, ajuste a la altitud del punto clave (−6.5 °C/km, con tope de 1 km) con humedad recalculada, y ventanas de salida que se cortan si falta una hora.
- **La app completa** arranca, calcula y cambia de ruta sin errores; sin pesos muestra un mensaje que dice qué falta.
- **Seguridad:** los pesos se cargan con `weights_only=True` (no ejecutan código), no hay claves en el repositorio (Open-Meteo no pide API key) y la data oficial no se sube (ni los `.npz` de Kaggle ni el CSV de ejemplo). Solo va la grilla de relieve `models/grid.npz`, que la organización confirmó que se puede publicar.
- **Pruebas de estrés (red team):** le damos a propósito datos malos — horas vacías, temperatura en °C en vez de Kelvin, viento imposible, horas repetidas o desordenadas, caché dañada, sin internet, pronósticos de pocas horas, todo en rojo — y comprobamos que la app **nunca muestra un pronóstico falso sin avisar**: omite o recorta lo dudoso con aviso, o se niega con un mensaje claro.
- **Estrés del modelo con la data real:** [`train/estres_modelo.ipynb`](train/estres_modelo.ipynb) simula un cambio de estación exagerado (entrena con feb–abr y mide en junio), descompone el error en correlación y sesgos (Murphy, 1988), mete ruido al GFS, quita horas, prueba que +1 K en el GFS mueva la predicción de forma razonable y mide los peores casos (madrugadas, alturas, viento fuerte).
- **Pruebas de falsación con la data real** ([`tools/falsacion.py`](tools/falsacion.py), ~1 min en CPU): le damos al modelo final datos "tentadores" para ver si se contradice — GFS +1 K, más húmedo, viento ×2, horas desordenadas, ruido mínimo, GFS fijo cambiando solo la hora, calma total — y comprobamos que responde como manda la física (más alto = más frío a ~−3.9 °C/km, madrugada más fría que la tarde, sigue al GFS hacia la época seca). Resultado: 10/10.
- Las pruebas corren solas en GitHub Actions en cada cambio.

## Limitaciones

- Umbrales del semáforo **orientativos** (viento ámbar ≥ 29 km/h, rojo ≥ 43 km/h; sensación térmica ámbar ≤ −10 °C, rojo ≤ −20 °C). No reemplazan el criterio del guía ni los avisos oficiales.
- Coordenadas y altitudes de las rutas aproximadas.
- El modelo se entrenó con febrero–junio de 2024; el viento (U, V) es la variable más difícil.

## Equipo

Los Prompteros · Carlos Villarreal, Joseph Romero, Gonzalo Salvador

Video pitch: [pendiente] · App desplegada: https://ruta-segura-cordillera.streamlit.app

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
