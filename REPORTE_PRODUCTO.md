# Reporte del producto · Los Prompteros

**Integrantes:** Carlos Villarreal, Joseph Romero, Gonzalo Salvador
**Producto:** **Ruta Segura · Cordillera Blanca** — **https://ruta-segura-cordillera.streamlit.app** · también se ejecuta en local (ver README)
**Video pitch:** [link: pendiente]

---

## 1. ¿Qué modelo o arquitectura usaron?

Una **mezcla de tres modelos**, cada uno fuerte en algo distinto, con pesos por variable elegidos en validación:

- **R2 · encoder + U-Net anclada en la climatología.** Un encoder convolucional lee el GFS en su propia grilla de 27 km (horas t−2, t−1 y t, 4 variables), lo lleva a 3 km con las coordenadas reales y una U-Net de 3 niveles predice la **anomalía** respecto de la climatología de esa hora. Usa 11 variables del terreno creadas desde la altura: altura relativa a lo que "ve" el GFS, pendientes, orientación de la ladera, curvatura y si el punto está en un valle o una cresta (a 2 escalas). Promedio móvil de pesos (EMA). 5 semillas.
- **E4 · U-Net a 3 km que corrige un cálculo físico.** Primero un *first guess* con física de montaña: temperatura del GFS corregida por la diferencia de altura (tasa de −3.2 °C/km estimada con el train) y humedad relativa recalculada conservando el vapor de agua. La U-Net solo aprende lo que le falta a ese cálculo. 3 semillas.
- **E2 · regresión por píxel (MOS clásico).** Cada punto del mapa aprende su propio sesgo; se equivoca distinto que las redes y suma en la mezcla.

Pérdida: MSE sobre variables normalizadas (equivale a pesar cada variable como la métrica oficial). **Validación temporal con 2 cortes**, nunca al azar: A = 2.ª quincena de junio (lo más parecido al test, época seca) y B = 2.ª quincena de mayo. Solo aceptamos un cambio si mejora en los dos.

| | |
|---|---|
| Arquitectura | Mezcla por variable: R2 (encoder + U-Net, 5 semillas) + E4 (U-Net residual sobre cálculo físico, 3 semillas) + E2 (regresión por píxel) |
| Parámetros / tamaño de los pesos | ~29.9 M parámetros en total (3.8 M por red R2, 3.7 M por red E4) · 116 MB en `models/` |
| Score en el leaderboard público | **0.49874** (mezcla final) · referencia del starter ≈ 0.40 |
| Score en tu validación local | 0.381 (corte A, 2.ª quincena de junio) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ≈ 3.5 s en CPU (2 hilos), sin GPU |

Cómo llegamos (todo está en `train/`): v1 (0.466) → laboratorio de 6 técnicas medidas con la misma validación (0.486) → ronda 2, que juntó lo mejor de cada familia (0.499). Lo que **no** sirvió también quedó medido: dar más peso a los días "parecidos al test" (E5) no ayudó, y el cálculo físico funciona mejor como base de la corrección que como entrada extra.

## 2. ¿Para quién es y qué problema le resuelve?

**Guías y andinistas de la Cordillera Blanca** (Huaraz, Áncash). Cada tarde deciden **si salen al día siguiente y a qué hora**: a Laguna 69, al campo base del Huascarán, a Pastoruri. Hoy deciden con apps de clima globales que muestran **un solo número para una celda de ~27 km** que mezcla el fondo del valle, la puna y el nevado. En la montaña eso falla justo donde importa: el GFS puede marcar 2 °C donde en el paso a 4 600 m hay −6 °C de sensación térmica y viento fuerte.

Con Ruta Segura el guía elige su ruta y ve, **hora por hora y a 3 km**, si las condiciones están en verde, ámbar o rojo, con el motivo ("viento 45 km/h", "sensación térmica −18 °C", "bajo 0 °C: hielo") y la **mejor ventana de salida**.

## 3. ¿Cuál es la propuesta de valor del producto?

**"¿Subo mañana y a qué hora?", respondido para tu ruta, a 3 km y con el motivo.** El guía pasa de interpretar un pronóstico global genérico a recibir una decisión concreta (ventana de salida) con la razón y un nivel de confianza, lo que reduce salidas en condiciones peligrosas y horas perdidas esperando en el camino.

## 4. ¿Por qué tu producto es diferente a algo usual?

- **Resolución donde importa:** 3 km en vez de ~27 km, corrigiendo por relieve real (valles, crestas, laderas) y ajustando además a la altitud del punto clave de la ruta.
- **Decide, no solo informa:** semáforo por hora con umbrales de montaña y la mejor ventana de salida según el tipo de ruta (alta montaña desde la madrugada, trekking desde las 4 a. m.).
- **Muestra su propio valor:** compara en la misma ruta lo que dice el GFS global con lo que dice nuestro modelo.
- **Honesto con la incertidumbre:** confianza alta/media/baja por hora según cuánto discrepan los 3 modelos, y un aviso cuando el GFS trae condiciones poco vistas en el entrenamiento (feb–jun), como puede pasar en la época seca.
- **Nunca muestra un pronóstico falso sin avisar:** control de calidad del GFS (horas vacías, unidades equivocadas, valores imposibles) y uso de la última descarga si Open-Meteo falla.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **GFS actual** de Open-Meteo con `app/gfs_forecast.py` (72 h + 2 h de historia), en caché por 3 h; si falla, última descarga guardada con aviso.
2. **Control de calidad** (`validar_gfs`): ordena, quita horas repetidas o incompletas, recorta valores apenas fuera de rango y rechaza datos imposibles.
3. **Nuestro modelo** (`app/modelo_v2.py`): la **misma mezcla R2 + E4 + E2 del envío de Kaggle**, con los mismos pesos. Una prueba automática ejecuta el notebook de entrenamiento y verifica que la app da la misma predicción.
4. **Negocio de montaña** (`app/montana.py`): para la celda de 3 km de cada ruta ajusta a la altitud del punto clave, calcula sensación térmica (índice de Environment Canada), semáforo, motivos y ventanas de salida.
5. **Pantalla** (Streamlit): veredicto por día, semáforo hora por hora, comparación con el GFS y mapa a 3 km con la línea de tiempo.

## 6. Limitaciones y próximos pasos

- **Cambio de estación:** entrenamos con feb–jun y el test es jul–ago (época seca). Por eso preferimos modelos anclados al GFS del día, validamos en junio y la app avisa cuando las condiciones salen de lo visto. Medimos además que las ganancias en validación se trasladan a la tabla pública a la mitad: el orden se mantiene, el tamaño no.
- **El viento es lo más difícil** (score por variable ~0.20–0.28 frente a ~0.48–0.56 en humedad y temperatura), sobre todo en extremos.
- **Umbrales y coordenadas de las rutas son orientativos**; los validaríamos con guías de la Casa de Guías de Huaraz.
- **Próximos pasos:** usar también las horas siguientes del GFS (ronda 3), comparar contra estaciones del SENAMHI en Huaraz, alertas por WhatsApp para la ruta elegida y resumen en quechua.
