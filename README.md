# Proyecto Aruba – Gemelo Digital

Proyecto de la asignatura **Proyecto de Computación I** (Universidad Europea de Madrid, curso 2026-2027).

El objetivo es desarrollar un Gemelo Digital de la red eléctrica de Aruba: un modelo de Machine Learning que, a partir de datos meteorológicos, prediga la velocidad del viento con 15 minutos de antelación y genere alertas visuales mediante una aplicación en Streamlit.

Este repositorio contiene el **proceso ETL**, el **modelado** (dataset de modelado, análisis de variables y entrenamiento) y la **inferencia con sistema de alertas**. La interfaz Streamlit se desarrolla en la fase siguiente.

## Flujo del proyecto

```
aruba_readings_20260924.json
        │  dataset.py  (ETL: limpieza + Open-Meteo)
        ▼
datos_salida/aruba_mix_renovable.csv
        │  modelado_Parte1.py  (lags, targets, división 80/20, baselines)
        ▼
datos_modelado/  (train, test, dataset de modelado)
        │  modelado_Parte2.py  (calidad, EDA, correlación, VIF → selección de variables)
        ▼
datos_analisis/variables_modelo.json
        │  modelado_Parte3.py  (entrena y exporta el modelo)
        ▼
resultados_parte3/modelo_aruba_energia.pkl
        │  predict.py + config_umbrales.json  (predicción + alertas)
        ▼
valor previsto a t+15  ·  estado: estable / advertencia / alerta
```

## Qué hace cada script

| Script | Responsable | Función |
|---|---|---|
| `dataset.py` | Equipo (ETL) | Limpia las cinco estaciones y las enriquece con radiación solar y viento a 100 m de Open-Meteo. |
| `modelado_Parte1.py` | Guillermo Briones | Dataset de modelado: rejilla de 5 min, lags y targets (5/10/15/20 min), división cronológica 80/20 y baselines (Dummy y persistencia). |
| `modelado_Parte2.py` | Esteban Laguinge | Comprobaciones de calidad, EDA del target, correlación y VIF (solo con train). Exporta la selección de variables. |
| `modelado_Parte3.py` | Carmen Bolaños | Compara Ridge, Random Forest y Gradient Boosting con validación temporal, ajusta hiperparámetros y exporta `modelo_aruba_energia.pkl`. |
| `calcular_umbrales.py` | Jimena Suárez-Valdés | Calcula los umbrales de alerta **solo con train** y genera `config_umbrales.json`. |
| `predict.py` | Jimena Suárez-Valdés | Carga el modelo, predice el viento a t+15, lo compara con los umbrales y devuelve el valor y el estado. |
| `ejecutar_pipeline.py` | Equipo | Ejecuta ETL → Parte 1 → Parte 2 → Parte 3 → umbrales (Parte 4) en orden. |

## Requisitos

- Python 3.10 o superior
- Conexión a internet (solo para el ETL, que consulta Open-Meteo)

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
pandas>=2.2
numpy
requests
scikit-learn
joblib
statsmodels
scipy
matplotlib
```

## Cómo ejecutarlo

1. Descarga los datos proporcionados por el profesor y extrae `aruba_readings_20260924.rar`.
2. Coloca `aruba_readings_20260924.json` en la raíz del repositorio, junto a `dataset.py`. El nombre debe ser exactamente ese.
3. Ejecuta todo el pipeline de modelado desde la raíz:

```bash
python ejecutar_pipeline.py
```

También puedes reanudar desde una etapa concreta si ya tienes los CSV intermedios, por ejemplo:

```bash
python ejecutar_pipeline.py --desde parte3
```

> El fichero de lecturas (~478 MB) no está en el repositorio porque supera el límite de tamaño de GitHub. Los datasets y el modelo tampoco se suben: se regeneran ejecutando los scripts.

## Predicción y alertas (Parte 4)

Una vez entrenado el modelo:

1. Los umbrales se calculan solo con el train. `ejecutar_pipeline.py` ya lo hace en su último paso; si quieres recalcularlos por separado:

```bash
python calcular_umbrales.py
# o, desde el pipeline:
python ejecutar_pipeline.py --desde umbrales
```

2. Haz predicciones y obtén el estado de cada fila:

```bash
# Con tus propias lecturas (CSV con las columnas de entrada del modelo):
python predict.py --entrada mis_lecturas.csv --salida predicciones_alertas.csv

# Demostración rápida con unas filas del test:
python predict.py --demo
```

`predict.py` devuelve, por cada fila, el viento previsto a t+15 (km/h) y el estado: **estable**, **advertencia** o **alerta**. La lógica es «a menos viento previsto, mayor riesgo», igual que la alerta por baja generación del enunciado.

> **Umbrales provisionales.** El enunciado define los umbrales en potencia (percentil 15, 15 % y 40 % de la capacidad, alerta por debajo de 500 kW). Como el dataset no tiene generación y el target es la velocidad del viento, los umbrales de `config_umbrales.json` son una aproximación en km/h calculada solo con train: **alerta por debajo del percentil 15** y **advertencia por debajo de la mediana**. El 15 % y el 40 % del viento máximo se guardan como referencia, pero no se usan, porque el 15 % queda por debajo del viento mínimo del train y la alerta no saltaría nunca. Están **pendientes de confirmar con el profesor**.

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── .gitignore
├── aruba_stations.json
├── dataset.py
├── ejecutar_pipeline.py
├── modelado_Parte1.py
├── modelado_Parte2.py
├── modelado_Parte3.py
├── calcular_umbrales.py
├── config_umbrales.json
└── predict.py
```

## Limitaciones conocidas

- Los datos de Open-Meteo proceden de una única coordenada de referencia (12.5211, -69.9683), así que son los mismos para las cinco estaciones.
- Las variables de Open-Meteo son horarias, mientras que las lecturas de las estaciones son cada 5 minutos. Además, al ser históricas y no una previsión, se tratan como exploratorias (posible fuga) y no entran en el modelo base.
- El dataset no incluye datos de generación ni de consumo eléctrico. Por eso la variable objetivo del modelo es la velocidad del viento (`wind_speed_kmh`), y los umbrales de alerta están pendientes de confirmar con el profesor.
- La persistencia (predecir que el viento a t+15 será igual al actual) es un baseline exigente: el modelo debe compararse siempre con ella, no presentarse como superior solo por tener un R² alto.

## Equipo

- Jimena Suárez-Valdés
- Guillermo Briones
- Esteban Laguinge
- Carmen Bolaños

Dirigido por **Miquel Colobran Huguet**.
