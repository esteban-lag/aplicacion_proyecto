# Proyecto Aruba (Meteoguess)

Proyecto de Computación I, Universidad Europea de Madrid, curso 2026-2027.

Modelo de machine learning que predice la velocidad del viento con 15 minutos de antelación en cinco estaciones meteorológicas de Aruba y clasifica cada predicción en un estado de alerta. Los datos disponibles son solo meteorológicos: no hay series de generación ni de consumo eléctrico.

La interfaz en Streamlit se desarrolla en la fase siguiente.

## Flujo

```
datos/aruba_readings_20260924.json + datos/aruba_stations.json
        │  src/dataset.py
        ▼
datos_salida/aruba_meteo_enriquecido.csv
        │  src/modelado_Parte1.py
        ▼
datos_modelado/
        │  src/modelado_Parte2.py
        ▼
datos_analisis/variables_modelo.json
        │  src/modelado_Parte3.py
        ▼
resultados_parte3/modelo_aruba_energia.pkl
        │  src/modelado_Parte2.py --graficos-resultados
        │  src/calcular_umbrales.py + src/predict.py
        ▼
viento previsto a t+15 y estado (estable / advertencia / alerta)
```

## Scripts

| Script | Responsable | Qué hace |
|---|---|---|
| `dataset.py` | Esteban Laguinge | ETL: limpia las 12 estaciones, comprueba el criterio de selección de las cinco y añade radiación solar y viento a 100 m de Open-Meteo, consultados en las coordenadas de cada estación. |
| `modelado_Parte1.py` | Guillermo Briones | Rejilla de 5 min, lags y targets (5/10/15/20 min), división cronológica 80/20 y baselines. |
| `modelado_Parte2.py` | Esteban Laguinge | Comprobaciones de calidad, EDA, correlación, VIF y experimentos con validación cruzada; decide las variables del modelo. Después de la Parte 3, genera los gráficos de resultados. |
| `modelado_Parte3.py` | Carmen Bolaños | Compara Ridge, Random Forest y Gradient Boosting, ajusta hiperparámetros y exporta el modelo. |
| `calcular_umbrales.py` | Jimena Suárez-Valdés | Umbrales de alerta calculados con train (`config/config_umbrales.json`). |
| `predict.py` | Jimena Suárez-Valdés | Predicción y estado de alerta. |
| `ejecutar_pipeline.py` (raíz) | Equipo | Ejecuta todo en orden. |

Todos los scripts están en `src/` y se ejecutan desde la raíz del repositorio.

## Ejecución

Requiere Python 3.10 o superior.

```bash
pip install -r requirements.txt
```

1. Extrae `aruba_readings_20260924.rar` (lo proporciona el profesor) y deja `aruba_readings_20260924.json` en la carpeta `datos/`. No se sube a GitHub por su tamaño (~478 MB).
2. Ejecuta:

```bash
python ejecutar_pipeline.py
python src/predict.py --demo
```

La primera ejecución necesita conexión para descargar Open-Meteo; la respuesta queda guardada en `datos_salida/cache_open_meteo/` y las siguientes ejecuciones la reutilizan.

Si una etapa falla, el pipeline se detiene. Se puede continuar desde una etapa concreta:

```bash
python ejecutar_pipeline.py --desde parte3
```

Otras opciones:

```bash
python src/dataset.py --refrescar-open-meteo     # vuelve a descargar Open-Meteo
python src/dataset.py --sin-open-meteo           # dataset solo con las estaciones
python src/predict.py --entrada lecturas.csv --salida predicciones.csv
```

## Estructura

```
├── README.md
├── requirements.txt
├── ejecutar_pipeline.py
├── src/
│   ├── dataset.py
│   ├── modelado_Parte1.py
│   ├── modelado_Parte2.py
│   ├── modelado_Parte3.py
│   ├── calcular_umbrales.py
│   └── predict.py
├── datos/
│   └── aruba_stations.json
├── config/
│   └── config_umbrales.json
└── docs/
    ├── Memoria_Meteoguess.docx
    └── Diagrama_de_Gantt_Proyecto_Aruba.xlsx
```

## Resultados generados

Se crean en la raíz al ejecutar el pipeline y no se suben al repositorio.

| Carpeta | Contenido principal |
|---|---|
| `datos_salida/` | Dataset, `informe_calidad.txt`, `auditoria_estaciones.csv`, `metadatos.json` |
| `datos_modelado/` | Train, test y baselines |
| `datos_analisis/` | `informe_parte2.md`, `variables_modelo.json`, gráficos |
| `resultados_parte3/` | Modelo, métricas en CV y en test, predicciones del test |

## Umbrales de alerta

El enunciado define los umbrales sobre potencia (percentil 15, 15 % y 40 % de la capacidad y alerta por debajo de 500 kW). Como el target es la velocidad del viento, de momento se usa: alerta por debajo del percentil 15 de train y advertencia por debajo de la mediana. Está pendiente de confirmar con el profesor.

## Limitaciones

- No hay datos de generación ni de consumo, por lo que el target es la velocidad del viento.
- Open-Meteo es un reanálisis con resolución de kilómetros: varias estaciones pueden compartir celda de malla. El ETL indica cuántas celdas distintas hay en `metadatos.json`.
- Los datos de Open-Meteo son horarios (la radiación es la media de la hora anterior y el viento a 100 m un valor instantáneo). Cada lectura recibe el último dato horario de su estación, sin interpolar. Como en uso real no estarían disponibles, no entran en el modelo base; la Parte 2 mide su efecto por separado.
- El modelo se compara siempre con la persistencia (viento en t+15 igual al actual).

## Equipo

Jimena Suárez-Valdés, Guillermo Briones, Esteban Laguinge y Carmen Bolaños. Director: Miquel Colobran Huguet.
