# Proyecto Aruba – Gemelo Digital

Proyecto de la asignatura **Proyecto de Computación I** (Universidad Europea de Madrid, curso 2026-2027).

El objetivo es desarrollar un Gemelo Digital de la red eléctrica de Aruba: un modelo de Machine Learning que, a partir de datos meteorológicos, prediga con 15 minutos de antelación y genere alertas visuales mediante una aplicación en Streamlit.

Este repositorio contiene la primera fase del proyecto: el **proceso ETL** que genera el dataset de trabajo.

## Qué hace `dataset.py`

1. Lee las lecturas meteorológicas de `aruba_readings_20260924.json`.
2. Selecciona cinco estaciones: San Nicolaas, Savaneta, Arikok National Park, Queen Beatrix Airport y Alto Vista.
3. Limpia los datos:
   - convierte las fechas a UTC;
   - elimina los duplicados por estación y fecha;
   - descarta temperaturas fuera de 0–55 °C y humedades fuera de 0–100 %.
4. Comprueba la continuidad temporal de cada estación, que debería tener una lectura cada 5 minutos.
5. Descarga de la API histórica de [Open-Meteo](https://open-meteo.com/en/docs/historical-weather-api) la radiación solar (onda corta, directa y difusa) y el viento a 100 m.
6. Une las dos fuentes **hacia atrás y sin interpolar**: cada lectura recibe el último dato horario disponible, con una tolerancia de 60 minutos.
7. Genera los datasets finales, un subconjunto de agosto de 2026 y un informe de calidad.

## Requisitos

- Python 3.10 o superior
- Conexión a internet (para consultar Open-Meteo)

```bash
pip install -r requirements.txt
```

`requirements.txt`:

```
pandas>=2.2
requests
```

## Cómo ejecutarlo

1. Descarga los datos proporcionados por el profesor y extrae `aruba_readings_20260924.rar`.
2. Coloca `aruba_readings_20260924.json` en la raíz del repositorio, junto a `dataset.py`. El nombre debe ser exactamente ese.
3. Desde la raíz del repositorio, ejecuta:

```bash
python dataset.py
```

> El fichero de lecturas (~478 MB) no está en el repositorio porque supera el límite de tamaño de GitHub.

## Resultados

El script crea la carpeta `datos_salida/` con estos archivos:

| Archivo | Contenido |
|---|---|
| `aruba_dataset_limpio.csv` | Lecturas limpias de las cinco estaciones |
| `aruba_mix_renovable.csv` | Dataset limpio enriquecido con Open-Meteo |
| `aruba_mix_renovable_agosto2026.csv` | Subconjunto de agosto de 2026 |
| `open_meteo_original.json` | Respuesta original de la API |
| `open_meteo_horario.csv` | Datos horarios de Open-Meteo en tabla |
| `duplicados_detectados.csv` | Registros duplicados encontrados (si los hay) |
| `registros_fuera_rango.csv` | Registros descartados por el filtro de rangos (si los hay) |
| `informe_calidad.txt` | Resumen de la limpieza, la cobertura y las limitaciones |
| `metadatos.json` | Parámetros y métricas de la ejecución |

Los datasets generados tampoco se suben al repositorio por su tamaño. Se pueden regenerar ejecutando el script.

## Estructura del repositorio

```
├── README.md
├── requirements.txt
├── .gitignore
├── dataset.py
└── aruba_stations.json
```

## Limitaciones conocidas

- Los datos de Open-Meteo proceden de una única coordenada de referencia (12.5211, -69.9683), así que son los mismos para las cinco estaciones.
- Las variables de Open-Meteo son horarias, mientras que las lecturas de las estaciones son cada 5 minutos.
- El dataset no incluye datos de generación ni de consumo eléctrico. Por eso la variable objetivo del modelo es la velocidad del viento (`wind_speed_kmh`).

## Equipo

- Jimena Suárez-Valdés
- Guillermo Briones
- Esteban Laguinge
- Carmen Bolaños

Dirigido por **Miquel Colobran Huguet**.
