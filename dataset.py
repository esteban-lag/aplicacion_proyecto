"""
ETL del proyecto Aruba (Meteoguess).
Autor: Esteban Laguinge

Entradas: datos/aruba_readings_20260924.json, datos/aruba_stations.json y la API historica de Open-Meteo.
Salida principal: datos_salida/aruba_meteo_enriquecido.csv

Uso (desde la raiz del repositorio):
    python src/dataset.py
    python src/dataset.py --refrescar-open-meteo   (vuelve a descargar aunque haya cache)
    python src/dataset.py --sin-open-meteo
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# --- Configuracion ---

ARCHIVO_LECTURAS = "datos/aruba_readings_20260924.json"
ARCHIVO_ESTACIONES = "datos/aruba_stations.json"
CARPETA_SALIDA = Path("datos_salida")

NOMBRE_DATASET = "aruba_meteo_enriquecido.csv"
NOMBRE_DATASET_AGOSTO = "aruba_meteo_enriquecido_agosto2026.csv"

ESTACIONES_SELECCIONADAS = [
    "San Nicolaas",
    "Savaneta",
    "Arikok National Park",
    "Queen Beatrix Airport",
    "Alto Vista",
]

VARIABLES = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "wind_direction_deg",
    "pressure_hpa",
    "precipitation_mm",
    "visibility_km",
    "uv_index",
]

RANGOS = {
    "temperature_c": (0, 55),
    "humidity_pct": (0, 100),
}
# Una direccion fuera de rango se deja como NaN, sin descartar la fila
RANGO_DIRECCION = (0, 360)

# Criterio de seleccion de estaciones
COBERTURA_MIN_PCT = 95.0
RADIO_MAX_KM = 4.5

ZONA_HORARIA = "America/Aruba"
FRECUENCIA = "5min"

INICIO_AGOSTO = pd.Timestamp("2026-08-01 00:00:00", tz=ZONA_HORARIA)
FIN_AGOSTO = pd.Timestamp("2026-09-01 00:00:00", tz=ZONA_HORARIA)

URL_API = "https://archive-api.open-meteo.com/v1/archive"
FUENTE_API = "Open-Meteo Historical Weather API"
CARPETA_CACHE = CARPETA_SALIDA / "cache_open_meteo"
TIEMPO_LIMITE = (20, 180)  # conexion, lectura (s)

VARIABLES_API = {
    "shortwave_radiation": "solar_shortwave_wm2",
    "direct_radiation": "solar_direct_wm2",
    "diffuse_radiation": "solar_diffuse_wm2",
    "wind_speed_100m": "wind_speed_100m_kmh",
    "wind_direction_100m": "wind_direction_100m_deg",
}

# Segun la documentacion de Open-Meteo
SEMANTICA_API = {
    "solar_shortwave_wm2": "media de la hora anterior: el valor de HH:00 resume (HH-1):00-HH:00",
    "solar_direct_wm2": "media de la hora anterior: el valor de HH:00 resume (HH-1):00-HH:00",
    "solar_diffuse_wm2": "media de la hora anterior: el valor de HH:00 resume (HH-1):00-HH:00",
    "wind_speed_100m_kmh": "valor instantaneo en HH:00",
    "wind_direction_100m_deg": "valor instantaneo en HH:00",
}

# Cada lectura toma el dato horario de su hora (HH:00), con 55 min de antiguedad como maximo
TOLERANCIA_UNION = pd.Timedelta("55min")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


# --- Utilidades ---

def huella_sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


def distancia_km(lat1, lon1, lat2, lon2) -> float:
    """Distancia de haversine en km."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    h = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * math.asin(min(1.0, math.sqrt(h)))


def guardar_json(ruta: Path, datos) -> None:
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


# --- 1. Catalogo y lecturas ---

def cargar_catalogo(ruta: Path) -> pd.DataFrame:
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra el catalogo de estaciones: {ruta}")
    catalogo = pd.read_json(ruta).rename(columns={"id": "station_id", "name": "station_name"})
    obligatorias = ["station_id", "station_name", "code", "district",
                    "latitude", "longitude", "elevation_m", "is_active"]
    faltan = [c for c in obligatorias if c not in catalogo.columns]
    if faltan:
        raise ValueError(f"Faltan campos en el catalogo de estaciones: {faltan}")
    catalogo = catalogo[obligatorias].copy()
    catalogo["station_id"] = catalogo["station_id"].astype(str).str.strip()
    if catalogo["station_id"].duplicated().any() or catalogo["station_name"].duplicated().any():
        raise ValueError("El catalogo tiene ids o nombres de estacion repetidos.")
    if not (catalogo["latitude"].between(-90, 90) & catalogo["longitude"].between(-180, 180)).all():
        raise ValueError("El catalogo tiene coordenadas invalidas.")
    ausentes = sorted(set(ESTACIONES_SELECCIONADAS) - set(catalogo["station_name"]))
    if ausentes:
        raise ValueError(f"Estaciones seleccionadas que no estan en el catalogo: {ausentes}")
    catalogo["seleccionada"] = catalogo["station_name"].isin(ESTACIONES_SELECCIONADAS)
    return catalogo.reset_index(drop=True)


def cargar_lecturas(ruta: Path, catalogo: pd.DataFrame) -> pd.DataFrame:
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra {ruta}")
    logging.info("Leyendo %s ...", ruta)
    df = pd.read_json(ruta)

    faltan = [c for c in ["station_id", "timestamp", *VARIABLES] if c not in df.columns]
    if faltan:
        raise ValueError(f"Faltan columnas obligatorias en las lecturas: {faltan}")

    if df["station_id"].isna().any():
        raise ValueError("Hay lecturas sin station_id.")
    df["station_id"] = df["station_id"].astype(str).str.strip()
    desconocidas = sorted(set(df["station_id"]) - set(catalogo["station_id"]))
    if desconocidas:
        raise ValueError(f"Lecturas de estaciones que no estan en el catalogo: {desconocidas[:5]}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    if df["timestamp"].isna().any():
        raise ValueError("Existen timestamps invalidos en las lecturas.")
    for variable in VARIABLES:
        df[variable] = pd.to_numeric(df[variable], errors="coerce")

    if "id" in df.columns:
        df = df.drop(columns=["id"])
    # stable: con duplicados se queda la primera lectura del fichero
    return df.sort_values(["station_id", "timestamp"], kind="stable").reset_index(drop=True)


# --- 2. Limpieza (mismos criterios para las 12 estaciones) ---

def limpiar_lecturas(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filtros en orden: duplicados, rango de temperatura/humedad y viento invalido."""
    brutas = df.groupby("station_id").size()

    duplicada = df.duplicated(["station_id", "timestamp"], keep="first")
    sin_dup = df.loc[~duplicada].copy()

    rango_mal = pd.Series(False, index=sin_dup.index)
    for variable, (minimo, maximo) in RANGOS.items():
        rango_mal |= ~sin_dup[variable].between(minimo, maximo)
    viento_mal = ~rango_mal & ~(sin_dup["wind_speed_kmh"] >= 0)

    descartados = pd.concat([
        df.loc[duplicada].assign(motivo_descarte="duplicado (station_id, timestamp)"),
        sin_dup.loc[rango_mal].assign(motivo_descarte="temperatura o humedad fuera de rango"),
        sin_dup.loc[viento_mal].assign(motivo_descarte="velocidad del viento ausente o negativa"),
    ], ignore_index=True)

    limpio = sin_dup.loc[~rango_mal & ~viento_mal].copy()
    direccion_mal = limpio["wind_direction_deg"].notna() & ~limpio["wind_direction_deg"].between(*RANGO_DIRECCION)
    limpio.loc[direccion_mal, "wind_direction_deg"] = np.nan

    conteos = pd.DataFrame({
        "lecturas_brutas": brutas,
        "duplicados": df.loc[duplicada].groupby("station_id").size(),
        "fuera_de_rango": sin_dup.loc[rango_mal].groupby("station_id").size(),
        "viento_invalido": sin_dup.loc[viento_mal].groupby("station_id").size(),
        "direccion_anulada": limpio.loc[direccion_mal].groupby("station_id").size(),
        "lecturas_validas": limpio.groupby("station_id").size(),
        "filas_con_algun_nulo": limpio[VARIABLES].isna().any(axis=1).groupby(limpio["station_id"]).sum(),
        "fuera_de_rejilla_5min": (limpio["timestamp"] != limpio["timestamp"].dt.floor(FRECUENCIA))
                                 .groupby(limpio["station_id"]).sum(),
    }).fillna(0).astype(int)
    conteos.index.name = "station_id"
    return limpio.reset_index(drop=True), conteos.reset_index(), descartados


# --- 3. Seleccion de estaciones ---

def radio_cobertura(indices_seleccion, matriz) -> float:
    """Distancia maxima de una estacion de la red a su seleccionada mas cercana."""
    return float(matriz[:, list(indices_seleccion)].min(axis=1).max())


def auditar_seleccion(limpio: pd.DataFrame, conteos: pd.DataFrame,
                      catalogo: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    a) Calidad: activa y cobertura >= COBERTURA_MIN_PCT.
    b) Espacial: minimo numero de estaciones que deja toda la red a <= RADIO_MAX_KM.
    c) Redundancia: correlacion del viento de cada descartada con su seleccionada mas cercana.
    """
    tabla = catalogo.merge(conteos, on="station_id", how="left").fillna(
        {c: 0 for c in conteos.columns if c != "station_id"})

    # a) cobertura sobre una rejilla comun
    rejilla = pd.date_range(limpio["timestamp"].min(), limpio["timestamp"].max(), freq=FRECUENCIA)
    en_rejilla = limpio[limpio["timestamp"].isin(rejilla)].groupby("station_id").size()
    tabla["lecturas_en_rejilla"] = tabla["station_id"].map(en_rejilla).fillna(0).astype(int)
    tabla["lecturas_esperadas"] = len(rejilla)
    tabla["huecos"] = tabla["lecturas_esperadas"] - tabla["lecturas_en_rejilla"]
    tabla["cobertura_pct"] = (100 * tabla["lecturas_en_rejilla"] / len(rejilla)).round(3)
    tabla["cumple_calidad"] = tabla["is_active"].astype(bool) & (tabla["cobertura_pct"] >= COBERTURA_MIN_PCT)

    # b) criterio espacial
    n = len(tabla)
    matriz = np.array([[distancia_km(tabla.latitude[i], tabla.longitude[i],
                                     tabla.latitude[j], tabla.longitude[j]) for j in range(n)]
                       for i in range(n)])
    sel = list(tabla.index[tabla["seleccionada"]])
    candidatas = list(tabla.index[tabla["cumple_calidad"]])

    mas_cercana = matriz[:, sel].argmin(axis=1)
    tabla["seleccionada_mas_cercana"] = [tabla.station_name[sel[k]] for k in mas_cercana]
    tabla["distancia_km"] = matriz[:, sel].min(axis=1).round(3)
    tabla["radio_red_sin_esta_estacion_km"] = [
        round(radio_cobertura([s for s in sel if s != i], matriz), 3) if i in sel else np.nan
        for i in range(n)]
    tabla["necesaria_para_el_radio"] = tabla["radio_red_sin_esta_estacion_km"] > RADIO_MAX_KM

    radio_minimo_por_k = {}
    validas_por_k = {}
    for k in range(1, len(candidatas) + 1):
        combinaciones = list(itertools.combinations(candidatas, k))
        radios = [radio_cobertura(c, matriz) for c in combinaciones]
        radio_minimo_por_k[k] = round(min(radios), 3)
        validas_por_k[k] = [c for c, r in zip(combinaciones, radios) if r <= RADIO_MAX_KM]
    k_minimo = next((k for k in validas_por_k if validas_por_k[k]), None)

    # puesto de la seleccion entre las combinaciones validas, por cobertura media
    posicion = None
    validas_mismo_k = validas_por_k.get(len(sel), [])
    if tuple(sorted(sel)) in {tuple(sorted(c)) for c in validas_mismo_k}:
        coberturas = sorted((tabla.cobertura_pct[list(c)].mean() for c in validas_mismo_k), reverse=True)
        propia = tabla.cobertura_pct[sel].mean()
        posicion = int(1 + sum(c > propia + 1e-9 for c in coberturas))

    # c) redundancia
    ancho = limpio.pivot(index="timestamp", columns="station_id", values="wind_speed_kmh")
    correlaciones, comunes = [], []
    for i in range(n):
        if tabla.seleccionada[i]:
            correlaciones.append(np.nan)
            comunes.append(np.nan)
            continue
        a, b = tabla.station_id[i], tabla.station_id[sel[mas_cercana[i]]]
        par = ancho[[a, b]].dropna() if a in ancho and b in ancho else pd.DataFrame()
        comunes.append(len(par))
        correlaciones.append(round(float(par[a].corr(par[b])), 4) if len(par) > 2 else np.nan)
    tabla["correlacion_viento_con_seleccionada"] = correlaciones
    tabla["lecturas_comunes_para_correlacion"] = comunes

    radio_sel = radio_cobertura(sel, matriz)
    resumen = {
        "criterio": {
            "calidad": f"activa y cobertura >= {COBERTURA_MIN_PCT} % sobre la rejilla comun de 5 min",
            "espacial": f"minimo numero de estaciones que deja toda la red a <= {RADIO_MAX_KM} km",
            "redundancia": "correlacion del viento de cada descartada con su seleccionada mas cercana",
        },
        "rejilla_comun": {"inicio": str(rejilla.min()), "fin": str(rejilla.max()), "instantes": len(rejilla)},
        "estaciones_red": n,
        "estaciones_que_cumplen_calidad": int(len(candidatas)),
        "radio_minimo_alcanzable_por_numero_de_estaciones_km": radio_minimo_por_k,
        "numero_minimo_de_estaciones": k_minimo,
        "combinaciones_validas_con_ese_numero": len(validas_por_k.get(k_minimo, [])) if k_minimo else 0,
        "seleccion": [tabla.station_name[i] for i in sel],
        "radio_de_la_seleccion_km": round(radio_sel, 3),
        "posicion_de_la_seleccion_por_cobertura_media": posicion,
        "combinaciones_validas_del_mismo_tamano": len(validas_mismo_k),
    }

    errores = []
    if not tabla.loc[sel, "cumple_calidad"].all():
        malas = tabla.loc[sel][~tabla.loc[sel, "cumple_calidad"]]
        errores.append("seleccionadas que no cumplen calidad: "
                       + ", ".join(f"{r.station_name} ({r.cobertura_pct} %)" for r in malas.itertuples()))
    if radio_sel > RADIO_MAX_KM:
        errores.append(f"la seleccion deja estaciones a {radio_sel:.2f} km (> {RADIO_MAX_KM} km)")
    if errores:
        raise ValueError("La seleccion de estaciones no cumple el criterio: " + "; ".join(errores))
    if k_minimo is not None and k_minimo < len(sel):
        logging.warning("Con %s estaciones tambien se cumpliria el radio; la seleccion no es minima.", k_minimo)
    resumen["seleccion_cumple_criterio"] = True
    resumen["seleccion_es_de_tamano_minimo"] = k_minimo == len(sel)
    return tabla, resumen


# --- 4. Open-Meteo por estacion ---

def crear_sesion() -> requests.Session:
    reintentos = Retry(total=5, connect=5, read=5, backoff_factor=1,
                       status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"])
    sesion = requests.Session()
    sesion.mount("https://", HTTPAdapter(max_retries=reintentos))
    sesion.headers.update({"User-Agent": "Meteoguess/1.0 (proyecto academico UEM)"})
    return sesion


def parametros_open_meteo(estaciones: pd.DataFrame, inicio: str, fin: str) -> dict:
    return {
        "latitude": ",".join(f"{v:.4f}" for v in estaciones["latitude"]),
        "longitude": ",".join(f"{v:.4f}" for v in estaciones["longitude"]),
        "elevation": ",".join(f"{float(v):.1f}" for v in estaciones["elevation_m"]),
        "start_date": inicio,
        "end_date": fin,
        "hourly": ",".join(VARIABLES_API),
        "timezone": "GMT",
        "wind_speed_unit": "kmh",
        "timeformat": "iso8601",
    }


def descargar_o_cache(parametros: dict, refrescar: bool) -> tuple[list, dict]:
    """Usa la respuesta guardada si existe con los mismos parametros; si no, descarga."""
    CARPETA_CACHE.mkdir(parents=True, exist_ok=True)
    clave = hashlib.sha256(json.dumps(parametros, sort_keys=True).encode()).hexdigest()[:16]
    ruta = CARPETA_CACHE / f"open_meteo_{clave}.json"

    if ruta.exists() and not refrescar:
        guardado = json.loads(ruta.read_text(encoding="utf-8"))
        logging.info("Open-Meteo: usando la cache %s (descargada el %s)", ruta.name, guardado["descargado_utc"])
        info = {k: guardado[k] for k in ("url", "parametros", "descargado_utc")}
        info.update({"cache": str(ruta), "desde_cache": True})
        return guardado["respuesta"], info

    logging.info("Consultando Open-Meteo para %s estaciones...", len(parametros["latitude"].split(",")))
    respuesta = crear_sesion().get(URL_API, params=parametros, timeout=TIEMPO_LIMITE)
    if respuesta.status_code >= 400:
        try:
            motivo = respuesta.json().get("reason", "")
        except ValueError:
            motivo = respuesta.text[:200]
        raise RuntimeError(f"Open-Meteo respondio {respuesta.status_code}: {motivo}")
    datos = respuesta.json()
    if isinstance(datos, dict) and datos.get("error"):
        raise RuntimeError(f"Open-Meteo devolvio un error: {datos.get('reason')}")
    datos = datos if isinstance(datos, list) else [datos]

    info = {"url": respuesta.url, "parametros": parametros,
            "descargado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    guardar_json(ruta, {**info, "respuesta": datos})
    info.update({"cache": str(ruta), "desde_cache": False})
    return datos, info


def extraer_open_meteo(estaciones: pd.DataFrame, limpio: pd.DataFrame,
                       refrescar: bool) -> tuple[pd.DataFrame, dict]:
    inicio = limpio["timestamp"].min().strftime("%Y-%m-%d")
    fin = limpio["timestamp"].max().strftime("%Y-%m-%d")
    parametros = parametros_open_meteo(estaciones, inicio, fin)
    datos, info = descargar_o_cache(parametros, refrescar)

    if len(datos) != len(estaciones):
        raise ValueError(f"Open-Meteo devolvio {len(datos)} ubicaciones para {len(estaciones)} estaciones.")

    partes = []
    for est, bloque in zip(estaciones.itertuples(), datos):
        horario = bloque.get("hourly")
        if not horario or "time" not in horario:
            raise ValueError(f"Open-Meteo no devolvio datos horarios para {est.station_name}.")
        serie = pd.DataFrame({"timestamp_open_meteo": pd.to_datetime(horario["time"], utc=True, errors="coerce")})
        for variable, nombre in VARIABLES_API.items():
            if variable not in horario:
                raise ValueError(f"Falta {variable} en la respuesta de {est.station_name}.")
            serie[nombre] = pd.to_numeric(pd.Series(horario[variable], dtype="object"), errors="coerce")
        if serie["timestamp_open_meteo"].isna().any():
            raise ValueError(f"Open-Meteo devolvio fechas invalidas para {est.station_name}.")
        serie["station_id"] = est.station_id
        # celda de la malla que ha usado la API
        serie["open_meteo_latitude"] = bloque.get("latitude")
        serie["open_meteo_longitude"] = bloque.get("longitude")
        serie["open_meteo_elevation_m"] = bloque.get("elevation")
        partes.append(serie.drop_duplicates("timestamp_open_meteo").sort_values("timestamp_open_meteo"))
    api = pd.concat(partes, ignore_index=True)

    # cuantas celdas distintas hay y que estaciones comparten serie
    nombres = estaciones.set_index("station_id")["station_name"]
    celdas = api.drop_duplicates("station_id")[["station_id", "open_meteo_latitude",
                                                "open_meteo_longitude", "open_meteo_elevation_m"]]
    variables = list(VARIABLES_API.values())
    ancho = {sid: g.set_index("timestamp_open_meteo")[variables] for sid, g in api.groupby("station_id")}
    identicas = [
        [nombres[a], nombres[b]] for a, b in itertools.combinations(ancho, 2)
        if ancho[a].equals(ancho[b])
    ]
    irregulares = {
        nombres[sid]: int((g["timestamp_open_meteo"].diff().dropna() != pd.Timedelta("1h")).sum())
        for sid, g in api.groupby("station_id")
    }
    info.update({
        "fuente": FUENTE_API,
        "endpoint": URL_API,
        "fecha_inicio": inicio,
        "fecha_fin": fin,
        "zona_horaria": "GMT (UTC)",
        "unidades": datos[0].get("hourly_units", {}),
        "semantica_temporal": SEMANTICA_API,
        "registros_horarios_por_estacion": api.groupby("station_id").size().rename(nombres).to_dict(),
        "celdas_de_malla": [
            {"estacion": nombres[r.station_id], "latitud_celda": r.open_meteo_latitude,
             "longitud_celda": r.open_meteo_longitude, "elevacion_m": r.open_meteo_elevation_m}
            for r in celdas.itertuples()],
        "celdas_distintas": int(len(celdas[["open_meteo_latitude", "open_meteo_longitude"]].drop_duplicates())),
        "pares_de_estaciones_con_series_identicas": identicas,
        "intervalos_no_horarios_por_estacion": irregulares,
    })
    if info["celdas_distintas"] < len(estaciones):
        logging.warning("Open-Meteo usa %s celdas de malla para %s estaciones: algunas comparten datos.",
                        info["celdas_distintas"], len(estaciones))
    api.to_csv(CARPETA_SALIDA / "open_meteo_horario_por_estacion.csv", index=False)
    return api, info


# --- 5. Union de fuentes ---

def fusionar_datos(limpio: pd.DataFrame, api: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    merge_asof hacia atras por estacion, sin interpolar: cada lectura recibe el ultimo
    dato horario de su estacion, asi que la radiacion es la de una hora ya cerrada.
    """
    izquierda = limpio.sort_values("timestamp").reset_index(drop=True)
    derecha = api.sort_values("timestamp_open_meteo").reset_index(drop=True)
    final = pd.merge_asof(izquierda, derecha, left_on="timestamp", right_on="timestamp_open_meteo",
                          by="station_id", direction="backward", tolerance=TOLERANCIA_UNION)
    if len(final) != len(limpio):
        raise ValueError("La union ha cambiado el numero de filas.")

    final["open_meteo_age_minutes"] = (final["timestamp"] - final["timestamp_open_meteo"]).dt.total_seconds() / 60
    edad = final["open_meteo_age_minutes"].dropna()
    if (edad < 0).any() or (edad > TOLERANCIA_UNION.total_seconds() / 60).any():
        raise ValueError("La union ha asignado datos horarios futuros o fuera de la tolerancia.")

    variables = list(VARIABLES_API.values())
    completa = final[variables].notna().all(axis=1)
    calidad = {
        "filas_entrada": len(limpio),
        "filas_salida": len(final),
        "metodo": "merge_asof por station_id, direction='backward'",
        "tolerancia": str(TOLERANCIA_UNION),
        "interpolacion": False,
        "antiguedad_minutos": {"min": float(edad.min()) if len(edad) else None,
                               "max": float(edad.max()) if len(edad) else None,
                               "media": float(edad.mean()) if len(edad) else None},
        "filas_con_todas_las_variables_api": int(completa.sum()),
        "cobertura_api_pct": round(float(completa.mean() * 100), 3),
        "cobertura_api_por_estacion_pct": (completa.groupby(final["station_name"]).mean() * 100).round(3).to_dict(),
        "sin_informacion_futura": "La marca horaria usada es siempre <= la de la lectura.",
    }
    columnas = [c for c in final.columns if c not in variables] + variables
    return final[columnas].sort_values(["station_id", "timestamp"]).reset_index(drop=True), calidad


# --- 6. Agosto, informe y metadatos ---

def extraer_agosto(df: pd.DataFrame) -> pd.DataFrame:
    local = df["timestamp"].dt.tz_convert(ZONA_HORARIA)
    return df.loc[(local >= INICIO_AGOSTO) & (local < FIN_AGOSTO)].reset_index(drop=True)


def comprobar_agosto(df: pd.DataFrame, estaciones: pd.DataFrame) -> dict:
    calendario = pd.date_range(INICIO_AGOSTO, FIN_AGOSTO, freq=FRECUENCIA, inclusive="left").tz_convert("UTC")
    detalle = {}
    for est in estaciones.itertuples():
        fechas = pd.DatetimeIndex(df.loc[df["station_id"] == est.station_id, "timestamp"])
        detalle[est.station_name] = {"registros": int(len(fechas)), "esperados": int(len(calendario)),
                                     "ausentes": int(len(calendario.difference(fechas)))}
    return {"registros_esperados": len(calendario) * len(estaciones),
            "registros_encontrados": int(len(df)), "detalle_estaciones": detalle}


def generar_informe(ruta: Path, resumen: dict, auditoria: pd.DataFrame, final: pd.DataFrame) -> None:
    sel = resumen["seleccion"]
    lineas = [
        "INFORME DE CALIDAD DEL ETL - METEOGUESS",
        "=" * 60,
        "",
        "1. FUENTES",
        f"Lecturas: {resumen['lecturas']['archivo']} ({resumen['lecturas']['filas']} filas, sha256 {resumen['lecturas']['sha256'][:16]}...)",
        f"Catalogo: {resumen['catalogo']['archivo']} ({resumen['catalogo']['estaciones']} estaciones)",
        f"Open-Meteo: {resumen['open_meteo'].get('fuente', 'no utilizado')}",
        "",
        "2. LIMPIEZA (mismos criterios para las 12 estaciones)",
        "- Duplicados por (station_id, timestamp): se conserva la primera lectura.",
        "- Temperatura valida entre 0 y 55 C y humedad entre 0 y 100 %.",
        "- Velocidad del viento obligatoria y >= 0 (es la variable objetivo).",
        "- Direccion del viento fuera de [0, 360]: se anula el valor, no la fila.",
        "",
        auditoria[["station_name", "lecturas_brutas", "duplicados", "fuera_de_rango", "viento_invalido",
                   "lecturas_validas", "fuera_de_rejilla_5min", "cobertura_pct"]].to_string(index=False),
        "",
        "3. SELECCION DE ESTACIONES",
        f"Criterio de calidad: {sel['criterio']['calidad']}.",
        f"Criterio espacial: {sel['criterio']['espacial']}.",
        f"Radio minimo alcanzable segun el numero de estaciones (km): {sel['radio_minimo_alcanzable_por_numero_de_estaciones_km']}",
        f"Numero minimo de estaciones que cumple el radio: {sel['numero_minimo_de_estaciones']} "
        f"({sel['combinaciones_validas_con_ese_numero']} combinaciones validas).",
        f"Seleccion: {', '.join(sel['seleccion'])}. Radio de la red: {sel['radio_de_la_seleccion_km']} km.",
        f"Posicion de la seleccion entre {sel['combinaciones_validas_del_mismo_tamano']} combinaciones validas "
        f"(ordenadas por cobertura media de datos): {sel['posicion_de_la_seleccion_por_cobertura_media']}.",
        "",
        "Estaciones descartadas y su estacion seleccionada mas cercana:",
        auditoria.loc[~auditoria["seleccionada"], ["station_name", "seleccionada_mas_cercana", "distancia_km",
                                                   "correlacion_viento_con_seleccionada"]].to_string(index=False),
        "",
        "4. OPEN-METEO",
    ]
    om = resumen["open_meteo"]
    if om.get("fuente"):
        lineas += [
            f"Consulta por estacion (coordenadas y elevacion del catalogo), periodo {om['fecha_inicio']} - {om['fecha_fin']}, UTC.",
            f"Celdas de malla distintas usadas por la API: {om['celdas_distintas']} para {len(sel['seleccion'])} estaciones.",
            f"Pares de estaciones con series identicas: {om['pares_de_estaciones_con_series_identicas'] or 'ninguno'}",
            "Semantica temporal: la radiacion es la media de la hora anterior; el viento a 100 m es instantaneo.",
            f"Union: {resumen['union']['metodo']}, tolerancia {resumen['union']['tolerancia']}, sin interpolacion.",
            f"Antiguedad del dato horario (min): {resumen['union']['antiguedad_minutos']}",
            f"Cobertura de las variables de la API: {resumen['union']['cobertura_api_pct']} %",
            f"Respuesta guardada en: {om['cache']} (descargada el {om['descargado_utc']}).",
        ]
    else:
        lineas.append("No se ha consultado Open-Meteo (--sin-open-meteo).")
    nulos = final.isna().mean().mul(100).round(3)
    lineas += ["", "5. VALORES NULOS DEL DATASET FINAL (%)"]
    lineas += [f"{c}: {v}" for c, v in nulos.items()]
    lineas += [
        "",
        "6. LIMITACIONES",
        "- El dataset solo contiene variables meteorologicas: no incluye generacion ni consumo electrico.",
        "- Open-Meteo es un reanalisis historico horario con resolucion de kilometros; varias estaciones",
        "  pueden compartir celda y, en uso real, haria falta una prevision en lugar del historico.",
        "- Los datos horarios no se convierten en medidas de 5 minutos: se repite el ultimo valor publicado.",
    ]
    ruta.write_text("\n".join(lineas), encoding="utf-8")


# --- Proceso principal ---

def main() -> int:
    parser = argparse.ArgumentParser(description="ETL de Meteoguess")
    parser.add_argument("--lecturas", default=ARCHIVO_LECTURAS)
    parser.add_argument("--estaciones", default=ARCHIVO_ESTACIONES)
    parser.add_argument("--refrescar-open-meteo", action="store_true",
                        help="Ignora la cache y vuelve a descargar Open-Meteo.")
    parser.add_argument("--sin-open-meteo", action="store_true",
                        help="Genera el dataset solo con las lecturas de las estaciones.")
    args = parser.parse_args()
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    logging.info("Iniciando el ETL de Meteoguess")

    ruta_lecturas, ruta_estaciones = Path(args.lecturas), Path(args.estaciones)
    catalogo = cargar_catalogo(ruta_estaciones)
    lecturas = cargar_lecturas(ruta_lecturas, catalogo)

    limpio_red, conteos, descartados = limpiar_lecturas(lecturas)
    if len(descartados):
        descartados.to_csv(CARPETA_SALIDA / "registros_descartados.csv", index=False)

    auditoria, resumen_seleccion = auditar_seleccion(limpio_red, conteos, catalogo)
    auditoria.to_csv(CARPETA_SALIDA / "auditoria_estaciones.csv", index=False)

    estaciones = catalogo[catalogo["seleccionada"]].reset_index(drop=True)
    metadatos_est = estaciones[["station_id", "station_name", "code", "district",
                                "latitude", "longitude", "elevation_m"]]
    limpio = limpio_red[limpio_red["station_id"].isin(estaciones["station_id"])].merge(
        metadatos_est, on="station_id", how="left", validate="many_to_one")
    limpio["timestamp_local"] = limpio["timestamp"].dt.tz_convert(ZONA_HORARIA)
    limpio = limpio.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    limpio.to_csv(CARPETA_SALIDA / "aruba_dataset_limpio.csv", index=False, encoding="utf-8")

    if args.sin_open_meteo:
        final, info_api = limpio.copy(), {}
        calidad_union = {"metodo": "sin Open-Meteo"}
    else:
        api, info_api = extraer_open_meteo(estaciones, limpio, args.refrescar_open_meteo)
        final, calidad_union = fusionar_datos(limpio, api)
    final.to_csv(CARPETA_SALIDA / NOMBRE_DATASET, index=False, encoding="utf-8")

    agosto = extraer_agosto(final)
    agosto.to_csv(CARPETA_SALIDA / NOMBRE_DATASET_AGOSTO, index=False, encoding="utf-8")

    resumen = {
        "proyecto": "Meteoguess",
        "lecturas": {"archivo": str(ruta_lecturas), "filas": int(len(lecturas)), "sha256": huella_sha256(ruta_lecturas)},
        "catalogo": {"archivo": str(ruta_estaciones), "estaciones": int(len(catalogo)),
                     "sha256": huella_sha256(ruta_estaciones)},
        "limpieza_red": {"filas_entrada": int(len(lecturas)), "filas_validas": int(len(limpio_red)),
                         "descartadas_por_motivo": descartados["motivo_descarte"].value_counts().to_dict()
                         if len(descartados) else {}},
        "seleccion": resumen_seleccion,
        "dataset": {"archivo": str(CARPETA_SALIDA / NOMBRE_DATASET), "filas": int(len(final)),
                    "columnas": list(final.columns), "estaciones": estaciones["station_name"].tolist()},
        "open_meteo": info_api,
        "union": calidad_union,
        "agosto_2026": comprobar_agosto(agosto, estaciones),
        "versiones": {"python": platform.python_version(), "pandas": pd.__version__,
                      "numpy": np.__version__, "requests": requests.__version__},
    }
    guardar_json(CARPETA_SALIDA / "metadatos.json", resumen)
    generar_informe(CARPETA_SALIDA / "informe_calidad.txt", resumen, auditoria, final)

    print("\n" + "=" * 60)
    print("RESULTADO DEL ETL - METEOGUESS")
    print("=" * 60)
    print(f"Lecturas leidas (12 estaciones): {len(lecturas):,}")
    print(f"Lecturas validas (12 estaciones): {len(limpio_red):,}")
    print(f"Seleccion: {', '.join(resumen_seleccion['seleccion'])}")
    print(f"  radio de la red {resumen_seleccion['radio_de_la_seleccion_km']} km; "
          f"minimo de estaciones necesario: {resumen_seleccion['numero_minimo_de_estaciones']}")
    print(f"Dataset final: {len(final):,} filas, {final.shape[1]} columnas -> {CARPETA_SALIDA / NOMBRE_DATASET}")
    if info_api:
        print(f"Open-Meteo: {info_api['celdas_distintas']} celdas de malla para {len(estaciones)} estaciones; "
              f"cobertura {calidad_union['cobertura_api_pct']} %")
    print(f"Registros de agosto 2026 (hora local): {len(agosto):,}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
