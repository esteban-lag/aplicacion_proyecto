"""
Parte 2 - Analisis de variables (calidad, EDA, correlacion y VIF)
Proyecto Aruba - Gemelo Digital
Responsable: Esteban Laguinge

Trabaja sobre la salida de modelado_Parte1.py (Guillermo) y sobre el CSV del ETL
(dataset.py). Todo el analisis estadistico se hace SOLO con el conjunto de train,
para no usar informacion del test (manual de ML, cap. 9).

Pasos:
  1. Comprobaciones de calidad del dataset de modelado (memoria 7.21).
  2. EDA de la variable objetivo por estacion (manual, cap. 3).
  3. Correlacion (Pearson y Spearman), ANOVA e informacion mutua (manual, caps. 6 y 8.3),
     VIF para estudiar la redundancia (manual, cap. 7) y propuesta de variables de
     entrada para el modelo (variables_modelo.json).

Como ejecutar (desde la carpeta del repositorio):

python modelado_Parte2.py \
  --etl datos_salida/aruba_mix_renovable.csv \
  --datos-modelado datos_modelado \
  --output-dir datos_analisis

Devuelve codigo de salida 1 si alguna comprobacion de calidad falla.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Genera las figuras sin necesidad de pantalla.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.feature_selection import mutual_info_regression
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# Se reutiliza la configuracion y la validacion cruzada de la Parte 1, para que
# las comprobaciones usen exactamente las mismas particiones que el resto del equipo.
from modelado_Parte1 import (
    COLUMNA_PERSISTENCIA,
    FRECUENCIA,
    HORIZONTES_MIN,
    MAX_HORIZONTE_MIN,
    TARGET_PRINCIPAL,
    calcular_metricas,
    crear_time_series_split,
)


# Configuracion

TOLERANCIA_NUMERICA = 1e-9

# Columnas que existen en el dataset de modelado pero no deben entrar en X.
# Cada una lleva el motivo, que se exporta a variables_modelo.json.
EXCLUSIONES_FIJAS = {
    "timestamp": "Marca temporal: sirve para ordenar y dividir, no es una medida.",
    "timestamp_local": "Copia de timestamp en hora de Aruba (texto).",
    "timestamp_open_meteo": "Hora del dato de Open-Meteo unido; es una marca temporal, no una medida.",
    "station_name": "Duplica station_id (mismo dato en texto).",
    "open_meteo_source": "Texto constante con el nombre de la fuente.",
    "open_meteo_latitude": "Constante: coordenada de la consulta a Open-Meteo.",
    "open_meteo_longitude": "Constante: coordenada de la consulta a Open-Meteo.",
    "open_meteo_age_minutes": "Describe la union del ETL (minutos desde la hora en punto), no el tiempo meteorologico.",
    "row_observed": "Indicador de la rejilla de la Parte 1; vale 1 en todas las filas del dataset de modelado.",
    "is_gap_original": "Indicador de la rejilla de la Parte 1; vale 0 en todas las filas del dataset de modelado.",
    "wind_direction_deg": "Sustituida por wind_direction_sin y wind_direction_cos (variable circular).",
    "wind_direction_100m_deg": "Sustituida por wind_direction_100m_sin y wind_direction_100m_cos (variable circular).",
}

# Metadatos de estacion que la Parte 1 conserva si existen en el CSV. Son constantes
# dentro de cada estacion, asi que duplican la informacion de station_id.
METADATOS_ESTACION = ["name", "code", "district", "latitude", "longitude", "elevation_m"]

COLUMNA_ESTACION = "station_id"
UMBRAL_VIF = 10  # Manual de ML, 7.5: por encima de 10 la multicolinealidad es problematica.

# Redundancia exacta conocida de Open-Meteo: onda corta = directa + difusa.
SOLAR_TOTAL = "solar_shortwave_wm2"
SOLAR_COMPONENTES = ["solar_direct_wm2", "solar_diffuse_wm2"]
# Open-Meteo redondea a 0,1 W/m2, asi que la suma puede diferir en unas decimas.
TOLERANCIA_SOLAR_WM2 = 0.5

# Rangos validos (memoria 7.21). Temperatura y humedad son los mismos que usa dataset.py.
RANGOS_VALIDOS = {
    "temperature_c": (0, 55),
    "humidity_pct": (0, 100),
    "wind_speed_kmh": (0, None),
    **{f"wind_speed_kmh_lag_{m}": (0, None) for m in HORIZONTES_MIN},
    **{f"wind_speed_kmh_target_{m}": (0, None) for m in HORIZONTES_MIN},
    "wind_direction_deg": (0, 360),
    "wind_direction_100m_deg": (0, 360),
    "hour_sin": (-1, 1), "hour_cos": (-1, 1),
    "wind_direction_sin": (-1, 1), "wind_direction_cos": (-1, 1),
    "wind_direction_100m_sin": (-1, 1), "wind_direction_100m_cos": (-1, 1),
}

# La informacion mutua (k vecinos) es lenta con cientos de miles de filas; se calcula
# sobre una muestra aleatoria fija de train, que se documenta en el resultado.
MUESTRA_INFO_MUTUA = 20_000
SEMILLA = 42


# Utilidades

def leer_csv_temporal(ruta: Path) -> pd.DataFrame:
    """Lee un CSV del proyecto con station_id como texto y timestamp en UTC."""
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra el fichero: {ruta}")
    df = pd.read_csv(ruta, dtype={COLUMNA_ESTACION: str}, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError(f"Hay timestamps que no se pueden convertir en {ruta}")
    return df


def comprobacion(nombre: str, ok: bool, detalle, aviso: bool = False) -> dict:
    """
    Registra una comprobacion. Con aviso=True, un resultado negativo se marca como
    AVISO (algo a revisar que no invalida el modelo principal) en lugar de FALLA.
    """
    estado = "OK" if ok else ("AVISO" if aviso else "FALLA")
    print(f"  [{estado}] {nombre}")
    return {"comprobacion": nombre, "resultado": estado, "detalle": detalle}


def columnas_lag() -> list[str]:
    return [f"wind_speed_kmh_lag_{m}" for m in HORIZONTES_MIN]


def columnas_target() -> list[str]:
    return [f"wind_speed_kmh_target_{m}" for m in HORIZONTES_MIN]


def nombres_estacion(df: pd.DataFrame) -> dict:
    """station_id -> nombre legible para tablas y graficos."""
    if "station_name" in df.columns:
        return (
            df.dropna(subset=["station_name"])
            .drop_duplicates(COLUMNA_ESTACION)
            .set_index(COLUMNA_ESTACION)["station_name"]
            .to_dict()
        )
    return {s: s for s in df[COLUMNA_ESTACION].unique()}


# Paso 0: seleccion de variables de entrada

def seleccionar_variables(train: pd.DataFrame) -> tuple[list[str], list[str], dict]:
    """
    Devuelve (numericas, categoricas, excluidas) a partir de las columnas de train.

    Las reglas son explicitas para que el resto del equipo use exactamente la
    misma lista de variables (se exporta a variables_modelo.json).
    """
    excluidas = {}
    for col in train.columns:
        if col in EXCLUSIONES_FIJAS:
            excluidas[col] = EXCLUSIONES_FIJAS[col]
        elif col.startswith("wind_speed_kmh_target_"):
            excluidas[col] = "Variable objetivo (informacion futura): nunca puede ser entrada."
        elif col in METADATOS_ESTACION:
            excluidas[col] = "Metadato constante por estacion; duplica station_id."

    categoricas = [COLUMNA_ESTACION]

    numericas = []
    for col in train.columns:
        if col in excluidas or col in categoricas:
            continue
        if not pd.api.types.is_numeric_dtype(train[col]):
            excluidas[col] = "No es numerica."
            continue
        if train[col].nunique(dropna=True) <= 1:
            excluidas[col] = "Constante en train: no aporta informacion."
            continue
        numericas.append(col)

    return numericas, categoricas, excluidas


# Paso 1: comprobaciones de calidad (7.21)

def comprobar_lags_y_targets(modelado: pd.DataFrame, etl: pd.DataFrame) -> list[dict]:
    """
    Compara cada lag y cada target con la lectura real del ETL de la MISMA estacion
    en el instante t - k (lag) o t + k (target). Es una comprobacion independiente:
    no reutiliza el codigo de la Parte 1, solo las lecturas originales.
    """
    resultados = []
    ref = etl[[COLUMNA_ESTACION, "timestamp", "wind_speed_kmh"]].rename(
        columns={"wind_speed_kmh": "viento_ref"}
    )
    base = modelado[[COLUMNA_ESTACION, "timestamp", "wind_speed_kmh", *columnas_lag(), *columnas_target()]]

    # El viento actual del dataset de modelado debe ser el mismo que el del ETL.
    actual = base.merge(ref, on=[COLUMNA_ESTACION, "timestamp"], how="left")
    malas = (~np.isclose(actual["wind_speed_kmh"], actual["viento_ref"], atol=TOLERANCIA_NUMERICA)).sum()
    resultados.append(comprobacion(
        "wind_speed_kmh coincide con el ETL en el mismo instante y estacion",
        malas == 0,
        {"filas_comprobadas": len(actual), "discrepancias": int(malas)},
    ))

    for minutos in HORIZONTES_MIN:
        desfase = pd.Timedelta(minutes=minutos)
        for tipo, signo in (("lag", -1), ("target", 1)):
            col = f"wind_speed_kmh_{tipo}_{minutos}"
            # Para el lag se busca la lectura de t - k; para el target, la de t + k.
            buscado = ref.copy()
            buscado["timestamp"] = buscado["timestamp"] - signo * desfase
            unido = base[[COLUMNA_ESTACION, "timestamp", col]].merge(
                buscado, on=[COLUMNA_ESTACION, "timestamp"], how="left"
            )
            sin_lectura = int(unido["viento_ref"].isna().sum())
            distintos = int(
                (~np.isclose(unido[col], unido["viento_ref"], atol=TOLERANCIA_NUMERICA)
                 & unido["viento_ref"].notna()).sum()
            )
            resultados.append(comprobacion(
                f"{col} = viento real de la misma estacion en t {'-' if signo < 0 else '+'} {minutos} min",
                sin_lectura == 0 and distintos == 0,
                {
                    "filas_comprobadas": len(unido),
                    "sin_lectura_real_en_ese_instante": sin_lectura,
                    "valores_distintos": distintos,
                },
            ))
    return resultados


def comprobar_estructura(modelado, train, test, purgado, etl, resumen_p1) -> list[dict]:
    resultados = []

    # Duplicados de estacion e instante.
    dup = int(modelado.duplicated([COLUMNA_ESTACION, "timestamp"]).sum())
    resultados.append(comprobacion(
        "Sin duplicados de (station_id, timestamp) en el dataset de modelado",
        dup == 0, {"duplicados": dup},
    ))

    # Los indicadores de la rejilla no aportan nada en el dataset de modelado (se excluyen de X).
    if {"row_observed", "is_gap_original"}.issubset(modelado.columns):
        n_obs = int((modelado["row_observed"] != 1).sum())
        n_gap = int((modelado["is_gap_original"] != 0).sum())
        resultados.append(comprobacion(
            "Todas las filas del dataset de modelado son lecturas reales (row_observed = 1, is_gap_original = 0)",
            n_obs == 0 and n_gap == 0,
            {"filas_row_observed_distinto_de_1": n_obs, "filas_is_gap_original_distinto_de_0": n_gap},
        ))

    # Rangos fisicamente validos (memoria 7.21).
    fuera_rango = {}
    for col, (minimo, maximo) in RANGOS_VALIDOS.items():
        if col not in modelado.columns:
            continue
        valores = modelado[col].dropna()
        n = 0
        if minimo is not None:
            n += int((valores < minimo).sum())
        if maximo is not None:
            n += int((valores > maximo).sum())
        if n:
            fuera_rango[col] = n
    resultados.append(comprobacion(
        "Valores dentro de rangos validos (temperatura, humedad, viento >= 0, direcciones, seno/coseno)",
        not fuera_rango,
        {"variables_revisadas": [c for c in RANGOS_VALIDOS if c in modelado.columns],
         "fuera_de_rango": fuera_rango},
    ))

    # Todas las marcas temporales caen en la rejilla de 5 minutos.
    fuera_rejilla = int((modelado["timestamp"] != modelado["timestamp"].dt.floor(FRECUENCIA)).sum())
    resultados.append(comprobacion(
        "Todos los timestamps estan en la rejilla de 5 minutos",
        fuera_rejilla == 0, {"fuera_de_rejilla": fuera_rejilla},
    ))

    # Ninguna variable de entrada es una copia de un target (fuga directa).
    numericas, _, _ = seleccionar_variables(train)
    copias = []
    for col in numericas:
        for tgt in columnas_target():
            par = train[[col, tgt]].dropna()
            if len(par) and np.allclose(par[col], par[tgt], atol=TOLERANCIA_NUMERICA):
                copias.append(f"{col} == {tgt}")
    resultados.append(comprobacion(
        "Ninguna variable de entrada es igual a un target (sin informacion futura)",
        not copias, {"variables_revisadas": len(numericas), "copias_de_target": copias},
    ))

    # Particion: train + purgado + test = dataset de modelado, sin solaparse.
    suma = len(train) + len(purgado) + len(test)
    ts_train, ts_test, ts_purg = set(train["timestamp"]), set(test["timestamp"]), set(purgado["timestamp"])
    solapes = len(ts_train & ts_test) + len(ts_train & ts_purg) + len(ts_test & ts_purg)
    resultados.append(comprobacion(
        "train + purgado + test = dataset de modelado, sin instantes compartidos",
        suma == len(modelado) and solapes == 0,
        {"train": len(train), "purgado": len(purgado), "test": len(test),
         "dataset_modelado": len(modelado), "instantes_compartidos": solapes},
    ))

    # Corte 80/20: todo train es anterior al test con, al menos, el horizonte maximo de margen.
    margen = test["timestamp"].min() - train["timestamp"].max()
    resultados.append(comprobacion(
        f"Train termina antes que el test con mas de {MAX_HORIZONTE_MIN} min de margen",
        margen > pd.Timedelta(minutes=MAX_HORIZONTE_MIN),
        {"fin_train": str(train["timestamp"].max()), "inicio_test": str(test["timestamp"].min()),
         "margen_min": margen.total_seconds() / 60},
    ))

    # Mismo corte para las 5 estaciones.
    fin_por_estacion = train.groupby(COLUMNA_ESTACION)["timestamp"].max()
    ini_por_estacion = test.groupby(COLUMNA_ESTACION)["timestamp"].min()
    resultados.append(comprobacion(
        "El corte es el mismo para todas las estaciones (ninguna estacion tiene train despues del test de otra)",
        fin_por_estacion.max() < ini_por_estacion.min(),
        {"ultimo_train": str(fin_por_estacion.max()), "primer_test": str(ini_por_estacion.min())},
    ))

    # Orden de train exigido por el TimeSeriesSplit de la Parte 1.
    # Se compara con una copia ordenada: si el orden ya era (timestamp, station_id), los indices coinciden.
    ordenado = train.sort_values(["timestamp", COLUMNA_ESTACION], kind="stable")
    orden_ok = bool(ordenado.index.equals(train.index))
    resultados.append(comprobacion(
        "Train esta ordenado por (timestamp, station_id), como necesita el TimeSeriesSplit",
        orden_ok, {},
    ))

    # Folds de la validacion cruzada. La etiqueta de una fila de train en T es el viento
    # en T + h; para que no sea ya una lectura del periodo de validacion, el margen entre
    # el ultimo instante de train y el primero de validacion debe ser mayor que h.
    horizonte_principal = int(TARGET_PRINCIPAL.rsplit("_", 1)[1])
    cv, gap_filas, test_size = crear_time_series_split(train)
    folds = []
    for i, (idx_tr, idx_val) in enumerate(cv.split(train), start=1):
        fin_tr = train["timestamp"].iloc[idx_tr].max()
        ini_val = train["timestamp"].iloc[idx_val].min()
        compartidos = len(set(train["timestamp"].iloc[idx_tr]) & set(train["timestamp"].iloc[idx_val]))
        folds.append({"fold": i, "n_train": len(idx_tr), "n_validacion": len(idx_val),
                      "fin_train": str(fin_tr), "inicio_validacion": str(ini_val),
                      "margen_min": (ini_val - fin_tr).total_seconds() / 60,
                      "instantes_compartidos": compartidos})
    margen_min_cv = min(f["margen_min"] for f in folds)
    compartidos_cv = sum(f["instantes_compartidos"] for f in folds)
    detalle_cv = {"gap_filas": gap_filas, "test_size": test_size,
                  "margen_minimo_min": margen_min_cv, "folds": folds}
    resultados.append(comprobacion(
        f"CV: en cada fold la validacion empieza mas de {horizonte_principal} min despues del train "
        f"(sin fuga para el target principal t+{horizonte_principal})",
        compartidos_cv == 0 and margen_min_cv > horizonte_principal, detalle_cv,
    ))
    resultados.append(comprobacion(
        f"CV: margen mayor que {MAX_HORIZONTE_MIN} min en todos los folds (necesario para entrenar el target t+{MAX_HORIZONTE_MIN})",
        margen_min_cv > MAX_HORIZONTE_MIN,
        {"margen_minimo_min": margen_min_cv,
         "solucion_si_falla": "En modelado_Parte1.crear_time_series_split usar "
                              "gap_filas = (MAX_HORIZONTE_MIN // 5 + 1) * n_estaciones (25 filas)."},
        aviso=True,
    ))

    # Recuentos coherentes con resumen_modelado.json.
    esperado = {
        "filas_entrada_etl": len(etl),
        "filas_dataset_modelado": len(modelado),
        "filas_train": len(train),
        "filas_test": len(test),
        "filas_purgadas_en_corte": len(purgado),
    }
    distintos = {k: {"resumen": resumen_p1.get(k), "real": v}
                 for k, v in esperado.items() if resumen_p1.get(k) != v}
    resultados.append(comprobacion(
        "Los recuentos coinciden con resumen_modelado.json de la Parte 1",
        not distintos, {"diferencias": distintos} if distintos else esperado,
    ))
    return resultados


def huecos_por_estacion(etl: pd.DataFrame, modelado: pd.DataFrame,
                        resumen_p1: dict) -> tuple[pd.DataFrame, list[dict]]:
    """
    Huecos de la serie original de cada estacion (antes), calculados de forma
    independiente, y filas que quedan en el dataset de modelado (despues).
    """
    filas_modelado = modelado.groupby(COLUMNA_ESTACION).size()
    filas = []
    for sid, g in etl.groupby(COLUMNA_ESTACION):
        ts = g["timestamp"].sort_values()
        esperadas = int((ts.max() - ts.min()) / pd.Timedelta(FRECUENCIA)) + 1
        desalineadas = int(((ts - ts.min()) % pd.Timedelta(FRECUENCIA) != pd.Timedelta(0)).sum())
        filas.append({
            COLUMNA_ESTACION: sid,
            "primera_lectura": str(ts.min()),
            "ultima_lectura": str(ts.max()),
            "lecturas_observadas": len(ts),
            "lecturas_esperadas_rejilla": esperadas,
            "huecos": esperadas - (len(ts) - desalineadas),
            "lecturas_fuera_de_rejilla": desalineadas,
            "cobertura_pct": round(100 * (len(ts) - desalineadas) / esperadas, 2),
            # Despues: cada hueco hace perder tambien las filas cuyos lags o targets caen en el.
            "filas_en_dataset_modelado": int(filas_modelado.get(sid, 0)),
            "pct_lecturas_conservadas": round(100 * int(filas_modelado.get(sid, 0)) / len(ts), 2),
        })
    tabla = pd.DataFrame(filas)

    resultados = [
        comprobacion(
            "Todas las lecturas del ETL caen en la rejilla de 5 min (si no, la Parte 1 las perderia al reindexar)",
            int(tabla["lecturas_fuera_de_rejilla"].sum()) == 0,
            {"lecturas_fuera_de_rejilla": int(tabla["lecturas_fuera_de_rejilla"].sum())},
        ),
        comprobacion(
            "Los huecos calculados coinciden con huecos_insertados_como_nan de la Parte 1",
            int(tabla["huecos"].sum()) == resumen_p1.get("huecos_insertados_como_nan"),
            {"calculados": int(tabla["huecos"].sum()),
             "resumen_parte1": resumen_p1.get("huecos_insertados_como_nan")},
        ),
    ]
    return tabla, resultados


def tabla_nulos(etl, modelado, train, test) -> pd.DataFrame:
    """Nulos por columna antes (ETL) y despues (dataset de modelado, train y test)."""
    columnas = list(dict.fromkeys([*etl.columns, *modelado.columns]))
    filas = []
    for col in columnas:
        fila = {"columna": col}
        for nombre, df in (("etl", etl), ("modelado", modelado), ("train", train), ("test", test)):
            if col in df.columns:
                n = int(df[col].isna().sum())
                fila[f"nulos_{nombre}"] = n
                fila[f"pct_{nombre}"] = round(100 * n / len(df), 3) if len(df) else 0.0
            else:
                fila[f"nulos_{nombre}"] = None
                fila[f"pct_{nombre}"] = None
        filas.append(fila)
    return pd.DataFrame(filas)


def comprobar_baselines_parte1(train, test, ruta_baselines: Path) -> list[dict]:
    """Recalcula los baselines del test para verificar los de la Parte 1."""
    if not ruta_baselines.exists():
        return [comprobacion("baselines_test.csv de la Parte 1 existe", False, {"ruta": str(ruta_baselines)})]
    p1 = pd.read_csv(ruta_baselines).set_index("baseline")
    y = test[TARGET_PRINCIPAL].to_numpy()
    propios = {
        "DummyMedia": calcular_metricas(y, np.full(len(y), train[TARGET_PRINCIPAL].mean())),
        "Persistencia": calcular_metricas(y, test[COLUMNA_PERSISTENCIA].to_numpy()),
    }
    diferencias = {}
    for nombre, met in propios.items():
        for m, v in met.items():
            if not np.isclose(v, p1.loc[nombre, m], rtol=1e-9, atol=1e-12):
                diferencias[f"{nombre}_{m}"] = {"parte1": float(p1.loc[nombre, m]), "recalculado": v}
    return [comprobacion(
        "Los baselines del test de la Parte 1 se reproducen al recalcularlos",
        not diferencias, diferencias or propios,
    )]


# Paso 2: EDA del target (solo train)

def eda_target(train: pd.DataFrame, nombres: dict, out: Path) -> pd.DataFrame:
    y = TARGET_PRINCIPAL
    # Cambio real del viento en 15 minutos: explica por que la persistencia es tan buena.
    cambio = train[y] - train[COLUMNA_PERSISTENCIA]

    def resumen(serie, cambio_serie, etiqueta):
        return {
            "estacion": etiqueta,
            "n": int(serie.count()),
            "media": serie.mean(), "desv_tipica": serie.std(),
            "min": serie.min(), "p25": serie.quantile(0.25), "mediana": serie.median(),
            "p75": serie.quantile(0.75), "max": serie.max(),
            "rango_intercuartilico": serie.quantile(0.75) - serie.quantile(0.25),
            "asimetria": serie.skew(), "curtosis": serie.kurt(),
            "nulos": int(serie.isna().sum()),
            "cambio_15min_medio_abs": cambio_serie.abs().mean(),
            "cambio_15min_desv": cambio_serie.std(),
        }

    filas = [resumen(train[y], cambio, "TODAS")]
    for sid, g in train.groupby(COLUMNA_ESTACION):
        filas.append(resumen(g[y], cambio.loc[g.index], nombres.get(sid, sid)))
    tabla = pd.DataFrame(filas)
    tabla.round(4).to_csv(out / "eda_target_por_estacion.csv", index=False)

    # Histograma global.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(train[y].dropna(), bins=60, color="#4C72B0", edgecolor="white")
    ax.axvline(train[y].mean(), color="black", linestyle="--", linewidth=1, label=f"Media {train[y].mean():.2f} km/h")
    ax.set_xlabel("Velocidad del viento a t+15 min (km/h)")
    ax.set_ylabel("Numero de registros")
    ax.set_title("Distribucion de la variable objetivo (train)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "eda_histograma_target.png", dpi=150)
    plt.close(fig)

    # Boxplot por estacion.
    estaciones = sorted(train[COLUMNA_ESTACION].unique(), key=lambda s: nombres.get(s, s))
    datos = [train.loc[train[COLUMNA_ESTACION] == s, y].dropna() for s in estaciones]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.boxplot(datos, showfliers=True, flierprops={"markersize": 2, "alpha": 0.4})
    ax.set_xticks(range(1, len(estaciones) + 1), [nombres.get(s, s) for s in estaciones], rotation=15)
    ax.set_ylabel("Velocidad del viento a t+15 min (km/h)")
    ax.set_title("Variable objetivo por estacion (train)")
    fig.tight_layout()
    fig.savefig(out / "eda_boxplot_por_estacion.png", dpi=150)
    plt.close(fig)
    return tabla


# Paso 3: correlacion y VIF (solo train)

def correlaciones(train: pd.DataFrame, numericas: list[str], out: Path) -> pd.DataFrame:
    columnas = [*numericas, TARGET_PRINCIPAL]
    matriz = train[columnas].corr(method="pearson")
    matriz.round(4).to_csv(out / "correlacion_pearson.csv")

    # Correlacion de cada variable con el target (Pearson lineal y Spearman monotona).
    con_target = pd.DataFrame({
        "variable": numericas,
        "pearson": [train[c].corr(train[TARGET_PRINCIPAL], method="pearson") for c in numericas],
        "spearman": [train[c].corr(train[TARGET_PRINCIPAL], method="spearman") for c in numericas],
    })
    con_target = con_target.reindex(con_target["pearson"].abs().sort_values(ascending=False).index)
    con_target.round(4).to_csv(out / "correlacion_con_target.csv", index=False)

    n = len(columnas)
    fig, ax = plt.subplots(figsize=(0.55 * n + 3, 0.55 * n + 2))
    im = ax.imshow(matriz.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n), columnas, rotation=90, fontsize=7)
    ax.set_yticks(range(n), columnas, fontsize=7)
    for i in range(n):
        for j in range(n):
            v = matriz.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5,
                        color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, label="Correlacion de Pearson")
    ax.set_title("Matriz de correlacion (train)")
    fig.tight_layout()
    fig.savefig(out / "correlacion_heatmap.png", dpi=150)
    plt.close(fig)
    return con_target


def relacion_categorica_e_informacion_mutua(train: pd.DataFrame, numericas: list[str],
                                            nombres: dict, out: Path) -> dict:
    """
    Manual 6.6: la estacion es categorica, asi que Pearson no se aplica. Se usa
    ANOVA de un factor (la media del target cambia entre estaciones?) e informacion
    mutua, que tambien detecta relaciones no lineales (manual 8.3, metodo filter).
    Todo solo con train.
    """
    grupos = [g[TARGET_PRINCIPAL].dropna().to_numpy() for _, g in train.groupby(COLUMNA_ESTACION)]
    anova = f_oneway(*grupos)
    resultado_anova = {
        "variable": COLUMNA_ESTACION,
        "F": float(anova.statistic),
        "p_valor": float(anova.pvalue),
        "medias_por_estacion": {
            nombres.get(sid, sid): float(g[TARGET_PRINCIPAL].mean())
            for sid, g in train.groupby(COLUMNA_ESTACION)
        },
    }

    # Informacion mutua: necesita datos sin nulos. La estacion se codifica con las
    # categorias vistas en train y se marca como discreta.
    columnas = [*numericas, COLUMNA_ESTACION]
    completos = train[[*columnas, TARGET_PRINCIPAL]].dropna()
    muestra = completos.sample(n=min(MUESTRA_INFO_MUTUA, len(completos)), random_state=SEMILLA)
    X = muestra[numericas].astype(float).copy()
    X[COLUMNA_ESTACION] = pd.Categorical(muestra[COLUMNA_ESTACION],
                                         categories=sorted(train[COLUMNA_ESTACION].unique())).codes
    discretas = [c == COLUMNA_ESTACION for c in X.columns]
    mi = mutual_info_regression(X, muestra[TARGET_PRINCIPAL], discrete_features=discretas,
                                random_state=SEMILLA)
    tabla_mi = (pd.DataFrame({"variable": X.columns, "informacion_mutua": mi})
                .sort_values("informacion_mutua", ascending=False).reset_index(drop=True))
    tabla_mi.round(4).to_csv(out / "informacion_mutua_con_target.csv", index=False)

    resultado = {"anova_estacion": resultado_anova,
                 "informacion_mutua": {
                     "filas_muestra": len(muestra), "semilla": SEMILLA,
                     "filas_train_completas": len(completos),
                     "precaucion": (
                         "Las variables de Open-Meteo son horarias: el mismo valor se repite en 12 "
                         "lecturas seguidas. El estimador de informacion mutua (vecinos cercanos) puede "
                         "usarlas como marca de tiempo y, como el viento cambia despacio, darles una "
                         "informacion mutua alta aunque no aporten. Su utilidad real se decide con CV "
                         "(experimento con y sin Open-Meteo, paso 4)."
                     ),
                 }}
    with open(out / "anova_estacion.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    return {"anova": resultado_anova, "tabla_mi": tabla_mi}


def calcular_vif(train: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    """VIF de cada variable frente al resto (se usan las filas completas de train)."""
    datos = train[columnas].dropna()
    X = add_constant(datos.to_numpy(dtype=float), has_constant="add")
    # Con una redundancia exacta (onda corta = directa + difusa) el VIF tiende a infinito y
    # statsmodels avisa de que la matriz es singular. Es el resultado esperado y se trata en
    # estudiar_redundancia, asi que esos avisos se silencian aqui.
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        vif = [variance_inflation_factor(X, i + 1) for i in range(len(columnas))]  # i+1: salta la constante
    tabla = pd.DataFrame({"variable": columnas, "VIF": vif, "filas_usadas": len(datos)})
    tabla["nivel"] = pd.cut(
        tabla["VIF"], bins=[-np.inf, 5, 10, np.inf],
        labels=["aceptable (<=5)", "investigar (5-10)", "problematico (>10)"],
    ).astype(str)
    return tabla.sort_values("VIF", ascending=False).reset_index(drop=True)


def estudiar_redundancia(train: pd.DataFrame, numericas: list[str], out: Path) -> dict:
    vif_inicial = calcular_vif(train, numericas)
    vif_inicial.round(3).to_csv(out / "vif_inicial.csv", index=False)

    decisiones = {}
    finales = list(numericas)

    # Redundancia exacta: onda corta = directa + difusa (definicion de Open-Meteo).
    if SOLAR_TOTAL in numericas and all(c in numericas for c in SOLAR_COMPONENTES):
        datos = train[[SOLAR_TOTAL, *SOLAR_COMPONENTES]].dropna()
        diferencia = (datos[SOLAR_TOTAL] - datos[SOLAR_COMPONENTES].sum(axis=1)).abs()
        exacta = bool(diferencia.max() <= TOLERANCIA_SOLAR_WM2)
        decisiones[SOLAR_TOTAL] = {
            "diferencia_max_wm2": float(diferencia.max()),
            "diferencia_media_wm2": float(diferencia.mean()),
            "es_redundancia_exacta": exacta,
            "decision": (
                "Se elimina: es la suma de la radiacion directa y la difusa (redundancia exacta, "
                "como grados C y F en el manual). Se conservan las dos componentes."
                if exacta else
                "Se mantiene: la suma no coincide dentro de la tolerancia; revisar los datos de Open-Meteo."
            ),
        }
        if exacta:
            finales.remove(SOLAR_TOTAL)

    vif_final = calcular_vif(train, finales)
    vif_final.round(3).to_csv(out / "vif_final.csv", index=False)
    vif = vif_final.set_index("variable")["VIF"]

    # Lags consecutivos: son la misma serie desplazada, por lo que su VIF alto es esperado.
    # El manual (6.7 y 7.6) indica no eliminarlos automaticamente sino comparar con CV.
    bloque_viento = [c for c in ["wind_speed_kmh", *columnas_lag()] if c in finales]
    if len(bloque_viento) > 1:
        corr_bloque = train[bloque_viento].corr().to_numpy()
        fuera_diagonal = corr_bloque[~np.eye(len(bloque_viento), dtype=bool)]
        decisiones["lags_de_wind_speed_kmh"] = {
            "variables": bloque_viento,
            "correlacion_minima_entre_ellas": float(fuera_diagonal.min()),
            "vif_maximo": float(vif[bloque_viento].max()),
            "decision": (
                "Se mantienen por ahora. No es una redundancia exacta: cada lag aporta la tendencia "
                "reciente, que es la base del problema (RF-10). Se decide en el paso 4 comparando con CV "
                "el modelo con todos los lags frente a menos lags."
            ),
        }

    # Viento en superficie (estacion) frente a viento a 100 m (Open-Meteo).
    if {"wind_speed_kmh", "wind_speed_100m_kmh"}.issubset(finales):
        r = float(train["wind_speed_kmh"].corr(train["wind_speed_100m_kmh"]))
        decisiones["wind_speed_100m_kmh"] = {
            "correlacion_con_wind_speed_kmh": r,
            "vif": float(vif["wind_speed_100m_kmh"]),
            "decision": (
                "Se mantiene: no es la misma medida (otra altura, otra fuente y resolucion horaria). "
                "Su utilidad, y la posible fuga por ser datos historicos, se decide en el paso 4 "
                "con el experimento con y sin las variables de Open-Meteo."
            ),
        }

    # Resto de variables con VIF alto (ciclo diario: hora, temperatura, radiacion, UV...).
    otras = [c for c in vif.index[vif > UMBRAL_VIF] if c not in bloque_viento]
    if otras:
        decisiones["otras_con_vif_alto"] = {
            "variables": otras,
            "vif": {c: float(vif[c]) for c in otras},
            "decision": (
                "Se mantienen: estan relacionadas a traves del ciclo diario pero no son redundancias "
                "exactas. Ridge (regularizacion) y los arboles toleran esta colinealidad; si alguna no "
                "aporta, se vera en el paso 4."
            ),
        }

    # Lo que sigue por encima del umbral no se elimina a ciegas: se decide con CV (paso 4).
    pendientes = vif_final.loc[vif_final["VIF"] > UMBRAL_VIF, "variable"].tolist()
    return {
        "numericas_finales": finales,
        "decisiones": decisiones,
        "pendientes_de_cv": pendientes,
        "vif_inicial": vif_inicial,
        "vif_final": vif_final,
    }


# Programa principal

def main() -> int:
    parser = argparse.ArgumentParser(description="Parte 2 del modelado del Proyecto Aruba")
    parser.add_argument("--etl", default="datos_salida/aruba_mix_renovable.csv",
                        help="CSV generado por dataset.py")
    parser.add_argument("--datos-modelado", default="datos_modelado",
                        help="Carpeta de salida de modelado_Parte1.py")
    parser.add_argument("--output-dir", default="datos_analisis",
                        help="Carpeta donde se guardan los resultados de la Parte 2")
    args = parser.parse_args()

    entrada = Path(args.datos_modelado)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n=== PARTE 2 - ANALISIS DE VARIABLES ===")
    etl = leer_csv_temporal(Path(args.etl))
    etl["wind_speed_kmh"] = pd.to_numeric(etl["wind_speed_kmh"], errors="coerce")
    modelado = leer_csv_temporal(entrada / "aruba_dataset_modelado.csv")
    train = leer_csv_temporal(entrada / "aruba_train_modelado.csv")
    test = leer_csv_temporal(entrada / "aruba_test_modelado.csv")
    purgado = leer_csv_temporal(entrada / "aruba_purgado_80_20.csv")
    resumen_p1 = json.loads((entrada / "resumen_modelado.json").read_text(encoding="utf-8"))
    nombres = nombres_estacion(modelado)
    print(f"ETL: {len(etl):,} filas | modelado: {len(modelado):,} | train: {len(train):,} | test: {len(test):,}")

    # El ETL de dataset.py no deberia tener duplicados; si los tuviera, la comparacion
    # de lags seria ambigua, asi que se informa y se usa la primera lectura (como la Parte 1).
    duplicados_etl = int(etl.duplicated([COLUMNA_ESTACION, "timestamp"]).sum())
    etl_ref = etl.drop_duplicates([COLUMNA_ESTACION, "timestamp"], keep="first")

    print("\n--- 1. Comprobaciones de calidad ---")
    resultados = [comprobacion("El ETL no tiene duplicados de (station_id, timestamp)",
                               duplicados_etl == 0, {"duplicados": duplicados_etl})]
    resultados += comprobar_estructura(modelado, train, test, purgado, etl, resumen_p1)
    resultados += comprobar_lags_y_targets(modelado, etl_ref)
    huecos, res_huecos = huecos_por_estacion(etl_ref, modelado, resumen_p1)
    resultados += res_huecos
    resultados += comprobar_baselines_parte1(train, test, entrada / "baselines_test.csv")

    huecos.insert(1, "estacion", huecos[COLUMNA_ESTACION].map(nombres))
    huecos.to_csv(out / "calidad_huecos_por_estacion.csv", index=False)
    tabla_nulos(etl, modelado, train, test).to_csv(out / "calidad_nulos.csv", index=False)
    with open(out / "calidad_comprobaciones.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2, default=str)
    fallos = [r["comprobacion"] for r in resultados if r["resultado"] == "FALLA"]
    avisos = [r["comprobacion"] for r in resultados if r["resultado"] == "AVISO"]
    print(f"Comprobaciones: {len(resultados) - len(fallos) - len(avisos)}/{len(resultados)} correctas, "
          f"{len(avisos)} avisos, {len(fallos)} fallos")

    print("\n--- 2. EDA del target (train) ---")
    eda = eda_target(train, nombres, out)
    print(eda[["estacion", "n", "media", "desv_tipica", "min", "max", "cambio_15min_medio_abs"]]
          .round(3).to_string(index=False))

    print("\n--- 3. Correlacion y VIF (train) ---")
    numericas, categoricas, excluidas = seleccionar_variables(train)
    con_target = correlaciones(train, numericas, out)
    categorica = relacion_categorica_e_informacion_mutua(train, numericas, nombres, out)
    print(f"ANOVA del target por estacion: F = {categorica['anova']['F']:.1f}, "
          f"p = {categorica['anova']['p_valor']:.3g}")
    print("Informacion mutua con el target (top 5):")
    print(categorica["tabla_mi"].head(5).round(4).to_string(index=False))
    redundancia = estudiar_redundancia(train, numericas, out)
    print(redundancia["vif_inicial"][["variable", "VIF", "nivel"]].round(2).to_string(index=False))
    for var, d in redundancia["decisiones"].items():
        print(f"Decision sobre {var}: {d['decision']}")
    with open(out / "decisiones_redundancia.json", "w", encoding="utf-8") as f:
        json.dump(redundancia["decisiones"], f, ensure_ascii=False, indent=2)
    print(f"Variables con VIF > {UMBRAL_VIF} que se deciden con CV: {redundancia['pendientes_de_cv']}")

    eliminadas = {v: d["decision"] for v, d in redundancia["decisiones"].items()
                  if v not in redundancia["numericas_finales"]}
    variables_modelo = {
        "target_principal": TARGET_PRINCIPAL,
        "numericas": redundancia["numericas_finales"],
        "categoricas": categoricas,
        "eliminadas_por_redundancia": eliminadas,
        "pendientes_de_decidir_con_cv": redundancia["pendientes_de_cv"],
        "excluidas": excluidas,
        "nota": "Lista de entrada propuesta para el pipeline de la Parte 3 (calculada solo con train).",
    }
    with open(out / "variables_modelo.json", "w", encoding="utf-8") as f:
        json.dump(variables_modelo, f, ensure_ascii=False, indent=2)

    resumen = {
        "comprobaciones_total": len(resultados),
        "comprobaciones_falladas": fallos,
        "comprobaciones_con_aviso": avisos,
        "n_variables_numericas_finales": len(redundancia["numericas_finales"]),
        "n_variables_excluidas": len(excluidas) + len(eliminadas),
        "correlacion_mas_alta_con_target": con_target.iloc[0].to_dict() if len(con_target) else None,
        "anova_estacion": {"F": categorica["anova"]["F"], "p_valor": categorica["anova"]["p_valor"]},
    }
    with open(out / "resumen_parte2.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2, default=str)

    print(f"\nArchivos guardados en: {out}")
    for a in avisos:
        print(f"AVISO: {a}")
    if fallos:
        print("ATENCION: fallan estas comprobaciones:")
        for f_ in fallos:
            print(f"  - {f_}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
