"""
Parte 2 - Analisis de variables
Proyecto Aruba (Meteoguess)
Autor: Esteban Laguinge

Pasos (todo el analisis se hace solo con train):
  1. Comprobaciones de calidad del dataset de modelado.
  2. EDA de la variable objetivo.
  3. Correlacion, ANOVA, informacion mutua y VIF.
  4. Experimentos con validacion cruzada -> variables_modelo.json
  5. Graficos de resultados (se ejecuta aparte, despues de la Parte 3).

Uso (desde la raiz del repositorio):
    python src/modelado_Parte2.py
    python src/modelado_Parte2.py --graficos-resultados resultados_parte3

Sale con codigo 1 si falla alguna comprobacion.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Genera las figuras sin necesidad de pantalla.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_selection import mutual_info_regression
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant

# Misma configuracion y misma CV que la Parte 1
from modelado_Parte1 import (
    COLUMNA_PERSISTENCIA,
    FRECUENCIA,
    HORIZONTES_MIN,
    MAX_HORIZONTE_MIN,
    TARGET_PRINCIPAL,
    calcular_metricas,
    crear_time_series_split,
)

# Mismo preprocesado que la Parte 3
from modelado_Parte3 import crear_pipeline, modelos_iniciales


# --- Configuracion ---

TOLERANCIA_NUMERICA = 1e-9

# Columnas que no entran en el modelo y motivo
EXCLUSIONES_FIJAS = {
    "timestamp": "Marca temporal.",
    "timestamp_local": "Marca temporal en hora local.",
    "timestamp_open_meteo": "Marca temporal del dato de Open-Meteo.",
    "station_name": "Duplica station_id.",
    "open_meteo_source": "Texto constante.",
    "open_meteo_latitude": "Coordenada de la celda de Open-Meteo (constante por estacion).",
    "open_meteo_longitude": "Coordenada de la celda de Open-Meteo (constante por estacion).",
    "open_meteo_elevation_m": "Elevacion de la celda de Open-Meteo (constante por estacion).",
    "open_meteo_age_minutes": "Dato de la union del ETL, no meteorologico.",
    "is_active": "Metadato del catalogo.",
    "row_observed": "Indicador de la rejilla de la Parte 1 (siempre 1 en el dataset de modelado).",
    "is_gap_original": "Indicador de la rejilla de la Parte 1 (siempre 0 en el dataset de modelado).",
    "wind_direction_deg": "Se usa como seno y coseno.",
    "wind_direction_100m_deg": "Se usa como seno y coseno.",
}

# Constantes dentro de cada estacion: con el one-hot de station_id serian redundantes
METADATOS_ESTACION = ["name", "code", "district", "latitude", "longitude", "elevation_m"]

# Reanalisis historico: no estaria disponible al predecir, solo se prueba en el paso 4
VARIABLES_OPEN_METEO = [
    "solar_shortwave_wm2", "solar_direct_wm2", "solar_diffuse_wm2",
    "wind_speed_100m_kmh", "wind_direction_100m_sin", "wind_direction_100m_cos",
]

COLUMNA_ESTACION = "station_id"
UMBRAL_VIF = 10  # Manual de ML, 7.5: por encima de 10 la multicolinealidad es problematica.

# Onda corta = directa + difusa (se comprueba con los datos)
SOLAR_TOTAL = "solar_shortwave_wm2"
SOLAR_COMPONENTES = ["solar_direct_wm2", "solar_diffuse_wm2"]
# margen por el redondeo de la API
TOLERANCIA_SOLAR_WM2 = 0.5

# Mismos rangos que dataset.py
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

# La informacion mutua es lenta con todo train, se usa una muestra
MUESTRA_INFO_MUTUA = 20_000
SEMILLA = 42

# Paso 4: una variante aporta si mejora el MAE medio y en al menos el 80 % de los folds
FRACCION_FOLDS_CONSISTENTE = 0.8
LAGS_EXTRA = ["wind_speed_kmh_lag_10", "wind_speed_kmh_lag_15", "wind_speed_kmh_lag_20"]


# --- Utilidades ---

def leer_csv_temporal(ruta: Path) -> pd.DataFrame:
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra el fichero: {ruta}")
    df = pd.read_csv(ruta, dtype={COLUMNA_ESTACION: str}, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError(f"Hay timestamps que no se pueden convertir en {ruta}")
    return df


def comprobacion(nombre: str, ok: bool, detalle, aviso: bool = False) -> dict:
    """Con aviso=True un resultado negativo cuenta como AVISO y no como FALLA."""
    estado = "OK" if ok else ("AVISO" if aviso else "FALLA")
    print(f"  [{estado}] {nombre}")
    return {"comprobacion": nombre, "resultado": estado, "detalle": detalle}


def columnas_lag() -> list[str]:
    return [f"wind_speed_kmh_lag_{m}" for m in HORIZONTES_MIN]


def columnas_target() -> list[str]:
    return [f"wind_speed_kmh_target_{m}" for m in HORIZONTES_MIN]


def nombres_estacion(df: pd.DataFrame) -> dict:
    if "station_name" in df.columns:
        return (
            df.dropna(subset=["station_name"])
            .drop_duplicates(COLUMNA_ESTACION)
            .set_index(COLUMNA_ESTACION)["station_name"]
            .to_dict()
        )
    return {s: s for s in df[COLUMNA_ESTACION].unique()}


# --- Paso 0: seleccion de variables de entrada ---

def seleccionar_variables(train: pd.DataFrame) -> tuple[list[str], list[str], dict]:
    """Devuelve (numericas, categoricas, excluidas)."""
    excluidas = {}
    for col in train.columns:
        if col in EXCLUSIONES_FIJAS:
            excluidas[col] = EXCLUSIONES_FIJAS[col]
        elif col.startswith("wind_speed_kmh_target_"):
            excluidas[col] = "Variable objetivo (informacion futura): nunca puede ser entrada."
        elif col in METADATOS_ESTACION:
            constante = train.groupby(COLUMNA_ESTACION)[col].nunique(dropna=True).max() <= 1
            excluidas[col] = ("Constante en cada estacion: redundante con station_id." if constante
                              else "Metadato que cambia dentro de una estacion: revisar el catalogo.")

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


# --- Paso 1: comprobaciones de calidad (7.21) ---

def comprobar_lags_y_targets(modelado: pd.DataFrame, etl: pd.DataFrame) -> list[dict]:
    """Compara cada lag/target con la lectura real del ETL de la misma estacion en t-k / t+k."""
    resultados = []
    ref = etl[[COLUMNA_ESTACION, "timestamp", "wind_speed_kmh"]].rename(
        columns={"wind_speed_kmh": "viento_ref"}
    )
    base = modelado[[COLUMNA_ESTACION, "timestamp", "wind_speed_kmh", *columnas_lag(), *columnas_target()]]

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

    dup = int(modelado.duplicated([COLUMNA_ESTACION, "timestamp"]).sum())
    resultados.append(comprobacion(
        "Sin duplicados de (station_id, timestamp) en el dataset de modelado",
        dup == 0, {"duplicados": dup},
    ))

    if {"row_observed", "is_gap_original"}.issubset(modelado.columns):
        n_obs = int((modelado["row_observed"] != 1).sum())
        n_gap = int((modelado["is_gap_original"] != 0).sum())
        resultados.append(comprobacion(
            "Todas las filas del dataset de modelado son lecturas reales (row_observed = 1, is_gap_original = 0)",
            n_obs == 0 and n_gap == 0,
            {"filas_row_observed_distinto_de_1": n_obs, "filas_is_gap_original_distinto_de_0": n_gap},
        ))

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

    fuera_rejilla = int((modelado["timestamp"] != modelado["timestamp"].dt.floor(FRECUENCIA)).sum())
    resultados.append(comprobacion(
        "Todos los timestamps estan en la rejilla de 5 minutos",
        fuera_rejilla == 0, {"fuera_de_rejilla": fuera_rejilla},
    ))

    # fuga directa: una entrada identica a un target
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

    suma = len(train) + len(purgado) + len(test)
    ts_train, ts_test, ts_purg = set(train["timestamp"]), set(test["timestamp"]), set(purgado["timestamp"])
    solapes = len(ts_train & ts_test) + len(ts_train & ts_purg) + len(ts_test & ts_purg)
    resultados.append(comprobacion(
        "train + purgado + test = dataset de modelado, sin instantes compartidos",
        suma == len(modelado) and solapes == 0,
        {"train": len(train), "purgado": len(purgado), "test": len(test),
         "dataset_modelado": len(modelado), "instantes_compartidos": solapes},
    ))

    margen = test["timestamp"].min() - train["timestamp"].max()
    resultados.append(comprobacion(
        f"Train termina antes que el test con mas de {MAX_HORIZONTE_MIN} min de margen",
        margen > pd.Timedelta(minutes=MAX_HORIZONTE_MIN),
        {"fin_train": str(train["timestamp"].max()), "inicio_test": str(test["timestamp"].min()),
         "margen_min": margen.total_seconds() / 60},
    ))

    fin_por_estacion = train.groupby(COLUMNA_ESTACION)["timestamp"].max()
    ini_por_estacion = test.groupby(COLUMNA_ESTACION)["timestamp"].min()
    resultados.append(comprobacion(
        "El corte es el mismo para todas las estaciones (ninguna estacion tiene train despues del test de otra)",
        fin_por_estacion.max() < ini_por_estacion.min(),
        {"ultimo_train": str(fin_por_estacion.max()), "primer_test": str(ini_por_estacion.min())},
    ))

    ordenado = train.sort_values(["timestamp", COLUMNA_ESTACION], kind="stable")
    orden_ok = bool(ordenado.index.equals(train.index))
    resultados.append(comprobacion(
        "Train esta ordenado por (timestamp, station_id), como necesita el TimeSeriesSplit",
        orden_ok, {},
    ))

    # La etiqueta de train en T es el viento en T+h: el margen hasta validacion debe ser > h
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
    """Huecos de cada estacion en el ETL (antes) y filas que quedan en el dataset de modelado (despues)."""
    filas_modelado = modelado.groupby(COLUMNA_ESTACION).size()
    # rejilla comun a todas las estaciones, igual que en la Parte 1
    inicio, fin = etl["timestamp"].min(), etl["timestamp"].max()
    esperadas = int((fin - inicio) / pd.Timedelta(FRECUENCIA)) + 1
    filas = []
    for sid, g in etl.groupby(COLUMNA_ESTACION):
        ts = g["timestamp"].sort_values()
        desalineadas = int(((ts - inicio) % pd.Timedelta(FRECUENCIA) != pd.Timedelta(0)).sum())
        filas.append({
            COLUMNA_ESTACION: sid,
            "primera_lectura": str(ts.min()),
            "ultima_lectura": str(ts.max()),
            "lecturas_observadas": len(ts),
            "lecturas_esperadas_rejilla": esperadas,
            "huecos": esperadas - (len(ts) - desalineadas),
            "lecturas_fuera_de_rejilla": desalineadas,
            "cobertura_pct": round(100 * (len(ts) - desalineadas) / esperadas, 2),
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


# --- Paso 2: EDA del target (solo train) ---

def eda_target(train: pd.DataFrame, nombres: dict, out: Path) -> pd.DataFrame:
    y = TARGET_PRINCIPAL
    # cuanto cambia el viento en 15 min (explica por que la persistencia funciona tan bien)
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


# --- Paso 3: correlacion y VIF (solo train) ---

def correlaciones(train: pd.DataFrame, numericas: list[str], out: Path) -> pd.DataFrame:
    columnas = [*numericas, TARGET_PRINCIPAL]
    matriz = train[columnas].corr(method="pearson")
    matriz.round(4).to_csv(out / "correlacion_pearson.csv")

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
    """ANOVA del target por estacion e informacion mutua de cada variable con el target."""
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
                     "precaucion": ("Las variables de Open-Meteo son horarias y repiten valor 12 lecturas seguidas; "
                                    "la informacion mutua puede sobrevalorarlas. Su efecto real se mide en el paso 4."),
                 }}
    with open(out / "anova_estacion.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    return {"anova": resultado_anova, "tabla_mi": tabla_mi}


def calcular_vif(train: pd.DataFrame, columnas: list[str]) -> pd.DataFrame:
    datos = train[columnas].dropna()
    X = add_constant(datos.to_numpy(dtype=float), has_constant="add")
    # con la redundancia exacta de la radiacion statsmodels avisa de matriz singular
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

    if SOLAR_TOTAL in numericas and all(c in numericas for c in SOLAR_COMPONENTES):
        datos = train[[SOLAR_TOTAL, *SOLAR_COMPONENTES]].dropna()
        diferencia = (datos[SOLAR_TOTAL] - datos[SOLAR_COMPONENTES].sum(axis=1)).abs()
        exacta = bool(diferencia.max() <= TOLERANCIA_SOLAR_WM2)
        decisiones[SOLAR_TOTAL] = {
            "diferencia_max_wm2": float(diferencia.max()),
            "diferencia_media_wm2": float(diferencia.mean()),
            "es_redundancia_exacta": exacta,
            "decision": (
                "Se elimina: es la suma de la directa y la difusa (redundancia exacta)."
                if exacta else
                "Se mantiene: no coincide con la suma de la directa y la difusa."
            ),
        }
        if exacta:
            finales.remove(SOLAR_TOTAL)

    vif_final = calcular_vif(train, finales)
    vif_final.round(3).to_csv(out / "vif_final.csv", index=False)
    vif = vif_final.set_index("variable")["VIF"]

    bloque_viento = [c for c in ["wind_speed_kmh", *columnas_lag()] if c in finales]
    if len(bloque_viento) > 1:
        corr_bloque = train[bloque_viento].corr().to_numpy()
        fuera_diagonal = corr_bloque[~np.eye(len(bloque_viento), dtype=bool)]
        decisiones["lags_de_wind_speed_kmh"] = {
            "variables": bloque_viento,
            "correlacion_minima_entre_ellas": float(fuera_diagonal.min()),
            "vif_maximo": float(vif[bloque_viento].max()),
            "decision": (
                "No se eliminan por el VIF: no es una redundancia exacta. Se decide en el paso 4."
            ),
        }

    if {"wind_speed_kmh", "wind_speed_100m_kmh"}.issubset(finales):
        r = float(train["wind_speed_kmh"].corr(train["wind_speed_100m_kmh"]))
        decisiones["wind_speed_100m_kmh"] = {
            "correlacion_con_wind_speed_kmh": r,
            "vif": float(vif["wind_speed_100m_kmh"]),
            "decision": (
                "No es redundante (otra altura y otra fuente). Se evalua con el grupo de Open-Meteo en el paso 4."
            ),
        }

    otras = [c for c in vif.index[vif > UMBRAL_VIF] if c not in bloque_viento]
    if otras:
        decisiones["otras_con_vif_alto"] = {
            "variables": otras,
            "vif": {c: float(vif[c]) for c in otras},
            "decision": (
                "Se mantienen: tienen VIF alto, pero no son una redundancia exacta."
            ),
        }

    pendientes = vif_final.loc[vif_final["VIF"] > UMBRAL_VIF, "variable"].tolist()
    return {
        "numericas_finales": finales,
        "decisiones": decisiones,
        "pendientes_de_cv": pendientes,
        "vif_inicial": vif_inicial,
        "vif_final": vif_final,
    }


# --- Paso 4: experimentos con validacion cruzada temporal (solo train) ---

def modelos_experimento() -> dict:
    # HistGradientBoosting en lugar de GradientBoosting por tiempo de ejecucion
    return {
        "Ridge": clone(modelos_iniciales()["Ridge"]),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, random_state=SEMILLA),
    }


def efecto_en_folds(deltas: np.ndarray, sentido: str) -> dict:
    """deltas = MAE(variante) - MAE(base) por fold."""
    necesarios = math.ceil(FRACCION_FOLDS_CONSISTENTE * len(deltas))
    if sentido == "anadir":
        folds_a_favor = int((deltas < 0).sum())
        aporta = deltas.mean() < 0 and folds_a_favor >= necesarios
    else:
        folds_a_favor = int((deltas > 0).sum())
        aporta = deltas.mean() > 0 and folds_a_favor >= necesarios
    return {"delta_MAE_medio": float(deltas.mean()), "delta_MAE_desv": float(deltas.std(ddof=1)),
            "folds_a_favor": folds_a_favor, "folds_necesarios": necesarios, "aporta": bool(aporta)}


def experimentos_cv(train: pd.DataFrame, base: list[str], api: list[str],
                    categoricas: list[str], out: Path) -> dict:
    datos = train.copy()
    # variable irrelevante de control
    datos["ruido_aleatorio"] = np.random.default_rng(SEMILLA).normal(size=len(datos))

    variantes = {
        "base": (base, None),
        "base + ruido": (base + ["ruido_aleatorio"], "anadir"),
        "base + Open-Meteo": (base + api, "anadir"),
        "base solo con lag_5": ([c for c in base if c not in LAGS_EXTRA], "quitar"),
        "base sin lags": ([c for c in base if c not in columnas_lag()], "quitar"),
    }
    if not api:
        variantes.pop("base + Open-Meteo")

    cv = crear_time_series_split(datos)[0]
    splits = list(cv.split(datos))
    y = datos[TARGET_PRINCIPAL].astype(float)
    filas = []
    for nombre_modelo, modelo in modelos_experimento().items():
        for nombre_var, (numericas, _) in variantes.items():
            for fold, (it, iv) in enumerate(splits, start=1):
                pipeline = crear_pipeline(numericas, categoricas, clone(modelo))
                pipeline.fit(datos.iloc[it][numericas + categoricas], y.iloc[it])
                pred = pipeline.predict(datos.iloc[iv][numericas + categoricas])
                filas.append({"modelo": nombre_modelo, "variante": nombre_var, "fold": fold,
                              "n_variables": len(numericas) + len(categoricas),
                              **calcular_metricas(y.iloc[iv], pred)})
            print(f"  {nombre_modelo} | {nombre_var}: hecho")
    folds = pd.DataFrame(filas)
    folds.to_csv(out / "experimentos_cv_folds.csv", index=False)

    resumen = (folds.groupby(["modelo", "variante"])[["MAE", "RMSE", "R2"]].agg(["mean", "std"]))
    resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
    resumen = resumen.reset_index()
    efectos = []
    for nombre_modelo in folds["modelo"].unique():
        base_mae = folds.query("modelo == @nombre_modelo and variante == 'base'").sort_values("fold")["MAE"].to_numpy()
        for nombre_var, (_, sentido) in variantes.items():
            if sentido is None:
                continue
            var_mae = folds.query("modelo == @nombre_modelo and variante == @nombre_var").sort_values("fold")["MAE"].to_numpy()
            efectos.append({"modelo": nombre_modelo, "variante": nombre_var, "sentido": sentido,
                            **efecto_en_folds(var_mae - base_mae, sentido)})
    efectos = pd.DataFrame(efectos)
    resumen.to_csv(out / "experimentos_cv_resumen.csv", index=False)
    efectos.to_csv(out / "experimentos_efectos.csv", index=False)

    def aporta(variante):
        return bool(efectos.loc[efectos["variante"] == variante, "aporta"].any())

    decisiones = {}
    ruido_aporta = aporta("base + ruido")
    decisiones["ruido_aleatorio"] = (
        "AVISO: el ruido mejora la validacion; revisar posible sobreajuste o fuga." if ruido_aporta
        else "No mejora la validacion, como se esperaba. No entra en el modelo.")
    if api:
        decisiones["open_meteo"] = (
            ("Mejora" if aporta("base + Open-Meteo") else "No mejora")
            + " la validacion. Se deja fuera del modelo base porque no estaria disponible al predecir.")
    lags_extra_aportan = aporta("base solo con lag_5")
    decisiones["lags_10_15_20"] = (
        "Se mantienen: quitarlos empeora el MAE." if lags_extra_aportan
        else "Se eliminan: quitarlos no empeora el MAE en ningun modelo.")
    decisiones["todos_los_lags"] = "Sin lags el MAE " + ("empeora." if aporta("base sin lags") else "no empeora.")

    finales = list(base) if lags_extra_aportan else [c for c in base if c not in LAGS_EXTRA]
    return {"resumen": resumen, "efectos": efectos, "decisiones": decisiones,
            "numericas_finales": finales, "n_folds": len(splits),
            "variables_por_variante": {k: v[0] for k, v in variantes.items()}}


# --- Paso 5: graficos de resultados (despues de la Parte 3) ---

def graficos_resultados(dir_p3: Path, datos_modelado: Path, out: Path) -> dict:
    predicciones = pd.read_csv(dir_p3 / "predicciones_test.csv", dtype={COLUMNA_ESTACION: str})
    folds = pd.read_csv(dir_p3 / "resultados_cv_folds.csv")
    metricas_p3 = pd.read_csv(dir_p3 / "metricas_test.csv")
    test = pd.read_csv(datos_modelado / "aruba_test_modelado.csv", dtype={COLUMNA_ESTACION: str},
                       usecols=[COLUMNA_ESTACION, "station_name"])
    nombres = test.drop_duplicates(COLUMNA_ESTACION).set_index(COLUMNA_ESTACION)["station_name"].to_dict()

    real = predicciones["valor_real_kmh"].to_numpy()
    pred = predicciones["valor_predicho_kmh"].to_numpy()
    pers = predicciones["persistencia_kmh"].to_numpy()
    propias = {"Modelo final": calcular_metricas(real, pred), "Persistencia": calcular_metricas(real, pers)}

    p3 = metricas_p3.set_index("modelo")
    coinciden = all(np.isclose(propias[m][k], p3.loc[m, k], rtol=1e-9)
                    for m in propias for k in ("MAE", "RMSE", "R2"))

    fig, ax = plt.subplots(figsize=(6.5, 6))
    hb = ax.hexbin(real, pred, gridsize=70, mincnt=1, bins="log", cmap="viridis")
    lim = [min(real.min(), pred.min()), max(real.max(), pred.max())]
    ax.plot(lim, lim, color="black", linewidth=1, linestyle="--", label="prediccion perfecta (y = x)")
    ax.set_xlabel("Viento real a t+15 min (km/h)")
    ax.set_ylabel("Viento predicho a t+15 min (km/h)")
    ax.set_title(f"Test: real frente a prediccion\nMAE modelo {propias['Modelo final']['MAE']:.3f} km/h | "
                 f"persistencia {propias['Persistencia']['MAE']:.3f} km/h", fontsize=10)
    fig.colorbar(hb, ax=ax, label="Registros (escala log)")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "resultados_real_vs_prediccion.png", dpi=150)
    plt.close(fig)

    predicciones["estacion"] = predicciones[COLUMNA_ESTACION].map(nombres)
    estaciones = sorted(predicciones["estacion"].dropna().unique())
    fig, ax = plt.subplots(figsize=(10, 4.8))
    pos = np.arange(len(estaciones))
    for desplaz, col, color, etiqueta in [(-0.18, "error_modelo_kmh", "#4C72B0", "Modelo final"),
                                          (0.18, "error_persistencia_kmh", "#DD8452", "Persistencia")]:
        datos = [predicciones.loc[predicciones["estacion"] == e, col] for e in estaciones]
        bp = ax.boxplot(datos, positions=pos + desplaz, widths=0.32, patch_artist=True, showfliers=False,
                        medianprops={"color": "black", "linewidth": 1.2})
        for caja in bp["boxes"]:
            caja.set_facecolor(color)
            caja.set_alpha(0.7)
        ax.plot([], [], color=color, linewidth=8, alpha=0.7, label=etiqueta)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(pos, estaciones, rotation=15)
    ax.set_ylabel("Error = real - predicho (km/h)")
    ax.set_title("Test: distribucion del error por estacion (sin valores atipicos)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "resultados_residuos_por_estacion.png", dpi=150)
    plt.close(fig)

    resumen = folds.groupby("modelo")[["MAE", "RMSE"]].agg(["mean", "std"])
    resumen.columns = [f"{a}_{b}" for a, b in resumen.columns]
    resumen = resumen.sort_values("MAE_mean")
    excluidos = resumen.index[resumen["MAE_mean"] > 5 * resumen["MAE_mean"].min()].tolist()
    graf = resumen.drop(index=excluidos)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, met in zip(axes, ["MAE", "RMSE"]):
        ax.bar(graf.index, graf[f"{met}_mean"], yerr=graf[f"{met}_std"], capsize=5,
               color=["#DD8452" if m == "Persistencia" else "#4C72B0" for m in graf.index])
        ax.set_ylabel(f"{met} en validacion (km/h)")
        ax.set_title(f"{met}: media y desviacion entre folds")
        ax.tick_params(axis="x", rotation=15)
    nota = ""
    if excluidos:
        nota = "No se dibuja (escala muy distinta): " + ", ".join(
            f"{m} MAE {resumen.loc[m, 'MAE_mean']:.2f}" for m in excluidos)
        fig.text(0.5, 0.01, nota, ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "resultados_comparacion_modelos_cv.png", dpi=150)
    plt.close(fig)

    resultado = {"metricas_test_recalculadas": propias, "coinciden_con_parte3": bool(coinciden),
                 "cv_resumen": resumen.round(4).reset_index().to_dict("records"),
                 "nota_grafico_comparacion": nota}
    with open(out / "resultados_graficos.json", "w", encoding="utf-8") as f:
        json.dump(resultado, f, ensure_ascii=False, indent=2)
    return resultado


# --- Informe en Markdown ---

def tabla_md(df: pd.DataFrame, decimales: int = 4) -> str:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].round(decimales)
    lineas = ["| " + " | ".join(map(str, df.columns)) + " |",
              "|" + "|".join("---" for _ in df.columns) + "|"]
    lineas += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in fila) + " |"
               for fila in df.itertuples(index=False)]
    return "\n".join(lineas)


def escribir_informe(out: Path, resultados: list[dict], huecos: pd.DataFrame, eda: pd.DataFrame,
                     categorica: dict, redundancia: dict, experimentos: dict | None,
                     variables_modelo: dict) -> None:
    comprobaciones = pd.DataFrame([{"Comprobacion": r["comprobacion"], "Resultado": r["resultado"]}
                                   for r in resultados])
    partes = [
        "# Parte 2 - Analisis de variables: resultados de la ejecucion",
        "",
        "Generado por `modelado_Parte2.py`. Todo el analisis usa solo train.",
        "",
        "## 1. Comprobaciones de calidad (memoria 7.21)",
        tabla_md(comprobaciones),
        "",
        "Huecos por estacion:",
        tabla_md(huecos.drop(columns=[COLUMNA_ESTACION, "primera_lectura", "ultima_lectura"])),
        "",
        "## 2. EDA de la variable objetivo (train)",
        tabla_md(eda[["estacion", "n", "media", "desv_tipica", "min", "p25", "mediana", "p75", "max",
                      "asimetria", "curtosis", "cambio_15min_medio_abs"]], 3),
        "",
        "## 3. Correlacion, ANOVA, informacion mutua y VIF (train)",
        f"ANOVA del target por estacion: F = {categorica['anova']['F']:.2f}, p = {categorica['anova']['p_valor']:.3g}.",
        "",
        "Informacion mutua con el target (muestra de train):",
        tabla_md(categorica["tabla_mi"]),
        "",
        "VIF tras eliminar las redundancias exactas:",
        tabla_md(redundancia["vif_final"][["variable", "VIF", "nivel"]], 2),
        "",
        "Decisiones:",
    ]
    partes += [f"- **{k}**: {v['decision']}" for k, v in redundancia["decisiones"].items()]
    if experimentos:
        partes += [
            "",
            f"## 4. Experimentos con validacion cruzada temporal ({experimentos['n_folds']} folds de la Parte 1)",
            "Una variante aporta si mejora el MAE medio y en al menos el 80 % de los folds.",
            "",
            tabla_md(experimentos["resumen"]),
            "",
            "Efecto frente al modelo base (delta MAE = variante - base, en km/h):",
            tabla_md(experimentos["efectos"]),
            "",
            "Decisiones:",
        ]
        partes += [f"- **{k}**: {v}" for k, v in experimentos["decisiones"].items()]
    partes += [
        "",
        "## Variables finales del modelo (variables_modelo.json)",
        f"- Numericas ({len(variables_modelo['numericas'])}): " + ", ".join(variables_modelo["numericas"]),
        "- Categoricas: " + ", ".join(variables_modelo["categoricas"]),
        "- Grupo Open-Meteo (solo experimento): " + (", ".join(variables_modelo["open_meteo_experimento"]) or "ninguna"),
    ]
    (out / "informe_parte2.md").write_text("\n".join(partes) + "\n", encoding="utf-8")


# --- Programa principal ---

def main() -> int:
    parser = argparse.ArgumentParser(description="Parte 2 del modelado del Proyecto Aruba")
    parser.add_argument("--etl", default="datos_salida/aruba_meteo_enriquecido.csv",
                        help="CSV generado por dataset.py")
    parser.add_argument("--datos-modelado", default="datos_modelado",
                        help="Carpeta de salida de modelado_Parte1.py")
    parser.add_argument("--output-dir", default="datos_analisis",
                        help="Carpeta donde se guardan los resultados de la Parte 2")
    parser.add_argument("--sin-experimentos", action="store_true",
                        help="Omite el paso 4 (experimentos con CV); util para una revision rapida.")
    parser.add_argument("--graficos-resultados", metavar="DIR_PARTE3",
                        help="Solo paso 5: graficos a partir de los resultados de la Parte 3.")
    args = parser.parse_args()

    entrada = Path(args.datos_modelado)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.graficos_resultados:
        print("\n=== PARTE 2 - PASO 5: GRAFICOS DE RESULTADOS ===")
        res = graficos_resultados(Path(args.graficos_resultados), entrada, out)
        print(json.dumps(res["metricas_test_recalculadas"], indent=2))
        if not res["coinciden_con_parte3"]:
            print("FALLA: las metricas recalculadas no coinciden con metricas_test.csv de la Parte 3.")
            return 1
        print(f"Metricas coherentes con la Parte 3. Graficos guardados en: {out}")
        return 0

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
    if fallos:
        print("Se detiene la Parte 2. Fallan estas comprobaciones:")
        for f_ in fallos:
            print(f"  - {f_}")
        return 1

    print("\n--- 2. EDA del target (train) ---")
    eda = eda_target(train, nombres, out)
    print(eda[["estacion", "n", "media", "desv_tipica", "min", "max", "cambio_15min_medio_abs"]]
          .round(3).to_string(index=False))

    print("\n--- 3. Correlacion, ANOVA, informacion mutua y VIF (train) ---")
    candidatas, categoricas, excluidas = seleccionar_variables(train)
    con_target = correlaciones(train, candidatas, out)
    categorica = relacion_categorica_e_informacion_mutua(train, candidatas, nombres, out)
    print(f"ANOVA del target por estacion: F = {categorica['anova']['F']:.1f}, "
          f"p = {categorica['anova']['p_valor']:.3g}")
    redundancia = estudiar_redundancia(train, candidatas, out)
    print(redundancia["vif_final"][["variable", "VIF", "nivel"]].round(2).to_string(index=False))
    for var, d in redundancia["decisiones"].items():
        print(f"Decision sobre {var}: {d['decision']}")
    with open(out / "decisiones_redundancia.json", "w", encoding="utf-8") as f:
        json.dump(redundancia["decisiones"], f, ensure_ascii=False, indent=2)

    sin_redundancia = redundancia["numericas_finales"]
    base = [c for c in sin_redundancia if c not in VARIABLES_OPEN_METEO]
    api = [c for c in sin_redundancia if c in VARIABLES_OPEN_METEO]
    for c in candidatas:
        if c in VARIABLES_OPEN_METEO:
            excluidas[c] = "Open-Meteo: fuera del modelo base, se evalua en el paso 4."

    experimentos = None
    finales = base
    if args.sin_experimentos:
        print("\n--- 4. Experimentos con CV: omitidos (--sin-experimentos) ---")
    else:
        print("\n--- 4. Experimentos con validacion cruzada temporal (train) ---")
        experimentos = experimentos_cv(train, base, api, categoricas, out)
        print(experimentos["efectos"][["modelo", "variante", "delta_MAE_medio", "folds_a_favor", "aporta"]]
              .round(4).to_string(index=False))
        for k, v in experimentos["decisiones"].items():
            print(f"Decision sobre {k}: {v}")
        finales = experimentos["numericas_finales"]
        for c in base:
            if c not in finales:
                excluidas[c] = "Eliminada en el paso 4."

    eliminadas = {v: d["decision"] for v, d in redundancia["decisiones"].items()
                  if v not in redundancia["numericas_finales"]}
    handoff = {}
    ruta_handoff = entrada / "handoff_modelado.json"
    if ruta_handoff.exists():
        h = json.loads(ruta_handoff.read_text(encoding="utf-8"))
        propuesta = set(h.get("features_base", []))
        elegidas = set(finales) | set(categoricas)
        handoff = {
            "en_parte1_y_no_en_parte2": {c: excluidas.get(c, "") for c in sorted(propuesta - elegidas)},
            "en_parte2_y_no_en_parte1": sorted(elegidas - propuesta),
        }
    variables_modelo = {
        "target_principal": TARGET_PRINCIPAL,
        "numericas": finales,
        "categoricas": categoricas,
        "open_meteo_experimento": api,
        "eliminadas_por_redundancia": eliminadas,
        "decisiones_experimentos": experimentos["decisiones"] if experimentos else "no ejecutados",
        "diferencias_con_handoff_parte1": handoff,
        "excluidas": excluidas,
        "nota": "Variables de entrada para la Parte 3 y predict.py.",
    }
    with open(out / "variables_modelo.json", "w", encoding="utf-8") as f:
        json.dump(variables_modelo, f, ensure_ascii=False, indent=2)

    escribir_informe(out, resultados, huecos, eda, categorica, redundancia, experimentos, variables_modelo)
    resumen = {
        "comprobaciones_total": len(resultados),
        "comprobaciones_falladas": fallos,
        "comprobaciones_con_aviso": avisos,
        "n_variables_numericas_finales": len(finales),
        "n_variables_excluidas": len(excluidas) + len(eliminadas),
        "correlacion_mas_alta_con_target": con_target.iloc[0].to_dict() if len(con_target) else None,
        "anova_estacion": {"F": categorica["anova"]["F"], "p_valor": categorica["anova"]["p_valor"]},
        "experimentos": experimentos["decisiones"] if experimentos else None,
    }
    with open(out / "resumen_parte2.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2, default=str)

    print(f"\nVariables del modelo ({len(finales)} numericas + {categoricas}): {finales}")
    print(f"Informe legible: {out / 'informe_parte2.md'}")
    for a_ in avisos:
        print(f"AVISO: {a_}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
