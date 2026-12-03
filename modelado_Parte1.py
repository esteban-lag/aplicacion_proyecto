"""
Parte 1 - Dataset de modelado y baselines
Responsable: Guillermo Briones
El target principal del proyecto en esta fase es wind_speed_kmh_target_15.

Como ejecutar:

python modelado_Parte1.py \
  --input datos_salida/aruba_mix_renovable.csv \
  --output-dir datos_modelado
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


# Configuracion

FRECUENCIA = "5min"
HORIZONTES_MIN = (5, 10, 15, 20)
TARGET_PRINCIPAL = "wind_speed_kmh_target_15"
COLUMNA_PERSISTENCIA = "wind_speed_kmh"
N_SPLITS = 5
MAX_HORIZONTE_MIN = max(HORIZONTES_MIN)



# Carga y validacion basica

def cargar_dataset(ruta: str | Path) -> pd.DataFrame:
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra el dataset de entrada: {ruta}")

    df = pd.read_csv(ruta)

    columnas_obligatorias = {
        "station_id",
        "timestamp",
        "wind_speed_kmh",
        "wind_direction_deg",
    }
    faltan = columnas_obligatorias.difference(df.columns)
    if faltan:
        raise ValueError(
            "El dataset no contiene las columnas obligatorias: "
            + ", ".join(sorted(faltan))
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    if df["timestamp"].isna().any():
        raise ValueError("Existen timestamps que no se han podido convertir a UTC.")

    # Estas variables deben ser numericas para crear lags, targets y componentes ciclicas.
    df["wind_speed_kmh"] = pd.to_numeric(df["wind_speed_kmh"], errors="coerce")
    df["wind_direction_deg"] = pd.to_numeric(df["wind_direction_deg"], errors="coerce")

    # Proteccion por si el CSV de entrada contuviera duplicados residuales.
    df = (
        df.sort_values(["station_id", "timestamp"])
        .drop_duplicates(subset=["station_id", "timestamp"], keep="first")
        .reset_index(drop=True)
    )

    return df



# Rejilla temporal de 5 minutos

def regularizar_a_5_minutos(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reindexa cada estacion a una rejilla exacta de 5 minutos.

    No se interpolan las variables meteorologicas: cuando falta una lectura real,
    la fila se crea y sus medidas quedan como NaN. De este modo, shift(1) siempre
    significa exactamente 5 minutos y nunca "la fila anterior disponible".
    """

    partes = []

    # Columnas que son constantes para una estacion y se pueden conservar en filas
    # insertadas sin inventar una medicion meteorologica.
    columnas_estacion = [
        c
        for c in [
            "station_name",
            "name",
            "code",
            "district",
            "latitude",
            "longitude",
            "elevation_m",
        ]
        if c in df.columns
    ]

    for station_id, grupo in df.groupby("station_id", sort=True):
        grupo = grupo.sort_values("timestamp").copy()
        grupo["row_observed"] = 1
        grupo = grupo.set_index("timestamp")

        rejilla = pd.date_range(
            start=grupo.index.min(),
            end=grupo.index.max(),
            freq=FRECUENCIA,
            tz="UTC",
        )

        regular = grupo.reindex(rejilla)
        regular.index.name = "timestamp"
        regular["station_id"] = station_id
        regular["row_observed"] = regular["row_observed"].fillna(0).astype("int8")

        # Los metadatos de estacion se pueden rellenar porque no son observaciones
        # cambiantes en el tiempo.
        for columna in columnas_estacion:
            valores = grupo[columna].dropna()
            if not valores.empty:
                regular[columna] = regular[columna].fillna(valores.iloc[0])

        partes.append(regular.reset_index())

    resultado = pd.concat(partes, ignore_index=True)
    resultado = resultado.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
    resultado["is_gap_original"] = (resultado["row_observed"] == 0).astype("int8")

    return resultado



# Variables ciclicas

def anadir_variables_ciclicas(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Hora local de Aruba (UTC-4) para representar correctamente el ciclo diario.
    hora_local = df["timestamp"].dt.tz_convert("America/Aruba")
    hora_decimal = hora_local.dt.hour + hora_local.dt.minute / 60.0

    df["hour_sin"] = np.sin(2.0 * np.pi * hora_decimal / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hora_decimal / 24.0)

    # La direccion del viento es circular: 359 grados y 1 grado estan muy cerca.
    angulo = np.deg2rad(df["wind_direction_deg"])
    df["wind_direction_sin"] = np.sin(angulo)
    df["wind_direction_cos"] = np.cos(angulo)

    # Si dataset.py ya ha incorporado la direccion de Open-Meteo a 100 m,
    # se codifica tambien de forma circular.
    if "wind_direction_100m_deg" in df.columns:
        angulo_100 = np.deg2rad(pd.to_numeric(df["wind_direction_100m_deg"], errors="coerce"))
        df["wind_direction_100m_sin"] = np.sin(angulo_100)
        df["wind_direction_100m_cos"] = np.cos(angulo_100)

    return df



# Lags y targets

def crear_lags_y_targets(df: pd.DataFrame):
    df = df.copy()
    serie_por_estacion = df.groupby("station_id", sort=False)["wind_speed_kmh"]

    lag_cols = []
    target_cols = []

    for minutos in HORIZONTES_MIN:
        pasos = minutos // 5

        lag_col = f"wind_speed_kmh_lag_{minutos}"
        target_col = f"wind_speed_kmh_target_{minutos}"

        df[lag_col] = serie_por_estacion.shift(pasos)
        df[target_col] = serie_por_estacion.shift(-pasos)

        lag_cols.append(lag_col)
        target_cols.append(target_col)

    return df, lag_cols, target_cols


def preparar_dataset_modelado(df: pd.DataFrame):
    """Construye el dataset final de modelado a partir del dataset ETL."""

    filas_entrada = len(df)
    n_estaciones = df["station_id"].nunique()

    df = regularizar_a_5_minutos(df)
    filas_rejilla = len(df)
    huecos_insertados = int(df["is_gap_original"].sum())

    df = anadir_variables_ciclicas(df)
    df, lag_cols, target_cols = crear_lags_y_targets(df)

    # Se eliminan solo las filas que no pueden utilizarse para el problema temporal.
    # Los posibles NaN de otras variables se dejan para el pipeline de imputacion
    # que se aplicara durante el entrenamiento.
    columnas_temporales_obligatorias = [
        "wind_speed_kmh",
        *lag_cols,
        *target_cols,
    ]

    antes_drop = len(df)
    df_modelado = df.dropna(subset=columnas_temporales_obligatorias).copy()
    eliminadas_por_contexto = antes_drop - len(df_modelado)

    # Para TimeSeriesSplit interesa que las cinco estaciones queden intercaladas
    # dentro de cada timestamp.
    df_modelado = df_modelado.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    resumen = {
        "filas_entrada_etl": filas_entrada,
        "numero_estaciones": int(n_estaciones),
        "filas_rejilla_5min": filas_rejilla,
        "huecos_insertados_como_nan": huecos_insertados,
        "filas_eliminadas_por_lags_targets": int(eliminadas_por_contexto),
        "filas_dataset_modelado": len(df_modelado),
        "target_principal": TARGET_PRINCIPAL,
        "lags": lag_cols,
        "targets": target_cols,
    }

    return df_modelado, resumen



# Division temporal y CV

def division_cronologica_80_20(df_modelado: pd.DataFrame):
    """
    Usa un unico corte temporal para todas las estaciones.

    Se deja un embargo de 20 minutos entre train y test. Como el dataset contiene
    targets hasta t+20, esto evita que una etiqueta del final de train utilice una
    observacion que ya pertenece al periodo de test.
    """

    timestamps = pd.Series(df_modelado["timestamp"].unique()).sort_values().reset_index(drop=True)
    indice_corte = int(len(timestamps) * 0.80) - 1
    corte = timestamps.iloc[indice_corte]

    embargo = pd.Timedelta(minutes=MAX_HORIZONTE_MIN)
    fin_train = corte - embargo

    train = df_modelado[df_modelado["timestamp"] <= fin_train].copy()
    test = df_modelado[df_modelado["timestamp"] > corte].copy()
    purgado = df_modelado[
        (df_modelado["timestamp"] > fin_train)
        & (df_modelado["timestamp"] <= corte)
    ].copy()

    # Orden requerido para el TimeSeriesSplit con estaciones intercaladas.
    train = train.sort_values(["timestamp", "station_id"]).reset_index(drop=True)
    test = test.sort_values(["timestamp", "station_id"]).reset_index(drop=True)

    return train, test, purgado, corte, fin_train


def crear_time_series_split(train: pd.DataFrame):
    n_estaciones = int(train["station_id"].nunique())

    # 4 pasos de 5 min hasta el maximo horizonte (20 min), multiplicados por
    # las 5 estaciones intercaladas: 4 * 5 = 20 filas de gap minimo.
    gap_filas = (MAX_HORIZONTE_MIN // 5) * n_estaciones

    # Se redondea test_size a un multiplo del numero de estaciones para evitar
    # cortar un mismo timestamp entre train y validacion.
    test_size_base = len(train) // (N_SPLITS + 1)
    test_size = (test_size_base // n_estaciones) * n_estaciones

    cv = TimeSeriesSplit(
        n_splits=N_SPLITS,
        gap=gap_filas,
        test_size=test_size,
    )

    return cv, gap_filas, test_size



# Baselines

def calcular_metricas(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluar_baselines_cv(train: pd.DataFrame, cv: TimeSeriesSplit) -> pd.DataFrame:
    resultados = []

    for fold, (idx_train, idx_val) in enumerate(cv.split(train), start=1):
        train_fold = train.iloc[idx_train]
        val_fold = train.iloc[idx_val]

        y_train = train_fold[TARGET_PRINCIPAL].to_numpy()
        y_val = val_fold[TARGET_PRINCIPAL].to_numpy()

        # Baseline 1: predecir siempre la media del target observada en train.
        dummy = DummyRegressor(strategy="mean")
        dummy.fit(np.zeros((len(y_train), 1)), y_train)
        pred_dummy = dummy.predict(np.zeros((len(y_val), 1)))

        fila_dummy = {
            "fold": fold,
            "baseline": "DummyMedia",
            "n_train": len(train_fold),
            "n_validacion": len(val_fold),
            "train_end": train_fold["timestamp"].max(),
            "validacion_start": val_fold["timestamp"].min(),
            "validacion_end": val_fold["timestamp"].max(),
        }
        fila_dummy.update(calcular_metricas(y_val, pred_dummy))
        resultados.append(fila_dummy)

        # Baseline 2: persistencia. Para t+15 se supone que el viento futuro
        # sera igual al viento observado en el instante actual.
        pred_persistencia = val_fold[COLUMNA_PERSISTENCIA].to_numpy()

        fila_persistencia = {
            "fold": fold,
            "baseline": "Persistencia",
            "n_train": len(train_fold),
            "n_validacion": len(val_fold),
            "train_end": train_fold["timestamp"].max(),
            "validacion_start": val_fold["timestamp"].min(),
            "validacion_end": val_fold["timestamp"].max(),
        }
        fila_persistencia.update(calcular_metricas(y_val, pred_persistencia))
        resultados.append(fila_persistencia)

    return pd.DataFrame(resultados)


def resumir_cv(resultados_cv: pd.DataFrame) -> pd.DataFrame:
    resumen = (
        resultados_cv.groupby("baseline")[["MAE", "RMSE", "R2"]]
        .agg(["mean", "std"])
        .reset_index()
    )

    # Aplanar nombres de columnas para exportar un CSV facil de leer.
    resumen.columns = [
        "baseline" if c[0] == "baseline" else f"{c[0]}_{c[1]}"
        for c in resumen.columns
    ]
    return resumen


def evaluar_baselines_test(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    y_train = train[TARGET_PRINCIPAL].to_numpy()
    y_test = test[TARGET_PRINCIPAL].to_numpy()

    dummy = DummyRegressor(strategy="mean")
    dummy.fit(np.zeros((len(y_train), 1)), y_train)
    pred_dummy = dummy.predict(np.zeros((len(y_test), 1)))

    pred_persistencia = test[COLUMNA_PERSISTENCIA].to_numpy()

    filas = []
    for nombre, pred in [
        ("DummyMedia", pred_dummy),
        ("Persistencia", pred_persistencia),
    ]:
        fila = {
            "baseline": nombre,
            "n_train": len(train),
            "n_test": len(test),
        }
        fila.update(calcular_metricas(y_test, pred))
        filas.append(fila)

    return pd.DataFrame(filas)



# Exportacion

def guardar_salidas(
    df_modelado: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    purgado: pd.DataFrame,
    resultados_cv: pd.DataFrame,
    resumen_cv: pd.DataFrame,
    resultados_test: pd.DataFrame,
    resumen: dict,
    corte: pd.Timestamp,
    fin_train: pd.Timestamp,
    gap_filas: int,
    test_size_cv: int,
    output_dir: str | Path,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_modelado.to_csv(output_dir / "aruba_dataset_modelado.csv", index=False)
    train.to_csv(output_dir / "aruba_train_modelado.csv", index=False)
    test.to_csv(output_dir / "aruba_test_modelado.csv", index=False)

    # El purgado es pequeno, pero se guarda para dejar documentado que filas se
    # excluyeron alrededor del corte 80/20.
    purgado.to_csv(output_dir / "aruba_purgado_80_20.csv", index=False)

    resultados_cv.to_csv(output_dir / "baselines_cv_folds.csv", index=False)
    resumen_cv.to_csv(output_dir / "baselines_cv_resumen.csv", index=False)
    resultados_test.to_csv(output_dir / "baselines_test.csv", index=False)

    resumen.update(
        {
            "corte_80_20": str(corte),
            "fin_train_tras_embargo": str(fin_train),
            "filas_train": len(train),
            "filas_test": len(test),
            "filas_purgadas_en_corte": len(purgado),
            "gap_cv_filas": gap_filas,
            "n_splits_cv": N_SPLITS,
            "test_size_por_fold_cv": test_size_cv,
            "orden_para_cv": "timestamp, station_id",
        }
    )

    with open(output_dir / "resumen_modelado.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)

    columnas_handoff = {
        "target_principal": TARGET_PRINCIPAL,
        "variable_persistencia": COLUMNA_PERSISTENCIA,
        "columnas_que_NO_deben_entrar_en_X": [
            "timestamp",
            *[f"wind_speed_kmh_target_{m}" for m in HORIZONTES_MIN],
        ],
        "variables_ciclicas_creadas": [
            "hour_sin",
            "hour_cos",
            "wind_direction_sin",
            "wind_direction_cos",
        ],
        "nota": (
            "Si existen wind_direction_100m_deg en el CSV de entrada, tambien se crean "
            "wind_direction_100m_sin y wind_direction_100m_cos."
        ),
    }
    with open(output_dir / "handoff_modelado.json", "w", encoding="utf-8") as f:
        json.dump(columnas_handoff, f, ensure_ascii=False, indent=2)



# Programa principal

def main():
    parser = argparse.ArgumentParser(description="Parte 1 del modelado del Proyecto Aruba")
    parser.add_argument(
        "--input",
        default="datos_salida/aruba_mix_renovable.csv",
        help="CSV generado por dataset.py",
    )
    parser.add_argument(
        "--output-dir",
        default="datos_modelado",
        help="Carpeta donde se guardaran los resultados",
    )
    args = parser.parse_args()

    print("\n=== PARTE 1 - DATASET DE MODELADO Y BASELINES ===")
    print(f"Entrada: {args.input}")

    df = cargar_dataset(args.input)
    print(f"Filas recibidas del ETL: {len(df):,}")
    print(f"Estaciones: {df['station_id'].nunique()}")

    df_modelado, resumen = preparar_dataset_modelado(df)
    train, test, purgado, corte, fin_train = division_cronologica_80_20(df_modelado)

    cv, gap_filas, test_size_cv = crear_time_series_split(train)
    resultados_cv = evaluar_baselines_cv(train, cv)
    resumen_cv = resumir_cv(resultados_cv)
    resultados_test = evaluar_baselines_test(train, test)

    guardar_salidas(
        df_modelado=df_modelado,
        train=train,
        test=test,
        purgado=purgado,
        resultados_cv=resultados_cv,
        resumen_cv=resumen_cv,
        resultados_test=resultados_test,
        resumen=resumen,
        corte=corte,
        fin_train=fin_train,
        gap_filas=gap_filas,
        test_size_cv=test_size_cv,
        output_dir=args.output_dir,
    )

    print("\n--- Dataset de modelado ---")
    print(f"Filas: {len(df_modelado):,}")
    print(f"Target principal: {TARGET_PRINCIPAL}")
    print(f"Corte temporal 80/20: {corte}")
    print(f"Train: {len(train):,} filas")
    print(f"Test: {len(test):,} filas")
    print(f"Purgadas en el corte: {len(purgado):,} filas")
    print(f"TimeSeriesSplit: {N_SPLITS} folds, gap={gap_filas} filas")
    print("\n--- Baselines - CV sobre train ---")
    print(resumen_cv.to_string(index=False))
    print("\n--- Baselines - test final ---")
    print(resultados_test.to_string(index=False))
    print(f"\nArchivos guardados en: {args.output_dir}")


if __name__ == "__main__":
    main()
