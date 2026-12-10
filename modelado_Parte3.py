"""\
Parte 3 - Entrenamiento y exportacion del modelo
Proyecto Aruba - Gemelo Digital
Responsable: Carmen Bolaños

Entrena un pipeline completo para predecir wind_speed_kmh_target_15.
Usa exclusivamente las variables seleccionadas por la Parte 2 y reutiliza
la validacion temporal creada por modelado_Parte1.py.

Ejecucion desde la raiz del repositorio:

    python modelado_Parte3.py \
        --datos-modelado datos_modelado \
        --variables-modelo datos_analisis/variables_modelo.json \
        --output-dir resultados_parte3

Salidas principales:
    modelo_aruba_energia.pkl
    resultados_cv_folds.csv
    resultados_cv_resumen.csv
    predicciones_test.csv
    metricas_test.csv
    gridsearch_cv.csv
    metadatos_modelo.json

Nota metodologica:
    - El 20 % de test se reserva y se evalua una sola vez, al final.
    - La eleccion del algoritmo y el ajuste de hiperparametros se hacen solo
      mediante validacion cruzada temporal dentro de train.
    - La persistencia predice que el viento a t+15 sera igual al viento actual.
      Es un baseline exigente que debe compararse con el modelo, no ignorarse.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modelado_Parte1 import (
    COLUMNA_PERSISTENCIA,
    TARGET_PRINCIPAL,
    crear_time_series_split,
)


SEMILLA = 42
NOMBRE_MODELO = "modelo_aruba_energia.pkl"


def cargar_csv_temporal(ruta: Path) -> pd.DataFrame:
    """Carga un CSV conservando station_id como categoria y timestamp en UTC."""
    if not ruta.exists():
        raise FileNotFoundError(f"No se encuentra el fichero requerido: {ruta}")

    df = pd.read_csv(ruta, dtype={"station_id": "string"}, low_memory=False)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
        if df["timestamp"].isna().any():
            raise ValueError(f"Hay timestamps no validos en {ruta}.")

    if "station_id" in df.columns:
        # OneHotEncoder trabaja con object/strings y SimpleImputer puede tratar
        # los valores ausentes de forma uniforme.
        df["station_id"] = df["station_id"].astype(object)
        df.loc[pd.isna(df["station_id"]), "station_id"] = np.nan

    return df


def cargar_variables(ruta: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    """Lee la seleccion de variables que Esteban exporta en variables_modelo.json."""
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encuentra {ruta}. Primero debe ejecutarse la Parte 2 de Esteban "
            "para generar datos_analisis/variables_modelo.json."
        )

    with ruta.open("r", encoding="utf-8") as f:
        config = json.load(f)

    numericas = config.get("numericas")
    categoricas = config.get("categoricas")
    if not isinstance(numericas, list) or not isinstance(categoricas, list):
        raise ValueError(
            "variables_modelo.json debe incluir las listas 'numericas' y 'categoricas'."
        )

    numericas = [str(c) for c in numericas]
    categoricas = [str(c) for c in categoricas]

    target_config = config.get("target_principal")
    if target_config is not None and target_config != TARGET_PRINCIPAL:
        raise ValueError(
            f"El JSON indica como target {target_config!r}, pero la Parte 3 debe predecir "
            f"{TARGET_PRINCIPAL!r}."
        )

    if not numericas:
        raise ValueError("La lista 'numericas' de variables_modelo.json esta vacia.")
    if "station_id" not in categoricas:
        raise ValueError(
            "La seleccion de variables debe incluir 'station_id' como variable categorica "
            "para aplicar one-hot encoding a la estacion."
        )
    if len(set(numericas)) != len(numericas) or len(set(categoricas)) != len(categoricas):
        raise ValueError("Hay nombres de variables repetidos en variables_modelo.json.")
    solapadas = sorted(set(numericas).intersection(categoricas))
    if solapadas:
        raise ValueError(f"Variables incluidas como numericas y categoricas: {solapadas}")

    return numericas, categoricas, config


def validar_y_preparar_datos(
    train: pd.DataFrame,
    test: pd.DataFrame,
    numericas: list[str],
    categoricas: list[str],
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Valida columnas, tipos, target y orden temporal sin mezclar train/test."""
    columnas_x = numericas + categoricas
    obligatorias = set(columnas_x + [TARGET_PRINCIPAL, COLUMNA_PERSISTENCIA, "timestamp"])

    for nombre, df in (("train", train), ("test", test)):
        faltan = sorted(obligatorias.difference(df.columns))
        if faltan:
            raise ValueError(f"Faltan columnas en {nombre}: {faltan}")
        if df.empty:
            raise ValueError(f"El fichero de {nombre} esta vacio.")
        if df[TARGET_PRINCIPAL].isna().any():
            raise ValueError(f"El target {TARGET_PRINCIPAL} contiene nulos en {nombre}.")
        if df[COLUMNA_PERSISTENCIA].isna().any():
            raise ValueError(
                f"{COLUMNA_PERSISTENCIA} contiene nulos en {nombre}; no se puede calcular "
                "el baseline de persistencia."
            )

    # Garantiza que los indices usados por TimeSeriesSplit siguen el orden temporal
    # de la Parte 1: timestamp y, dentro de cada instante, station_id.
    train = train.sort_values(["timestamp", "station_id"], kind="stable").reset_index(drop=True)
    test = test.sort_values(["timestamp", "station_id"], kind="stable").reset_index(drop=True)

    if train[TARGET_PRINCIPAL].isna().any() or test[TARGET_PRINCIPAL].isna().any():
        raise ValueError("Hay valores nulos en el target despues de ordenar los datos.")

    for col in numericas:
        train[col] = pd.to_numeric(train[col], errors="coerce")
        test[col] = pd.to_numeric(test[col], errors="coerce")

    train[TARGET_PRINCIPAL] = pd.to_numeric(train[TARGET_PRINCIPAL], errors="coerce")
    test[TARGET_PRINCIPAL] = pd.to_numeric(test[TARGET_PRINCIPAL], errors="coerce")
    train[COLUMNA_PERSISTENCIA] = pd.to_numeric(train[COLUMNA_PERSISTENCIA], errors="coerce")
    test[COLUMNA_PERSISTENCIA] = pd.to_numeric(test[COLUMNA_PERSISTENCIA], errors="coerce")

    if train[TARGET_PRINCIPAL].isna().any() or test[TARGET_PRINCIPAL].isna().any():
        raise ValueError("El target contiene valores no numericos.")
    if train[COLUMNA_PERSISTENCIA].isna().any() or test[COLUMNA_PERSISTENCIA].isna().any():
        raise ValueError("La variable necesaria para persistencia contiene valores no numericos.")

    # Evita fugas directas: la columna objetivo ni otros horizontes futuros pueden
    # aparecer entre las variables de entrada elegidas por la Parte 2.
    columnas_futuras = [c for c in columnas_x if c == TARGET_PRINCIPAL or c.startswith("wind_speed_kmh_target_")]
    if columnas_futuras:
        raise ValueError(f"Hay targets futuros dentro de X (fuga de informacion): {columnas_futuras}")

    X_train = train[columnas_x].copy()
    y_train = train[TARGET_PRINCIPAL].astype(float).copy()
    X_test = test[columnas_x].copy()
    y_test = test[TARGET_PRINCIPAL].astype(float).copy()

    return X_train, y_train, X_test, y_test


def crear_pipeline(
    numericas: list[str],
    categoricas: list[str],
    estimador,
) -> Pipeline:
    """Pipeline: imputacion + escalado numerico, one-hot de estacion y modelo."""
    transformadores = []

    if numericas:
        pipeline_numericas = Pipeline(
            steps=[
                ("imputador", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("escalador", StandardScaler()),
            ]
        )
        transformadores.append(("numericas", pipeline_numericas, numericas))

    if categoricas:
        pipeline_categoricas = Pipeline(
            steps=[
                ("imputador", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
            ]
        )
        transformadores.append(("categoricas", pipeline_categoricas, categoricas))

    preprocesador = ColumnTransformer(
        transformers=transformadores,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("preprocesador", preprocesador),
            ("regresor", estimador),
        ]
    )


def metricas_regresion(y_real, y_predicho) -> dict[str, float]:
    """MAE, RMSE y R2 expresados en las unidades del target (km/h)."""
    return {
        "MAE": float(mean_absolute_error(y_real, y_predicho)),
        "RMSE": float(root_mean_squared_error(y_real, y_predicho)),
        "R2": float(r2_score(y_real, y_predicho)),
    }


def modelos_iniciales() -> dict[str, Any]:
    """Configuraciones base comparables; el ajuste posterior usa GridSearchCV."""
    return {
        "Ridge": Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=150,
            max_depth=None,
            min_samples_leaf=2,
            random_state=SEMILLA,
            n_jobs=1,
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=2,
            random_state=SEMILLA,
        ),
    }


def evaluar_validacion_cruzada(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    train: pd.DataFrame,
    numericas: list[str],
    categoricas: list[str],
    cv,
) -> pd.DataFrame:
    """Evalua modelos y baselines fold a fold con exactamente las particiones de Parte 1."""
    filas: list[dict[str, Any]] = []
    modelos = modelos_iniciales()

    # Se materializan los indices para asegurar que modelos y baselines usan
    # exactamente los mismos folds y que GridSearchCV reutiliza estos cortes.
    splits = list(cv.split(X_train, y_train))
    if not splits:
        raise RuntimeError("TimeSeriesSplit no ha generado ningun fold.")

    for num_fold, (idx_train, idx_validacion) in enumerate(splits, start=1):
        y_fold_train = y_train.iloc[idx_train]
        y_validacion = y_train.iloc[idx_validacion]
        X_fold_train = X_train.iloc[idx_train]
        X_validacion = X_train.iloc[idx_validacion]
        validacion_original = train.iloc[idx_validacion]

        # Baseline persistencia: viento observado en t como estimacion del viento en t+15.
        pred_persistencia = validacion_original[COLUMNA_PERSISTENCIA].to_numpy(dtype=float)
        fila = {
            "fold": num_fold,
            "modelo": "Persistencia",
            "n_train": len(idx_train),
            "n_validacion": len(idx_validacion),
            "train_fin": train.iloc[idx_train]["timestamp"].max(),
            "validacion_inicio": validacion_original["timestamp"].min(),
            "validacion_fin": validacion_original["timestamp"].max(),
        }
        fila.update(metricas_regresion(y_validacion, pred_persistencia))
        filas.append(fila)

        # Baseline Dummy: media del target calculada exclusivamente en el train del fold.
        media_fold = float(y_fold_train.mean())
        pred_dummy = np.full(len(y_validacion), media_fold, dtype=float)
        fila = {
            "fold": num_fold,
            "modelo": "DummyMedia",
            "n_train": len(idx_train),
            "n_validacion": len(idx_validacion),
            "train_fin": train.iloc[idx_train]["timestamp"].max(),
            "validacion_inicio": validacion_original["timestamp"].min(),
            "validacion_fin": validacion_original["timestamp"].max(),
        }
        fila.update(metricas_regresion(y_validacion, pred_dummy))
        filas.append(fila)

        for nombre, estimador in modelos.items():
            pipeline = crear_pipeline(numericas, categoricas, clone(estimador))
            pipeline.fit(X_fold_train, y_fold_train)
            pred = pipeline.predict(X_validacion)

            fila = {
                "fold": num_fold,
                "modelo": nombre,
                "n_train": len(idx_train),
                "n_validacion": len(idx_validacion),
                "train_fin": train.iloc[idx_train]["timestamp"].max(),
                "validacion_inicio": validacion_original["timestamp"].min(),
                "validacion_fin": validacion_original["timestamp"].max(),
            }
            fila.update(metricas_regresion(y_validacion, pred))
            filas.append(fila)

        print(f"  Fold {num_fold}/{len(splits)} completado.")

    return pd.DataFrame(filas)


def resumir_validacion_cruzada(resultados: pd.DataFrame) -> pd.DataFrame:
    """Media y desviacion tipica de MAE, RMSE y R2 para cada algoritmo."""
    resumen = (
        resultados.groupby("modelo")[["MAE", "RMSE", "R2"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    resumen.columns = [
        "modelo" if col[0] == "modelo" else f"{col[0]}_{col[1]}"
        for col in resumen.columns
    ]
    return resumen.sort_values(["MAE_mean", "RMSE_mean"], ascending=[True, True]).reset_index(drop=True)


def rejilla_hiperparametros(nombre: str) -> dict[str, list[Any]]:
    """Rejilla corta para ajustar solo el algoritmo seleccionado mediante CV."""
    rejillas = {
        "Ridge": {
            "regresor__alpha": [0.1, 1.0, 10.0, 100.0],
        },
        "RandomForest": {
            "regresor__n_estimators": [100, 200],
            "regresor__max_depth": [None, 12],
            "regresor__min_samples_leaf": [1, 3],
        },
        "GradientBoosting": {
            "regresor__n_estimators": [100, 200],
            "regresor__learning_rate": [0.03, 0.07],
            "regresor__max_depth": [2, 3],
        },
    }
    if nombre not in rejillas:
        raise ValueError(f"No hay rejilla de hiperparametros para {nombre}.")
    return rejillas[nombre]


def calcular_metricas_test(
    y_test: pd.Series,
    pred_modelo: np.ndarray,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    """Compara modelo final y baselines en el test reservado (una unica evaluacion)."""
    pred_persistencia = test[COLUMNA_PERSISTENCIA].to_numpy(dtype=float)
    pred_dummy = np.full(len(y_test), float(train[TARGET_PRINCIPAL].mean()), dtype=float)

    resultados = []
    for nombre, pred in (
        ("Modelo final", pred_modelo),
        ("Persistencia", pred_persistencia),
        ("DummyMedia", pred_dummy),
    ):
        fila = {"modelo": nombre, "n_test": len(y_test)}
        fila.update(metricas_regresion(y_test, pred))
        resultados.append(fila)
    return pd.DataFrame(resultados)


def guardar_predicciones(
    test: pd.DataFrame,
    y_test: pd.Series,
    pred_modelo: np.ndarray,
) -> pd.DataFrame:
    """Crea la tabla de prediccion individual solicitada para Esteban."""
    salida = pd.DataFrame(
        {
            "timestamp": test["timestamp"].astype(str).to_numpy(),
            "station_id": test["station_id"].astype(str).to_numpy(),
            "valor_real_kmh": y_test.to_numpy(dtype=float),
            "valor_predicho_kmh": np.asarray(pred_modelo, dtype=float),
            "persistencia_kmh": test[COLUMNA_PERSISTENCIA].to_numpy(dtype=float),
        }
    )
    salida["error_modelo_kmh"] = salida["valor_real_kmh"] - salida["valor_predicho_kmh"]
    salida["error_absoluto_modelo_kmh"] = salida["error_modelo_kmh"].abs()
    salida["error_persistencia_kmh"] = salida["valor_real_kmh"] - salida["persistencia_kmh"]
    salida["error_absoluto_persistencia_kmh"] = salida["error_persistencia_kmh"].abs()
    return salida


def main() -> int:
    parser = argparse.ArgumentParser(description="Parte 3: entrenamiento del modelo de viento de Aruba")
    parser.add_argument("--datos-modelado", default="datos_modelado",
                        help="Carpeta con aruba_train_modelado.csv y aruba_test_modelado.csv")
    parser.add_argument("--variables-modelo", default="datos_analisis/variables_modelo.json",
                        help="JSON de seleccion de variables creado por la Parte 2")
    parser.add_argument("--output-dir", default=".",
                        help="Carpeta para el modelo y los resultados (por defecto, raiz del repositorio)")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Procesos para GridSearchCV (1 reduce el consumo de memoria; -1 usa todos)")
    args = parser.parse_args()

    carpeta_datos = Path(args.datos_modelado)
    ruta_train = carpeta_datos / "aruba_train_modelado.csv"
    ruta_test = carpeta_datos / "aruba_test_modelado.csv"
    ruta_variables = Path(args.variables_modelo)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n=== PARTE 3 - ENTRENAMIENTO Y EXPORTACION ===")
    numericas, categoricas, config_variables = cargar_variables(ruta_variables)
    train = cargar_csv_temporal(ruta_train)
    test = cargar_csv_temporal(ruta_test)
    X_train, y_train, X_test, y_test = validar_y_preparar_datos(
        train, test, numericas, categoricas
    )

    print(f"Train: {len(train):,} filas | Test: {len(test):,} filas")
    print(f"Variables numericas: {len(numericas)} | Categoricas: {categoricas}")
    print(f"Target: {TARGET_PRINCIPAL}")

    # Reutilizacion exacta de la funcion de Guillermo (5 folds y gap coherente
    # con sus cinco estaciones y los targets hasta t+20).
    cv, gap_filas, test_size = crear_time_series_split(train)
    splits_cv = list(cv.split(X_train, y_train))
    if len(splits_cv) != 5:
        raise RuntimeError(
            f"Se esperaban 5 folds de TimeSeriesSplit y se han generado {len(splits_cv)}."
        )
    print(f"TimeSeriesSplit de Parte 1: {len(splits_cv)} folds | gap={gap_filas} filas | test_size={test_size}")

    print("\n--- 1. Comparacion con validacion cruzada temporal ---")
    resultados_cv = evaluar_validacion_cruzada(
        X_train, y_train, train, numericas, categoricas, cv
    )
    resumen_cv = resumir_validacion_cruzada(resultados_cv)
    resultados_cv.to_csv(out / "resultados_cv_folds.csv", index=False)
    resumen_cv.to_csv(out / "resultados_cv_resumen.csv", index=False)
    print(resumen_cv.round(4).to_string(index=False))

    # Seleccion del algoritmo unicamente por CV: primero MAE medio y, en empate,
    # RMSE medio. El test no interviene en esta decision.
    modelos_ml = resumen_cv[resumen_cv["modelo"].isin(modelos_iniciales().keys())].copy()
    if modelos_ml.empty:
        raise RuntimeError("No hay resultados CV de los modelos de machine learning.")
    mejor_nombre = str(modelos_ml.sort_values(["MAE_mean", "RMSE_mean"]).iloc[0]["modelo"])

    persistencia_cv = resumen_cv.loc[resumen_cv["modelo"] == "Persistencia"].iloc[0]
    mejor_cv = modelos_ml.loc[modelos_ml["modelo"] == mejor_nombre].iloc[0]
    supera_persistencia_cv = bool(
        mejor_cv["MAE_mean"] < persistencia_cv["MAE_mean"]
        and mejor_cv["RMSE_mean"] < persistencia_cv["RMSE_mean"]
    )

    print(f"\nModelo elegido por CV: {mejor_nombre}")
    print(
        "Mejora simultaneamente MAE y RMSE medios frente a persistencia en CV: "
        f"{'SI' if supera_persistencia_cv else 'NO'}"
    )

    # Ajuste de hiperparametros del mejor algoritmo usando solo los folds de train.
    print("\n--- 2. GridSearchCV del mejor algoritmo ---")
    estimador_base = clone(modelos_iniciales()[mejor_nombre])
    pipeline_base = crear_pipeline(numericas, categoricas, estimador_base)
    grid = GridSearchCV(
        estimator=pipeline_base,
        param_grid=rejilla_hiperparametros(mejor_nombre),
        scoring="neg_mean_absolute_error",
        cv=splits_cv,
        refit=True,
        n_jobs=args.n_jobs,
        pre_dispatch="n_jobs",
        error_score="raise",
        return_train_score=False,
        verbose=0,
    )
    grid.fit(X_train, y_train)
    mejor_pipeline = grid.best_estimator_

    resultados_grid = pd.DataFrame(grid.cv_results_).sort_values("rank_test_score")
    columnas_grid = [c for c in [
        "rank_test_score", "mean_test_score", "std_test_score", "params"
    ] if c in resultados_grid.columns]
    resultados_grid[columnas_grid].to_csv(out / "gridsearch_cv.csv", index=False)
    print(f"Mejores parametros: {grid.best_params_}")
    print(f"MAE medio CV del ajuste: {-grid.best_score_:.4f} km/h")

    # La evaluacion del test reservado se realiza aqui una sola vez, despues
    # de terminar la seleccion y el ajuste por validacion cruzada.
    print("\n--- 3. Evaluacion final en el test reservado (una vez) ---")
    pred_test_antes = mejor_pipeline.predict(X_test)
    metricas_test = calcular_metricas_test(y_test, pred_test_antes, train, test)
    metricas_test.to_csv(out / "metricas_test.csv", index=False)
    predicciones = guardar_predicciones(test, y_test, pred_test_antes)
    predicciones.to_csv(out / "predicciones_test.csv", index=False)
    print(metricas_test.round(4).to_string(index=False))

    # Exportar el pipeline COMPLETO (preprocesamiento + modelo) con el nombre exigido.
    ruta_modelo = out / NOMBRE_MODELO
    joblib.dump(mejor_pipeline, ruta_modelo)

    # Comprobacion obligatoria de equivalencia antes/despues de serializar.
    pipeline_cargado = joblib.load(ruta_modelo)
    pred_test_despues = pipeline_cargado.predict(X_test)
    equivalente = bool(np.allclose(pred_test_antes, pred_test_despues, rtol=1e-12, atol=1e-12))
    diferencia_maxima = float(np.max(np.abs(pred_test_antes - pred_test_despues)))
    if not equivalente:
        raise RuntimeError(
            "El modelo cargado no reproduce las predicciones previas a la exportacion."
        )
    print(f"\nSerializacion joblib comprobada: {equivalente} (diferencia maxima: {diferencia_maxima:.3e})")

    # Resultado interpretable: no se considera suficiente un R2 alto por si solo.
    test_modelo = metricas_test.loc[metricas_test["modelo"] == "Modelo final"].iloc[0]
    test_persistencia = metricas_test.loc[metricas_test["modelo"] == "Persistencia"].iloc[0]
    supera_persistencia_test = bool(
        test_modelo["MAE"] < test_persistencia["MAE"]
        and test_modelo["RMSE"] < test_persistencia["RMSE"]
    )

    versiones = {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    metadatos = {
        "responsable": "Carmen Bolaños",
        "target": TARGET_PRINCIPAL,
        "unidades_target": "km/h",
        "columna_baseline_persistencia": COLUMNA_PERSISTENCIA,
        "modelo_seleccionado_por_cv": mejor_nombre,
        "criterio_seleccion": "menor MAE medio CV; desempate por menor RMSE medio CV",
        "mejores_hiperparametros": grid.best_params_,
        "mejor_mae_cv_gridsearch_kmh": float(-grid.best_score_),
        "variables_numericas": numericas,
        "variables_categoricas": categoricas,
        "origen_seleccion_variables": str(ruta_variables),
        "nota_seleccion_variables": config_variables.get("nota"),
        "filas_train": int(len(train)),
        "filas_test": int(len(test)),
        "train_inicio": str(train["timestamp"].min()),
        "train_fin": str(train["timestamp"].max()),
        "test_inicio": str(test["timestamp"].min()),
        "test_fin": str(test["timestamp"].max()),
        "time_series_split": {"n_splits": len(splits_cv), "gap_filas": int(gap_filas), "test_size": int(test_size)},
        "mejora_simultanea_mae_rmse_vs_persistencia_cv": supera_persistencia_cv,
        "metricas_test": metricas_test.to_dict(orient="records"),
        "mejora_simultanea_mae_rmse_vs_persistencia_test": supera_persistencia_test,
        "predicciones_iguales_tras_cargar_joblib": equivalente,
        "diferencia_maxima_predicciones_kmh": diferencia_maxima,
        "versiones": versiones,
        "ruta_modelo": str(ruta_modelo),
    }
    with (out / "metadatos_modelo.json").open("w", encoding="utf-8") as f:
        json.dump(metadatos, f, ensure_ascii=False, indent=2, default=str)

    print("\n--- 4. Archivos generados ---")
    for nombre in [
        NOMBRE_MODELO,
        "resultados_cv_folds.csv",
        "resultados_cv_resumen.csv",
        "predicciones_test.csv",
        "metricas_test.csv",
        "gridsearch_cv.csv",
        "metadatos_modelo.json",
    ]:
        print(f"  - {out / nombre}")

    if not supera_persistencia_cv:
        print(
            "\nAVISO IMPORTANTE: el mejor modelo no mejora simultaneamente MAE y RMSE "
            "de persistencia en validacion cruzada. No debe presentarse como superior "
            "solo por tener un R2 elevado."
        )
    if not supera_persistencia_test:
        print(
            "AVISO IMPORTANTE: el modelo final no mejora simultaneamente MAE y RMSE "
            "de persistencia en test. Hay que comunicarlo como resultado, no ocultarlo."
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
