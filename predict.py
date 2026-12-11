"""
Parte 4 - Inferencia y sistema de alertas (Jimena Suarez-Valdes)
Proyecto Aruba - Gemelo Digital

Implementa la prediccion y la clasificacion en estados operativos
(RF-17 y RF-18, apartados 7.16 y 7.18 de la memoria):

  1. Carga el pipeline entrenado modelo_aruba_energia.pkl (Parte 3, Carmen).
  2. Recibe las variables de entrada de una o varias filas.
  3. Predice la velocidad del viento a t+15 min (wind_speed_kmh_target_15).
  4. Compara la prediccion con los umbrales de config_umbrales.json.
  5. Devuelve, por cada fila, el valor previsto y el estado:
        estable / advertencia / alerta.

El modelo .pkl es un Pipeline completo (imputacion + escalado + one-hot + modelo),
asi que aqui solo hay que pasarle un DataFrame con las columnas que selecciono la
Parte 2 en variables_modelo.json; el propio pipeline hace el preprocesado.

Las funciones cargar_modelo, cargar_umbrales, predecir y clasificar_estado estan
pensadas para reutilizarse tal cual desde la interfaz Streamlit de la siguiente
entrega.

Ejecucion desde la raiz del repositorio:

    # Prediccion sobre un CSV con las columnas de entrada del modelo:
    python predict.py --entrada mis_lecturas.csv --salida predicciones_alertas.csv

    # Demostracion rapida con unas filas del test (si existe):
    python predict.py --demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from modelado_Parte1 import TARGET_PRINCIPAL

# Rutas por defecto (coinciden con las salidas del resto del equipo).
MODELO_POR_DEFECTO = "resultados_parte3/modelo_aruba_energia.pkl"
UMBRALES_POR_DEFECTO = "config_umbrales.json"
VARIABLES_POR_DEFECTO = "datos_analisis/variables_modelo.json"

ESTADO_ESTABLE = "estable"
ESTADO_ADVERTENCIA = "advertencia"
ESTADO_ALERTA = "alerta"


def cargar_modelo(ruta: str | Path = MODELO_POR_DEFECTO):
    """Carga el pipeline completo serializado con joblib en la Parte 3."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encuentra el modelo {ruta}. Ejecuta antes la Parte 3 "
            "(modelado_Parte3.py) para generar modelo_aruba_energia.pkl."
        )
    return joblib.load(ruta)


def cargar_umbrales(ruta: str | Path = UMBRALES_POR_DEFECTO) -> dict[str, Any]:
    """Lee la configuracion de umbrales (fichero externo al modelo)."""
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encuentra {ruta}. Genera los umbrales con 'python calcular_umbrales.py'."
        )
    config = json.loads(ruta.read_text(encoding="utf-8"))

    umbrales = config.get("umbrales", {})
    for clave in ("umbral_advertencia", "umbral_alerta"):
        if clave not in umbrales:
            raise ValueError(f"Falta '{clave}' en {ruta}.")
    if umbrales["umbral_alerta"] > umbrales["umbral_advertencia"]:
        raise ValueError(
            "El umbral de alerta debe ser menor o igual que el de advertencia "
            "(a menos viento, mayor riesgo)."
        )
    return config


def cargar_columnas_entrada(ruta: str | Path = VARIABLES_POR_DEFECTO) -> list[str]:
    """
    Lee de variables_modelo.json (Parte 2) las columnas que espera el modelo.
    Es opcional: si no esta el fichero, se devuelve una lista vacia y se confia
    en que la entrada ya traiga las columnas correctas.
    """
    ruta = Path(ruta)
    if not ruta.exists():
        return []
    config = json.loads(ruta.read_text(encoding="utf-8"))
    numericas = list(config.get("numericas", []))
    categoricas = list(config.get("categoricas", []))
    return numericas + categoricas


def clasificar_estado(valor: float, config_umbrales: dict[str, Any]) -> str:
    """
    Traduce un valor de viento previsto (km/h) en un estado operativo.

    Logica 'menor_es_peor': cuanto menor es el viento previsto, menor es la
    generacion y mayor el riesgo, igual que la alerta "por debajo de 500 kW"
    del enunciado. Por eso siempre se compara con "menor que".
    """
    umbrales = config_umbrales["umbrales"]
    if valor < umbrales["umbral_alerta"]:
        return ESTADO_ALERTA
    if valor < umbrales["umbral_advertencia"]:
        return ESTADO_ADVERTENCIA
    return ESTADO_ESTABLE


def predecir(
    entrada: pd.DataFrame | dict[str, Any],
    modelo,
    config_umbrales: dict[str, Any],
    columnas_entrada: list[str] | None = None,
) -> pd.DataFrame:
    """
    Predice el viento a t+15 y clasifica el estado de una o varias filas.

    - entrada: un DataFrame con una fila por instante/estacion, o un dict con una
      sola fila. Debe contener las columnas de variables_modelo.json.
    - modelo: pipeline cargado con cargar_modelo().
    - config_umbrales: dict devuelto por cargar_umbrales().
    - columnas_entrada: lista opcional de columnas a pasar al modelo; si se indica,
      se comprueba que esten todas.

    Devuelve un DataFrame con 'valor_predicho_kmh' y 'estado'.
    """
    if isinstance(entrada, dict):
        datos = pd.DataFrame([entrada])
    else:
        datos = entrada.copy()

    if datos.empty:
        raise ValueError("La entrada no tiene ninguna fila que predecir.")

    # Nunca se debe usar el propio target como entrada (fuga de informacion).
    if TARGET_PRINCIPAL in datos.columns and (not columnas_entrada or TARGET_PRINCIPAL not in columnas_entrada):
        datos = datos.drop(columns=[TARGET_PRINCIPAL])

    if columnas_entrada:
        faltan = [c for c in columnas_entrada if c not in datos.columns]
        if faltan:
            raise ValueError(
                f"Faltan columnas de entrada que el modelo necesita: {faltan}"
            )
        X = datos[columnas_entrada]
    else:
        X = datos

    predicciones = modelo.predict(X)

    resultado = pd.DataFrame(index=datos.index)
    # Se arrastran columnas identificativas si vienen en la entrada, para que la
    # tabla de salida sea legible (util para la interfaz y los avisos).
    for columna in ("timestamp", "station_id", "station_name"):
        if columna in datos.columns:
            resultado[columna] = datos[columna].to_numpy()

    resultado["valor_predicho_kmh"] = [round(float(v), 3) for v in predicciones]
    resultado["estado"] = [
        clasificar_estado(float(v), config_umbrales) for v in predicciones
    ]
    return resultado.reset_index(drop=True)


def _filas_de_demostracion() -> pd.DataFrame | None:
    """Toma unas filas del test de la Parte 1, si existe, para la demo."""
    ruta_test = Path("datos_modelado/aruba_test_modelado.csv")
    if not ruta_test.exists():
        return None
    test = pd.read_csv(ruta_test, dtype={"station_id": "string"}, low_memory=False)
    return test.head(10)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prediccion de viento a t+15 y clasificacion de alertas (Parte 4)."
    )
    parser.add_argument(
        "--entrada",
        help="CSV con las columnas de entrada del modelo (una fila por instante/estacion).",
    )
    parser.add_argument("--modelo", default=MODELO_POR_DEFECTO, help="Ruta del .pkl del modelo.")
    parser.add_argument("--umbrales", default=UMBRALES_POR_DEFECTO, help="Ruta de config_umbrales.json.")
    parser.add_argument("--variables", default=VARIABLES_POR_DEFECTO, help="Ruta de variables_modelo.json.")
    parser.add_argument("--salida", help="CSV donde guardar las predicciones y los estados.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Usa unas filas del test como ejemplo si no se indica --entrada.",
    )
    args = parser.parse_args()

    modelo = cargar_modelo(args.modelo)
    config_umbrales = cargar_umbrales(args.umbrales)
    columnas_entrada = cargar_columnas_entrada(args.variables)

    if config_umbrales.get("pendiente_confirmar_con_profesor"):
        print(
            "AVISO: los umbrales son PROVISIONALES "
            "(pendiente_confirmar_con_profesor = true). Recalcula con "
            "calcular_umbrales.py y confirma con el profesor antes de la entrega.\n"
        )

    if args.entrada:
        datos = pd.read_csv(args.entrada, dtype={"station_id": "string"}, low_memory=False)
    elif args.demo:
        datos = _filas_de_demostracion()
        if datos is None:
            print(
                "No hay datos de demostracion: ejecuta primero el pipeline "
                "(ejecutar_pipeline.py) o indica --entrada con tu propio CSV."
            )
            return 1
        print(f"Demostracion con {len(datos)} filas del test.\n")
    else:
        parser.error("Indica --entrada <csv> o usa --demo.")

    resultado = predecir(datos, modelo, config_umbrales, columnas_entrada)

    print(resultado.to_string(index=False))
    resumen = resultado["estado"].value_counts().to_dict()
    print(f"\nResumen de estados: {resumen}")

    if args.salida:
        resultado.to_csv(args.salida, index=False, encoding="utf-8")
        print(f"\nPredicciones guardadas en: {args.salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
