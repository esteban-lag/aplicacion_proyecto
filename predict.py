"""
Parte 4 - Prediccion y alertas
Proyecto Aruba (Meteoguess)
Autora: Jimena Suarez-Valdes

Carga modelo_aruba_energia.pkl, predice el viento a t+15 min y lo clasifica con los
umbrales de config/config_umbrales.json (estable / advertencia / alerta).

Uso (desde la raiz del repositorio):
    python src/predict.py --entrada mis_lecturas.csv --salida predicciones_alertas.csv
    python src/predict.py --demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from modelado_Parte1 import TARGET_PRINCIPAL

MODELO_POR_DEFECTO = "resultados_parte3/modelo_aruba_energia.pkl"
UMBRALES_POR_DEFECTO = "config/config_umbrales.json"
VARIABLES_POR_DEFECTO = "datos_analisis/variables_modelo.json"

ESTADO_ESTABLE = "estable"
ESTADO_ADVERTENCIA = "advertencia"
ESTADO_ALERTA = "alerta"


def cargar_modelo(ruta: str | Path = MODELO_POR_DEFECTO):
    ruta = Path(ruta)
    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encuentra el modelo {ruta}. Ejecuta antes la Parte 3 "
            "(modelado_Parte3.py) para generar modelo_aruba_energia.pkl."
        )
    return joblib.load(ruta)


def cargar_umbrales(ruta: str | Path = UMBRALES_POR_DEFECTO) -> dict[str, Any]:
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
    """Columnas de entrada de variables_modelo.json (lista vacia si no existe)."""
    ruta = Path(ruta)
    if not ruta.exists():
        return []
    config = json.loads(ruta.read_text(encoding="utf-8"))
    numericas = list(config.get("numericas", []))
    categoricas = list(config.get("categoricas", []))
    return numericas + categoricas


def clasificar_estado(valor: float, config_umbrales: dict[str, Any]) -> str:
    """A menor viento previsto, mayor riesgo."""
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
    """Predice el viento a t+15 y su estado. Acepta un DataFrame o un dict con una fila."""
    if isinstance(entrada, dict):
        datos = pd.DataFrame([entrada])
    else:
        datos = entrada.copy()

    if datos.empty:
        raise ValueError("La entrada no tiene ninguna fila que predecir.")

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
    # columnas identificativas para que la salida se entienda
    for columna in ("timestamp", "station_id", "station_name"):
        if columna in datos.columns:
            resultado[columna] = datos[columna].to_numpy()

    resultado["valor_predicho_kmh"] = [round(float(v), 3) for v in predicciones]
    resultado["estado"] = [
        clasificar_estado(float(v), config_umbrales) for v in predicciones
    ]
    return resultado.reset_index(drop=True)


def _filas_de_demostracion() -> pd.DataFrame | None:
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
