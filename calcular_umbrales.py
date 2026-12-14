"""
Parte 4 - Umbrales de alerta
Proyecto Aruba (Meteoguess)
Autora: Jimena Suarez-Valdes

Calcula con train los umbrales de los estados estable / advertencia / alerta y los
guarda en config/config_umbrales.json.

El enunciado los define sobre potencia (percentil 15, 15 % y 40 % de la capacidad y
alerta bajo 500 kW). Como el target es el viento, de forma provisional:
  - alerta: por debajo del percentil 15 del target
  - advertencia: por debajo de la mediana
El 15 % y el 40 % del viento maximo se guardan solo como referencia: con los datos
reales el 15 % (8,49 km/h) queda por debajo del minimo de train (13,6 km/h).
Pendiente de confirmar con el profesor.

Uso (desde la raiz del repositorio):
    python src/calcular_umbrales.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from modelado_Parte1 import TARGET_PRINCIPAL

# percentil del enunciado
PERCENTIL = 15


def calcular_referencias(train: pd.DataFrame) -> dict:
    objetivo = pd.to_numeric(train[TARGET_PRINCIPAL], errors="coerce").dropna()
    if objetivo.empty:
        raise ValueError(
            f"La columna {TARGET_PRINCIPAL} del train no tiene valores validos."
        )

    maximo = float(objetivo.max())
    return {
        "percentil_15_train": round(float(objetivo.quantile(PERCENTIL / 100)), 3),
        "mediana_train": round(float(objetivo.median()), 3),
        "minimo_train": round(float(objetivo.min()), 3),
        "viento_maximo_train": round(maximo, 3),
        "pct_15_de_capacidad": round(0.15 * maximo, 3),
        "pct_40_de_capacidad": round(0.40 * maximo, 3),
        "media_train": round(float(objetivo.mean()), 3),
        "filas_usadas": int(objetivo.size),
    }


def construir_config(referencias: dict) -> dict:
    """Alerta: percentil 15 de train. Advertencia: mediana de train."""
    umbral_alerta = referencias["percentil_15_train"]
    umbral_advertencia = referencias["mediana_train"]

    return {
        "variable_objetivo": TARGET_PRINCIPAL,
        "unidades": "km/h",
        "logica": "menor_es_peor",  # viento bajo -> poca generacion -> riesgo
        "umbrales": {
            "umbral_advertencia": umbral_advertencia,
            "umbral_alerta": umbral_alerta,
        },
        "estados": {
            "estable": f"viento previsto >= {umbral_advertencia} km/h",
            "advertencia": f"{umbral_alerta} km/h <= viento previsto < {umbral_advertencia} km/h",
            "alerta": f"viento previsto < {umbral_alerta} km/h",
        },
        "referencias_calculadas_solo_con_train": referencias,
        "pendiente_confirmar_con_profesor": True,
        "nota": (
            "Umbrales PROVISIONALES. El enunciado los define en potencia (percentil 15, "
            "15 % y 40 % de la capacidad, alerta < 500 kW). Como el target es viento "
            "(km/h), aqui se usa el percentil 15 del train como umbral de alerta y la "
            "mediana del train como umbral de advertencia. El 15 % y el 40 % del viento "
            "maximo se guardan solo como referencia: el 15 % queda por debajo del viento "
            "minimo del train, asi que la alerta no saltaria nunca. Confirmar con el "
            "profesor y, si procede, editar a mano 'umbral_advertencia' y 'umbral_alerta'."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Calcula los umbrales de alerta solo con train (Parte 4)."
    )
    parser.add_argument(
        "--train",
        default="datos_modelado/aruba_train_modelado.csv",
        help="CSV de train generado por modelado_Parte1.py",
    )
    parser.add_argument(
        "--salida",
        default="config/config_umbrales.json",
        help="Fichero de configuracion de umbrales que se genera",
    )
    args = parser.parse_args()

    ruta_train = Path(args.train)
    if not ruta_train.exists():
        raise FileNotFoundError(
            f"No se encuentra {ruta_train}. Ejecuta antes la Parte 1 (modelado_Parte1.py)."
        )

    train = pd.read_csv(ruta_train, low_memory=False)
    if TARGET_PRINCIPAL not in train.columns:
        raise ValueError(f"El train no contiene la columna {TARGET_PRINCIPAL}.")

    referencias = calcular_referencias(train)
    config = construir_config(referencias)

    Path(args.salida).write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Referencias calculadas solo con train:")
    for clave, valor in referencias.items():
        print(f"  {clave}: {valor}")
    print(f"\nUmbral de advertencia (provisional): {config['umbrales']['umbral_advertencia']} km/h")
    print(f"Umbral de alerta (provisional):      {config['umbrales']['umbral_alerta']} km/h")
    print(f"\nConfiguracion escrita en: {args.salida}")
    print("RECUERDA confirmar los umbrales con el profesor antes de la entrega.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
