from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

PASOS = {
    "etl": {
        "script": "dataset.py",
        "comando": [],
        "entradas": ["aruba_readings_20260924.json"],
    },
    "parte1": {
        "script": "modelado_Parte1.py",
        "comando": ["--input", "datos_salida/aruba_mix_renovable.csv", "--output-dir", "datos_modelado"],
        "entradas": ["datos_salida/aruba_mix_renovable.csv"],
    },
    "parte2": {
        "script": "modelado_Parte2.py",
        "comando": [
            "--etl", "datos_salida/aruba_mix_renovable.csv",
            "--datos-modelado", "datos_modelado",
            "--output-dir", "datos_analisis",
        ],
        "entradas": [
            "datos_salida/aruba_mix_renovable.csv",
            "datos_modelado/aruba_dataset_modelado.csv",
            "datos_modelado/aruba_train_modelado.csv",
            "datos_modelado/aruba_test_modelado.csv",
            "datos_modelado/aruba_purgado_80_20.csv",
            "datos_modelado/resumen_modelado.json",
            "datos_modelado/baselines_test.csv",
        ],
    },
    "parte3": {
        "script": "modelado_Parte3.py",
        "comando": [
            "--datos-modelado", "datos_modelado",
            "--variables-modelo", "datos_analisis/variables_modelo.json",
            "--output-dir", "resultados_parte3",
        ],
        "entradas": [
            "datos_modelado/aruba_train_modelado.csv",
            "datos_modelado/aruba_test_modelado.csv",
            "datos_analisis/variables_modelo.json",
        ],
    },
    # Parte 4: umbrales de alerta calculados solo con train (config_umbrales.json).
    "umbrales": {
        "script": "calcular_umbrales.py",
        "comando": [
            "--train", "datos_modelado/aruba_train_modelado.csv",
            "--salida", "config_umbrales.json",
        ],
        "entradas": ["datos_modelado/aruba_train_modelado.csv"],
    },
}

ORDEN = ["etl", "parte1", "parte2", "parte3", "umbrales"]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ejecuta por orden el ETL, las partes 1 a 3 y el calculo de umbrales (Parte 4)."
    )
    parser.add_argument(
        "--desde",
        choices=ORDEN,
        default="etl",
        help="Primera etapa que se ejecuta. Permite continuar desde un CSV ya generado.",
    )
    args = parser.parse_args()

    inicio = ORDEN.index(args.desde)
    pasos = ORDEN[inicio:]

    print("PIPELINE METEOGUESS", flush=True)
    print(f"Etapa inicial: {args.desde}", flush=True)

    for nombre in pasos:
        paso = PASOS[nombre]
        faltan = [archivo for archivo in paso["entradas"] if not (ROOT / archivo).is_file()]
        if faltan:
            print(f"\nNo se puede iniciar la etapa {nombre}. Faltan estos archivos:", flush=True)
            for archivo in faltan:
                print(f"  - {archivo}", flush=True)
            print("Añade los ficheros de entrada o ejecuta desde una etapa anterior.", flush=True)
            return 2

        script = ROOT / paso["script"]
        comando = [sys.executable, str(script), *paso["comando"]]
        print(f"\n--- {nombre.upper()} ---", flush=True)
        resultado = subprocess.run(comando, cwd=ROOT, check=False)
        if resultado.returncode != 0:
            print(
                f"\nLa etapa {nombre} terminó con código {resultado.returncode}. "
                "Se detiene el pipeline para no continuar con resultados incompletos.",
                flush=True,
            )
            return resultado.returncode

    print("\nPipeline finalizado correctamente.", flush=True)
    print("Resultados de Carmen: resultados_parte3/", flush=True)
    print("Umbrales de alerta: config_umbrales.json (prueba con: python predict.py --demo)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
