"""
Script 00b: Consolidate raw AEMET daily minimum and maximum temperature files
for the five Spanish climatic hubs (Bizkaia, Sevilla, Madrid, Zaragoza, Barcelona)
into datos/temperaturas_medidas.csv.
"""

import os
import sys
from pathlib import Path
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.leer_csv_con_fechas import leer_csv_con_fechas

# ------------------------------------------- #
CARPETA_LECTURA = os.path.join(str(RAIZ_PROYECTO), 'datos', 'crudos')
CARPETA_GUARDADO = os.path.join(str(RAIZ_PROYECTO), 'datos')
ESTACIONES = ('Bizkaia', 'Sevilla', 'Madrid', 'Zaragoza', 'Barcelona')
# ------------------------------------------- #


def main():
    os.makedirs(CARPETA_GUARDADO, exist_ok=True)
    df_final = pd.DataFrame()
    for est in ESTACIONES:
        ruta_est = os.path.join(CARPETA_LECTURA, f'temperaturas_medidas_{est}.csv')
        df_temps_api = leer_csv_con_fechas(ruta_est)

        columna_max = f'maxima_en_{est}'
        columna_min = f'minima_en_{est}'

        df_final[columna_max] = df_temps_api['tmax']
        df_final[columna_min] = df_temps_api['tmin']

    df_final.to_csv(os.path.join(CARPETA_GUARDADO, 'temperaturas_medidas.csv'))


if __name__ == '__main__':
    main()