"""
Script 00c: Calibrate station-specific Cooling and Heating Degree-Day comfort
thresholds (THC, THH at 0.1 C resolution) on pre-evaluation data (2019-2020)
via least-squares grid search, saving datos/umbrales_coeficientes.json.
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.leer_csv_con_fechas import leer_csv_con_fechas

# --------------------------------------------------- #
INICIO_ENTRENAR = datetime(2019, 1, 1, 0, 0, 0)
FIN_ENTRENAR = datetime(2020, 12, 31, 23, 0, 0)
CARPETA_DATOS = os.path.join(str(RAIZ_PROYECTO), 'datos')
ESTACIONES = ('Bizkaia', 'Sevilla', 'Madrid', 'Zaragoza', 'Barcelona')
# --------------------------------------------------- #


def main():
    UMBRAL_MINIMO = 5
    UMBRAL_MAXIMO = 25
    RESOLUCION_UMBRAL = 0.1

    rango_fechas = pd.date_range(start=INICIO_ENTRENAR, end=FIN_ENTRENAR, freq='d')

    df_temps = leer_csv_con_fechas(os.path.join(CARPETA_DATOS, 'temperaturas_medidas.csv'))
    df_demandas = leer_csv_con_fechas(os.path.join(CARPETA_DATOS, 'demandas.csv'))

    df_temps = df_temps.loc[rango_fechas]
    df_demandas = df_demandas.loc[rango_fechas]

    df_medias = calcular_medias_temperaturas(df_temps)

    parametros = {}
    for estacion in ESTACIONES:
        print(f'Calculando umbrales y coeficientes térmicos para estación: {estacion}')
        parametros[f'estacion_{estacion}'] = {}
        serie_medias = df_medias[f'estacion_{estacion}']
        mejor_error = np.inf
        mejores_umbrales = {'THC': None, 'THH': None}
        for THC in np.arange(UMBRAL_MINIMO, UMBRAL_MAXIMO, RESOLUCION_UMBRAL):
            for THH in np.arange(THC + RESOLUCION_UMBRAL, UMBRAL_MAXIMO, RESOLUCION_UMBRAL):
                umbrales = {'THC': THC, 'THH': THH}
                coefs, mse = calcular_coefs_rectas(umbrales, serie_medias, df_demandas)
                if mse < mejor_error:
                    mejor_error = mse
                    mejores_umbrales = umbrales
                    mejores_coefs = coefs
        parametros[f'estacion_{estacion}']['umbrales'] = mejores_umbrales
        parametros[f'estacion_{estacion}']['coeficientes'] = mejores_coefs

    os.makedirs(CARPETA_DATOS, exist_ok=True)
    ruta_completa = os.path.join(CARPETA_DATOS, 'umbrales_coeficientes.json')

    with open(ruta_completa, 'w', encoding='utf-8') as f:
        json.dump(parametros, f, indent=4, ensure_ascii=False)

    print(f'Umbrales y coeficientes guardados exitosamente en: {ruta_completa}')

    return parametros


def calcular_medias_temperaturas(df_temperaturas):
    df_medias = pd.DataFrame(index=df_temperaturas.index)
    for est in ESTACIONES:
        maximas = df_temperaturas[f'maxima_en_{est}']
        minimas = df_temperaturas[f'minima_en_{est}']
        df_medias[f'estacion_{est}'] = (maximas + minimas) / 2

    return df_medias


def calcular_coefs_rectas(umbrales, serie_medias, demandas):
    common_index = serie_medias.index.intersection(demandas.index)
    temps = serie_medias.loc[common_index].values
    loads = demandas.loc[common_index].values

    thc = umbrales['THC']
    thh = umbrales['THH']

    X_bias = np.ones_like(temps)
    X_cold_slope = np.maximum(0, thc - temps)
    X_hot_slope = np.maximum(0, temps - thh)

    A = np.column_stack([X_bias, X_cold_slope, X_hot_slope])

    loads_1d = loads.flatten()
    A = np.repeat(A, 24, axis=0)
    sol, residuals, rank, s = np.linalg.lstsq(A, loads_1d, rcond=None)
    if residuals.shape == (0,):
        coefs = {
            'constante': np.nan,
            'pendiente_frio': np.nan,
            'pendiente_calor': np.nan,
        }
        mse = np.nan
    else:
        mse = residuals[0]
        coefs = {
            'constante': sol[0],
            'pendiente_frio': sol[1],
            'pendiente_calor': sol[2],
        }
    return coefs, mse


if __name__ == '__main__':
    main()