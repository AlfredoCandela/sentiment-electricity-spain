"""
Utility to load daily time-series CSV files indexed by the 'Fecha' column.
"""

import pandas as pd

def leer_csv_con_fechas(ruta):
    return pd.read_csv(ruta, index_col='Fecha', parse_dates=True)