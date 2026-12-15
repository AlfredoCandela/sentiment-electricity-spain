"""
Script 00a: Format raw hourly ESIOS/REData CSV files (wind, solar PV, spot price)
into daily 24-hour matrices indexed by local Europe/Madrid date ('Fecha'),
handling DST 25-hour days and linearly interpolating the April 28-29, 2025 blackout.
"""

import os
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent

# -------------------------------------------------------------- #
CARPETA_LEER = os.path.join(str(RAIZ_PROYECTO), 'datos', 'crudos')
CARPETA_GUARDAR = os.path.join(str(RAIZ_PROYECTO), 'datos')
ARCHIVOS_TRATAR = (
    'GeneracionMedidaEolica',
    'GeneracionTRealSolarFotovoltaica',
    'PrecioMercadoSPOTDiario',
)
DIA_APAGON_PARCIAL = date(2025, 4, 28)
HORAS_APAGON_PARCIAL = range(12, 24)
DIA_APAGON_TOTAL = date(2025, 4, 29)
# -------------------------------------------------------------- #


def formatear(df):
    df['datetime_utc'] = pd.to_datetime(df['datetime'], utc=True)
    df['datetime_local'] = df['datetime_utc'].dt.tz_convert('Europe/Madrid')
    df['fecha'] = df['datetime_local'].dt.date
    df['hora'] = df['datetime_local'].dt.hour
    serie_agrupada = df.groupby(['fecha', 'hora'])['value'].mean()

    df_matriz = serie_agrupada.unstack(level='hora')
    df_matriz.columns = [f'hora_{int(col)}' for col in df_matriz.columns]
    df_matriz.index.name = 'Fecha'
    return df_matriz


def interpolar_apagon(df_apagon):
    for hora in HORAS_APAGON_PARCIAL:
        df_apagon.loc[DIA_APAGON_PARCIAL, f'hora_{hora}'] = np.nan

    for hora in range(24):
        df_apagon.loc[DIA_APAGON_TOTAL, f'hora_{hora}'] = np.nan

    return df_apagon.interpolate(method='linear', axis=0)


def main():
    os.makedirs(CARPETA_GUARDAR, exist_ok=True)
    for archivo in ARCHIVOS_TRATAR:
        full_path_leer = os.path.join(CARPETA_LEER, f'{archivo}.csv')
        full_path_escribir = os.path.join(CARPETA_GUARDAR, f'{archivo}.csv')

        df = pd.read_csv(full_path_leer, sep=';', low_memory=False)
        df_formateado = formatear(df)
        df_formateado_interpolado = df_formateado.interpolate(method='linear', axis=0)
        df_tratado = interpolar_apagon(df_formateado_interpolado)

        df_tratado.to_csv(full_path_escribir, na_rep='')


if __name__ == '__main__':
    main()