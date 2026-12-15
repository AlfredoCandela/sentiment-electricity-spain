"""
Script 07: Hourly Double Machine Learning (DML) nuisance training with annual block
cross-fitting and a symmetric +/-45-day embargo (2021-2025).

INPUTS:
    - series_sentimiento/media_sentimientos_{elegibles,global}.csv
    - datos/{demandas,temperaturas_medidas,GeneracionMedidaEolica,GeneracionTRealSolarFotovoltaica,tipo_dia}.csv
    - datos/umbrales_coeficientes.json

OUTPUTS (in double_ml/modelos/<variante>/):
    - xgb_lineal_<hour>.joblib (hours 0..23, 5 lookback windows)
    - xgb_lineal_asimetrico_<hour>.joblib (hours 0..23, positive vs. negative 30d sentiment)
    - coefs_ml_l_rodantes.csv and metadata_entrenamiento.json
"""

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from time import time
import joblib
import numpy as np
import pandas as pd
from doubleml import DoubleMLData, DoubleMLPLR
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.config import (
    ANIOS_EVALUACION,
    ANIOS_VENTANA_TRAIN,
    ARCHIVO_DEMANDAS,
    ARCHIVO_EOLICA,
    ARCHIVO_SENTIMIENTO_PRINCIPAL,
    ARCHIVO_SENTIMIENTO_ROBUSTEZ,
    ARCHIVO_SOLAR,
    ARCHIVO_SPOT,
    ARCHIVO_TEMPERATURAS,
    ARCHIVO_UMBRALES,
    CARPETA_MODELOS_DML,
    ESTACIONES,
    FIN_ENTRENAR,
    INICIO_ENTRENAR,
    LAGS_TERMICOS,
    VENTANA_SPOT,
    XGB_PARAMS,
)
from src.io_datos import limpiar_para_json

from src.leer_csv_con_fechas import leer_csv_con_fechas

# -------------------- CONFIGURACIÓN DE EJECUCIÓN -------------------- #
VARIANTE_SENTIMIENTO = 'ambas'            # Opciones: 'principal', 'robustez', 'ambas'
HORAS_ENTRENAR = list(range(24))          # Ej. [12] para prueba rápida, o list(range(24))
ENTRENAR_VENTANAS = True                  # True para entrenar xgb_lineal (5 ventanas)
ENTRENAR_ASIMETRICO = True                # True para entrenar xgb_lineal_asimetrico
COL_SENT_ASIMETRICO = 'media_sentimiento_mensual'
LAGS_DEMANDA = 7

# Especificación econométrica definitiva:
ESQUEMA_VALIDACION = 'bloques_embargo'    # Opciones: 'bloques_embargo', 'rodante'
EMBARGO_DIAS = 45                         # Embargo temporal simétrico (±45 días) en 'bloques_embargo'
USAR_TIPO_DIA_54 = True                   # True usa datos/tipo_dia.csv (54 vars); False usa 6 días de la semana
ARCHIVO_TIPO_DIA = str(RAIZ_PROYECTO / 'datos' / 'tipo_dia.csv')
INCLUIR_FOURIER = True                    # True añade 2*ORDEN_FOURIER armónicos suaves de estacionalidad anual
ORDEN_FOURIER = 3                         # k = 1, 2, 3 (anual, semestral, cuatrimestral -> 6 features)
INCLUIR_RENOVABLES = True                 # True incluye eolica_h y solar_h
INCLUIR_SPOT = False                      # False elimina spot_lag1_h y spot_ma7_diario
MODELO_ML_M = 'ridge_estacionario'        # Opciones: 'ridge_estacionario', 'constante', 'ridge_bloques', 'xgb_regularizado', 'xgb_original'
FECHAS_ATIPICAS_DEMANDA = ('2025-04-28',) # Apagón ibérico: excluido de evaluación y saneado causalmente para lags
# -------------------------------------------------------------------- #

XGB_PARAMS_REGULARIZADO = {
    'n_estimators': 100,
    'learning_rate': 0.03,
    'max_depth': 2,
    'subsample': 0.7,
    'colsample_bytree': 0.7,
    'min_child_weight': 20,
    'gamma': 0.0,
    'reg_alpha': 1.0,
    'reg_lambda': 20.0,
    'random_state': 42,
    'n_jobs': -1,
}

COLS_VENTANAS = [
    'media_sentimiento_diario',
    'media_sentimiento_semanal',
    'media_sentimiento_15d',
    'media_sentimiento_mensual',
    'media_sentimiento_45d',
]

MAPA_ARCHIVOS_SENTIMIENTO = {
    'principal': ARCHIVO_SENTIMIENTO_PRINCIPAL,
    'robustez': ARCHIVO_SENTIMIENTO_ROBUSTEZ,
}

MODELOS_ML_M_INDEPENDIENTES_HORA = {'constante', 'ridge_estacionario'}
PATRON_COLS_ESTACIONARIAS = r'^(?!lag_|media_anual$|eolica_h$|solar_h$|spot_)'


def construir_ml_m(tipo_modelo: str = MODELO_ML_M):
    """Devuelve el aprendiz auxiliar ml_m (E[D | X]) según la configuración elegida."""
    if tipo_modelo == 'constante':
        return DummyRegressor(strategy='mean')
    if tipo_modelo == 'ridge_estacionario':
        return make_pipeline(
            ColumnTransformer(
                transformers=[
                    ('estac', StandardScaler(), make_column_selector(pattern=PATRON_COLS_ESTACIONARIAS))
                ],
                remainder='drop',
            ),
            RidgeCV(
                alphas=np.logspace(0, 6, 25),
                cv=KFold(n_splits=4, shuffle=False),
            ),
        )
    if tipo_modelo == 'ridge_bloques':
        return make_pipeline(
            StandardScaler(),
            RidgeCV(
                alphas=np.logspace(0, 6, 25),
                cv=KFold(n_splits=4, shuffle=False),
            ),
        )
    if tipo_modelo == 'xgb_regularizado':
        return make_pipeline(XGBRegressor(**XGB_PARAMS_REGULARIZADO))
    if tipo_modelo == 'xgb_original':
        return make_pipeline(XGBRegressor(**XGB_PARAMS))
    raise ValueError(
        f'MODELO_ML_M inválido: "{tipo_modelo}". '
        "Usa uno de: ['ridge_estacionario', 'constante', 'ridge_bloques', 'xgb_regularizado', 'xgb_original']"
    )


def sanear_demandas_para_lags(
    df_demandas: pd.DataFrame,
    fechas_atipicas: tuple[str, ...],
) -> pd.DataFrame:
    """
    Crea una copia de df_demandas sustituyendo cada fecha atípica (ej. apagón 2025-04-28)
    por el mismo día de la semana inmediatamente anterior (d - 7 días, estrictamente pasado),
    para evitar que lag_1..lag_7 y media_anual hereden un fallo físico de red sin introducir fuga.
    """
    df_saneada = df_demandas.copy()
    for f_str in fechas_atipicas:
        ts = pd.Timestamp(f_str).normalize()
        ts_ref = ts - pd.Timedelta(days=7)
        if ts in df_saneada.index and ts_ref in df_saneada.index:
            df_saneada.loc[ts] = df_saneada.loc[ts_ref]
    return df_saneada


def generar_covariables_energia(
    hora: int,
    rango_fechas: pd.DatetimeIndex,
    df_eolica: pd.DataFrame | None = None,
    df_solar: pd.DataFrame | None = None,
    df_spot: pd.DataFrame | None = None,
    spot_ma_pasada: pd.Series | None = None,
    incluir_spot: bool = True,
    incluir_renovables: bool = True,
) -> pd.DataFrame:
    col_h = f'hora_{hora}'
    datos = {}
    if incluir_renovables:
        if df_eolica is None or df_solar is None:
            raise ValueError('Se solicitó incluir_renovables=True pero df_eolica o df_solar es None.')
        datos['eolica_h'] = df_eolica.loc[rango_fechas, col_h]
        datos['solar_h'] = df_solar.loc[rango_fechas, col_h]
    if incluir_spot:
        if df_spot is None or spot_ma_pasada is None:
            raise ValueError('Se solicitó incluir_spot=True pero df_spot o spot_ma_pasada es None.')
        datos['spot_lag1_h'] = df_spot[col_h].shift(1).loc[rango_fechas]
        datos['spot_ma7_diario'] = spot_ma_pasada.loc[rango_fechas]
    return pd.DataFrame(datos, index=rango_fechas)


def calcular_dia_semana(rango_fechas: pd.DatetimeIndex) -> pd.DataFrame:
    num_dias = len(rango_fechas)
    matriz_7_dias = np.zeros((num_dias, 7))
    matriz_7_dias[tuple(range(num_dias)), rango_fechas.weekday] = 1
    matriz_6_dias = np.delete(matriz_7_dias, 0, axis=1)
    nombres = ('martes', 'miercoles', 'jueves', 'viernes', 'sabado', 'domingo')
    return pd.DataFrame(matriz_6_dias, index=rango_fechas, columns=nombres)


def cargar_tipo_dia_54(
    rango_fechas: pd.DatetimeIndex,
    ruta_csv: str = ARCHIVO_TIPO_DIA,
) -> pd.DataFrame:
    """Carga las 54 variables de tipo de día desde datos/tipo_dia.csv y valida cobertura."""
    if not (os.path.exists(ruta_csv) and os.path.getsize(ruta_csv) > 0):
        raise FileNotFoundError(f'No se encontró el archivo de tipo de día: {ruta_csv}')

    df_td = pd.read_csv(ruta_csv, parse_dates=['Fecha'], index_col='Fecha').sort_index()
    df_td.index = df_td.index.normalize()

    if df_td.index.has_duplicates:
        raise ValueError(f'Hay fechas duplicadas en {ruta_csv}.')

    faltantes = rango_fechas.difference(df_td.index)
    if len(faltantes) > 0:
        raise ValueError(
            f'Faltan {len(faltantes)} fechas en {ruta_csv} '
            f'(primeras faltantes: {[str(f.date()) for f in faltantes[:5]]}).'
        )

    df_out = df_td.loc[rango_fechas].astype(float)
    if df_out.isna().any().any():
        cols_nan = df_out.columns[df_out.isna().any()].tolist()
        raise ValueError(f'Hay NaNs en {ruta_csv} dentro del rango de entrenamiento: {cols_nan}')
    return df_out


def generar_df_mes(rango_fechas: pd.DatetimeIndex) -> pd.DataFrame:
    meses = rango_fechas.month
    matriz_tipo_mes = np.zeros((len(rango_fechas), 11), dtype=int)
    indices_no_enero = np.where(meses > 1)[0]
    matriz_tipo_mes[indices_no_enero, meses[indices_no_enero] - 2] = 1
    nombres_mes = (
        'febrero', 'marzo', 'abril', 'mayo', 'junio',
        'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre',
    )
    return pd.DataFrame(data=matriz_tipo_mes, columns=nombres_mes, index=rango_fechas)


def generar_df_fourier(
    rango_fechas: pd.DatetimeIndex,
    orden: int = ORDEN_FOURIER,
) -> pd.DataFrame:
    """Genera pares seno/coseno anuales de orden 1..orden para suavizar estacionalidad intra-anual."""
    if orden <= 0:
        return pd.DataFrame(index=rango_fechas)
    doy = rango_fechas.dayofyear.to_numpy(dtype=float)
    datos = {}
    for k in range(1, orden + 1):
        angulo = 2.0 * np.pi * k * doy / 365.25
        datos[f'fourier_sin_{k}'] = np.sin(angulo)
        datos[f'fourier_cos_{k}'] = np.cos(angulo)
    return pd.DataFrame(datos, index=rango_fechas)


def calcular_temperaturas_medias(
    df_temperaturas: pd.DataFrame,
    estaciones: tuple[str, ...],
) -> pd.DataFrame:
    datos = {}
    for estacion in estaciones:
        serie_max = df_temperaturas[f'maxima_en_{estacion}']
        serie_min = df_temperaturas[f'minima_en_{estacion}']
        datos[estacion] = (serie_max + serie_min) / 2.0
    return pd.DataFrame(datos)


def calcular_cdd_hdd(
    umbrales: dict,
    df_temperaturas_medias: pd.DataFrame,
    rango_fechas: pd.DatetimeIndex,
    lags: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rango_ampliado = pd.date_range(
        start=rango_fechas[0] - timedelta(days=lags),
        end=FIN_ENTRENAR,
        freq='d',
    )
    df_temp_amp = df_temperaturas_medias.loc[rango_ampliado]

    dict_cdd = {}
    dict_hdd = {}
    lon = len(rango_fechas)
    for estacion in ESTACIONES:
        serie = df_temp_amp[estacion]
        thc = umbrales[f'estacion_{estacion}']['umbrales']['THC']
        thh = umbrales[f'estacion_{estacion}']['umbrales']['THH']

        cdd_completo = (thc - serie).clip(lower=0).values
        hdd_completo = (serie - thh).clip(lower=0).values
        for lag in range(lags + 1):
            idx_min = lags - lag
            idx_max = idx_min + lon
            dict_cdd[f'cdd_{estacion}_lag{lag}'] = cdd_completo[idx_min:idx_max]
            dict_hdd[f'hdd_{estacion}_lag{lag}'] = hdd_completo[idx_min:idx_max]

    return (
        pd.DataFrame(dict_cdd, index=rango_fechas),
        pd.DataFrame(dict_hdd, index=rango_fechas),
    )


def obtener_medias_anual(
    df_demandas: pd.DataFrame,
    rango_fechas: pd.DatetimeIndex,
) -> pd.DataFrame:
    df_medias_anual = pd.DataFrame(np.nan, index=rango_fechas, columns=df_demandas.columns)
    for fecha in rango_fechas:
        primer_dia = fecha - timedelta(days=371)
        ultimo_dia = fecha - timedelta(days=7)
        rango_anual = pd.date_range(start=primer_dia, end=ultimo_dia)
        df_medias_anual.loc[fecha] = df_demandas.loc[rango_anual].mean()
    return df_medias_anual.mean(axis=1, numeric_only=True).to_frame(name='media_anual')


def generar_demanda_con_lags(
    hora: int,
    rango_fechas: pd.DatetimeIndex,
    df_demandas: pd.DataFrame,
    lags: int,
) -> pd.DataFrame:
    diccionario = {}
    col_dem = f'demanda_a_la_hora_{hora}'
    for lag in range(1, lags + 1):
        serie = df_demandas.loc[rango_fechas - timedelta(days=lag), col_dem].copy()
        serie.index = serie.index + pd.Timedelta(days=lag)
        diccionario[f'lag_{lag}'] = serie
    return pd.DataFrame(diccionario)


def _extraer_coefs_pipeline_lineal(
    modelo_l,
    feature_names: list[str],
    hora: int,
    anio_eval: int,
) -> list[dict]:
    """
    Extrae coeficientes del modelo lineal ml_l tanto en escala estandarizada
    como en unidades originales (dividiendo por la desviación típica del StandardScaler).
    """
    reg = modelo_l[-1] if hasattr(modelo_l, '__getitem__') else modelo_l
    coefs_std = np.ravel(reg.coef_)

    escala = np.ones_like(coefs_std, dtype=float)
    if hasattr(modelo_l, 'steps'):
        for _, paso in modelo_l.steps:
            if isinstance(paso, StandardScaler) and hasattr(paso, 'scale_'):
                escala = np.where(paso.scale_ == 0, 1.0, paso.scale_)
                break

    coefs_orig = coefs_std / escala
    filas = []
    for feat, c_std, c_orig in zip(feature_names, coefs_std, coefs_orig):
        filas.append({
            'Hour': int(hora),
            'Anio_eval': int(anio_eval),
            'Feature': feat,
            'Coef_estandarizado': float(c_std),
            'Coef_escala_original': float(c_orig),
        })
    return filas


def _obtener_mascaras_particion(
    indice: pd.DatetimeIndex,
    anio: int,
    esquema_validacion: str,
    excluir_ts: pd.DatetimeIndex,
    embargo_dias: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (mask_train, mask_test) sin fuga temporal para el año de evaluación dado."""
    inicio_test = pd.Timestamp(year=anio, month=1, day=1)
    fin_test = pd.Timestamp(year=anio, month=12, day=31)
    mask_test = (indice >= inicio_test) & (indice <= fin_test) & (~indice.isin(excluir_ts))

    if esquema_validacion == 'bloques_embargo':
        if len(ANIOS_EVALUACION) < 2:
            raise ValueError(
                'ESQUEMA_VALIDACION="bloques_embargo" requiere al menos 2 años en ANIOS_EVALUACION.'
            )
        en_eval = indice.year.isin(ANIOS_EVALUACION) & (~indice.isin(excluir_ts))
        en_embargo = (
            (indice >= inicio_test - pd.Timedelta(days=embargo_dias))
            & (indice <= fin_test + pd.Timedelta(days=embargo_dias))
        )
        mask_train = en_eval & (~en_embargo)
        if int(mask_train.sum()) == 0:
            raise ValueError(
                f'Partición de entrenamiento vacía en bloques_embargo para {anio} (embargo={embargo_dias}d).'
            )
    elif esquema_validacion == 'rodante':
        inicio_train = pd.Timestamp(year=anio - ANIOS_VENTANA_TRAIN, month=1, day=1)
        fin_train = inicio_test - pd.Timedelta(days=1)
        en_rango_train = (indice >= inicio_train) & (indice <= fin_train)
        excluidas_en_train = en_rango_train & indice.isin(excluir_ts)
        mask_train = en_rango_train & (~excluidas_en_train)

        dias_esperados = (fin_train - inicio_train).days + 1 - int(excluidas_en_train.sum())
        if int(mask_train.sum()) < dias_esperados:
            raise ValueError(
                f'Ventana de train incompleta para {anio}: '
                f'tiene {int(mask_train.sum())} días y se esperaban {dias_esperados} '
                f'({inicio_train.date()} a {fin_train.date()}).'
            )
    else:
        raise ValueError(
            f'ESQUEMA_VALIDACION inválido: "{esquema_validacion}". '
            "Usa 'bloques_embargo' o 'rodante'."
        )

    return mask_train, mask_test


def precalcular_m_hat_estacionario(
    df_estacionario: pd.DataFrame,
    df_sentimiento: pd.DataFrame,
    cols_sentimiento: list[str],
    ml_m,
    esquema_validacion: str = ESQUEMA_VALIDACION,
    embargo_dias: int = EMBARGO_DIAS,
    fechas_atipicas_excluir: tuple[str, ...] = FECHAS_ATIPICAS_DEMANDA,
) -> dict[str, pd.Series]:
    """
    Precalcula E[D | X_estacionario] una sola vez por variante para modelos ml_m que no
    dependen de la hora ('constante' o 'ridge_estacionario'), produciendo resultados
    bit a bit idénticos a entrenarlo en cada una de las 24 horas.
    """
    excluir_ts = pd.DatetimeIndex(pd.to_datetime(fechas_atipicas_excluir)).normalize()
    indice = df_estacionario.index
    fechas_eval = indice[indice.year.isin(ANIOS_EVALUACION)]
    if len(excluir_ts) > 0:
        fechas_eval = fechas_eval[~fechas_eval.isin(excluir_ts)]

    m_hat_por_col = {
        col: pd.Series(np.nan, index=fechas_eval, dtype=float)
        for col in cols_sentimiento
    }

    for anio in ANIOS_EVALUACION:
        mask_train, mask_test = _obtener_mascaras_particion(
            indice=indice,
            anio=anio,
            esquema_validacion=esquema_validacion,
            excluir_ts=excluir_ts,
            embargo_dias=embargo_dias,
        )
        X_train = df_estacionario.loc[mask_train]
        X_test = df_estacionario.loc[mask_test]
        fechas_test = X_test.index

        if X_train.isna().any().any() or X_test.isna().any().any():
            cols_nan = X_train.columns[X_train.isna().any()].tolist()
            raise ValueError(f'Hay NaNs en covariables estacionarias para {anio}: {cols_nan}')

        for col in cols_sentimiento:
            d_train = df_sentimiento.loc[mask_train, col]
            if d_train.isna().any():
                raise ValueError(f'Hay NaNs en la serie de sentimiento "{col}" para {anio}.')
            modelo_m = clone(ml_m)
            modelo_m.fit(X_train, d_train)
            m_hat_por_col[col].loc[fechas_test] = modelo_m.predict(X_test)

    return m_hat_por_col


def entrenar_doubleml(
    hora: int,
    df: pd.DataFrame,
    ml_l,
    ml_m,
    cols_sentimiento: list[str],
    nombre_modelo: str,
    feature_names: list[str],
    carpeta_destino: str,
    registrar_coefs_ml_l: bool = False,
    fechas_atipicas_excluir: tuple[str, ...] = (),
    esquema_validacion: str = ESQUEMA_VALIDACION,
    embargo_dias: int = EMBARGO_DIAS,
    m_hat_precalculado: dict[str, pd.Series] | None = None,
) -> list[dict]:
    y_col = f'lag0_demanda_a_la_hora_{hora}'
    excluir_ts = pd.DatetimeIndex(pd.to_datetime(fechas_atipicas_excluir)).normalize()

    fechas_eval = df.index[df.index.year.isin(ANIOS_EVALUACION)]
    if len(excluir_ts) > 0:
        fechas_eval = fechas_eval[~fechas_eval.isin(excluir_ts)]

    l_hat = pd.Series(np.nan, index=fechas_eval, dtype=float)
    usar_cache_m = (
        m_hat_precalculado is not None
        and all(col in m_hat_precalculado for col in cols_sentimiento)
    )
    if usar_cache_m:
        m_hat_por_col = {
            col: m_hat_precalculado[col].loc[fechas_eval].copy()
            for col in cols_sentimiento
        }
    else:
        m_hat_por_col = {
            col: pd.Series(np.nan, index=fechas_eval, dtype=float)
            for col in cols_sentimiento
        }

    registros_coefs: list[dict] = []

    for anio in ANIOS_EVALUACION:
        mask_train, mask_test = _obtener_mascaras_particion(
            indice=df.index,
            anio=anio,
            esquema_validacion=esquema_validacion,
            excluir_ts=excluir_ts,
            embargo_dias=embargo_dias,
        )

        X_train = df.loc[mask_train, feature_names]
        X_test = df.loc[mask_test, feature_names]
        y_train = df.loc[mask_train, y_col]
        fechas_test = X_test.index

        if X_train.isna().any().any() or X_test.isna().any().any() or y_train.isna().any():
            cols_nan = X_train.columns[X_train.isna().any()].tolist()
            raise ValueError(f'Hay NaNs en la ventana de {anio}. Columnas en X_train: {cols_nan}')

        # 1. Predecir demanda esperada E[Y | X]
        modelo_l = clone(ml_l)
        modelo_l.fit(X_train, y_train)
        l_hat.loc[fechas_test] = modelo_l.predict(X_test)

        if registrar_coefs_ml_l:
            registros_coefs.extend(
                _extraer_coefs_pipeline_lineal(modelo_l, feature_names, hora, anio)
            )

        # 2. Predecir cada tratamiento de sentimiento E[D | X] (si no vino precalculado)
        if not usar_cache_m:
            for col in cols_sentimiento:
                d_train = df.loc[mask_train, col]
                modelo_m = clone(ml_m)
                modelo_m.fit(X_train, d_train)
                m_hat_por_col[col].loc[fechas_test] = modelo_m.predict(X_test)

    df_eval = df.loc[fechas_eval].copy()
    external_predictions = {
        col: {
            'ml_l': l_hat.values.reshape(-1, 1),
            'ml_m': m_hat_por_col[col].values.reshape(-1, 1),
        }
        for col in cols_sentimiento
    }

    obj_dml_data = DoubleMLData(
        df_eval,
        y_col=y_col,
        d_cols=cols_sentimiento,
        x_cols=feature_names,
        use_other_treat_as_covariate=False,
    )

    dml_plr = DoubleMLPLR(obj_dml_data, ml_l=ml_l, ml_m=ml_m, n_folds=5)
    dml_plr.fit(external_predictions=external_predictions, store_models=False)

    ruta_modelo = os.path.join(carpeta_destino, f'{nombre_modelo}_{hora}.joblib')
    joblib.dump(dml_plr, ruta_modelo)
    return registros_coefs


def cargar_insumos_comunes(rango_fechas: pd.DatetimeIndex) -> dict:
    """Carga una sola vez todos los datos energéticos, térmicos y de calendario compartidos."""
    df_eolica = leer_csv_con_fechas(ARCHIVO_EOLICA) if INCLUIR_RENOVABLES else None
    df_solar = leer_csv_con_fechas(ARCHIVO_SOLAR).clip(lower=0.0) if INCLUIR_RENOVABLES else None

    df_spot = None
    spot_ma_pasada = None
    if INCLUIR_SPOT:
        df_spot = leer_csv_con_fechas(ARCHIVO_SPOT).asfreq('D')
        spot_ma_pasada = df_spot.mean(axis=1).shift(1).rolling(window=VENTANA_SPOT).mean()

    df_calendario_dia = (
        cargar_tipo_dia_54(rango_fechas, ARCHIVO_TIPO_DIA)
        if USAR_TIPO_DIA_54
        else calcular_dia_semana(rango_fechas)
    )
    df_fourier = (
        generar_df_fourier(rango_fechas, orden=ORDEN_FOURIER)
        if INCLUIR_FOURIER
        else pd.DataFrame(index=rango_fechas)
    )

    df_temperaturas = leer_csv_con_fechas(ARCHIVO_TEMPERATURAS)
    df_demandas = leer_csv_con_fechas(ARCHIVO_DEMANDAS)
    df_demandas_para_lags = sanear_demandas_para_lags(df_demandas, FECHAS_ATIPICAS_DEMANDA)
    df_demandas_lag0 = df_demandas.loc[rango_fechas].add_prefix('lag0_')

    with open(ARCHIVO_UMBRALES, 'r', encoding='utf-8') as f:
        umbrales = json.load(f)

    df_temp_medias = calcular_temperaturas_medias(df_temperaturas, ESTACIONES)
    df_cdd, df_hdd = calcular_cdd_hdd(umbrales, df_temp_medias, rango_fechas, LAGS_TERMICOS)

    return {
        'df_eolica': df_eolica,
        'df_solar': df_solar,
        'df_spot': df_spot,
        'spot_ma_pasada': spot_ma_pasada,
        'df_dia_semana': df_calendario_dia,
        'df_mes': generar_df_mes(rango_fechas),
        'df_fourier': df_fourier,
        'df_cdd': df_cdd,
        'df_hdd': df_hdd,
        'df_demandas': df_demandas,
        'df_demandas_para_lags': df_demandas_para_lags,
        'df_demandas_lag0': df_demandas_lag0,
        'df_medias_anual': obtener_medias_anual(df_demandas_para_lags, rango_fechas),
    }


def preparar_sentimiento(ruta_csv: str, rango_fechas: pd.DatetimeIndex) -> pd.DataFrame:
    if not (os.path.exists(ruta_csv) and os.path.getsize(ruta_csv) > 0):
        raise FileNotFoundError(
            f'No se encontró el archivo de sentimiento: {ruta_csv}\n'
            'Ejecuta primero scripts/06_agregar_series_sentimiento.py.'
        )

    df_sent = leer_csv_con_fechas(ruta_csv).loc[rango_fechas].copy()
    df_sent[f'{COL_SENT_ASIMETRICO}_positivo'] = df_sent[COL_SENT_ASIMETRICO].clip(lower=0.0)
    df_sent[f'{COL_SENT_ASIMETRICO}_negativo'] = df_sent[COL_SENT_ASIMETRICO].clip(upper=0.0)

    es_fin_semana = df_sent.index.dayofweek >= 5
    df_sent[f'{COL_SENT_ASIMETRICO}_entre_semana'] = np.where(es_fin_semana, 0.0, df_sent[COL_SENT_ASIMETRICO])
    df_sent[f'{COL_SENT_ASIMETRICO}_fin_semana'] = np.where(es_fin_semana, df_sent[COL_SENT_ASIMETRICO], 0.0)
    return df_sent


def ejecutar_variante(
    variante: str,
    rango_fechas: pd.DatetimeIndex,
    insumos: dict,
) -> None:
    t0 = time()
    ruta_sentimiento = MAPA_ARCHIVOS_SENTIMIENTO[variante]
    carpeta_destino = os.path.join(CARPETA_MODELOS_DML, variante)
    os.makedirs(carpeta_destino, exist_ok=True)

    desc_esquema = (
        f'bloques anuales con embargo ±{EMBARGO_DIAS}d'
        if ESQUEMA_VALIDACION == 'bloques_embargo'
        else f'ventanas rodantes de {ANIOS_VENTANA_TRAIN} años'
    )

    print(f'\n================ ENTRENAMIENTO DOUBLEML ({variante.upper()}) ================')
    print(f'Archivo sentimiento : {ruta_sentimiento}')
    print(f'Carpeta modelos     : {carpeta_destino}')
    print(f'Validación temporal : {list(ANIOS_EVALUACION)} ({desc_esquema})')
    print(
        f'Calendario          : tipo_dia_54={USAR_TIPO_DIA_54} ({insumos["df_dia_semana"].shape[1]} cols) | '
        f'Fourier={INCLUIR_FOURIER} ({insumos["df_fourier"].shape[1]} cols)'
    )
    print(
        f'Energía / ml_m      : renovables={INCLUIR_RENOVABLES} | SPOT={INCLUIR_SPOT} | '
        f'ml_m={MODELO_ML_M} | excluidas={list(FECHAS_ATIPICAS_DEMANDA)}'
    )

    df_sentimiento = preparar_sentimiento(ruta_sentimiento, rango_fechas)
    cols_asimetricas = [f'{COL_SENT_ASIMETRICO}_positivo', f'{COL_SENT_ASIMETRICO}_negativo']

    # Precálculo único de ml_m para modelos independientes de la hora (ahorra 24x tiempo)
    m_hat_cache: dict[str, pd.Series] | None = None
    if MODELO_ML_M in MODELOS_ML_M_INDEPENDIENTES_HORA:
        t_m = time()
        cols_cache = []
        if ENTRENAR_VENTANAS:
            cols_cache.extend(COLS_VENTANAS)
        if ENTRENAR_ASIMETRICO:
            cols_cache.extend(cols_asimetricas)

        df_estacionario = pd.concat(
            (
                insumos['df_dia_semana'],
                insumos['df_mes'],
                insumos['df_fourier'],
                insumos['df_cdd'],
                insumos['df_hdd'],
            ),
            axis=1,
        )
        m_hat_cache = precalcular_m_hat_estacionario(
            df_estacionario=df_estacionario,
            df_sentimiento=df_sentimiento,
            cols_sentimiento=cols_cache,
            ml_m=construir_ml_m(MODELO_ML_M),
            esquema_validacion=ESQUEMA_VALIDACION,
            embargo_dias=EMBARGO_DIAS,
            fechas_atipicas_excluir=FECHAS_ATIPICAS_DEMANDA,
        )
        print(
            f'  [{variante}] ml_m ({MODELO_ML_M}) precalculado para {len(cols_cache)} '
            f'series sobre {df_estacionario.shape[1]} covariables estacionarias en {time() - t_m:.1f}s'
        )

    todos_coefs_ml_l: list[dict] = []
    feature_names_ref: list[str] = []

    for idx_h, hora_prevista in enumerate(HORAS_ENTRENAR, start=1):
        t_h = time()
        df_demandas_lags = generar_demanda_con_lags(
            hora_prevista, rango_fechas, insumos['df_demandas_para_lags'], lags=LAGS_DEMANDA
        )
        df_energia = generar_covariables_energia(
            hora_prevista,
            rango_fechas,
            insumos['df_eolica'],
            insumos['df_solar'],
            insumos['df_spot'],
            insumos['spot_ma_pasada'],
            incluir_spot=INCLUIR_SPOT,
            incluir_renovables=INCLUIR_RENOVABLES,
        )

        df_inputs = pd.concat(
            (
                df_sentimiento,
                insumos['df_dia_semana'],
                insumos['df_mes'],
                insumos['df_fourier'],
                insumos['df_cdd'],
                insumos['df_hdd'],
                df_demandas_lags,
                insumos['df_medias_anual'],
                df_energia,
                insumos['df_demandas_lag0'],
            ),
            axis=1,
        )

        feature_names = (
            insumos['df_dia_semana'].columns.tolist()
            + insumos['df_mes'].columns.tolist()
            + insumos['df_fourier'].columns.tolist()
            + insumos['df_cdd'].columns.tolist()
            + insumos['df_hdd'].columns.tolist()
            + df_demandas_lags.columns.tolist()
            + insumos['df_medias_anual'].columns.tolist()
            + df_energia.columns.tolist()
        )
        feature_names_ref = feature_names

        if ENTRENAR_VENTANAS:
            ml_l = make_pipeline(StandardScaler(), LinearRegression())
            ml_m = construir_ml_m(MODELO_ML_M)
            coefs_h = entrenar_doubleml(
                hora=hora_prevista,
                df=df_inputs,
                ml_l=ml_l,
                ml_m=ml_m,
                cols_sentimiento=COLS_VENTANAS,
                nombre_modelo='xgb_lineal',
                feature_names=feature_names,
                carpeta_destino=carpeta_destino,
                registrar_coefs_ml_l=True,
                fechas_atipicas_excluir=FECHAS_ATIPICAS_DEMANDA,
                esquema_validacion=ESQUEMA_VALIDACION,
                embargo_dias=EMBARGO_DIAS,
                m_hat_precalculado=m_hat_cache,
            )
            todos_coefs_ml_l.extend(coefs_h)

        if ENTRENAR_ASIMETRICO:
            ml_l_asim = make_pipeline(StandardScaler(), LinearRegression())
            ml_m_asim = construir_ml_m(MODELO_ML_M)
            coefs_h = entrenar_doubleml(
                hora=hora_prevista,
                df=df_inputs,
                ml_l=ml_l_asim,
                ml_m=ml_m_asim,
                cols_sentimiento=cols_asimetricas,
                nombre_modelo='xgb_lineal_asimetrico',
                feature_names=feature_names,
                carpeta_destino=carpeta_destino,
                registrar_coefs_ml_l=(not ENTRENAR_VENTANAS),
                fechas_atipicas_excluir=FECHAS_ATIPICAS_DEMANDA,
                esquema_validacion=ESQUEMA_VALIDACION,
                embargo_dias=EMBARGO_DIAS,
                m_hat_precalculado=m_hat_cache,
            )
            if not ENTRENAR_VENTANAS:
                todos_coefs_ml_l.extend(coefs_h)

        print(
            f'  [{variante}] Hora {hora_prevista:02d}:00 completada '
            f'({idx_h}/{len(HORAS_ENTRENAR)}) en {time() - t_h:.1f}s'
        )

    if todos_coefs_ml_l:
        ruta_coefs = os.path.join(carpeta_destino, 'coefs_ml_l_rodantes.csv')
        pd.DataFrame(todos_coefs_ml_l).to_csv(ruta_coefs, index=False, sep=',', encoding='utf-8')
        print(f'📑 Coeficientes anuales de ml_l guardados en: {ruta_coefs}')

    duracion_seg = time() - t0
    excluir_ts = pd.DatetimeIndex(pd.to_datetime(FECHAS_ATIPICAS_DEMANDA)).normalize()
    fechas_eval_final = rango_fechas[rango_fechas.year.isin(ANIOS_EVALUACION)]
    fechas_eval_final = fechas_eval_final[~fechas_eval_final.isin(excluir_ts)]

    metadata = {
        'fecha_ejecucion': datetime.now().isoformat(timespec='seconds'),
        'variante': variante,
        'archivo_sentimiento': ruta_sentimiento,
        'esquema_validacion': ESQUEMA_VALIDACION,
        'embargo_dias': EMBARGO_DIAS if ESQUEMA_VALIDACION == 'bloques_embargo' else 0,
        'anios_evaluacion': list(ANIOS_EVALUACION),
        'anios_ventana_train': ANIOS_VENTANA_TRAIN if ESQUEMA_VALIDACION == 'rodante' else None,
        'n_obs_eval': int(len(fechas_eval_final)),
        'fechas_atipicas_excluidas': list(FECHAS_ATIPICAS_DEMANDA),
        'usar_tipo_dia_54': USAR_TIPO_DIA_54,
        'archivo_tipo_dia': ARCHIVO_TIPO_DIA if USAR_TIPO_DIA_54 else None,
        'incluir_fourier': INCLUIR_FOURIER,
        'orden_fourier': ORDEN_FOURIER if INCLUIR_FOURIER else 0,
        'incluir_renovables': INCLUIR_RENOVABLES,
        'incluir_spot': INCLUIR_SPOT,
        'modelo_ml_m': MODELO_ML_M,
        'n_features_ml_l': len(feature_names_ref),
        'horas_entrenadas': HORAS_ENTRENAR,
        'entreno_ventanas': ENTRENAR_VENTANAS,
        'entreno_asimetrico': ENTRENAR_ASIMETRICO,
        'cols_ventanas': COLS_VENTANAS,
        'cols_asimetricas': cols_asimetricas,
        'feature_names': feature_names_ref,
        'xgb_params': (
            XGB_PARAMS_REGULARIZADO if MODELO_ML_M == 'xgb_regularizado'
            else (XGB_PARAMS if MODELO_ML_M == 'xgb_original' else None)
        ),
        'duracion_segundos': round(duracion_seg, 2),
    }
    ruta_meta = os.path.join(carpeta_destino, 'metadata_entrenamiento.json')
    with open(ruta_meta, 'w', encoding='utf-8') as f:
        json.dump(limpiar_para_json(metadata), f, ensure_ascii=False, indent=2)

    print(f'✅ Variante "{variante}" finalizada en {duracion_seg / 60.0:.2f} min.')


def main() -> None:
    opciones = {'principal', 'robustez', 'ambas'}
    if VARIANTE_SENTIMIENTO not in opciones:
        raise ValueError(
            f'VARIANTE_SENTIMIENTO inválido: "{VARIANTE_SENTIMIENTO}". Usa uno de: {sorted(opciones)}'
        )

    rango_fechas = pd.date_range(start=INICIO_ENTRENAR, end=FIN_ENTRENAR, freq='d')
    print(f'📚 Cargando covariables comunes ({INICIO_ENTRENAR.date()} a {FIN_ENTRENAR.date()})...')
    insumos = cargar_insumos_comunes(rango_fechas)

    variantes = ['principal', 'robustez'] if VARIANTE_SENTIMIENTO == 'ambas' else [VARIANTE_SENTIMIENTO]
    for var in variantes:
        ejecutar_variante(var, rango_fechas, insumos)


if __name__ == '__main__':
    main()