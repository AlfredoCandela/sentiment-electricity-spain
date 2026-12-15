"""
Central configuration for the replication pipeline: relative project paths,
temporal windows, LLM scoring parameters, sentiment aggregation horizons,
and Double Machine Learning (DML) econometric settings.

Environment variables (see .env.example):
- GEMINI_API_KEY : API key required only to re-run Gemini validation (script 03).
- OLLAMA_HOST    : Optional Ollama server URL (read natively by ollama.Client).
"""

import os
from datetime import datetime
from pathlib import Path

# -------------------- Base paths (relative to repository root) -------------------- #
PATH_BASE = str(Path(__file__).resolve().parent.parent)

CARPETA_DATOS = os.path.join(PATH_BASE, 'datos')
CARPETA_VALIDACION = os.path.join(PATH_BASE, 'validacion_llm')
CARPETA_PUNTUACIONES_QWEN = os.path.join(PATH_BASE, 'puntuaciones_qwen')
CARPETA_SERIES_SENTIMIENTO = os.path.join(PATH_BASE, 'series_sentimiento')
CARPETA_MODELOS_DML = os.path.join(PATH_BASE, 'double_ml', 'modelos')
CARPETA_RESULTADOS = os.path.join(PATH_BASE, 'resultados')

# -------------------- Input data -------------------- #
DOMINIO = 'El Economista'
PREFIJO_NOTICIAS = f'noticias_de_{DOMINIO}_'

ARCHIVO_NOTICIAS_2018 = os.path.join(PATH_BASE, f'{PREFIJO_NOTICIAS}2018.csv')
ARCHIVO_UMBRALES = os.path.join(CARPETA_DATOS, 'umbrales_coeficientes.json')
ARCHIVO_DEMANDAS = os.path.join(CARPETA_DATOS, 'demandas.csv')
ARCHIVO_TEMPERATURAS = os.path.join(CARPETA_DATOS, 'temperaturas_medidas.csv')
ARCHIVO_EOLICA = os.path.join(CARPETA_DATOS, 'GeneracionMedidaEolica.csv')
ARCHIVO_SOLAR = os.path.join(CARPETA_DATOS, 'GeneracionTRealSolarFotovoltaica.csv')
ARCHIVO_SPOT = os.path.join(CARPETA_DATOS, 'PrecioMercadoSPOTDiario.csv')

# -------------------- Date ranges -------------------- #
FECHA_INICIO_CORPUS = '2018-11-01'
FECHA_FIN_CORPUS = '2025-12-31'

FECHA_INICIO_VALIDACION = '2019-01-01'
FECHA_FIN_VALIDACION = '2025-12-31'

# Continuous 60-day window used for moving-average validation checks
MOVIL_60D_INICIO = '2022-02-01'
MOVIL_60D_FIN = '2022-04-01'

# -------------------- Validation samples -------------------- #
SEMILLA = 42
N_MUESTRA_PILOTO = 150
N_MUESTRA_FORMAL = 1000
CONJUNTOS_VALIDACION = {
    'piloto': os.path.join(CARPETA_VALIDACION, 'piloto'),
    'formal': os.path.join(CARPETA_VALIDACION, 'formal_1000'),
    'movil': os.path.join(CARPETA_VALIDACION, 'movil_60d'),
}

# -------------------- LLM parameters -------------------- #
MODELO_QWEN = 'qwen3:8b'
QWEN_NUM_CTX = 2048
QWEN_TEMPERATURE = 0.0
QWEN_THINK = False

MODELO_GEMINI = 'gemini-3.5-flash-lite'
GEMINI_API_KEY_ENV = 'GEMINI_API_KEY'
GEMINI_TEMPERATURE = 0.0
PAUSA_SEGUNDOS_GEMINI = 6.5
MAX_PETICIONES_GEMINI_SESION = 450
MAX_REINTENTOS_GEMINI = 6

# -------------------- Evaluation parameters -------------------- #
N_BOOTSTRAP = 2000
TOP_DISCREPANCIAS = 30
MOSTRAR_GRAFICOS = False  # Set to True to display interactive Matplotlib windows

# -------------------- Sentiment aggregation -------------------- #
VENTANAS_SENTIMIENTO = {
    'diario': 1,
    'semanal': 7,
    '15d': 15,
    'mensual': 30,
    '45d': 45,
}

ARCHIVO_SENTIMIENTO_PRINCIPAL = os.path.join(
    CARPETA_SERIES_SENTIMIENTO, 'media_sentimientos_elegibles.csv'
)
ARCHIVO_SENTIMIENTO_ROBUSTEZ = os.path.join(
    CARPETA_SERIES_SENTIMIENTO, 'media_sentimientos_global.csv'
)

# -------------------- Econometric parameters (DoubleML) -------------------- #
ANIOS_EVALUACION = range(2021, 2026)
ANIOS_VENTANA_TRAIN = 2
INICIO_ENTRENAR = datetime(min(ANIOS_EVALUACION) - ANIOS_VENTANA_TRAIN, 1, 1, 0, 0, 0)
FIN_ENTRENAR = datetime(max(ANIOS_EVALUACION), 12, 31, 23, 0, 0)

ESTACIONES = ('Bizkaia', 'Sevilla', 'Madrid', 'Zaragoza', 'Barcelona')
LAGS_TERMICOS = 2
VENTANA_SPOT = 7

MAXLAGS_HAC = {
    'diario': 7,
    'semanal': 7,
    '15d': 15,
    'mensual': 30,
    '45d': 45,
}

XGB_PARAMS = {
    'n_estimators': 500,
    'learning_rate': 0.02,
    'max_depth': 5,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 2,
    'gamma': 0.0,
    'reg_alpha': 0.001,
    'reg_lambda': 0.5,
    'random_state': SEMILLA,
    'n_jobs': -1,
}