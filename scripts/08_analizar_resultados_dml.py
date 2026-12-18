"""
Script 08: Second-stage econometric inference reproducing Tables 4, 5, 6, 7 and Figures 3, 4, 5:
- Hourly DML estimates, 95% Newey-West HAC CIs (24h-average and hourly envelope), BH-FDR,
  Diebold-Mariano forecast accuracy tests, and HAC Wald tests (weekday/weekend & asymmetry).
- Bidirectional Jorda Local Projections (Demand -> Press and Press -> Demand), backward
  placebos, diurnal 24h profile, year-by-year stability, and Leave-One-Year-Out (LOYO).

INPUTS:
    - double_ml/modelos/<variante>/xgb_lineal_<hour>.joblib
    - double_ml/modelos/<variante>/xgb_lineal_asimetrico_<hour>.joblib
    - series_sentimiento/media_sentimientos_{elegibles,global}.csv

OUTPUTS (in resultados/econometria_<variante>/):
    - analisis_dml_reporte.txt, analisis_dml_resumen.json, tablas_csv/*.csv, and published figures.{svg,png}
      (principal variant only: xgb_lineal_R2_demanda_mensual, lp_bidireccional_horizontes,
      lp_estabilidad_anual_loyo)
"""

import os
import sys
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from dieboldmariano import dm_test
from sklearn.metrics import r2_score
from statsmodels.stats.multitest import multipletests

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.config import (
    ARCHIVO_SENTIMIENTO_PRINCIPAL,
    ARCHIVO_SENTIMIENTO_ROBUSTEZ,
    CARPETA_MODELOS_DML,
    CARPETA_RESULTADOS,
    MAXLAGS_HAC,
    MOSTRAR_GRAFICOS,
)
from src.io_datos import guardar_paquete_resultados
from src.leer_csv_con_fechas import leer_csv_con_fechas

# Estilo tipográfico de publicación (Times New Roman / serif)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['pdf.fonttype'] = 42

# -------------------- CONFIGURACIÓN DE EJECUCIÓN -------------------- #
VARIANTE_SENTIMIENTO = 'ambas'                    # Opciones: 'principal', 'robustez', 'ambas'
FRECUENCIAS_ANALIZAR = ['15d', 'mensual', '45d']  # Subconjunto de ['diario', 'semanal', '15d', 'mensual', '45d']
ANALIZAR_VENTANAS = True                          # True para evaluar xgb_lineal (DML, DM y tipos de día)
ANALIZAR_ASIMETRICO = True                        # True para evaluar xgb_lineal_asimetrico
ANALIZAR_DIRECCION_CAUSAL = True                  # True para Proyecciones Locales de Jordà + placebos + LOYO
ALFA_FDR = 0.05                                   # Nivel de significación para Benjamini-Hochberg
ALFA_IC = 0.05                                    # Nivel de significación para intervalos de confianza (95%)
NOMBRE_MODELO_BASE = 'xgb_lineal'
NOMBRE_MODELO_ASIM = 'xgb_lineal_asimetrico'
MOSTRAR_FIGS = MOSTRAR_GRAFICOS                   # True para abrir ventanas de Matplotlib
INICIO_SERIE_TABLA3 = '2019-01-01'                # Ventana de SD de referencia en Tabla 3
FIN_SERIE_TABLA3 = '2025-12-31'

# Control de sesgo de nivel y deriva intra-anual en segunda etapa:
#   'efectos_fijos_anuales_tendencia' : EF anuales + tendencia lineal dentro de cada año (recomendado)
#   'efectos_fijos_anuales'           : solo EF anuales (absorbe saltos de nivel por año)
#   'intercepto'                      : único intercepto global
#   'ninguno'                         : regresión por el origen sin intercepto
AJUSTE_NIVEL_RESIDUOS = 'efectos_fijos_anuales_tendencia'
# -------------------------------------------------------------------- #

COLUMNA_SEGUN_FRECUENCIA = {
    'diario': 'media_sentimiento_diario',
    'semanal': 'media_sentimiento_semanal',
    '15d': 'media_sentimiento_15d',
    'mensual': 'media_sentimiento_mensual',
    '45d': 'media_sentimiento_45d',
}

MAPA_ARCHIVOS_SENTIMIENTO = {
    'principal': ARCHIVO_SENTIMIENTO_PRINCIPAL,
    'robustez': ARCHIVO_SENTIMIENTO_ROBUSTEZ,
}

MODOS_AJUSTE_NIVEL = {
    'efectos_fijos_anuales_tendencia',
    'efectos_fijos_anuales',
    'intercepto',
    'ninguno',
}

# Horizontes de Proyecciones Locales de Jordà
HORIZONTES_LP_DEM_A_PRENSA = [
    ('placebo', 31, 60, 'Placebo [-60, -31]', 'Placebo\n[-60,-31]', 30),
    ('placebo', 1,  30, 'Placebo [-30, -1 ]', 'Placebo\n[-30,-1]',  30),
    ('futuro',  1,  7,  'Sem +1  [+1 , +7 ]', 'Week +1\n[+1,+7]',   7),
    ('futuro',  8,  14, 'Sem +2  [+8 , +14]', 'Week +2\n[+8,+14]',  7),
    ('futuro',  15, 28, 'Sem +3-4[+15, +28]', 'Weeks +3-4\n[+15,+28]', 14),
    ('futuro',  1,  30, 'Mes +1  [+1 , +30]', 'Month +1\n[+1,+30]', 30),
    ('futuro',  31, 60, 'Mes +2  [+31, +60]', 'Month +2\n[+31,+60]', 30),
]

HORIZONTES_LP_PRENSA_A_DEM = [
    (1,  1,  'Dia +1  [+1 , +1 ]', 'Day +1\n[+1]',          7),
    (1,  7,  'Sem +1  [+1 , +7 ]', 'Week +1\n[+1,+7]',      7),
    (8,  14, 'Sem +2  [+8 , +14]', 'Week +2\n[+8,+14]',     7),
    (15, 28, 'Sem +3-4[+15, +28]', 'Weeks +3-4\n[+15,+28]', 14),
    (1,  30, 'Mes +1  [+1 , +30]', 'Month +1\n[+1,+30]',    30),
]

HORIZONTES_LP_ESTABILIDAD = [
    (8,  14, 'Sem +2 [+8, +14]',   7),
    (15, 28, 'Sem +3-4 [+15,+28]', 14),
    (1,  30, 'Mes +1 [+1, +30]',   30),
]


def aplicar_fdr(p_values: list | np.ndarray, alpha: float = ALFA_FDR) -> tuple[np.ndarray, np.ndarray]:
    """Aplica corrección FDR (Benjamini-Hochberg) y devuelve (q_values, es_significativo)."""
    rechazar, q_values, _, _ = multipletests(p_values, alpha=alpha, method='fdr_bh')
    return q_values, rechazar


def _construir_controles_nivel(fechas: pd.DatetimeIndex, modo: str) -> np.ndarray | None:
    """Devuelve la matriz de controles de baja frecuencia según el modo configurado."""
    if modo not in MODOS_AJUSTE_NIVEL:
        raise ValueError(
            f'AJUSTE_NIVEL_RESIDUOS inválido: "{modo}". Usa uno de: {sorted(MODOS_AJUSTE_NIVEL)}'
        )
    if modo == 'ninguno':
        return None
    if modo == 'intercepto':
        return np.ones((len(fechas), 1), dtype=float)
    d_yr = pd.get_dummies(fechas.year, dtype=float).to_numpy()
    if modo == 'efectos_fijos_anuales':
        return d_yr
    t_norm = (fechas.dayofyear.to_numpy(dtype=float) - 183.0) / 365.0
    return np.column_stack([d_yr, d_yr * t_norm[:, None]])


def _centrar_residuos(valores: np.ndarray, fechas: pd.DatetimeIndex, modo: str) -> np.ndarray:
    """Proyecta ortogonalmente `valores` fuera del espacio de controles de nivel/tendencia (FWL)."""
    controles = _construir_controles_nivel(fechas, modo)
    if controles is None:
        return np.asarray(valores, dtype=float)
    v = np.asarray(valores, dtype=float)
    beta, _, _, _ = np.linalg.lstsq(controles, v, rcond=None)
    return v - controles @ beta


def _estandarizar_efecto_pct_carga(
    valor_mwh_sp: float,
    sd_sentimiento: float,
    demanda_media_mwh: float,
) -> float:
    """Convierte un efecto en MWh/SP a % de la demanda horaria media ante un choque de +1 SD."""
    if demanda_media_mwh <= 0.0:
        return float('nan')
    return float((valor_mwh_sp * sd_sentimiento / demanda_media_mwh) * 100.0)


def _obtener_sd_sentimiento_serie_completa(
    ruta_sentimiento: str | None,
    col_sentimiento: str,
    fecha_inicio: str = INICIO_SERIE_TABLA3,
    fecha_fin: str = FIN_SERIE_TABLA3,
) -> float | None:
    """
    Calcula la desviación típica (ddof=1) de la serie de sentimiento en la ventana completa
    de referencia (2019-2025, Tabla 3). Devuelve None si no se proporciona archivo o falta columna.
    """
    if not ruta_sentimiento or not (os.path.exists(ruta_sentimiento) and os.path.getsize(ruta_sentimiento) > 0):
        return None
    df_sent = leer_csv_con_fechas(ruta_sentimiento).sort_index()
    if col_sentimiento not in df_sent.columns:
        return None
    serie = df_sent.loc[fecha_inicio:fecha_fin, col_sentimiento].dropna()
    if len(serie) < 2:
        return None
    return float(serie.std(ddof=1))


def _construir_bloque_estandarizado(
    theta_24h: float,
    ci95_24h_low: float,
    ci95_24h_high: float,
    env_ci95_low: float,
    env_ci95_high: float,
    sd_sentimiento: float,
    demanda_media_mwh: float,
) -> dict[str, float]:
    """Construye el diccionario de magnitudes estandarizadas (% carga media por +1 SD)."""
    return {
        'sd_sentimiento': float(sd_sentimiento),
        'demanda_media_24h_mwh': float(demanda_media_mwh),
        'theta_24h_pct_por_1sd': _estandarizar_efecto_pct_carga(
            theta_24h, sd_sentimiento, demanda_media_mwh
        ),
        'ci95_24h_low_pct_por_1sd': _estandarizar_efecto_pct_carga(
            ci95_24h_low, sd_sentimiento, demanda_media_mwh
        ),
        'ci95_24h_high_pct_por_1sd': _estandarizar_efecto_pct_carga(
            ci95_24h_high, sd_sentimiento, demanda_media_mwh
        ),
        'env_ci95_low_pct_por_1sd': _estandarizar_efecto_pct_carga(
            env_ci95_low, sd_sentimiento, demanda_media_mwh
        ),
        'env_ci95_high_pct_por_1sd': _estandarizar_efecto_pct_carga(
            env_ci95_high, sd_sentimiento, demanda_media_mwh
        ),
    }


def _dm_test_seguro(
    demanda_real: np.ndarray,
    pred_sin: np.ndarray,
    pred_con: np.ndarray,
) -> tuple[float, float]:
    """Ejecuta Diebold-Mariano capturando ZeroVarianceException si ambas predicciones coinciden."""
    try:
        dm_stat, p_val = dm_test(
            demanda_real,
            pred_sin,
            pred_con,
            h=1,
            loss=lambda u, v: abs((u - v) / u),
        )
        return float(dm_stat), float(p_val)
    except Exception as exc:
        if type(exc).__name__ == 'ZeroVarianceException':
            return 0.0, 1.0
        raise


def _ventana_futura_media(serie_diaria: pd.Series, h_ini: int, h_fin: int) -> pd.Series:
    """Media de serie_diaria en [t + h_ini, t + h_fin] inclusive sobre calendario diario contiguo."""
    ancho = h_fin - h_ini + 1
    return serie_diaria.rolling(window=ancho, min_periods=ancho).mean().shift(-h_fin)


def _ventana_pasada_media(serie_diaria: pd.Series, lag_ini: int, lag_fin: int) -> pd.Series:
    """Media de serie_diaria en [t - lag_fin, t - lag_ini] inclusive sobre calendario diario contiguo."""
    ancho = lag_fin - lag_ini + 1
    return serie_diaria.rolling(window=ancho, min_periods=ancho).mean().shift(lag_ini)


def _detectar_desfase_diario(s_diario: pd.Series, s_mensual: pd.Series) -> int:
    """Detecta si s_diario[t] corresponde a noticias de t-1 (devuelve -1) o del día natural t (0)."""
    r_misma = s_diario.rolling(30, min_periods=15).mean().corr(s_mensual)
    r_shift1 = s_diario.shift(1).rolling(30, min_periods=15).mean().corr(s_mensual)
    return -1 if r_misma >= r_shift1 else 0

def _guardar_figura(fig: plt.Figure, carpeta_salida: str, nombre_archivo: str) -> dict[str, str]:
    os.makedirs(carpeta_salida, exist_ok=True)
    ruta_svg = os.path.join(carpeta_salida, f'{nombre_archivo}.svg')
    ruta_png = os.path.join(carpeta_salida, f'{nombre_archivo}.png')
    ruta_pdf = os.path.join(carpeta_salida, f'{nombre_archivo}.pdf')
    fig.savefig(ruta_svg, format='svg', bbox_inches='tight', transparent=False, dpi=300)
    fig.savefig(ruta_png, format='png', bbox_inches='tight', transparent=False, dpi=300)
    fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight', transparent=False, dpi=300)
    if MOSTRAR_FIGS:
        plt.show()
    plt.close(fig)
    return {'svg': ruta_svg, 'png': ruta_png, 'pdf': ruta_pdf}


def exportar_grafico_barras_24h(
    valores: list | np.ndarray,
    ylabel: str,
    fmt: str,
    carpeta_salida: str,
    nombre_archivo: str,
) -> dict[str, str]:
    horas = list(range(24))
    vals = np.asarray(valores, dtype=float)

    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    barras = ax.bar(horas, vals, color='#2b5c8f', edgecolor='#1d3e61', alpha=0.85, width=0.7, zorder=3)

    min_val = float(np.min(vals)) if len(vals) > 0 else 0.0
    max_val = float(np.max(vals)) if len(vals) > 0 else 1.0
    rango = max(max_val - min_val, 0.05)

    for barra in barras:
        yval = barra.get_height()
        offset = 5 if yval >= 0 else -5
        va = 'bottom' if yval >= 0 else 'top'
        ax.annotate(
            f'{yval:{fmt}}',
            xy=(barra.get_x() + barra.get_width() / 2.0, yval),
            xytext=(0, offset),
            textcoords='offset points',
            ha='center',
            va=va,
            fontsize=10.5,
            color='#333333',
            rotation=45,
        )

    ax.set_xlabel('Hour', fontsize=13.0, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=13.0, labelpad=8)
    ax.set_xticks(horas)
    ax.tick_params(axis='both', labelsize=12.0)

    y_inf = (min_val - rango * 0.14) if min_val < 0 else max(0.0, min_val - rango * 0.12)
    y_sup = max_val + rango * 0.25
    ax.set_ylim(y_inf, y_sup)
    if y_inf < 0 < y_sup:
        ax.axhline(0.0, color='#333333', linewidth=1.0, zorder=2)

    ax.set_xlim(-0.6, 23.6)
    ax.grid(axis='y', linestyle='--', alpha=0.5, color='#cccccc', zorder=0)
    ax.set_axisbelow(True)
    fig.tight_layout()

    return _guardar_figura(fig, carpeta_salida, nombre_archivo)

def exportar_grafico_lp_bidireccional(
    df_dir_a: pd.DataFrame,
    df_dir_b: pd.DataFrame,
    carpeta_salida: str,
    nombre_archivo: str = 'lp_bidireccional_horizontes',
) -> dict[str, str]:
    """Figura comparativa de 2 paneles lado a lado: Dir. A (Demanda -> Prensa) vs. Dir. B (Prensa -> Demanda)."""
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10.8, 5.5),
        gridspec_kw={'width_ratios': [1.38, 1.0]},
    )

    # Panel (a): Demand -> Press
    labels_a = [h[4].replace('\n', ' ') for h in HORIZONTES_LP_DEM_A_PRENSA]
    x_a = np.arange(len(labels_a))
    betas_a = df_dir_a['Beta_24hAvg'].to_numpy(dtype=float)
    ses_a = df_dir_a['SE_24hAvg'].to_numpy(dtype=float)
    pvals_a = df_dir_a['P_24hAvg'].to_numpy(dtype=float)

    axes[0].axhline(0.0, color='black', linewidth=1.0, linestyle='--', zorder=2)
    axes[0].axvline(1.5, color='#888888', linewidth=1.0, linestyle=':', zorder=2)
    for i in range(len(labels_a)):
        es_plac = HORIZONTES_LP_DEM_A_PRENSA[i][0] == 'placebo'
        if es_plac:
            color = '#7f8c8d'
        elif pvals_a[i] < 0.05:
            color = '#1b4f72'
        else:
            color = '#5d8aa8'
        axes[0].errorbar(
            x_a[i],
            betas_a[i],
            yerr=1.96 * ses_a[i],
            fmt='o',
            color=color,
            capsize=4,
            markersize=7,
            linewidth=1.7,
            zorder=3,
        )
    axes[0].set_xticks(x_a)
    axes[0].set_xticklabels(
        labels_a,
        fontsize=13.5,
        rotation=40,
        ha='right',
        rotation_mode='anchor',
    )
    axes[0].tick_params(axis='y', labelsize=14.5)
    axes[0].set_xlabel('(a)', fontsize=16.5, labelpad=8)
    axes[0].set_ylabel(
        r'Impulse response $\hat{\beta}$' + '\n(SP per +1 GWh, 95% HAC CI)',
        fontsize=15.5,
    )
    axes[0].grid(axis='y', linestyle='--', alpha=0.45, zorder=0)

    # Panel (b): Press -> Demand
    labels_b = [h[3].replace('\n', ' ') for h in HORIZONTES_LP_PRENSA_A_DEM]
    x_b = np.arange(len(labels_b))
    thetas_b = df_dir_b['Th_24hAvg'].to_numpy(dtype=float)
    ses_b = df_dir_b['SE_24hAvg'].to_numpy(dtype=float)
    pvals_b = df_dir_b['P_24hAvg'].to_numpy(dtype=float)

    axes[1].axhline(0.0, color='black', linewidth=1.0, linestyle='--', zorder=2)
    for i in range(len(labels_b)):
        color = '#a04000' if pvals_b[i] < 0.05 else '#c75b12'
        axes[1].errorbar(
            x_b[i],
            thetas_b[i],
            yerr=1.96 * ses_b[i],
            fmt='s',
            color=color,
            capsize=4,
            markersize=7,
            linewidth=1.7,
            zorder=3,
        )
    axes[1].set_xticks(x_b)
    axes[1].set_xticklabels(
        labels_b,
        fontsize=13.5,
        rotation=40,
        ha='right',
        rotation_mode='anchor',
    )
    axes[1].tick_params(axis='y', labelsize=14.5)
    axes[1].set_xlabel('(b)', fontsize=16.5, labelpad=8)
    axes[1].set_ylabel(
        r'Impulse response $\hat{\theta}$' + '\n(MWh per SP, 95% HAC CI)',
        fontsize=15.5,
    )
    axes[1].grid(axis='y', linestyle='--', alpha=0.45, zorder=0)

    fig.tight_layout(w_pad=2.0)
    fig.align_xlabels(axes)
    return _guardar_figura(fig, carpeta_salida, nombre_archivo)

def exportar_grafico_estabilidad_anual_loyo(
    df_anual: pd.DataFrame,
    df_loyo: pd.DataFrame,
    carpeta_salida: str,
    nombre_archivo: str = 'lp_estabilidad_anual_loyo',
) -> dict[str, str]:
    """Figura de 2 paneles: estabilidad año por año y Leave-One-Year-Out para Sem +3-4 y Mes +1."""
    horizontes_plot = [
        ('Sem +3-4 [+15,+28]', 'Weeks +3–4 [+15, +28]', '#1b4f72', 'o', -0.14),
        ('Mes +1 [+1, +30]',   'Month +1 [+1, +30]',    '#c75b12', 's',  0.14),
    ]
    anios = sorted(df_anual['Anio'].unique().tolist())
    x = np.arange(len(anios))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for hor_key, hor_lbl, color, marker, dx in horizontes_plot:
        sub_a = df_anual[df_anual['Horizonte'] == hor_key].sort_values('Anio')
        sub_l = df_loyo[df_loyo['Horizonte'] == hor_key].copy()
        sub_l['Anio_out'] = sub_l['Excluido'].str.replace('sin ', '', regex=False).astype(int)
        sub_l = sub_l.sort_values('Anio_out')

        axes[0].errorbar(
            x + dx,
            sub_a['Beta_24hAvg'].to_numpy(dtype=float),
            yerr=1.96 * sub_a['SE_24hAvg'].to_numpy(dtype=float),
            fmt=marker,
            color=color,
            capsize=4,
            markersize=6.5,
            linewidth=1.6,
            label=hor_lbl,
            zorder=3,
        )
        axes[1].errorbar(
            x + dx,
            sub_l['Beta_24hAvg'].to_numpy(dtype=float),
            yerr=1.96 * sub_l['SE_24hAvg'].to_numpy(dtype=float),
            fmt=marker,
            color=color,
            capsize=4,
            markersize=6.5,
            linewidth=1.6,
            label=hor_lbl,
            zorder=3,
        )

    for ax_i, etiqueta_panel, xlabels in [
        (axes[0], '(a)', [str(a) for a in anios]),
        (axes[1], '(b)', [f'Excl.\n{a}' for a in anios]),
    ]:
        ax_i.axhline(0.0, color='black', linewidth=1.0, linestyle='--', zorder=2)
        ax_i.set_xticks(x)
        ax_i.set_xticklabels(xlabels, fontsize=14.0)
        ax_i.tick_params(axis='y', labelsize=14.0)
        ax_i.set_xlabel(etiqueta_panel, fontsize=16.0, labelpad=8)
        ax_i.grid(axis='y', linestyle='--', alpha=0.45, zorder=0)

    axes[1].legend(loc='upper right', fontsize=13.0)
    axes[0].set_ylabel(r'$\hat{\beta}$' + '\n(SP per +1 GWh, 95% HAC CI)', fontsize=15.0)
    fig.tight_layout(w_pad=1.8)
    fig.align_xlabels(axes)
    return _guardar_figura(fig, carpeta_salida, nombre_archivo)


def cargar_modelos_horarios(carpeta_modelos: str, nombre_modelo: str) -> dict[int, object]:
    modelos = {}
    for hora in range(24):
        ruta = os.path.join(carpeta_modelos, f'{nombre_modelo}_{hora}.joblib')
        if not os.path.exists(ruta):
            raise FileNotFoundError(
                f'Falta el modelo horario: {ruta}\n'
                'Ejecuta primero scripts/07_entrenar_doubleml.py para esta variante.'
            )
        modelos[hora] = joblib.load(ruta)
    return modelos


def analizar_frecuencia_base(
    modelos_base: dict[int, object],
    col_sentimiento: str,
    frecuencia: str,
    carpeta_salida: str,
    ruta_sentimiento: str | None = None,
    exportar_graficas: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict, list[str]]:
    maxlags = MAXLAGS_HAC[frecuencia]
    filas_dml = []
    filas_dm = []
    filas_r2 = []

    r2_dem_horas = []
    r2_sent_horas = []
    dm_pvals = []

    fechas_horas: list[pd.DatetimeIndex] = []
    demanda_real_horas: list[np.ndarray] = []
    sentimiento_real_horas: list[np.ndarray] = []
    residuos_y_horas: list[np.ndarray] = []
    residuos_d_horas: list[np.ndarray] = []

    for hora in range(24):
        dml_plr = modelos_base[hora]
        df_interno = dml_plr._dml_data.data
        rango_fechas = df_interno.index
        d_cols = dml_plr._dml_data.d_cols

        if col_sentimiento not in d_cols:
            raise ValueError(f"La columna '{col_sentimiento}' no existe en d_cols: {d_cols}")
        idx_col = d_cols.index(col_sentimiento)

        demanda_real = df_interno[dml_plr._dml_data.y_col].values
        sentimiento_real = df_interno[col_sentimiento].values
        demanda_prevista = dml_plr.predictions['ml_l'][:, 0, idx_col]
        sentimiento_previsto = dml_plr.predictions['ml_m'][:, 0, idx_col]

        residuos_Y = demanda_real - demanda_prevista
        residuos_D = sentimiento_real - sentimiento_previsto

        fechas_horas.append(rango_fechas)
        demanda_real_horas.append(np.asarray(demanda_real, dtype=float))
        sentimiento_real_horas.append(np.asarray(sentimiento_real, dtype=float))
        residuos_y_horas.append(np.asarray(residuos_Y, dtype=float))
        residuos_d_horas.append(np.asarray(residuos_D, dtype=float))

        controles_nivel = _construir_controles_nivel(rango_fechas, AJUSTE_NIVEL_RESIDUOS)
        X_reg = residuos_D.reshape(-1, 1)
        if controles_nivel is not None:
            X_reg = np.column_stack([X_reg, controles_nivel])

        # Inferencia DML con matriz de covarianzas HAC (Newey-West)
        modelo_hac = sm.OLS(residuos_Y, X_reg).fit(
            cov_type='HAC', cov_kwds={'maxlags': maxlags}
        )
        theta = float(modelo_hac.params[0])
        ci_h = modelo_hac.conf_int(alpha=ALFA_IC)

        filas_dml.append({
            'Hour': f'{hora:02d}:00',
            'Theta': theta,
            'SE (HAC)': float(modelo_hac.bse[0]),
            'CI95_low (HAC)': float(ci_h[0, 0]),
            'CI95_high (HAC)': float(ci_h[0, 1]),
            'Z-stat (HAC)': float(modelo_hac.tvalues[0]),
            'P-val (HAC)': float(modelo_hac.pvalues[0]),
        })

        residuos_D_eval = _centrar_residuos(residuos_D, rango_fechas, AJUSTE_NIVEL_RESIDUOS)
        demanda_prevista_final = demanda_prevista + theta * residuos_D_eval
        mape_sin = float(np.mean(np.abs(demanda_real - demanda_prevista) / demanda_real) * 100.0)
        mape_con = float(np.mean(np.abs(demanda_real - demanda_prevista_final) / demanda_real) * 100.0)

        dm_stat, p_val_dm = _dm_test_seguro(
            demanda_real,
            demanda_prevista,
            demanda_prevista_final,
        )
        dm_pvals.append(p_val_dm)
        filas_dm.append({
            'Hour': f'{hora:02d}:00',
            'MAPE (%) without sentiment': mape_sin,
            'MAPE (%) with sentiment': mape_con,
            'MAPE (%) reduction': mape_sin - mape_con,
            'DM-stat': dm_stat,
            'P-value DM': p_val_dm,
        })

        r2_dem = float(r2_score(demanda_real, demanda_prevista))
        r2_sent = float(r2_score(sentimiento_real, sentimiento_previsto))
        r2_dem_horas.append(r2_dem)
        r2_sent_horas.append(r2_sent)
        filas_r2.append({
            'Hour': f'{hora:02d}:00',
            'R2_demanda_ml_l': r2_dem,
            'R2_sentimiento_ml_m': r2_sent,
        })

    # Ajuste FDR sobre los 24 contrastes horarios de DML y Diebold-Mariano
    df_dml = pd.DataFrame(filas_dml)
    q_dml, sig_dml = aplicar_fdr(df_dml['P-val (HAC)'].values)
    df_dml['Q-val (FDR)'] = q_dml
    df_dml['Sig (5%)'] = np.where(sig_dml, '*', '')

    df_dm = pd.DataFrame(filas_dm)
    q_dm, sig_dm = aplicar_fdr(np.array(dm_pvals))
    df_dm['Q-val DM (FDR)'] = q_dm
    df_dm['Sig DM (5%)'] = np.where(sig_dm, '*', '')

    df_r2 = pd.DataFrame(filas_r2)

    # Estimación DML agrupada de 24 horas (24hAvg) con IC 95% HAC (Newey-West)
    fechas_ref = fechas_horas[0]
    if not all(fechas_horas[h].equals(fechas_ref) for h in range(1, 24)):
        raise ValueError(
            f'Las 24 horas no comparten el mismo índice de fechas para {frecuencia}; '
            'no se puede construir el residuo medio diario 24hAvg.'
        )

    d_comun_24h = all(
        np.allclose(residuos_d_horas[h], residuos_d_horas[0], atol=1e-12)
        for h in range(1, 24)
    )
    residuos_y_24h_avg = np.mean(np.column_stack(residuos_y_horas), axis=1)
    residuos_d_24h_avg = (
        residuos_d_horas[0]
        if d_comun_24h
        else np.mean(np.column_stack(residuos_d_horas), axis=1)
    )

    controles_24h = _construir_controles_nivel(fechas_ref, AJUSTE_NIVEL_RESIDUOS)
    X_reg_24h = residuos_d_24h_avg.reshape(-1, 1)
    if controles_24h is not None:
        X_reg_24h = np.column_stack([X_reg_24h, controles_24h])

    modelo_hac_24h = sm.OLS(residuos_y_24h_avg, X_reg_24h).fit(
        cov_type='HAC', cov_kwds={'maxlags': maxlags}
    )
    theta_24h = float(modelo_hac_24h.params[0])
    se_24h = float(modelo_hac_24h.bse[0])
    z_24h = float(modelo_hac_24h.tvalues[0])
    p_24h = float(modelo_hac_24h.pvalues[0])
    ci_24h = modelo_hac_24h.conf_int(alpha=ALFA_IC)
    ci95_24h_low = float(ci_24h[0, 0])
    ci95_24h_high = float(ci_24h[0, 1])

    mean_theta_24h = float(df_dml['Theta'].mean())
    coincide_media_horaria = bool(np.isclose(theta_24h, mean_theta_24h, rtol=1e-6, atol=1e-6))
    if d_comun_24h and not coincide_media_horaria:
        raise AssertionError(
            f'Inconsistencia algebraica en DML 24hAvg ({frecuencia}): '
            f'theta_24h={theta_24h:.6f} != mean(theta_h)={mean_theta_24h:.6f}'
        )

    dml_24h_avg = {
        'N': int(len(fechas_ref)),
        'Theta': theta_24h,
        'SE (HAC)': se_24h,
        'CI95_low (HAC)': ci95_24h_low,
        'CI95_high (HAC)': ci95_24h_high,
        'Z-stat (HAC)': z_24h,
        'P-val (HAC)': p_24h,
        'mean_theta_24h': mean_theta_24h,
        'd_comun_24h': bool(d_comun_24h),
        'coincide_media_horaria': coincide_media_horaria,
    }

    # Envolvente de los 24 IC 95% HAC horarios
    idx_env_low = int(df_dml['CI95_low (HAC)'].idxmin())
    idx_env_high = int(df_dml['CI95_high (HAC)'].idxmax())
    env_ci95_low = float(df_dml.loc[idx_env_low, 'CI95_low (HAC)'])
    hora_env_low = str(df_dml.loc[idx_env_low, 'Hour'])
    env_ci95_high = float(df_dml.loc[idx_env_high, 'CI95_high (HAC)'])
    hora_env_high = str(df_dml.loc[idx_env_high, 'Hour'])
    anchuras_ic = df_dml['CI95_high (HAC)'] - df_dml['CI95_low (HAC)']

    envolvente_ic95_horario = {
        'env_ci95_low': env_ci95_low,
        'hora_env_low': hora_env_low,
        'env_ci95_high': env_ci95_high,
        'hora_env_high': hora_env_high,
        'anchura_mediana_ic95': float(anchuras_ic.median()),
        'anchura_media_ic95': float(anchuras_ic.mean()),
    }

    # Traducción estandarizada (% de demanda horaria media por choque de +1 SD en sentimiento)
    demanda_media_24h_mwh = float(np.mean(np.column_stack(demanda_real_horas)))
    sent_real_comun = all(
        np.allclose(sentimiento_real_horas[h], sentimiento_real_horas[0], atol=1e-12)
        for h in range(1, 24)
    )
    sent_real_ref = (
        sentimiento_real_horas[0]
        if sent_real_comun
        else np.mean(np.column_stack(sentimiento_real_horas), axis=1)
    )
    sd_sent_eval = float(np.std(sent_real_ref, ddof=1))
    sd_sent_tabla3 = _obtener_sd_sentimiento_serie_completa(ruta_sentimiento, col_sentimiento)

    estandarizado_eval = _construir_bloque_estandarizado(
        theta_24h=theta_24h,
        ci95_24h_low=ci95_24h_low,
        ci95_24h_high=ci95_24h_high,
        env_ci95_low=env_ci95_low,
        env_ci95_high=env_ci95_high,
        sd_sentimiento=sd_sent_eval,
        demanda_media_mwh=demanda_media_24h_mwh,
    )
    estandarizado_tabla3 = (
        _construir_bloque_estandarizado(
            theta_24h=theta_24h,
            ci95_24h_low=ci95_24h_low,
            ci95_24h_high=ci95_24h_high,
            env_ci95_low=env_ci95_low,
            env_ci95_high=env_ci95_high,
            sd_sentimiento=sd_sent_tabla3,
            demanda_media_mwh=demanda_media_24h_mwh,
        )
        if sd_sent_tabla3 is not None
        else None
    )

    rutas_r2_dem = (
        exportar_grafico_barras_24h(
            r2_dem_horas, r'$R^2$', '.3f', carpeta_salida, f'{NOMBRE_MODELO_BASE}_R2_demanda_{frecuencia}'
        )
        if exportar_graficas
        else {}
    )

    fmt_dml = {
        'Theta': '{:.2f}'.format,
        'SE (HAC)': '{:.2f}'.format,
        'CI95_low (HAC)': '{:.2f}'.format,
        'CI95_high (HAC)': '{:.2f}'.format,
        'Z-stat (HAC)': '{:.2f}'.format,
        'P-val (HAC)': '{:.4f}'.format,
        'Q-val (FDR)': '{:.4f}'.format,
    }
    media_r2_dem = float(np.mean(r2_dem_horas))
    media_r2_sent = float(np.mean(r2_sent_horas))

    lineas_ic = [
        f'\n--- Acotación de magnitud (IC 95% Newey-West HAC, maxlags={maxlags}) ---',
        f'DML agrupado 24hAvg : Theta = {theta_24h:.2f} MWh/SP | SE = {se_24h:.2f} | '
        f'IC 95% = [{ci95_24h_low:.2f}, {ci95_24h_high:.2f}] MWh/SP | '
        f'Z = {z_24h:.2f}, P = {p_24h:.4f} (media 24h = {mean_theta_24h:.2f})',
        f'Envolvente 24h      : [{env_ci95_low:.2f} ({hora_env_low}), {env_ci95_high:.2f} ({hora_env_high})] MWh/SP | '
        f'anchura mediana = {envolvente_ic95_horario["anchura_mediana_ic95"]:.2f} MWh/SP',
        f'Estandarizado eval  (SD={sd_sent_eval:.4f} SP, carga media={demanda_media_24h_mwh:.1f} MWh): '
        f'24hAvg IC 95% = [{estandarizado_eval["ci95_24h_low_pct_por_1sd"]:+.3f}%, '
        f'{estandarizado_eval["ci95_24h_high_pct_por_1sd"]:+.3f}%] | '
        f'Envolvente = [{estandarizado_eval["env_ci95_low_pct_por_1sd"]:+.3f}%, '
        f'{estandarizado_eval["env_ci95_high_pct_por_1sd"]:+.3f}%] de carga por +1 SD',
    ]
    if estandarizado_tabla3 is not None:
        lineas_ic.append(
            f'Estandarizado 19-25 (SD={sd_sent_tabla3:.4f} SP, Tabla 3): '
            f'24hAvg IC 95% = [{estandarizado_tabla3["ci95_24h_low_pct_por_1sd"]:+.3f}%, '
            f'{estandarizado_tabla3["ci95_24h_high_pct_por_1sd"]:+.3f}%] | '
            f'Envolvente = [{estandarizado_tabla3["env_ci95_low_pct_por_1sd"]:+.3f}%, '
            f'{estandarizado_tabla3["env_ci95_high_pct_por_1sd"]:+.3f}%] de carga por +1 SD'
        )

    lineas = [
        f'===== DML HAC + FDR ({NOMBRE_MODELO_BASE.upper()}) - FRECUENCIA {frecuencia} '
        f'(maxlags={maxlags}, nivel={AJUSTE_NIVEL_RESIDUOS}) =====',
        df_dml.to_string(index=False, formatters=fmt_dml),
        f'Horas significativas (FDR < {ALFA_FDR}): {int(sig_dml.sum())}/24 '
        f'(min q = {float(q_dml.min()):.4f})',
        f'Media R² demanda (ml_l): {media_r2_dem:.4f} | Media R² sentimiento (ml_m): {media_r2_sent:.4f}',
        *lineas_ic,
        f'\n--- Mejora predictiva y test de Diebold-Mariano ({frecuencia}) ---',
        df_dm.to_string(index=False, float_format='{:.4f}'.format),
        '===========================================================================\n',
    ]

    tablas = {
        f'dml_hac_fdr_{frecuencia}': df_dml,
        f'diebold_mariano_{frecuencia}': df_dm,
        f'r2_fuera_muestra_{frecuencia}': df_r2,
    }
    resumen = {
        'maxlags_hac': maxlags,
        'ajuste_nivel_residuos': AJUSTE_NIVEL_RESIDUOS,
        'horas_significativas_fdr': int(sig_dml.sum()),
        'min_q_fdr': float(q_dml.min()),
        'horas_dm_significativas_fdr': int(sig_dm.sum()),
        'min_q_dm_fdr': float(q_dm.min()),
        'media_r2_demanda': media_r2_dem,
        'media_r2_sentimiento': media_r2_sent,
        'media_reduccion_mape_pct': float(df_dm['MAPE (%) reduction'].mean()),
        'dml_24h_avg': dml_24h_avg,
        'envolvente_ic95_horario': envolvente_ic95_horario,
        'estandarizado_pct_carga': {
            'ventana_eval': estandarizado_eval,
            'serie_2019_2025_tabla3': estandarizado_tabla3,
        },
        'dml_horario': df_dml.to_dict(orient='records'),
        'diebold_mariano_horario': df_dm.to_dict(orient='records'),
        'graficas': {'r2_demanda': rutas_r2_dem} if rutas_r2_dem else {},
    }
    return tablas, resumen, lineas


def analizar_efecto_tipos_dia(
    modelos_base: dict[int, object],
    col_sentimiento: str,
    frecuencia: str,
    carpeta_salida: str,
) -> tuple[pd.DataFrame, dict, list[str]]:
    maxlags = MAXLAGS_HAC[frecuencia]
    theta_wd, se_wd, p_wd = [], [], []
    theta_we, se_we, p_we = [], [], []
    wald_chi2, wald_p = [], []

    for hora in range(24):
        dml_plr = modelos_base[hora]
        df_interno = dml_plr._dml_data.data
        rango_fechas = df_interno.index
        idx_col = dml_plr._dml_data.d_cols.index(col_sentimiento)

        demanda_real = df_interno[dml_plr._dml_data.y_col].values
        sentimiento_real = df_interno[col_sentimiento].values
        demanda_prevista = dml_plr.predictions['ml_l'][:, 0, idx_col]
        sentimiento_previsto = dml_plr.predictions['ml_m'][:, 0, idx_col]

        residuos_Y = demanda_real - demanda_prevista
        residuos_D = sentimiento_real - sentimiento_previsto
        residuos_D_adj = _centrar_residuos(residuos_D, rango_fechas, AJUSTE_NIVEL_RESIDUOS)

        es_wd = (rango_fechas.dayofweek < 5).astype(float)
        es_we = (rango_fechas.dayofweek >= 5).astype(float)

        X_dias = np.column_stack([residuos_D_adj * es_wd, residuos_D_adj * es_we])
        controles_nivel = _construir_controles_nivel(rango_fechas, AJUSTE_NIVEL_RESIDUOS)
        if controles_nivel is not None:
            X_dias = np.column_stack([X_dias, controles_nivel])

        mod_dias = sm.OLS(residuos_Y, X_dias).fit(
            cov_type='HAC', cov_kwds={'maxlags': maxlags}
        )

        theta_wd.append(float(mod_dias.params[0]))
        se_wd.append(float(mod_dias.bse[0]))
        p_wd.append(float(mod_dias.pvalues[0]))
        theta_we.append(float(mod_dias.params[1]))
        se_we.append(float(mod_dias.bse[1]))
        p_we.append(float(mod_dias.pvalues[1]))

        restriccion = np.zeros((1, X_dias.shape[1]), dtype=float)
        restriccion[0, 0] = 1.0
        restriccion[0, 1] = -1.0
        wald = mod_dias.wald_test(restriccion, scalar=True, use_f=False)
        wald_chi2.append(float(wald.statistic))
        wald_p.append(float(wald.pvalue))

    q_todos, _ = aplicar_fdr(p_wd + p_we)
    q_wd, q_we = q_todos[:24], q_todos[24:]
    q_wald, sig_wald = aplicar_fdr(wald_p)

    df_wald = pd.DataFrame({
        'Hour': [f'{h:02d}:00' for h in range(24)],
        'Theta_wd': theta_wd,
        'SE_wd': se_wd,
        'Q_wd': q_wd,
        'Theta_we': theta_we,
        'SE_we': se_we,
        'Q_we': q_we,
        'Diff (wd-we)': np.array(theta_wd) - np.array(theta_we),
        'Wald chi2': wald_chi2,
        'P-val Wald': wald_p,
        'Q-val Wald (FDR)': q_wald,
        'Sig (5%)': np.where(sig_wald, '*', ''),
    })

    lineas = [
        f'=== TEST DE WALD (LABORABLE vs FIN DE SEMANA) - {frecuencia} '
        f'(HAC maxlags={maxlags}, nivel={AJUSTE_NIVEL_RESIDUOS}) ===',
        df_wald.to_string(index=False, float_format='{:.4f}'.format),
        f'Horas con diferencia significativa wd vs. we (FDR < {ALFA_FDR}): {int(sig_wald.sum())}/24',
        '================================================================================\n',
    ]

    resumen = {
        'maxlags_hac': maxlags,
        'ajuste_nivel_residuos': AJUSTE_NIVEL_RESIDUOS,
        'horas_diferencia_significativa_fdr': int(sig_wald.sum()),
        'tabla': df_wald.to_dict(orient='records'),
    }
    return df_wald, resumen, lineas


def analizar_modelo_asimetrico(
    modelos_asim: dict[int, object],
    carpeta_salida: str,
) -> tuple[pd.DataFrame, dict, list[str]]:
    maxlags = MAXLAGS_HAC['mensual']
    theta_pos, se_pos, p_pos = [], [], []
    theta_neg, se_neg, p_neg = [], [], []
    wald_chi2, wald_p = [], []

    for hora in range(24):
        dml_plr = modelos_asim[hora]
        df_interno = dml_plr._dml_data.data
        rango_fechas = df_interno.index
        y_real = df_interno[dml_plr._dml_data.y_col].values
        d_pos_real = df_interno[dml_plr._dml_data.d_cols[0]].values
        d_neg_real = df_interno[dml_plr._dml_data.d_cols[1]].values

        y_hat = dml_plr.predictions['ml_l'][:, 0, 0]
        d_pos_hat = dml_plr.predictions['ml_m'][:, 0, 0]
        d_neg_hat = dml_plr.predictions['ml_m'][:, 0, 1]

        residuos_Y = y_real - y_hat
        residuos_D_pos = d_pos_real - d_pos_hat
        residuos_D_neg = d_neg_real - d_neg_hat

        X_asim = np.column_stack([residuos_D_pos, residuos_D_neg])
        controles_nivel = _construir_controles_nivel(rango_fechas, AJUSTE_NIVEL_RESIDUOS)
        if controles_nivel is not None:
            X_asim = np.column_stack([X_asim, controles_nivel])

        mod_asim = sm.OLS(residuos_Y, X_asim).fit(
            cov_type='HAC', cov_kwds={'maxlags': maxlags}
        )

        theta_pos.append(float(mod_asim.params[0]))
        se_pos.append(float(mod_asim.bse[0]))
        p_pos.append(float(mod_asim.pvalues[0]))
        theta_neg.append(float(mod_asim.params[1]))
        se_neg.append(float(mod_asim.bse[1]))
        p_neg.append(float(mod_asim.pvalues[1]))

        restriccion = np.zeros((1, X_asim.shape[1]), dtype=float)
        restriccion[0, 0] = 1.0
        restriccion[0, 1] = -1.0
        wald = mod_asim.wald_test(restriccion, scalar=True, use_f=False)
        wald_chi2.append(float(wald.statistic))
        wald_p.append(float(wald.pvalue))

    q_todos, sig_todos = aplicar_fdr(p_pos + p_neg)
    q_pos, q_neg = q_todos[:24], q_todos[24:]
    q_wald, sig_wald = aplicar_fdr(wald_p)

    df_asim = pd.DataFrame({
        'Hour': [f'{h:02d}:00' for h in range(24)],
        'Theta_pos': theta_pos,
        'SE_pos': se_pos,
        'Q_pos': q_pos,
        'Theta_neg': theta_neg,
        'SE_neg': se_neg,
        'Q_neg': q_neg,
        'Diff (pos-neg)': np.array(theta_pos) - np.array(theta_neg),
        'Wald chi2': wald_chi2,
        'P_Wald': wald_p,
        'Q_Wald (FDR)': q_wald,
        'Asim (5%)': np.where(sig_wald, '*', ''),
    })

    fmt_asim = {
        'Theta_pos': '{:.2f}'.format,
        'SE_pos': '{:.2f}'.format,
        'Q_pos': '{:.4f}'.format,
        'Theta_neg': '{:.2f}'.format,
        'SE_neg': '{:.2f}'.format,
        'Q_neg': '{:.4f}'.format,
        'Diff (pos-neg)': '{:.2f}'.format,
        'Wald chi2': '{:.2f}'.format,
        'P_Wald': '{:.4f}'.format,
        'Q_Wald (FDR)': '{:.4f}'.format,
    }

    lineas = [
        f'=== RESUMEN ASIMÉTRICO CONJUNTO + WALD HAC ({NOMBRE_MODELO_ASIM.upper()}, '
        f'maxlags={maxlags}, nivel={AJUSTE_NIVEL_RESIDUOS}) ===',
        df_asim.to_string(index=False, formatters=fmt_asim),
        f'Horas significativas: Pos={int(sig_todos[:24].sum())}/24 | '
        f'Neg={int(sig_todos[24:].sum())}/24 | Asimetría Wald={int(sig_wald.sum())}/24',
        '=====================================================================================\n',
    ]

    resumen = {
        'maxlags_hac': maxlags,
        'ajuste_nivel_residuos': AJUSTE_NIVEL_RESIDUOS,
        'horas_sig_pos_fdr': int(sig_todos[:24].sum()),
        'horas_sig_neg_fdr': int(sig_todos[24:].sum()),
        'horas_asimetria_significativa_fdr': int(sig_wald.sum()),
        'tabla': df_asim.to_dict(orient='records'),
    }
    return df_asim, resumen, lineas


def _ajustar_regresion_lp_dir_a(
    y_target: pd.Series,
    ry_gwh: pd.Series,
    s_dia_t: pd.Series,
    idx_eval_cont: pd.DatetimeIndex,
    es_placebo: bool,
    maxlags: int,
    modo_controles: str,
    mask_fechas: np.ndarray | None = None,
) -> tuple[float, float, float, float, int]:
    """
    Estima la Proyección Local de Jordà Dirección A (Spec A2: Demanda_t -> Prensa futura):
    controla por persistencia de demanda (t-1, [t-7, t-2], [t-30, t-8]), sentimiento
    contemporáneo y pasado (s_t, [t-7, t-1], [t-30, t-8] en horizontes futuros) y
    controles de nivel/tendencia.
    """
    datos = {
        'y': y_target,
        'x': ry_gwh,
        'y_l1': ry_gwh.shift(1),
        'y_l2_7': _ventana_pasada_media(ry_gwh, 2, 7),
        'y_l8_30': _ventana_pasada_media(ry_gwh, 8, 30),
    }
    cols_x = ['x', 'y_l1', 'y_l2_7', 'y_l8_30']

    if not es_placebo:
        datos['s_0'] = s_dia_t.reindex(idx_eval_cont)
        datos['s_1_7'] = _ventana_pasada_media(s_dia_t, 1, 7).reindex(idx_eval_cont)
        datos['s_8_30'] = _ventana_pasada_media(s_dia_t, 8, 30).reindex(idx_eval_cont)
        cols_x.extend(['s_0', 's_1_7', 's_8_30'])

    df_reg = pd.DataFrame(datos, index=idx_eval_cont)
    if mask_fechas is not None:
        df_reg = df_reg.loc[mask_fechas]
    df_reg = df_reg.dropna()

    controles = _construir_controles_nivel(df_reg.index, modo_controles)
    X = df_reg[cols_x].to_numpy(dtype=float)
    if controles is not None:
        X = np.column_stack([X, controles])

    mod = sm.OLS(df_reg['y'].to_numpy(dtype=float), X).fit(
        cov_type='HAC', cov_kwds={'maxlags': maxlags}
    )
    return (
        float(mod.params[0]),
        float(mod.bse[0]),
        float(mod.tvalues[0]),
        float(mod.pvalues[0]),
        int(len(df_reg)),
    )


def analizar_direccion_causal_lp(
    modelos_base: dict[int, object],
    ruta_sentimiento: str,
    carpeta_salida: str,
    exportar_graficas: bool = True,
) -> tuple[dict[str, pd.DataFrame], dict, list[str]]:
    """
    Ejecuta el módulo completo de dirección causal mediante Proyecciones Locales de Jordà:
      - Dirección A (Demanda -> Prensa, Spec A2) con placebos pasados y perfiles horarios 24h
      - Dirección B (Prensa semanal ortogonalizada -> Demanda futura)
      - Estabilidad año por año (2021-2025) y Leave-One-Year-Out (LOYO)
    """
    if not (os.path.exists(ruta_sentimiento) and os.path.getsize(ruta_sentimiento) > 0):
        raise FileNotFoundError(
            f'No se encontró el archivo de sentimiento necesario para Proyecciones Locales: {ruta_sentimiento}'
        )

    # 1. Extraer residuos horarios de demanda y de sentimiento semanal sobre calendario diario contiguo
    idx_eval_raw = modelos_base[0]._dml_data.data.index
    idx_eval_cont = pd.date_range(start=idx_eval_raw.min(), end=idx_eval_raw.max(), freq='D')

    col_sem = COLUMNA_SEGUN_FRECUENCIA['semanal']
    d_cols_ref = modelos_base[0]._dml_data.d_cols
    if col_sem not in d_cols_ref:
        raise ValueError(f"La columna '{col_sem}' no existe en los modelos para Jordà LP: {d_cols_ref}")
    idx_sem = d_cols_ref.index(col_sem)

    res_y_cont: dict[int, pd.Series] = {}
    res_d_sem_cont: dict[int, pd.Series] = {}
    for hora in range(24):
        dml_plr = modelos_base[hora]
        df_int = dml_plr._dml_data.data
        y_real = df_int[dml_plr._dml_data.y_col].to_numpy(dtype=float)
        y_hat = dml_plr.predictions['ml_l'][:, 0, idx_sem]
        res_y_cont[hora] = pd.Series(y_real - y_hat, index=df_int.index).reindex(idx_eval_cont)

        d_sem_real = df_int[col_sem].to_numpy(dtype=float)
        d_sem_hat = dml_plr.predictions['ml_m'][:, 0, idx_sem]
        res_d_sem_cont[hora] = pd.Series(d_sem_real - d_sem_hat, index=df_int.index).reindex(idx_eval_cont)

    ry_avg_mwh = pd.concat(res_y_cont.values(), axis=1).mean(axis=1)
    ry_avg_gwh = ry_avg_mwh / 1000.0
    rd_sem_avg = pd.concat(res_d_sem_cont.values(), axis=1).mean(axis=1)

    # 2. Cargar serie diaria completa y alinear al día natural t
    df_sent_full = leer_csv_con_fechas(ruta_sentimiento).sort_index()
    s_diario_raw = df_sent_full[COLUMNA_SEGUN_FRECUENCIA['diario']].asfreq('D')
    s_mensual_full = df_sent_full[COLUMNA_SEGUN_FRECUENCIA['mensual']].asfreq('D')
    desfase_d = _detectar_desfase_diario(s_diario_raw, s_mensual_full)
    s_dia_t = s_diario_raw.shift(-1) if desfase_d == -1 else s_diario_raw.copy()
    etiq_desfase = 't-1 (aplicado shift(-1) -> día natural t)' if desfase_d == -1 else 'día natural t'

    # 3. Dirección A (Demanda -> Prensa, Spec A2)
    filas_dir_a = []
    tablas_horarias_a: dict[str, pd.DataFrame] = {}

    for tipo, h1, h2, etiq, _, maxlags in HORIZONTES_LP_DEM_A_PRENSA:
        es_plac = (tipo == 'placebo')
        y_target = (
            _ventana_pasada_media(s_dia_t, h1, h2).reindex(idx_eval_cont)
            if es_plac
            else _ventana_futura_media(s_dia_t, h1, h2).reindex(idx_eval_cont)
        )

        b_avg, se_avg, z_avg, p_avg, n_obs = _ajustar_regresion_lp_dir_a(
            y_target=y_target,
            ry_gwh=ry_avg_gwh,
            s_dia_t=s_dia_t,
            idx_eval_cont=idx_eval_cont,
            es_placebo=es_plac,
            maxlags=maxlags,
            modo_controles=AJUSTE_NIVEL_RESIDUOS,
        )

        filas_h = []
        for hora in range(24):
            bh, seh, zh, ph, _ = _ajustar_regresion_lp_dir_a(
                y_target=y_target,
                ry_gwh=res_y_cont[hora] / 1000.0,
                s_dia_t=s_dia_t,
                idx_eval_cont=idx_eval_cont,
                es_placebo=es_plac,
                maxlags=maxlags,
                modo_controles=AJUSTE_NIVEL_RESIDUOS,
            )
            filas_h.append({
                'Hour': f'{hora:02d}:00',
                'Beta': bh,
                'SE (HAC)': seh,
                'Z-stat (HAC)': zh,
                'P-val (HAC)': ph,
            })

        df_h = pd.DataFrame(filas_h)
        q_h, sig_h = aplicar_fdr(df_h['P-val (HAC)'].to_numpy(dtype=float))
        df_h['Q-val (FDR)'] = q_h
        df_h['Sig (5%)'] = np.where(sig_h, '*', '')

        if not es_plac and (h1, h2) == (15, 28):
            tablas_horarias_a['sem3_4'] = df_h
        elif not es_plac and (h1, h2) == (1, 30):
            tablas_horarias_a['mes1'] = df_h

        filas_dir_a.append({
            'Horizonte': etiq,
            'Tipo': tipo,
            'N': n_obs,
            'Beta_24hAvg': b_avg,
            'SE_24hAvg': se_avg,
            'Z_24hAvg': z_avg,
            'P_24hAvg': p_avg,
            'Pos/24': f"{int((df_h['Beta'] > 0).sum())}/24",
            'Sig_p05': f"{int((df_h['P-val (HAC)'] < 0.05).sum())}/24",
            'Sig_FDR': f"{int(sig_h.sum())}/24",
            'min_q': float(q_h.min()),
            'b_08h': float(df_h.loc[8, 'Beta']),
            'q_08h': float(df_h.loc[8, 'Q-val (FDR)']),
            'b_19h': float(df_h.loc[19, 'Beta']),
            'q_19h': float(df_h.loc[19, 'Q-val (FDR)']),
        })

    df_dir_a = pd.DataFrame(filas_dir_a)

    # 4. Dirección B (Prensa semanal ortogonalizada -> Demanda futura)
    s_past_prev = _ventana_pasada_media(s_dia_t, 7, 30).reindex(idx_eval_cont)
    filas_dir_b = []

    for h1, h2, etiq, _, maxlags in HORIZONTES_LP_PRENSA_A_DEM:
        df_m = pd.DataFrame({
            'y': _ventana_futura_media(ry_avg_mwh, h1, h2),
            'x': rd_sem_avg,
            'y1': _ventana_pasada_media(ry_avg_mwh, 0, 6),
            'y2': _ventana_pasada_media(ry_avg_mwh, 7, 13),
            'sp': s_past_prev,
        }, index=idx_eval_cont).dropna()
        controles_m = _construir_controles_nivel(df_m.index, AJUSTE_NIVEL_RESIDUOS)
        X_m = df_m[['x', 'y1', 'y2', 'sp']].to_numpy(dtype=float)
        if controles_m is not None:
            X_m = np.column_stack([X_m, controles_m])
        mod_m = sm.OLS(df_m['y'].to_numpy(dtype=float), X_m).fit(
            cov_type='HAC', cov_kwds={'maxlags': maxlags}
        )

        thetas_h, pvals_h = [], []
        for hora in range(24):
            ry_h = res_y_cont[hora]
            df_h_b = pd.DataFrame({
                'y': _ventana_futura_media(ry_h, h1, h2),
                'x': res_d_sem_cont[hora],
                'y1': _ventana_pasada_media(ry_h, 0, 6),
                'y2': _ventana_pasada_media(ry_h, 7, 13),
                'sp': s_past_prev,
            }, index=idx_eval_cont).dropna()
            controles_h = _construir_controles_nivel(df_h_b.index, AJUSTE_NIVEL_RESIDUOS)
            X_h = df_h_b[['x', 'y1', 'y2', 'sp']].to_numpy(dtype=float)
            if controles_h is not None:
                X_h = np.column_stack([X_h, controles_h])
            mod_h = sm.OLS(df_h_b['y'].to_numpy(dtype=float), X_h).fit(
                cov_type='HAC', cov_kwds={'maxlags': maxlags}
            )
            thetas_h.append(float(mod_h.params[0]))
            pvals_h.append(float(mod_h.pvalues[0]))

        q_b, sig_b = aplicar_fdr(pvals_h)
        th_arr = np.asarray(thetas_h)
        filas_dir_b.append({
            'Horizonte': etiq,
            'N': int(len(df_m)),
            'Th_24hAvg': float(mod_m.params[0]),
            'SE_24hAvg': float(mod_m.bse[0]),
            'Z_24hAvg': float(mod_m.tvalues[0]),
            'P_24hAvg': float(mod_m.pvalues[0]),
            'Pos/24': f'{int((th_arr > 0).sum())}/24',
            'Sig_p05': f'{int((np.asarray(pvals_h) < 0.05).sum())}/24',
            'Sig_FDR': f'{int(sig_b.sum())}/24',
            'min_q': float(q_b.min()),
            'Th_08h': float(th_arr[8]),
            'q_08h': float(q_b[8]),
            'Th_19h': float(th_arr[19]),
            'q_19h': float(q_b[19]),
        })

    df_dir_b = pd.DataFrame(filas_dir_b)

    # 5. Estabilidad año por año y Leave-One-Year-Out (LOYO) para Dirección A
    anios_eval = sorted(idx_eval_raw.year.unique().tolist())
    filas_anual = []
    filas_loyo = []

    for h1, h2, etiq, maxlags in HORIZONTES_LP_ESTABILIDAD:
        y_target = _ventana_futura_media(s_dia_t, h1, h2).reindex(idx_eval_cont)

        for anio in anios_eval:
            mask_yr = (idx_eval_cont.year == anio)
            b_avg, se_avg, z_avg, p_avg, n_obs = _ajustar_regresion_lp_dir_a(
                y_target=y_target,
                ry_gwh=ry_avg_gwh,
                s_dia_t=s_dia_t,
                idx_eval_cont=idx_eval_cont,
                es_placebo=False,
                maxlags=maxlags,
                modo_controles=AJUSTE_NIVEL_RESIDUOS,
                mask_fechas=mask_yr,
            )
            betas_h, pvals_h = [], []
            for hora in range(24):
                bh, _, _, ph, _ = _ajustar_regresion_lp_dir_a(
                    y_target=y_target,
                    ry_gwh=res_y_cont[hora] / 1000.0,
                    s_dia_t=s_dia_t,
                    idx_eval_cont=idx_eval_cont,
                    es_placebo=False,
                    maxlags=maxlags,
                    modo_controles=AJUSTE_NIVEL_RESIDUOS,
                    mask_fechas=mask_yr,
                )
                betas_h.append(bh)
                pvals_h.append(ph)
            q_yr, sig_yr = aplicar_fdr(pvals_h)
            filas_anual.append({
                'Horizonte': etiq,
                'Anio': int(anio),
                'N': n_obs,
                'Beta_24hAvg': b_avg,
                'SE_24hAvg': se_avg,
                'Z_24hAvg': z_avg,
                'P_24hAvg': p_avg,
                'Pos/24': f'{int((np.asarray(betas_h) > 0).sum())}/24',
                'Sig_p05': f'{int((np.asarray(pvals_h) < 0.05).sum())}/24',
                'Sig_FDR': f'{int(sig_yr.sum())}/24',
                'min_q': float(q_yr.min()),
            })

        if len(anios_eval) >= 2:
            for anio_out in anios_eval:
                mask_lo = (idx_eval_cont.year != anio_out)
                b_avg, se_avg, z_avg, p_avg, n_obs = _ajustar_regresion_lp_dir_a(
                    y_target=y_target,
                    ry_gwh=ry_avg_gwh,
                    s_dia_t=s_dia_t,
                    idx_eval_cont=idx_eval_cont,
                    es_placebo=False,
                    maxlags=maxlags,
                    modo_controles=AJUSTE_NIVEL_RESIDUOS,
                    mask_fechas=mask_lo,
                )
                betas_h, pvals_h = [], []
                for hora in range(24):
                    bh, _, _, ph, _ = _ajustar_regresion_lp_dir_a(
                        y_target=y_target,
                        ry_gwh=res_y_cont[hora] / 1000.0,
                        s_dia_t=s_dia_t,
                        idx_eval_cont=idx_eval_cont,
                        es_placebo=False,
                        maxlags=maxlags,
                        modo_controles=AJUSTE_NIVEL_RESIDUOS,
                        mask_fechas=mask_lo,
                    )
                    betas_h.append(bh)
                    pvals_h.append(ph)
                q_lo, sig_lo = aplicar_fdr(pvals_h)
                filas_loyo.append({
                    'Horizonte': etiq,
                    'Excluido': f'sin {anio_out}',
                    'N': n_obs,
                    'Beta_24hAvg': b_avg,
                    'SE_24hAvg': se_avg,
                    'Z_24hAvg': z_avg,
                    'P_24hAvg': p_avg,
                    'Pos/24': f'{int((np.asarray(betas_h) > 0).sum())}/24',
                    'Sig_p05': f'{int((np.asarray(pvals_h) < 0.05).sum())}/24',
                    'Sig_FDR': f'{int(sig_lo.sum())}/24',
                    'min_q': float(q_lo.min()),
                })

    df_anual = pd.DataFrame(filas_anual)
    df_loyo = pd.DataFrame(filas_loyo)

    # 6. Exportar figuras de publicación (Figuras 4 y 5, solo variante principal)
    if exportar_graficas:
        rutas_fig_bidir = exportar_grafico_lp_bidireccional(
            df_dir_a=df_dir_a,
            df_dir_b=df_dir_b,
            carpeta_salida=carpeta_salida,
            nombre_archivo='lp_bidireccional_horizontes',
        )
        rutas_fig_stab = (
            exportar_grafico_estabilidad_anual_loyo(
                df_anual=df_anual,
                df_loyo=df_loyo,
                carpeta_salida=carpeta_salida,
                nombre_archivo='lp_estabilidad_anual_loyo',
            )
            if not df_loyo.empty
            else {}
        )
    else:
        rutas_fig_bidir = {}
        rutas_fig_stab = {}

    lineas = [
        f'===== PROYECCIONES LOCALES DE JORDÀ BIDIRECCIONALES (nivel={AJUSTE_NIVEL_RESIDUOS}) =====',
        f'Alineación diaria detectada: {etiq_desfase}',
        '\n--- Dirección A: Demanda_t (GWh) -> Prensa futura (SP/+1 GWh), ctrl persistencia Y y prensa pasada ---',
        df_dir_a.to_string(index=False, float_format='{:.4f}'.format),
        '\n--- Perfil horario 24h Dirección A: Sem +3-4 [+15, +28] ---',
        tablas_horarias_a['sem3_4'].to_string(index=False, float_format='{:.4f}'.format),
        '\n--- Dirección B: Prensa semanal ortogonalizada -> Demanda futura (MWh/SP) ---',
        df_dir_b.to_string(index=False, float_format='{:.3f}'.format),
        '\n--- Estabilidad año por año Dirección A ---',
        df_anual.to_string(index=False, float_format='{:.4f}'.format),
        '\n--- Robustez Leave-One-Year-Out (LOYO) Dirección A ---',
        df_loyo.to_string(index=False, float_format='{:.4f}'.format) if not df_loyo.empty else '(requiere >= 2 años)',
        '=========================================================================================\n',
    ]

    tablas = {
        'lp_demanda_a_prensa_resumen': df_dir_a,
        'lp_demanda_a_prensa_horario_sem3_4': tablas_horarias_a['sem3_4'],
        'lp_demanda_a_prensa_horario_mes1': tablas_horarias_a['mes1'],
        'lp_prensa_a_demanda_resumen': df_dir_b,
        'lp_estabilidad_anual': df_anual,
    }
    if not df_loyo.empty:
        tablas['lp_estabilidad_loyo'] = df_loyo

    resumen = {
        'alineacion_diaria': etiq_desfase,
        'ajuste_nivel_residuos': AJUSTE_NIVEL_RESIDUOS,
        'direccion_a_demanda_a_prensa': df_dir_a.to_dict(orient='records'),
        'direccion_a_horario_sem3_4': tablas_horarias_a['sem3_4'].to_dict(orient='records'),
        'direccion_a_horario_mes1': tablas_horarias_a['mes1'].to_dict(orient='records'),
        'direccion_b_prensa_a_demanda': df_dir_b.to_dict(orient='records'),
        'estabilidad_anual': df_anual.to_dict(orient='records'),
        'estabilidad_loyo': df_loyo.to_dict(orient='records'),
        'graficas': (
            {
                'lp_bidireccional_horizontes': rutas_fig_bidir,
                'lp_estabilidad_anual_loyo': rutas_fig_stab,
            }
            if exportar_graficas
            else {}
        ),
    }
    return tablas, resumen, lineas


def _construir_fila_resumen_tabla4(
    frecuencia: str,
    res_base: dict,
    res_dias: dict,
) -> dict:
    """Condensa los indicadores principales de una frecuencia en una fila lista para la Tabla 4."""
    dml_24 = res_base['dml_24h_avg']
    env = res_base['envolvente_ic95_horario']
    est_eval = res_base['estandarizado_pct_carga']['ventana_eval']
    est_19_25 = res_base['estandarizado_pct_carga']['serie_2019_2025_tabla3']

    fila = {
        'Frecuencia': frecuencia,
        'N': dml_24['N'],
        'Maxlags_HAC': res_base['maxlags_hac'],
        'Mean_Theta_24h_MWh_SP': dml_24['mean_theta_24h'],
        'Theta_24hAvg_MWh_SP': dml_24['Theta'],
        'SE_24hAvg_HAC': dml_24['SE (HAC)'],
        'CI95_24hAvg_low_MWh_SP': dml_24['CI95_low (HAC)'],
        'CI95_24hAvg_high_MWh_SP': dml_24['CI95_high (HAC)'],
        'Z_24hAvg_HAC': dml_24['Z-stat (HAC)'],
        'P_24hAvg_HAC': dml_24['P-val (HAC)'],
        'Env_CI95_low_MWh_SP': env['env_ci95_low'],
        'Hora_Env_low': env['hora_env_low'],
        'Env_CI95_high_MWh_SP': env['env_ci95_high'],
        'Hora_Env_high': env['hora_env_high'],
        'Sig_FDR_horas': res_base['horas_significativas_fdr'],
        'Min_Q_FDR': res_base['min_q_fdr'],
        'Mean_MAPE_red_pp': res_base['media_reduccion_mape_pct'],
        'DM_sig_FDR_horas': res_base['horas_dm_significativas_fdr'],
        'Min_Q_DM_FDR': res_base['min_q_dm_fdr'],
        'Wald_wd_we_sig_FDR_horas': res_dias['horas_diferencia_significativa_fdr'],
        'Mean_R2_demanda': res_base['media_r2_demanda'],
        'Mean_R2_sentimiento': res_base['media_r2_sentimiento'],
        'Demanda_media_24h_MWh': est_eval['demanda_media_24h_mwh'],
        'SD_sent_eval': est_eval['sd_sentimiento'],
        'CI95_24hAvg_low_pct_1SD_eval': est_eval['ci95_24h_low_pct_por_1sd'],
        'CI95_24hAvg_high_pct_1SD_eval': est_eval['ci95_24h_high_pct_por_1sd'],
        'Env_CI95_low_pct_1SD_eval': est_eval['env_ci95_low_pct_por_1sd'],
        'Env_CI95_high_pct_1SD_eval': est_eval['env_ci95_high_pct_por_1sd'],
    }
    if est_19_25 is not None:
        fila.update({
            'SD_sent_2019_2025': est_19_25['sd_sentimiento'],
            'CI95_24hAvg_low_pct_1SD_19_25': est_19_25['ci95_24h_low_pct_por_1sd'],
            'CI95_24hAvg_high_pct_1SD_19_25': est_19_25['ci95_24h_high_pct_por_1sd'],
            'Env_CI95_low_pct_1SD_19_25': est_19_25['env_ci95_low_pct_por_1sd'],
            'Env_CI95_high_pct_1SD_19_25': est_19_25['env_ci95_high_pct_por_1sd'],
        })
    else:
        fila.update({
            'SD_sent_2019_2025': np.nan,
            'CI95_24hAvg_low_pct_1SD_19_25': np.nan,
            'CI95_24hAvg_high_pct_1SD_19_25': np.nan,
            'Env_CI95_low_pct_1SD_19_25': np.nan,
            'Env_CI95_high_pct_1SD_19_25': np.nan,
        })
    return fila


def ejecutar_variante(variante: str) -> None:
    es_principal = (variante == 'principal')
    carpeta_modelos = os.path.join(CARPETA_MODELOS_DML, variante)
    carpeta_salida = os.path.join(CARPETA_RESULTADOS, f'econometria_{variante}')
    os.makedirs(carpeta_salida, exist_ok=True)

    print(f'\n################ ANÁLISIS ECONOMÉTRICO ({variante.upper()}) ################')
    print(f'Modelos : {carpeta_modelos}')
    print(f'Salida  : {carpeta_salida}')
    print(f'Nivel   : {AJUSTE_NIVEL_RESIDUOS}\n')

    reporte_lineas: list[str] = [
        f'Variante de sentimiento : {variante}',
        f'Carpeta de modelos      : {carpeta_modelos}',
        f'Nivel FDR (BH)          : {ALFA_FDR}',
        f'Nivel IC (HAC)          : {1.0 - ALFA_IC:.0%}',
        f'Ajuste nivel residuos   : {AJUSTE_NIVEL_RESIDUOS}',
        '',
    ]
    tablas_exportar: dict[str, pd.DataFrame] = {}
    resumen_json: dict = {
        'configuracion': {
            'variante': variante,
            'frecuencias_analizadas': FRECUENCIAS_ANALIZAR if ANALIZAR_VENTANAS else [],
            'analizo_asimetrico': ANALIZAR_ASIMETRICO,
            'analizo_direccion_causal': ANALIZAR_DIRECCION_CAUSAL,
            'alfa_fdr': ALFA_FDR,
            'alfa_ic': ALFA_IC,
            'ajuste_nivel_residuos': AJUSTE_NIVEL_RESIDUOS,
            'maxlags_hac': MAXLAGS_HAC,
        },
        'frecuencias': {},
    }

    modelos_base = None
    if ANALIZAR_VENTANAS or ANALIZAR_DIRECCION_CAUSAL:
        modelos_base = cargar_modelos_horarios(carpeta_modelos, NOMBRE_MODELO_BASE)

    ruta_sent_variante = MAPA_ARCHIVOS_SENTIMIENTO[variante]

    if ANALIZAR_VENTANAS:
        filas_tabla4: list[dict] = []
        for freq in FRECUENCIAS_ANALIZAR:
            if freq not in COLUMNA_SEGUN_FRECUENCIA:
                raise ValueError(
                    f'Frecuencia inválida: "{freq}". Opciones: {list(COLUMNA_SEGUN_FRECUENCIA)}'
                )
            col_sent = COLUMNA_SEGUN_FRECUENCIA[freq]

            tablas_f, res_base, lineas_base = analizar_frecuencia_base(
                modelos_base,
                col_sent,
                freq,
                carpeta_salida,
                ruta_sentimiento=ruta_sent_variante,
                exportar_graficas=(es_principal and freq == 'mensual'),
            )
            tablas_exportar.update(tablas_f)
            reporte_lineas.extend(lineas_base)
            print('\n'.join(lineas_base))

            df_wald_d, res_dias, lineas_dias = analizar_efecto_tipos_dia(
                modelos_base, col_sent, freq, carpeta_salida
            )
            tablas_exportar[f'wald_tipos_dia_{freq}'] = df_wald_d
            reporte_lineas.extend(lineas_dias)
            print('\n'.join(lineas_dias))

            resumen_json['frecuencias'][freq] = {
                'dml_y_dm': res_base,
                'tipos_dia': res_dias,
            }
            filas_tabla4.append(_construir_fila_resumen_tabla4(freq, res_base, res_dias))

        df_tabla4 = pd.DataFrame(filas_tabla4)
        tablas_exportar['dml_resumen_tabla4'] = df_tabla4
        resumen_json['resumen_tabla4'] = df_tabla4.to_dict(orient='records')

        cols_consola_t4 = [
            'Frecuencia',
            'Theta_24hAvg_MWh_SP',
            'CI95_24hAvg_low_MWh_SP',
            'CI95_24hAvg_high_MWh_SP',
            'Env_CI95_low_MWh_SP',
            'Hora_Env_low',
            'Env_CI95_high_MWh_SP',
            'Hora_Env_high',
            'CI95_24hAvg_low_pct_1SD_eval',
            'CI95_24hAvg_high_pct_1SD_eval',
            'CI95_24hAvg_low_pct_1SD_19_25',
            'CI95_24hAvg_high_pct_1SD_19_25',
        ]
        lineas_t4 = [
            f'===== RESUMEN CONSOLIDADO PARA TABLA 4 ({variante.upper()}) =====',
            df_tabla4[cols_consola_t4].to_string(index=False, float_format='{:.3f}'.format),
            '===================================================================\n',
        ]
        reporte_lineas.extend(lineas_t4)
        print('\n'.join(lineas_t4))

    if ANALIZAR_ASIMETRICO:
        modelos_asim = cargar_modelos_horarios(carpeta_modelos, NOMBRE_MODELO_ASIM)
        df_asim, res_asim, lineas_asim = analizar_modelo_asimetrico(modelos_asim, carpeta_salida)
        tablas_exportar['asimetrico_wald_mensual'] = df_asim
        reporte_lineas.extend(lineas_asim)
        print('\n'.join(lineas_asim))
        resumen_json['asimetrico_mensual'] = res_asim

    if ANALIZAR_DIRECCION_CAUSAL:
        tablas_lp, res_lp, lineas_lp = analizar_direccion_causal_lp(
            modelos_base=modelos_base,
            ruta_sentimiento=ruta_sent_variante,
            carpeta_salida=carpeta_salida,
            exportar_graficas=es_principal,
        )
        tablas_exportar.update(tablas_lp)
        reporte_lineas.extend(lineas_lp)
        print('\n'.join(lineas_lp))
        resumen_json['proyecciones_locales'] = res_lp

    guardar_paquete_resultados(
        carpeta_salida=carpeta_salida,
        nombre_base='analisis_dml',
        reporte_lineas=reporte_lineas,
        resumen_json=resumen_json,
        tablas=tablas_exportar,
    )


def main() -> None:
    opciones = {'principal', 'robustez', 'ambas'}
    if VARIANTE_SENTIMIENTO not in opciones:
        raise ValueError(
            f'VARIANTE_SENTIMIENTO inválido: "{VARIANTE_SENTIMIENTO}". Usa uno de: {sorted(opciones)}'
        )

    variantes = ['principal', 'robustez'] if VARIANTE_SENTIMIENTO == 'ambas' else [VARIANTE_SENTIMIENTO]
    for var in variantes:
        ejecutar_variante(var)


if __name__ == '__main__':
    main()
