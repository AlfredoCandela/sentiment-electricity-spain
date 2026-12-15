"""
Statistical agreement, calibration, polarity, cross-correlation, and plotting
utilities for the external LLM audit (Qwen3-8B vs. Gemini).
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import MOSTRAR_GRAFICOS, N_BOOTSTRAP, SEMILLA


def safe_pearsonr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return np.nan, np.nan
    r, p = stats.pearsonr(x, y)
    return float(r), float(p)


def safe_spearmanr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(x) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return np.nan, np.nan
    rho, p = stats.spearmanr(x, y)
    return float(rho), float(p)


def lin_ccc(x: np.ndarray, y: np.ndarray) -> float:
    """Coeficiente de Correlación de Concordancia de Lin (1989) con estimador canónico (ddof=0)."""
    if len(x) < 2:
        return np.nan
    mx, my = np.mean(x), np.mean(y)
    vx, vy = np.var(x, ddof=0), np.var(y, ddof=0)
    cov = np.cov(x, y, ddof=0)[0, 1]
    denom = vx + vy + (mx - my) ** 2
    return float((2.0 * cov) / denom) if denom > 0 else np.nan


def krippendorff_alpha_interval(x: np.ndarray, y: np.ndarray) -> float:
    """Alfa de Krippendorff (métrica de intervalo) exacta para 2 codificadores completos."""
    if len(x) < 2:
        return np.nan
    do = np.mean((x - y) ** 2)
    de = 2.0 * np.var(np.concatenate([x, y]), ddof=1)
    return float(1.0 - do / de) if de > 0 else np.nan


def bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    func,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEMILLA,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    valores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        valores[i] = func(x[idx], y[idx])
    if np.all(np.isnan(valores)):
        return np.nan, np.nan
    lo, hi = np.nanpercentile(valores, [2.5, 97.5])
    return float(lo), float(hi)


def clasificar_polaridad(arr: np.ndarray, tolerancia: float = 0.0) -> np.ndarray:
    return np.where(arr > tolerancia, 1, np.where(arr < -tolerancia, -1, 0))


def metricas_booleano(y_gemini: np.ndarray, y_qwen: np.ndarray, nombre: str) -> dict:
    """Evalúa acuerdo binario entre Gemini (referencia) y Qwen en cada filtro booleano."""
    yg = np.asarray(y_gemini, dtype=bool)
    yq = np.asarray(y_qwen, dtype=bool)
    if len(yg) == 0:
        return {'Campo': nombre, 'N': 0}

    if len(np.unique(yg)) > 1 or len(np.unique(yq)) > 1:
        kappa = float(cohen_kappa_score(yg, yq, labels=[False, True]))
    else:
        kappa = 1.0 if np.array_equal(yg, yq) else 0.0

    return {
        'Campo': nombre,
        'N': int(len(yg)),
        'Acuerdo (%)': float(accuracy_score(yg, yq) * 100.0),
        'Kappa': kappa,
        'F1 (True)': float(f1_score(yg, yq, zero_division=0)),
        'Precision (True)': float(precision_score(yg, yq, zero_division=0)),
        'Recall (True)': float(recall_score(yg, yq, zero_division=0)),
        'Tasa True Qwen (%)': float(np.mean(yq) * 100.0),
        'Tasa True Gemini (%)': float(np.mean(yg) * 100.0),
    }


def calcular_resumen_continuo(
    q: np.ndarray,
    g: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = SEMILLA,
) -> dict:
    """Calcula métricas globales con IC 95% bootstrap, Bland-Altman y calibración OLS HC3."""
    r_val, p_r = safe_pearsonr(q, g)
    rho_val, p_rho = safe_spearmanr(q, g)
    ccc_val = lin_ccc(q, g)
    k_alpha = krippendorff_alpha_interval(q, g)
    mae = float(np.mean(np.abs(q - g)))
    rmse = float(np.sqrt(np.mean((q - g) ** 2)))
    diff = q - g
    sesgo = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else np.nan

    # Test t emparejado protegido frente a varianza cero (acuerdo perfecto o desplazamiento constante)
    if len(q) <= 1:
        t_sesgo, p_sesgo = np.nan, np.nan
    elif np.allclose(diff, sesgo, atol=1e-12):
        if abs(sesgo) < 1e-12:
            t_sesgo, p_sesgo = 0.0, 1.0
        else:
            t_sesgo, p_sesgo = float(np.sign(sesgo) * np.inf), 0.0
    else:
        t_sesgo, p_sesgo = stats.ttest_rel(q, g)
        t_sesgo, p_sesgo = float(t_sesgo), float(p_sesgo)

    ci_r = bootstrap_ci(q, g, lambda a, b: safe_pearsonr(a, b)[0], n_boot, seed)
    ci_r2 = bootstrap_ci(q, g, lambda a, b: safe_pearsonr(a, b)[0] ** 2, n_boot, seed)
    ci_rho = bootstrap_ci(q, g, lambda a, b: safe_spearmanr(a, b)[0], n_boot, seed)
    ci_ccc = bootstrap_ci(q, g, lin_ccc, n_boot, seed)
    ci_alpha = bootstrap_ci(q, g, krippendorff_alpha_interval, n_boot, seed)
    ci_mae = bootstrap_ci(q, g, lambda a, b: float(np.mean(np.abs(a - b))), n_boot, seed)
    ci_rmse = bootstrap_ci(q, g, lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))), n_boot, seed)
    ci_sesgo = bootstrap_ci(q, g, lambda a, b: float(np.mean(a - b)), n_boot, seed)

    df_metricas = pd.DataFrame([
        {'Métrica': 'Pearson r', 'Valor': r_val, 'IC 95% inf': ci_r[0], 'IC 95% sup': ci_r[1], 'p-valor': p_r},
        {'Métrica': 'R² (lineal)', 'Valor': r_val ** 2 if not np.isnan(r_val) else np.nan, 'IC 95% inf': ci_r2[0], 'IC 95% sup': ci_r2[1], 'p-valor': np.nan},
        {'Métrica': 'Spearman rho', 'Valor': rho_val, 'IC 95% inf': ci_rho[0], 'IC 95% sup': ci_rho[1], 'p-valor': p_rho},
        {'Métrica': "Lin's CCC", 'Valor': ccc_val, 'IC 95% inf': ci_ccc[0], 'IC 95% sup': ci_ccc[1], 'p-valor': np.nan},
        {'Métrica': 'Krippendorff alpha', 'Valor': k_alpha, 'IC 95% inf': ci_alpha[0], 'IC 95% sup': ci_alpha[1], 'p-valor': np.nan},
        {'Métrica': 'MAE', 'Valor': mae, 'IC 95% inf': ci_mae[0], 'IC 95% sup': ci_mae[1], 'p-valor': np.nan},
        {'Métrica': 'RMSE', 'Valor': rmse, 'IC 95% inf': ci_rmse[0], 'IC 95% sup': ci_rmse[1], 'p-valor': np.nan},
        {'Métrica': 'Sesgo medio (Q - G)', 'Valor': sesgo, 'IC 95% inf': ci_sesgo[0], 'IC 95% sup': ci_sesgo[1], 'p-valor': p_sesgo},
    ])

    # Calibración OLS HC3: Gemini = a + b * Qwen
    if np.std(q) > 0 and len(q) >= 4:
        mod_cal = sm.OLS(g, sm.add_constant(q)).fit(cov_type='HC3')
        alpha_cal, beta_cal = float(mod_cal.params[0]), float(mod_cal.params[1])

        # Ajuste lineal exacto (residuos nulos, p. ej. acuerdo perfecto Q == G): evita ruido numérico en HC3/Wald
        if float(np.max(np.abs(mod_cal.resid))) < 1e-12:
            if abs(alpha_cal) < 1e-12:
                alpha_cal = 0.0
            if abs(beta_cal - 1.0) < 1e-12:
                beta_cal = 1.0
            se_alpha, se_beta = 0.0, 0.0
            p_alpha = 1.0 if abs(alpha_cal) < 1e-12 else 0.0
            p_beta = 1.0 if abs(beta_cal) < 1e-12 else 0.0
            if abs(beta_cal - 1.0) < 1e-12:
                t_b_eq_1, p_b_eq_1 = 0.0, 1.0
            else:
                t_b_eq_1, p_b_eq_1 = float(np.sign(beta_cal - 1.0) * np.inf), 0.0
            es_identidad = (abs(alpha_cal) < 1e-12) and (abs(beta_cal - 1.0) < 1e-12)
            wald_chi2 = 0.0 if es_identidad else float(np.inf)
            wald_p = 1.0 if es_identidad else 0.0
        else:
            se_alpha, se_beta = float(mod_cal.bse[0]), float(mod_cal.bse[1])
            p_alpha, p_beta = float(mod_cal.pvalues[0]), float(mod_cal.pvalues[1])

            t_b_eq_1 = float((beta_cal - 1.0) / se_beta) if se_beta > 0 else np.nan
            if np.isnan(t_b_eq_1):
                p_b_eq_1 = np.nan
            elif getattr(mod_cal, 'use_t', False):
                p_b_eq_1 = float(2.0 * stats.t.sf(abs(t_b_eq_1), df=mod_cal.df_resid))
            else:
                p_b_eq_1 = float(2.0 * stats.norm.sf(abs(t_b_eq_1)))

            wald = mod_cal.wald_test((np.eye(2), np.array([0.0, 1.0])), scalar=True, use_f=False)
            wald_chi2 = float(wald.statistic)
            wald_p = float(wald.pvalue)

        calibracion = {
            'intercepto_a': alpha_cal,
            'se_a': se_alpha,
            'p_a': p_alpha,
            'pendiente_b': beta_cal,
            'se_b': se_beta,
            'p_b': p_beta,
            't_b_eq_1': t_b_eq_1,
            'p_b_eq_1': p_b_eq_1,
            'r2_ols': float(mod_cal.rsquared),
            'wald_chi2': wald_chi2,
            'wald_p': wald_p,
        }
    else:
        calibracion = {
            'intercepto_a': np.nan, 'se_a': np.nan, 'p_a': np.nan,
            'pendiente_b': np.nan, 'se_b': np.nan, 'p_b': np.nan,
            't_b_eq_1': np.nan, 'p_b_eq_1': np.nan,
            'r2_ols': np.nan, 'wald_chi2': np.nan, 'wald_p': np.nan,
        }

    bland_altman = {
        'sesgo_medio_q_menos_g': sesgo,
        'sd_diferencia': sd_diff,
        'limite_acuerdo_superior_95': float(sesgo + 1.96 * sd_diff) if not np.isnan(sd_diff) else np.nan,
        'limite_acuerdo_inferior_95': float(sesgo - 1.96 * sd_diff) if not np.isnan(sd_diff) else np.nan,
        't_sesgo': t_sesgo,
        'p_sesgo': p_sesgo,
    }

    return {
        'df_metricas': df_metricas,
        'r': r_val,
        'rho': rho_val,
        'ccc': ccc_val,
        'k_alpha': k_alpha,
        'mae': mae,
        'rmse': rmse,
        'calibracion': calibracion,
        'bland_altman': bland_altman,
        'descriptivos': {
            'media_qwen': float(np.mean(q)),
            'sd_qwen': float(np.std(q, ddof=1)) if len(q) > 1 else np.nan,
            'media_gemini': float(np.mean(g)),
            'sd_gemini': float(np.std(g, ddof=1)) if len(g) > 1 else np.nan,
        },
    }


def calcular_polaridad(q: np.ndarray, g: np.ndarray) -> tuple[pd.DataFrame, dict]:
    c_q = clasificar_polaridad(q)
    c_g = clasificar_polaridad(g)
    if len(np.unique(c_g)) > 1 or len(np.unique(c_q)) > 1:
        kappa_w = float(cohen_kappa_score(c_g, c_q, labels=[-1, 0, 1], weights='quadratic'))
    else:
        kappa_w = 1.0 if np.array_equal(c_g, c_q) else 0.0

    acuerdo_exacto = float(np.mean(c_q == c_g) * 100.0)
    inversion_signo = float(np.mean(((q > 0) & (g < 0)) | ((q < 0) & (g > 0))) * 100.0)
    cm = confusion_matrix(c_g, c_q, labels=[-1, 0, 1])
    df_cm = pd.DataFrame(
        cm,
        index=['Gemini Neg (<0)', 'Gemini Neu (=0)', 'Gemini Pos (>0)'],
        columns=['Qwen Neg (<0)', 'Qwen Neu (=0)', 'Qwen Pos (>0)'],
    )
    mask_nz = ~((q == 0.0) & (g == 0.0))
    n_nz = int(mask_nz.sum())
    r_nz, _ = safe_pearsonr(q[mask_nz], g[mask_nz]) if n_nz > 2 else (np.nan, np.nan)
    ccc_nz = lin_ccc(q[mask_nz], g[mask_nz]) if n_nz > 2 else np.nan
    mae_nz = float(np.mean(np.abs(q[mask_nz] - g[mask_nz]))) if n_nz > 0 else np.nan

    resumen = {
        'acuerdo_exacto_3clases_pct': acuerdo_exacto,
        'kappa_cohen_ponderado': kappa_w,
        'inversion_signo_pct': inversion_signo,
        'n_sin_ceros_conjuntos': n_nz,
        'r_sin_ceros_conjuntos': r_nz,
        'ccc_sin_ceros_conjuntos': ccc_nz,
        'mae_sin_ceros_conjuntos': mae_nz,
    }
    return df_cm, resumen


def calcular_correlacion_cruzada(
    s_q: pd.Series,
    s_g: pd.Series,
    max_lag: int = 5,
    muestra_comun: bool = True,
) -> pd.DataFrame:
    """
    Evalúa corr(Qwen(t), Gemini(t + lag)) sobre días naturales continuos.

    Si el índice es temporal, reindexa a frecuencia diaria ('D') antes de desplazar para
    evitar que posibles huecos conviertan desplazamientos posicionales en desfases falsos.
    Si muestra_comun=True y hay días suficientes, restringe la evaluación de todos los lags
    al mismo rango interior de fechas t para evitar distorsiones por recorte de bordes.
    """
    sq = s_q.copy().sort_index()
    sg = s_g.copy().sort_index()

    if isinstance(sq.index, pd.DatetimeIndex) and isinstance(sg.index, pd.DatetimeIndex) and len(sq) > 0 and len(sg) > 0:
        f_ini = min(sq.index.min(), sg.index.min())
        f_fin = max(sq.index.max(), sg.index.max())
        idx_diario = pd.date_range(start=f_ini, end=f_fin, freq='D')
        sq = sq.reindex(idx_diario)
        sg = sg.reindex(idx_diario)

    n_total = len(sq)
    usar_interior = muestra_comun and (n_total >= 2 * max_lag + 3)

    filas = []
    for lag in range(-max_lag, max_lag + 1):
        df_tmp = pd.DataFrame({'q': sq, 'g': sg.shift(-lag)})
        if usar_interior and max_lag > 0:
            df_tmp = df_tmp.iloc[max_lag:-max_lag]
        df_tmp = df_tmp.dropna()
        r_val, p_val = safe_pearsonr(df_tmp['q'].values, df_tmp['g'].values)
        filas.append({
            'Lag_dias': int(lag),
            'N': int(len(df_tmp)),
            'Pearson_r': r_val,
            'p_valor_nominal': p_val,
        })
    return pd.DataFrame(filas)


def graficar_dispersion(
    q: np.ndarray,
    g: np.ndarray,
    alpha_cal: float,
    beta_cal: float,
    r_val: float,
    ccc_val: float,
    k_alpha: float,
    mae: float,
    carpeta_salida: str,
    nombre_base: str = 'validacion_dispersion_qwen_gemini',
    mostrar: bool = MOSTRAR_GRAFICOS,
) -> dict[str, str]:
    os.makedirs(carpeta_salida, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 7.0))

    rng = np.random.default_rng(SEMILLA)
    q_vis = np.clip(q + rng.normal(0, 0.018, len(q)), -1.04, 1.04)
    g_vis = np.clip(g + rng.normal(0, 0.018, len(g)), -1.04, 1.04)

    ax.scatter(q_vis, g_vis, alpha=0.35, s=26, color='#2b5c8f', edgecolors='none', zorder=3, label='News articles')
    x_grid = np.linspace(-1.0, 1.0, 200)
    ax.plot(x_grid, x_grid, linestyle='--', color='#333333', linewidth=1.3, label='Identity ($y = x$)', zorder=4)
    if not (np.isnan(alpha_cal) or np.isnan(beta_cal)):
        ax.plot(
            x_grid,
            alpha_cal + beta_cal * x_grid,
            color='#C75B12',
            linewidth=2.0,
            label=fr'Calibration ($y = {alpha_cal:+.2f} + {beta_cal:.2f}x$)',
            zorder=5,
        )

    texto_box = (
        f'$N = {len(q)}$\n'
        f'Pearson $r = {r_val:.3f}$ ($R^2 = {r_val**2:.3f}$)\n'
        f"Lin's CCC $= {ccc_val:.3f}$\n"
        f'Krippendorff $\\alpha = {k_alpha:.3f}$\n'
        f'MAE $= {mae:.3f}$'
    )
    ax.text(
        0.04, 0.96, texto_box, transform=ax.transAxes, va='top', ha='left', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.45', facecolor='white', edgecolor='#cccccc', alpha=0.92),
    )
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.axhline(0, color='#bbbbbb', linewidth=0.8, zorder=1)
    ax.axvline(0, color='#bbbbbb', linewidth=0.8, zorder=1)
    ax.grid(True, linestyle=':', alpha=0.5, zorder=0)
    ax.set_xlabel('Qwen3:8B Economic Sentiment Score', fontsize=11, labelpad=8)
    ax.set_ylabel('Gemini Economic Sentiment Score', fontsize=11, labelpad=8)
    ax.legend(loc='lower right', fontsize=9.5)
    fig.tight_layout()

    ruta_svg = os.path.join(carpeta_salida, f'{nombre_base}.svg')
    ruta_png = os.path.join(carpeta_salida, f'{nombre_base}.png')
    fig.savefig(ruta_svg, format='svg', bbox_inches='tight', dpi=300)
    fig.savefig(ruta_png, format='png', bbox_inches='tight', dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)
    return {'svg': ruta_svg, 'png': ruta_png}


def graficar_bland_altman(
    q: np.ndarray,
    g: np.ndarray,
    carpeta_salida: str,
    nombre_base: str = 'validacion_bland_altman',
    mostrar: bool = MOSTRAR_GRAFICOS,
    jitter: float = 0.0,
) -> dict[str, str]:
    os.makedirs(carpeta_salida, exist_ok=True)
    media = (q + g) / 2.0
    diff = q - g
    sesgo = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    lim_sup = sesgo + 1.96 * sd
    lim_inf = sesgo - 1.96 * sd

    if jitter and jitter > 0.0:
        rng = np.random.default_rng(SEMILLA)
        media_vis = media + rng.normal(0.0, jitter, len(media))
        diff_vis = diff + rng.normal(0.0, jitter, len(diff))
    else:
        media_vis = media
        diff_vis = diff

    fig, ax = plt.subplots(figsize=(9.0, 5.5))
    ax.scatter(media_vis, diff_vis, alpha=0.35, s=26, color='#2b5c8f', edgecolors='none', zorder=3)
    ax.axhline(0, color='#666666', linewidth=0.9, linestyle=':', zorder=2)
    ax.axhline(sesgo, color='#C75B12', linewidth=1.8, label=f'Mean bias (Qwen - Gemini) = {sesgo:+.3f}', zorder=4)
    ax.axhline(lim_sup, color='#2E8B57', linewidth=1.3, linestyle='--', label=f'+1.96 SD = {lim_sup:+.3f}', zorder=4)
    ax.axhline(lim_inf, color='#2E8B57', linewidth=1.3, linestyle='--', label=f'-1.96 SD = {lim_inf:+.3f}', zorder=4)
    ax.grid(axis='y', linestyle='--', alpha=0.4, zorder=0)
    ax.set_xlabel('Mean Score: (Qwen + Gemini) / 2', fontsize=11, labelpad=8)
    ax.set_ylabel('Difference: Qwen - Gemini', fontsize=11, labelpad=8)
    ax.legend(loc='upper right', fontsize=9.5)
    fig.tight_layout()

    ruta_svg = os.path.join(carpeta_salida, f'{nombre_base}.svg')
    ruta_png = os.path.join(carpeta_salida, f'{nombre_base}.png')
    fig.savefig(ruta_svg, format='svg', bbox_inches='tight', dpi=300)
    fig.savefig(ruta_png, format='png', bbox_inches='tight', dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)
    return {'svg': ruta_svg, 'png': ruta_png}


def graficar_series_moviles(
    series_por_ventana: dict[str, pd.DataFrame],
    carpeta_salida: str,
    nombre_base: str = 'validacion_series_moviles_60d',
    titulo_sufijo: str = '',
    mostrar: bool = MOSTRAR_GRAFICOS,
) -> dict[str, str]:
    """Dibuja las curvas móviles superpuestas (Qwen vs. Gemini) para cada ventana temporal."""
    series_validas = {k: v for k, v in series_por_ventana.items() if v is not None and not v.empty}
    if not series_validas:
        return {}

    os.makedirs(carpeta_salida, exist_ok=True)
    n_paneles = len(series_validas)
    fig, axes = plt.subplots(n_paneles, 1, figsize=(11.5, 3.6 * n_paneles), sharex=False)
    if n_paneles == 1:
        axes = [axes]

    for ax, (etiqueta, df_s) in zip(axes, series_validas.items()):
        q = df_s['qwen'].values
        g = df_s['gemini'].values
        r_val, _ = safe_pearsonr(q, g)
        ccc_val = lin_ccc(q, g)
        mae_val = float(np.mean(np.abs(q - g)))

        ax.plot(df_s.index, q, color='#2b5c8f', linewidth=2.0, label='Qwen3:8B')
        ax.plot(df_s.index, g, color='#C75B12', linewidth=2.0, linestyle='--', label='Gemini')
        ax.axhline(0, color='#888888', linewidth=0.8, linestyle=':')
        ax.grid(True, linestyle=':', alpha=0.5)
        ax.set_ylabel('Sentiment Index', fontsize=10)
        ax.set_title(
            f'Moving Average ({etiqueta}){titulo_sufijo}  |  '
            f'N={len(df_s)} days, r={r_val:.3f}, CCC={ccc_val:.3f}, MAE={mae_val:.3f}',
            fontsize=10.5,
            fontweight='bold',
        )
        ax.legend(loc='best', fontsize=9)

    axes[-1].set_xlabel('Date', fontsize=10.5)
    fig.tight_layout()

    ruta_svg = os.path.join(carpeta_salida, f'{nombre_base}.svg')
    ruta_png = os.path.join(carpeta_salida, f'{nombre_base}.png')
    fig.savefig(ruta_svg, format='svg', bbox_inches='tight', dpi=300)
    fig.savefig(ruta_png, format='png', bbox_inches='tight', dpi=300)
    if mostrar:
        plt.show()
    plt.close(fig)
    return {'svg': ruta_svg, 'png': ruta_png}