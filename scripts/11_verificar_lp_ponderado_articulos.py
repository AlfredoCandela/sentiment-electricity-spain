"""
Script 11: Sensitivity of Direction A Jorda Local Projections (Demand -> Press) to target
window aggregation schemes (daily_with_zeros, article_weighted, daily_no_empty),
reproducing Table 8.

INPUTS:
    - double_ml/modelos/<variante>/xgb_lineal_<hour>.joblib
    - puntuaciones_qwen/puntuaciones_El Economista_YYYY.csv (2018-2025)

OUTPUTS:
    - resultados/verificar_lp_ponderado_articulos.txt
"""

import os
import sys
from datetime import datetime
from pathlib import Path
from time import time

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.config import (
    CARPETA_MODELOS_DML,
    CARPETA_PUNTUACIONES_QWEN,
    CARPETA_RESULTADOS,
    DOMINIO,
    FECHA_FIN_CORPUS,
    FECHA_INICIO_CORPUS,
)

# -------------------- CONFIGURACIÓN -------------------- #
VARIANTES = ['principal', 'robustez']
NOMBRE_MODELO_BASE = 'xgb_lineal'
ALFA_FDR = 0.05
PREFIJO_PUNTUACIONES = f'puntuaciones_{DOMINIO}_'

HORIZONTES = [
    ('placebo', 31, 60, 'Placebo [-60, -31]', 30),
    ('placebo', 1,  30, 'Placebo [-30, -1 ]', 30),
    ('futuro',  1,  7,  'Sem +1  [+1 , +7 ]', 7),
    ('futuro',  8,  14, 'Sem +2  [+8 , +14]', 7),
    ('futuro',  15, 28, 'Sem +3-4[+15, +28]', 14),
    ('futuro',  1,  30, 'Mes +1  [+1 , +30]', 30),
    ('futuro',  31, 60, 'Mes +2  [+31, +60]', 30),
]

HORIZONTES_LOYO = [
    (15, 28, 'Sem +3-4 [+15,+28]', 14),
    (1,  30, 'Mes +1 [+1, +30]',   30),
]
# ------------------------------------------------------- #


def _a_bool_seguro(serie: pd.Series) -> pd.Series:
    mapa = {'true': True, '1': True, '1.0': True, 'false': False, '0': False, '0.0': False}

    def _conv(v):
        if pd.isna(v):
            return False
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        return mapa.get(str(v).strip().lower(), False)

    return serie.map(_conv)


def cargar_puntuaciones_corpus() -> pd.DataFrame:
    """Replica exactamente la carga y deduplicación de scripts/06_agregar_series_sentimiento.py."""
    f_ini = pd.to_datetime(FECHA_INICIO_CORPUS)
    f_fin = pd.to_datetime(FECHA_FIN_CORPUS)

    dfs = []
    for anio in range(f_ini.year, f_fin.year + 1):
        ruta = os.path.join(CARPETA_PUNTUACIONES_QWEN, f'{PREFIJO_PUNTUACIONES}{anio}.csv')
        if not (os.path.exists(ruta) and os.path.getsize(ruta) > 0):
            raise FileNotFoundError(f'Falta el archivo anual de puntuaciones: {ruta}')

        df_a = pd.read_csv(ruta)
        df_a['_orden'] = np.arange(len(df_a))
        df_a['puntuacion'] = pd.to_numeric(df_a['puntuacion'], errors='coerce')
        df_a['_es_valida'] = (df_a['puntuacion'].notna() & df_a['puntuacion'].between(-1.0, 1.0)).astype(int)

        if 'url' in df_a.columns:
            df_a['url'] = df_a['url'].astype(str).str.strip()
            df_a = (
                df_a.sort_values(['url', '_es_valida', '_orden'])
                .drop_duplicates(subset=['url'], keep='last')
            )

        df_ok = df_a[df_a['_es_valida'] == 1].copy()
        df_ok['elegible'] = (
            _a_bool_seguro(df_ok['elegible'])
            if 'elegible' in df_ok.columns
            else (df_ok['puntuacion'] != 0.0)
        )
        df_ok['fecha_dt'] = pd.to_datetime(df_ok['fecha'], errors='coerce').dt.normalize()
        df_ok = df_ok.dropna(subset=['fecha_dt'])
        df_ok = df_ok[(df_ok['fecha_dt'] >= f_ini) & (df_ok['fecha_dt'] <= f_fin)].copy()
        dfs.append(df_ok[['fecha_dt', 'url', 'puntuacion', 'elegible']])

    df_todo = pd.concat(dfs, ignore_index=True)
    if 'url' in df_todo.columns:
        df_todo = df_todo.drop_duplicates(subset=['url'], keep='last')
    return df_todo


def extraer_residuos_demanda_24h(variante: str) -> tuple[pd.DatetimeIndex, dict[int, pd.Series]]:
    """Extrae res_Y en calendario diario contiguo desde los modelos entrenados del Script 07."""
    carpeta = os.path.join(CARPETA_MODELOS_DML, variante)
    modelos = {}
    for hora in range(24):
        ruta = os.path.join(carpeta, f'{NOMBRE_MODELO_BASE}_{hora}.joblib')
        if not os.path.exists(ruta):
            raise FileNotFoundError(f'Falta el modelo horario: {ruta}')
        modelos[hora] = joblib.load(ruta)

    idx_raw = modelos[0]._dml_data.data.index
    idx_eval_cont = pd.date_range(start=idx_raw.min(), end=idx_raw.max(), freq='D')

    res_y_cont: dict[int, pd.Series] = {}
    for hora in range(24):
        dml = modelos[hora]
        df_int = dml._dml_data.data
        y_real = df_int[dml._dml_data.y_col].to_numpy(dtype=float)
        y_hat = dml.predictions['ml_l'][:, 0, 0]
        res_y_cont[hora] = pd.Series(y_real - y_hat, index=df_int.index).reindex(idx_eval_cont)

    return idx_eval_cont, res_y_cont


def construir_controles_ef_tendencia(fechas: pd.DatetimeIndex) -> np.ndarray:
    d_yr = pd.get_dummies(fechas.year, dtype=float).to_numpy()
    t_norm = (fechas.dayofyear.to_numpy(dtype=float) - 183.0) / 365.0
    return np.column_stack([d_yr, d_yr * t_norm[:, None]])


def ventana_media_simple(serie: pd.Series, h1: int, h2: int, futura: bool) -> pd.Series:
    ancho = h2 - h1 + 1
    despl = -h2 if futura else h1
    return serie.rolling(window=ancho, min_periods=ancho).mean().shift(despl)


def ventana_ponderada_articulos(
    suma_d: pd.Series, cnt_d: pd.Series, h1: int, h2: int, futura: bool
) -> pd.Series:
    ancho = h2 - h1 + 1
    despl = -h2 if futura else h1
    s_w = suma_d.rolling(window=ancho, min_periods=ancho).sum().shift(despl)
    c_w = cnt_d.rolling(window=ancho, min_periods=ancho).sum().shift(despl)
    return pd.Series(np.where(c_w > 0, s_w / c_w, np.nan), index=suma_d.index)


def ventana_diaria_sin_vacios(s_dia_nan: pd.Series, h1: int, h2: int, futura: bool) -> pd.Series:
    ancho = h2 - h1 + 1
    despl = -h2 if futura else h1
    media = s_dia_nan.rolling(window=ancho, min_periods=1).mean().shift(despl)
    cal_ok = (
        pd.Series(1.0, index=s_dia_nan.index)
        .rolling(window=ancho, min_periods=ancho)
        .sum()
        .shift(despl)
        .notna()
    )
    return media.where(cal_ok)


def obtener_serie_ventana(
    esquema: str,
    suma_d: pd.Series,
    cnt_d: pd.Series,
    s_dia_ceros: pd.Series,
    s_dia_nan: pd.Series,
    h1: int,
    h2: int,
    futura: bool,
) -> pd.Series:
    if esquema == 'diario_con_ceros':
        return ventana_media_simple(s_dia_ceros, h1, h2, futura=futura)
    if esquema == 'ponderado_articulos':
        return ventana_ponderada_articulos(suma_d, cnt_d, h1, h2, futura=futura)
    if esquema == 'diario_sin_vacios':
        return ventana_diaria_sin_vacios(s_dia_nan, h1, h2, futura=futura)
    raise ValueError(f'Esquema inválido: {esquema}')


def ajustar_lp_una_serie(
    y_target: pd.Series,
    ry_gwh: pd.Series,
    s_0: pd.Series,
    s_1_7: pd.Series,
    s_8_30: pd.Series,
    idx_eval_cont: pd.DatetimeIndex,
    es_placebo: bool,
    maxlags: int,
    mask_fechas: np.ndarray | None = None,
) -> tuple[float, float, float, float, int]:
    datos = {
        'y': y_target.reindex(idx_eval_cont),
        'x': ry_gwh,
        'y_l1': ry_gwh.shift(1),
        'y_l2_7': ventana_media_simple(ry_gwh, 2, 7, futura=False),
        'y_l8_30': ventana_media_simple(ry_gwh, 8, 30, futura=False),
    }
    cols_x = ['x', 'y_l1', 'y_l2_7', 'y_l8_30']
    if not es_placebo:
        datos['s_0'] = s_0.reindex(idx_eval_cont)
        datos['s_1_7'] = s_1_7.reindex(idx_eval_cont)
        datos['s_8_30'] = s_8_30.reindex(idx_eval_cont)
        cols_x.extend(['s_0', 's_1_7', 's_8_30'])

    df_reg = pd.DataFrame(datos, index=idx_eval_cont)
    if mask_fechas is not None:
        df_reg = df_reg.loc[mask_fechas]
    df_reg = df_reg.dropna()

    C = construir_controles_ef_tendencia(df_reg.index)
    X = np.column_stack([df_reg[cols_x].to_numpy(dtype=float), C])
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


def main() -> None:
    t0 = time()
    print('Cargando corpus completo de puntuaciones_qwen/ (2018-2025)...')
    df_corpus = cargar_puntuaciones_corpus()
    rango_corpus = pd.date_range(start=FECHA_INICIO_CORPUS, end=FECHA_FIN_CORPUS, freq='D')

    lineas = [
        f'Fecha ejecución : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        f'Corpus cargado  : {len(df_corpus):,} noticias únicas válidas '
        f'({int(df_corpus["elegible"].sum()):,} elegibles)',
        'Controles LP    : Spec A2 (res_Y t-1, [t-7,t-2], [t-30,t-8] + s_t, s_[t-7,t-1], s_[t-30,t-8] '
        '+ EF anuales + tendencia lineal/año, HAC Newey-West)',
        '',
    ]

    esquemas = ['diario_con_ceros', 'ponderado_articulos', 'diario_sin_vacios']

    for variante in VARIANTES:
        print(f'\nEvaluando variante "{variante}"...')
        idx_eval_cont, res_y_cont = extraer_residuos_demanda_24h(variante)
        ry_avg_gwh = pd.concat(res_y_cont.values(), axis=1).mean(axis=1) / 1000.0

        df_base = df_corpus[df_corpus['elegible']] if variante == 'principal' else df_corpus
        suma_d = df_base.groupby('fecha_dt')['puntuacion'].sum().reindex(rango_corpus, fill_value=0.0)
        cnt_d = df_base.groupby('fecha_dt')['puntuacion'].count().reindex(rango_corpus, fill_value=0).astype(float)

        s_dia_ceros = pd.Series(np.where(cnt_d > 0, suma_d / cnt_d, 0.0), index=rango_corpus)
        s_dia_nan = pd.Series(np.where(cnt_d > 0, suma_d / cnt_d, np.nan), index=rango_corpus)

        dias_vacios_eval = int((cnt_d.reindex(idx_eval_cont) == 0).sum())
        lineas.append('####################################################################################')
        lineas.append(f'######################## VARIANTE: {variante.upper():<10s} ####################################')
        lineas.append('####################################################################################')
        lineas.append(
            f'Días sin noticias en 2021-2025: {dias_vacios_eval}/{len(idx_eval_cont)} '
            f'({dias_vacios_eval / len(idx_eval_cont) * 100:.1f}%)\n'
        )

        perfiles_24h: dict[tuple[str, str], np.ndarray] = {}

        for esq in esquemas:
            s_1_7 = obtener_serie_ventana(esq, suma_d, cnt_d, s_dia_ceros, s_dia_nan, 1, 7, futura=False)
            s_8_30 = obtener_serie_ventana(esq, suma_d, cnt_d, s_dia_ceros, s_dia_nan, 8, 30, futura=False)

            filas = []
            for tipo, h1, h2, etiq, maxlags in HORIZONTES:
                es_plac = (tipo == 'placebo')
                y_tgt = obtener_serie_ventana(
                    esq, suma_d, cnt_d, s_dia_ceros, s_dia_nan, h1, h2, futura=(not es_plac)
                )

                b_avg, se_avg, z_avg, p_avg, n_obs = ajustar_lp_una_serie(
                    y_tgt, ry_avg_gwh, s_dia_ceros, s_1_7, s_8_30, idx_eval_cont, es_plac, maxlags
                )

                betas_h, pvals_h = [], []
                for h in range(24):
                    bh, _, _, ph, _ = ajustar_lp_una_serie(
                        y_tgt, res_y_cont[h] / 1000.0, s_dia_ceros, s_1_7, s_8_30, idx_eval_cont, es_plac, maxlags
                    )
                    betas_h.append(bh)
                    pvals_h.append(ph)

                sig_h, qv_h, _, _ = multipletests(pvals_h, alpha=ALFA_FDR, method='fdr_bh')
                b_arr = np.asarray(betas_h)
                if not es_plac and (h1, h2) in {(15, 28), (1, 30)}:
                    perfiles_24h[(esq, f'{h1}_{h2}')] = b_arr

                filas.append({
                    'Horizonte': etiq,
                    'N': n_obs,
                    'Beta_24hAvg': b_avg,
                    'SE_24hAvg': se_avg,
                    'Z_24hAvg': z_avg,
                    'P_24hAvg': p_avg,
                    'Pos/24': f'{int((b_arr > 0).sum())}/24',
                    'Sig_FDR': f'{int(sig_h.sum())}/24',
                    'min_q': float(qv_h.min()),
                    'b_08h': float(b_arr[8]),
                    'b_13h': float(b_arr[13]),
                    'b_21h': float(b_arr[21]),
                })

            lineas.append(f'--- Esquema: {esq} ({variante}) ---')
            lineas.append(pd.DataFrame(filas).to_string(index=False, float_format='{:.4f}'.format))
            lineas.append('')

        # Correlación entre perfiles horarios 24h (diario_con_ceros vs ponderado_articulos)
        r_34 = float(np.corrcoef(perfiles_24h[('diario_con_ceros', '15_28')], perfiles_24h[('ponderado_articulos', '15_28')])[0, 1])
        r_m1 = float(np.corrcoef(perfiles_24h[('diario_con_ceros', '1_30')], perfiles_24h[('ponderado_articulos', '1_30')])[0, 1])
        b34_pa = perfiles_24h[('ponderado_articulos', '15_28')]
        lineas.append(f'--- Perfil horario 24h (ponderado_articulos, {variante}) ---')
        lineas.append(
            f'  Correlación 24h (diario_con_ceros vs. ponderado_articulos): '
            f'Sem +3-4 r = {r_34:.4f} | Mes +1 r = {r_m1:.4f}'
        )
        lineas.append(
            f'  Sem +3-4 media horaria: Madrugada (04-06h)={b34_pa[4:7].mean():.4f} | '
            f'Mediodía solar (11-16h)={b34_pa[11:17].mean():.4f} | '
            f'Noche (19-23h)={b34_pa[19:24].mean():.4f}'
        )
        lineas.append('')

        # LOYO bajo ponderado_articulos
        s_1_7_pa = obtener_serie_ventana('ponderado_articulos', suma_d, cnt_d, s_dia_ceros, s_dia_nan, 1, 7, futura=False)
        s_8_30_pa = obtener_serie_ventana('ponderado_articulos', suma_d, cnt_d, s_dia_ceros, s_dia_nan, 8, 30, futura=False)
        anios_eval = sorted(idx_eval_cont.year.unique().tolist())

        filas_loyo = []
        for h1, h2, etiq, maxlags in HORIZONTES_LOYO:
            y_tgt = obtener_serie_ventana('ponderado_articulos', suma_d, cnt_d, s_dia_ceros, s_dia_nan, h1, h2, futura=True)
            for anio_out in anios_eval:
                mask_lo = (idx_eval_cont.year != anio_out)
                b_avg, se_avg, z_avg, p_avg, n_obs = ajustar_lp_una_serie(
                    y_tgt, ry_avg_gwh, s_dia_ceros, s_1_7_pa, s_8_30_pa, idx_eval_cont, False, maxlags, mask_lo
                )
                betas_h, pvals_h = [], []
                for h in range(24):
                    bh, _, _, ph, _ = ajustar_lp_una_serie(
                        y_tgt, res_y_cont[h] / 1000.0, s_dia_ceros, s_1_7_pa, s_8_30_pa, idx_eval_cont, False, maxlags, mask_lo
                    )
                    betas_h.append(bh)
                    pvals_h.append(ph)
                sig_h, qv_h, _, _ = multipletests(pvals_h, alpha=ALFA_FDR, method='fdr_bh')
                filas_loyo.append({
                    'Horizonte': etiq,
                    'Excluido': f'sin {anio_out}',
                    'N': n_obs,
                    'Beta_24hAvg': b_avg,
                    'SE_24hAvg': se_avg,
                    'Z_24hAvg': z_avg,
                    'P_24hAvg': p_avg,
                    'Pos/24': f'{int((np.asarray(betas_h) > 0).sum())}/24',
                    'Sig_FDR': f'{int(sig_h.sum())}/24',
                    'min_q': float(qv_h.min()),
                })

        lineas.append(f'--- LOYO bajo ponderado_articulos ({variante}) ---')
        lineas.append(pd.DataFrame(filas_loyo).to_string(index=False, float_format='{:.4f}'.format))
        lineas.append('')

    lineas.append(f'Tiempo total: {time() - t0:.1f}s')
    texto = '\n'.join(lineas) + '\n'
    print('\n' + texto)

    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    ruta_out = os.path.join(CARPETA_RESULTADOS, 'verificar_lp_ponderado_articulos.txt')
    with open(ruta_out, 'w', encoding='utf-8') as f:
        f.write(texto)
    print(f'📄 Reporte guardado en: {ruta_out}')


if __name__ == '__main__':
    main()