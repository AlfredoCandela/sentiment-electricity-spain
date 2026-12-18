"""
Script 06: Temporal aggregation of article-level Qwen3-8B scores into strictly past-looking
daily sentiment indices (Eligible and Global), reproducing Table 3 (Panel B) and Figure 1.

INPUTS:
    - puntuaciones_qwen/puntuaciones_El Economista_YYYY.csv (2018-2025)
        Article-level structured annotations with ['fecha', 'url', 'puntuacion', 'elegible', ...].

OUTPUTS:
    - series_sentimiento/media_sentimientos_elegibles.csv (principal index, 2019-2025)
    - series_sentimiento/media_sentimientos_global.csv (robustness index, 2019-2025)
    - resultados/series_sentimiento/ (report TXT, JSON summary, descriptive CSV tables,
      and comparativa_elegibles_vs_global.{svg,png})
"""

import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.config import (
    ARCHIVO_SENTIMIENTO_PRINCIPAL,
    ARCHIVO_SENTIMIENTO_ROBUSTEZ,
    CARPETA_PUNTUACIONES_QWEN,
    CARPETA_RESULTADOS,
    CARPETA_SERIES_SENTIMIENTO,
    DOMINIO,
    FECHA_FIN_CORPUS,
    FECHA_FIN_VALIDACION,
    FECHA_INICIO_CORPUS,
    FECHA_INICIO_VALIDACION,
    MOSTRAR_GRAFICOS,
    VENTANAS_SENTIMIENTO,
)
from src.io_datos import guardar_paquete_resultados
from src.metricas_validacion import lin_ccc, safe_pearsonr, safe_spearmanr

# Estilo tipográfico de publicación (Times New Roman / serif)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['pdf.fonttype'] = 42

# -------------------- CONFIGURACIÓN DE EJECUCIÓN -------------------- #
FECHA_INICIO_SALIDA = FECHA_INICIO_VALIDACION  # '2019-01-01' (ventana 45d arranca el 2018-11-17)
FECHA_FIN_SALIDA = FECHA_FIN_VALIDACION        # '2025-12-31'
VALOR_VENTANA_VACIA = 0.0                      # Relleno si una ventana (ej. diario en fin de semana) tiene 0 noticias
VENTANA_GRAFICO = 'mensual'                    # Ventana principal a representar en la gráfica comparativa
MOSTRAR_FIGS = MOSTRAR_GRAFICOS                # True para abrir ventana de Matplotlib
# -------------------------------------------------------------------- #

PREFIJO_PUNTUACIONES = f'puntuaciones_{DOMINIO}_'


def _a_bool_seguro(serie: pd.Series) -> pd.Series:
    mapa = {
        'true': True,
        '1': True,
        '1.0': True,
        'false': False,
        '0': False,
        '0.0': False,
    }

    def _conv(v):
        if pd.isna(v):
            return False
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        return mapa.get(str(v).strip().lower(), False)

    return serie.map(_conv)


def cargar_puntuaciones_anuales() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carga y consolida los CSV anuales de puntuaciones_qwen/, conservando por cada URL
    la última evaluación válida en [-1, 1].
    """
    f_ini = pd.to_datetime(FECHA_INICIO_CORPUS)
    f_fin = pd.to_datetime(FECHA_FIN_CORPUS)

    dfs = []
    resumen_anual = []

    for anio in range(f_ini.year, f_fin.year + 1):
        ruta = os.path.join(CARPETA_PUNTUACIONES_QWEN, f'{PREFIJO_PUNTUACIONES}{anio}.csv')
        if not (os.path.exists(ruta) and os.path.getsize(ruta) > 0):
            raise FileNotFoundError(
                f'Falta el archivo anual de puntuaciones: {ruta}\n'
                'Completa primero scripts/05_puntuar_corpus_qwen.py para todos los años.'
            )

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

        n_total = len(df_a)
        df_ok = df_a[df_a['_es_valida'] == 1].copy()
        n_validas = len(df_ok)
        n_err = n_total - n_validas

        df_ok['elegible'] = (
            _a_bool_seguro(df_ok['elegible'])
            if 'elegible' in df_ok.columns
            else (df_ok['puntuacion'] != 0.0)
        )
        df_ok['fecha_dt'] = pd.to_datetime(df_ok['fecha'], errors='coerce').dt.normalize()
        df_ok = df_ok.dropna(subset=['fecha_dt'])
        df_ok = df_ok[(df_ok['fecha_dt'] >= f_ini) & (df_ok['fecha_dt'] <= f_fin)].copy()

        df_el = df_ok[df_ok['elegible']]
        resumen_anual.append({
            'Año': int(anio),
            'Noticias_unicas': int(n_total),
            'Validas': int(n_validas),
            'Errores': int(n_err),
            'Elegibles': int(len(df_el)),
            'Elegibles_pct': float(len(df_el) / max(n_validas, 1) * 100.0),
            'Media_Elegibles': float(df_el['puntuacion'].mean()) if len(df_el) else np.nan,
            'Media_Global': float(df_ok['puntuacion'].mean()) if n_validas else np.nan,
            'Positivas_Eleg_pct': float((df_el['puntuacion'] > 0).mean() * 100.0) if len(df_el) else np.nan,
            'Negativas_Eleg_pct': float((df_el['puntuacion'] < 0).mean() * 100.0) if len(df_el) else np.nan,
        })
        dfs.append(df_ok.drop(columns=['_orden', '_es_valida']))

    df_todo = pd.concat(dfs, ignore_index=True)
    if 'url' in df_todo.columns:
        df_todo = df_todo.drop_duplicates(subset=['url'], keep='last')

    return df_todo, pd.DataFrame(resumen_anual)


def construir_series_modo(
    df_todo: pd.DataFrame,
    modo: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """
    Construye las series diarias con medias móviles estrictamente pasadas [d - W, d - 1]
    ponderadas por artículo (suma de puntuaciones en la ventana / número de artículos en la ventana).
    """
    rango_completo = pd.date_range(start=FECHA_INICIO_CORPUS, end=FECHA_FIN_CORPUS, freq='D')
    rango_salida = pd.date_range(start=FECHA_INICIO_SALIDA, end=FECHA_FIN_SALIDA, freq='D')

    if modo == 'elegibles':
        df_base = df_todo[df_todo['elegible']].copy()
    elif modo == 'global':
        df_base = df_todo.copy()
    else:
        raise ValueError(f'Modo de agregación desconocido: {modo}')

    suma_diaria = df_base.groupby('fecha_dt')['puntuacion'].sum().reindex(rango_completo, fill_value=0.0)
    conteo_diario = df_base.groupby('fecha_dt')['puntuacion'].count().reindex(rango_completo, fill_value=0)

    dict_medias: dict[str, pd.Series] = {}
    dict_conteos: dict[str, pd.Series] = {}
    dias_vacios_por_ventana: dict[str, int] = {}

    for nombre_v, dias_w in VENTANAS_SENTIMIENTO.items():
        # Suma y conteo en ventana de W días, desplazados +1 día para garantizar [d - W, d - 1]
        roll_sum = suma_diaria.rolling(window=dias_w, min_periods=dias_w).sum().shift(1)
        roll_cnt = conteo_diario.rolling(window=dias_w, min_periods=dias_w).sum().shift(1)

        s_out = roll_sum.loc[rango_salida]
        c_out = roll_cnt.loc[rango_salida]

        n_vacios = int((c_out <= 0).sum())
        dias_vacios_por_ventana[nombre_v] = n_vacios

        media = np.where(c_out > 0, s_out / c_out, VALOR_VENTANA_VACIA)
        dict_medias[f'media_sentimiento_{nombre_v}'] = pd.Series(media, index=rango_salida, dtype=float)
        dict_conteos[f'n_articulos_{modo}_{nombre_v}'] = c_out.astype(int)

    df_series = pd.DataFrame(dict_medias, index=rango_salida)
    df_series.index.name = 'Fecha'

    df_conteos = pd.DataFrame(dict_conteos, index=rango_salida)
    df_conteos.index.name = 'Fecha'

    if df_series.isna().any().any():
        cols_nan = df_series.columns[df_series.isna().any()].tolist()
        raise ValueError(f'Se detectaron NaNs inesperados en modo "{modo}": {cols_nan}')

    return df_series, df_conteos, dias_vacios_por_ventana


def exportar_serie_diaria(df_series: pd.DataFrame, ruta_csv: str) -> None:
    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    df_exp = df_series.copy()
    df_exp.insert(0, 'Fecha', df_exp.index.strftime('%Y-%m-%d'))
    df_exp.to_csv(ruta_csv, index=False, sep=',', encoding='utf-8', quoting=1)

def graficar_comparativa(
    df_eleg: pd.DataFrame,
    df_glob: pd.DataFrame,
    carpeta_salida: str,
) -> dict[str, str]:
    col = f'media_sentimiento_{VENTANA_GRAFICO}'
    s_el = df_eleg[col]
    s_gl = df_glob[col]

    os.makedirs(carpeta_salida, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.plot(s_el.index, s_el.values, color='#2b5c8f', linewidth=1.6, label='Principal: Eligible articles only')
    ax.plot(s_gl.index, s_gl.values, color='#C75B12', linewidth=1.4, alpha=0.85, linestyle='--', label='Robustness: All articles (non-eligible = 0)')
    ax.axhline(0.0, color='#444444', linewidth=0.9, linestyle=':')
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.set_xlabel('Date', fontsize=12.5, labelpad=8)
    ax.set_ylabel('Economic Sentiment Index\n(30-day MA, SP)', fontsize=12.5, labelpad=8)
    ax.tick_params(axis='both', labelsize=11.5)
    ax.legend(loc='best', fontsize=11.0)
    fig.tight_layout()

    ruta_svg = os.path.join(carpeta_salida, 'comparativa_elegibles_vs_global.svg')
    ruta_png = os.path.join(carpeta_salida, 'comparativa_elegibles_vs_global.png')
    ruta_pdf = os.path.join(carpeta_salida, 'comparativa_elegibles_vs_global.pdf')
    fig.savefig(ruta_svg, format='svg', bbox_inches='tight', dpi=300)
    fig.savefig(ruta_png, format='png', bbox_inches='tight', dpi=300)
    fig.savefig(ruta_pdf, format='pdf', bbox_inches='tight', dpi=300)
    if MOSTRAR_FIGS:
        plt.show()
    plt.close(fig)
    return {'svg': ruta_svg, 'png': ruta_png, 'pdf': ruta_pdf}

def main() -> None:
    os.makedirs(CARPETA_SERIES_SENTIMIENTO, exist_ok=True)
    carpeta_diag = os.path.join(CARPETA_RESULTADOS, 'series_sentimiento')
    os.makedirs(carpeta_diag, exist_ok=True)

    # 1. Cargar puntuaciones anuales válidas
    df_todo, df_resumen_anual = cargar_puntuaciones_anuales()

    # 2. Construir series diarias (principal y robustez)
    df_eleg, cnt_eleg, vacios_eleg = construir_series_modo(df_todo, modo='elegibles')
    df_glob, cnt_glob, vacios_glob = construir_series_modo(df_todo, modo='global')

    # 3. Exportar ambos CSV para 07_entrenar_doubleml.py
    exportar_serie_diaria(df_eleg, ARCHIVO_SENTIMIENTO_PRINCIPAL)
    exportar_serie_diaria(df_glob, ARCHIVO_SENTIMIENTO_ROBUSTEZ)

    # 4. Estadísticos descriptivos y correlación entre ambas variantes
    filas_stats = []
    filas_corr = []
    for nombre_v in VENTANAS_SENTIMIENTO:
        col = f'media_sentimiento_{nombre_v}'
        for modo, df_s, vacios, df_cnt in (
            ('elegibles', df_eleg, vacios_eleg, cnt_eleg),
            ('global', df_glob, vacios_glob, cnt_glob),
        ):
            serie = df_s[col].values
            cnt_col = f'n_articulos_{modo}_{nombre_v}'
            filas_stats.append({
                'Modo': modo,
                'Ventana': nombre_v,
                'Dias': int(len(serie)),
                'Media': float(np.mean(serie)),
                'SD': float(np.std(serie, ddof=1)),
                'Min': float(np.min(serie)),
                'P25': float(np.percentile(serie, 25)),
                'Mediana': float(np.median(serie)),
                'P75': float(np.percentile(serie, 75)),
                'Max': float(np.max(serie)),
                'Articulos_medios_ventana': float(df_cnt[cnt_col].mean()),
                'Articulos_min_ventana': int(df_cnt[cnt_col].min()),
                'Dias_ventana_vacia': int(vacios[nombre_v]),
            })

        r_eg, p_eg = safe_pearsonr(df_eleg[col].values, df_glob[col].values)
        rho_eg, _ = safe_spearmanr(df_eleg[col].values, df_glob[col].values)
        ccc_eg = lin_ccc(df_eleg[col].values, df_glob[col].values)
        filas_corr.append({
            'Ventana': nombre_v,
            'Pearson_r': r_eg,
            'p_valor': p_eg,
            'Spearman_rho': rho_eg,
            'Lin_CCC': ccc_eg,
            'Ratio_SD_eleg_sobre_glob': float(
                np.std(df_eleg[col].values, ddof=1) / max(np.std(df_glob[col].values, ddof=1), 1e-12)
            ),
        })

    df_stats = pd.DataFrame(filas_stats)
    df_corr = pd.DataFrame(filas_corr)
    df_volumen = pd.concat([cnt_eleg, cnt_glob], axis=1).reset_index()
    df_volumen['Fecha'] = df_volumen['Fecha'].dt.strftime('%Y-%m-%d')

    # 5. Gráfica comparativa
    rutas_fig = graficar_comparativa(df_eleg, df_glob, carpeta_diag)

    # 6. Reporte y guardado completo en resultados/series_sentimiento/
    reporte_lineas = [
        '================ RESUMEN ANUAL DE PUNTUACIONES QWEN ================',
        df_resumen_anual.to_string(index=False, float_format='{:.3f}'.format),
        '\n================ ESTADÍSTICOS DE SERIES AGREGADAS ================',
        f'Rango de salida: {FECHA_INICIO_SALIDA} a {FECHA_FIN_SALIDA} ({len(df_eleg)} días)',
        df_stats.to_string(index=False, float_format='{:.4f}'.format),
        '\n================ COMPARATIVA ELEGIBLES vs. GLOBAL ================',
        df_corr.to_string(index=False, float_format='{:.4f}'.format),
        '\n================ SERIES EXPORTADAS PARA DOUBLEML ================',
        f'Principal (elegibles) : {ARCHIVO_SENTIMIENTO_PRINCIPAL}',
        f'Robustez  (global)    : {ARCHIVO_SENTIMIENTO_ROBUSTEZ}',
        '==================================================================',
    ]
    print('\n'.join(reporte_lineas))

    resumen_json = {
        'configuracion': {
            'fecha_inicio_corpus': FECHA_INICIO_CORPUS,
            'fecha_fin_corpus': FECHA_FIN_CORPUS,
            'fecha_inicio_salida': FECHA_INICIO_SALIDA,
            'fecha_fin_salida': FECHA_FIN_SALIDA,
            'ventanas': VENTANAS_SENTIMIENTO,
            'valor_ventana_vacia': VALOR_VENTANA_VACIA,
        },
        'archivos_salida': {
            'principal_elegibles': ARCHIVO_SENTIMIENTO_PRINCIPAL,
            'robustez_global': ARCHIVO_SENTIMIENTO_ROBUSTEZ,
        },
        'resumen_anual_corpus': df_resumen_anual.to_dict(orient='records'),
        'estadisticos_series': filas_stats,
        'correlacion_elegibles_vs_global': filas_corr,
        'grafica_comparativa': rutas_fig,
    }

    tablas = {
        'resumen_anual_corpus': df_resumen_anual,
        'estadisticos_series': df_stats,
        'correlacion_elegibles_vs_global': df_corr,
        'volumen_diario_ventanas': df_volumen,
    }

    guardar_paquete_resultados(
        carpeta_salida=carpeta_diag,
        nombre_base='agregacion_sentimiento',
        reporte_lineas=reporte_lineas,
        resumen_json=resumen_json,
        tablas=tablas,
    )


if __name__ == '__main__':
    main()