"""
Unit tests for the core shared modules (`src/`):
    - `src/esquema_llm.py`
    - `src/io_datos.py`
    - `src/metricas_validacion.py`
    - `src/clientes_llm.py` (using mocks, without network access or Ollama)

Validates deterministic eligibility gates and 5-level sentiment scoring rules,
Pydantic schema constraints, few-shot prompt assembly, corpus loading/deduplication,
validation caching, NaN/Inf-safe JSON serialization, exact agreement/calibration/CCF
metrics, and LLM retry/quota error handling.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from google.genai.errors import APIError
from pydantic import ValidationError
import sys
from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))
    
from src.clientes_llm import (
    ClienteGemini,
    ClienteQwen,
    CuotaDiariaAgotadaError,
    _es_limite_diario,
    _limpiar_json_bruto,
)
from src.config import GEMINI_API_KEY_ENV
from src.esquema_llm import (
    CAMPOS_BASE_EVALUACION,
    ESPECIFICACION_FEW_SHOT,
    EvaluacionEconomica,
    aplicar_sufijo_evaluacion,
    calcular_puntuacion,
    cargar_bloque_few_shot,
    columnas_evaluacion,
    construir_prompt,
    fila_error_evaluacion,
)
from src.io_datos import (
    anexar_fila_csv,
    cargar_cache_validacion,
    cargar_claves_validas,
    cargar_noticias_anuales,
    construir_texto_noticia,
    guardar_paquete_resultados,
    limpiar_para_json,
)
from src.metricas_validacion import (
    calcular_correlacion_cruzada,
    calcular_polaridad,
    calcular_resumen_continuo,
    graficar_bland_altman,
    graficar_dispersion,
    krippendorff_alpha_interval,
    lin_ccc,
    metricas_booleano,
    safe_pearsonr,
    safe_spearmanr,
)


# ============================================================================
# 1. TESTS DE `src/esquema_llm.py`
# ============================================================================

@pytest.mark.parametrize(
    'esp, act, real, direccion, intensidad, exp_elegible, exp_punt, exp_int_num',
    [
        # Elegibles en los 5 niveles de la escala
        (True, True, True, 'positiva', 'fuerte', True, 1.0, 2),
        (True, True, True, 'positiva', 'moderada', True, 0.5, 1),
        (True, True, True, 'neutra', 'nula', True, 0.0, 0),
        (True, True, True, 'negativa', 'moderada', True, -0.5, 1),
        (True, True, True, 'negativa', 'fuerte', True, -1.0, 2),
        # Inconsistencias internas del LLM que la regla determinista debe neutralizar a 0.0
        (True, True, True, 'positiva', 'nula', True, 0.0, 0),
        (True, True, True, 'negativa', 'nula', True, 0.0, 0),
        (True, True, True, 'neutra', 'fuerte', True, 0.0, 2),
        (True, True, True, 'neutra', 'moderada', True, 0.0, 1),
        # Veto por cualquiera de los 3 filtros booleanos (aunque el LLM diga positiva/fuerte)
        (False, True, True, 'positiva', 'fuerte', False, 0.0, 2),
        (True, False, True, 'negativa', 'fuerte', False, 0.0, 2),
        (True, True, False, 'positiva', 'moderada', False, 0.0, 1),
        (False, False, False, 'negativa', 'fuerte', False, 0.0, 2),
    ],
)
def test_calcular_puntuacion_reglas_deterministas(
    esp, act, real, direccion, intensidad, exp_elegible, exp_punt, exp_int_num
):
    ev = EvaluacionEconomica(
        razonamiento='  Texto con espacios extremos.  ',
        involucra_espana=esp,
        describe_actividad_actual=act,
        impacto_economia_real=real,
        direccion=direccion,
        intensidad=intensidad,
    )
    res = calcular_puntuacion(ev)

    assert set(res.keys()) == set(CAMPOS_BASE_EVALUACION)
    assert res['elegible'] is exp_elegible
    assert res['puntuacion'] == exp_punt
    assert res['intensidad_num'] == exp_int_num
    assert res['razonamiento'] == 'Texto con espacios extremos.'
    assert res['error'] is False
    assert res['detalle_error'] == ''


def test_pydantic_rechaza_literales_invalidos():
    with pytest.raises(ValidationError):
        EvaluacionEconomica(
            razonamiento='Prueba',
            involucra_espana=True,
            describe_actividad_actual=True,
            impacto_economia_real=True,
            direccion='muy_positiva',
            intensidad='fuerte',
        )

    with pytest.raises(ValidationError):
        EvaluacionEconomica(
            razonamiento='Prueba',
            involucra_espana=True,
            describe_actividad_actual=True,
            impacto_economia_real=True,
            direccion='positiva',
            intensidad='extrema',
        )


def test_especificacion_few_shot_valida_y_cubre_arquetipos():
    assert len(ESPECIFICACION_FEW_SHOT) == 6
    puntuaciones = []
    elegibles = []
    for item in ESPECIFICACION_FEW_SHOT:
        ev = EvaluacionEconomica(**item['etiqueta'])
        res = calcular_puntuacion(ev)
        puntuaciones.append(res['puntuacion'])
        elegibles.append(res['elegible'])

    # Debe contener no elegibles (3) y elegibles (3) cubriendo negativo, neutro y positivo
    assert sum(elegibles) == 3
    assert set(puntuaciones) == {-0.5, 0.0, 1.0}


def test_construir_prompt_usa_solo_primer_parrafo_en_few_shot(csv_few_shot_2018: Path):
    bloque = cargar_bloque_few_shot(str(csv_few_shot_2018))
    assert 'Ejemplo 1:' in bloque
    assert 'Ejemplo 6:' in bloque
    assert 'Primer parrafo sintetico del ejemplo 1.' in bloque
    assert 'SEGUNDO_PARRAFO_QUE_NO_DEBE_APARECER' not in bloque

    prompt = construir_prompt('Titular objetivo.\nCuerpo objetivo.', str(csv_few_shot_2018))
    assert prompt.endswith('AHORA EVALÚA LA SIGUIENTE NOTICIA:\nTitular objetivo.\nCuerpo objetivo.')


def test_fila_error_y_utilidades_sufijo():
    mensaje_largo = 'X' * 450
    err = fila_error_evaluacion(mensaje_largo)

    assert list(err.keys()) == CAMPOS_BASE_EVALUACION
    assert err['error'] is True
    assert np.isnan(err['puntuacion'])
    assert np.isnan(err['elegible'])
    assert len(err['detalle_error']) == 300

    assert columnas_evaluacion() == CAMPOS_BASE_EVALUACION
    assert columnas_evaluacion('qwen') == [f'{c}_qwen' for c in CAMPOS_BASE_EVALUACION]

    original = {'puntuacion': 0.5, 'elegible': True}
    con_sufijo = aplicar_sufijo_evaluacion(original, 'gemini')
    assert con_sufijo == {'puntuacion_gemini': 0.5, 'elegible_gemini': True}
    assert 'puntuacion' in original  # No muta el diccionario original


# ============================================================================
# 2. TESTS DE `src/io_datos.py`
# ============================================================================

def test_construir_texto_noticia_extrae_primer_parrafo_y_limpia():
    texto = construir_texto_noticia('  Titular de prueba  ', '  Primer parrafo. \nSegundo parrafo.\nTercero.')
    assert texto == 'Titular de prueba.\nPrimer parrafo.'


def test_cargar_noticias_anuales_filtra_fechas_limpia_y_deduplica(escribir_corpus_sintetico):
    carpeta = escribir_corpus_sintetico({
        2019: [
            # Fuera de rango inferior (debe excluirse)
            {'fecha': '2018-12-31', 'url': 'u_fuera_inf', 'titulo': 'Fuera', 'cuerpo': 'Cuerpo'},
            # Válida 1
            {'fecha': '2019-01-10', 'url': '  u1  ', 'titulo': ' Titular A ', 'cuerpo': 'Cuerpo 1'},
            # URL duplicada de u1 (debe descartarse)
            {'fecha': '2019-01-10', 'url': 'u1', 'titulo': 'Titular A dup url', 'cuerpo': 'Cuerpo dup'},
            # Mismo día y mismo título, distinta URL (depende de deduplicar_titulo_dia)
            {'fecha': '2019-01-10', 'url': 'u2', 'titulo': 'Titular A', 'cuerpo': 'Cuerpo 2'},
            # Fecha corrupta y cuerpo NaN (deben excluirse)
            {'fecha': 'no-es-fecha', 'url': 'u_bad_date', 'titulo': 'Mala fecha', 'cuerpo': 'Cuerpo'},
            {'fecha': '2019-02-01', 'url': 'u_nan', 'titulo': 'Sin cuerpo', 'cuerpo': np.nan},
        ],
        2020: [
            {'fecha': '2020-01-05', 'url': 'u3', 'titulo': 'Titular B', 'cuerpo': 'Cuerpo 3'},
            # Fuera de rango superior (debe excluirse)
            {'fecha': '2020-06-01', 'url': 'u_fuera_sup', 'titulo': 'Fuera sup', 'cuerpo': 'Cuerpo'},
        ],
    })

    df_dedup = cargar_noticias_anuales(
        path_carpeta=str(carpeta),
        prefijo='noticias_de_El Economista_',
        fecha_inicio='2019-01-01',
        fecha_fin='2020-03-01',
        deduplicar_titulo_dia=True,
    )
    assert df_dedup['url'].tolist() == ['u1', 'u3']
    assert df_dedup['fecha'].tolist() == ['2019-01-10', '2020-01-05']
    assert df_dedup['anio'].tolist() == [2019, 2020]

    df_sin_dedup_tit = cargar_noticias_anuales(
        path_carpeta=str(carpeta),
        prefijo='noticias_de_El Economista_',
        fecha_inicio='2019-01-01',
        fecha_fin='2020-03-01',
        deduplicar_titulo_dia=False,
    )
    assert df_sin_dedup_tit['url'].tolist() == ['u1', 'u2', 'u3']


def test_cargar_claves_validas_y_anexar_fila_filtran_errores_y_fuera_rango(tmp_path: Path):
    ruta = tmp_path / 'resultados_test.csv'
    cols = ['id_noticia', 'puntuacion']

    # Creación inicial con cabecera vacía
    claves_ini = cargar_claves_validas(str(ruta), 'id_noticia', 'puntuacion', cols)
    assert claves_ini == set()
    assert ruta.exists()

    filas = [
        {'id_noticia': 1, 'puntuacion': -1.0},    # Válida (borde inferior)
        {'id_noticia': 2, 'puntuacion': 0.0},     # Válida
        {'id_noticia': 3, 'puntuacion': 1.0},     # Válida (borde superior)
        {'id_noticia': 4, 'puntuacion': np.nan},  # Inválida (error)
        {'id_noticia': 5, 'puntuacion': 'ERROR'}, # Inválida (texto)
        {'id_noticia': 6, 'puntuacion': 1.5},     # Inválida (> 1)
        {'id_noticia': 7, 'puntuacion': -1.1},    # Inválida (< -1)
    ]
    for fila in filas:
        anexar_fila_csv(str(ruta), fila, cols)

    claves_ok = cargar_claves_validas(str(ruta), 'id_noticia', 'puntuacion', cols)
    assert claves_ok == {1, 2, 3}


def test_cargar_cache_validacion_conserva_ultima_valida_e_ignora_errores(tmp_path: Path):
    c1 = tmp_path / 'piloto'
    c2 = tmp_path / 'formal'
    c1.mkdir()
    c2.mkdir()

    pd.DataFrame([
        {'url': '  https://ej.es/1  ', 'puntuacion_qwen': 0.5, 'elegible_qwen': True},
        {'url': 'https://ej.es/1', 'puntuacion_qwen': np.nan, 'elegible_qwen': np.nan},
        {'url': 'https://ej.es/2', 'puntuacion_qwen': 2.0, 'elegible_qwen': True},
    ]).to_csv(c1 / 'resultados_qwen.csv', index=False)

    pd.DataFrame([
        {'url': 'https://ej.es/1', 'puntuacion_qwen': -0.5, 'elegible_qwen': True},
        {'url': 'https://ej.es/3', 'puntuacion_qwen': 0.0, 'elegible_qwen': False},
    ]).to_csv(c2 / 'resultados_qwen.csv', index=False)

    cache = cargar_cache_validacion(
        carpetas_conjuntos={'piloto': str(c1), 'formal': str(c2)},
        nombre_archivo='resultados_qwen.csv',
        col_puntuacion='puntuacion_qwen',
        columnas_valor=['puntuacion_qwen', 'elegible_qwen'],
    )

    assert set(cache.keys()) == {'https://ej.es/1', 'https://ej.es/3'}
    assert cache['https://ej.es/1']['puntuacion_qwen'] == -0.5
    assert cache['https://ej.es/3']['puntuacion_qwen'] == 0.0


def test_limpiar_para_json_y_guardar_paquete_resultados_con_indice(tmp_path: Path):
    objeto = {
        'entero': np.int64(7),
        'booleano': np.bool_(True),
        'nan_val': np.nan,
        'inf_val': np.inf,
        'neg_inf': -np.inf,
        'array': np.array([1.0, np.nan, 3.0]),
    }
    limpio = limpiar_para_json(objeto)
    texto_json = json.dumps(limpio, allow_nan=False)
    cargado = json.loads(texto_json)
    assert cargado == {
        'entero': 7,
        'booleano': True,
        'nan_val': None,
        'inf_val': None,
        'neg_inf': None,
        'array': [1.0, None, 3.0],
    }

    df_cm = pd.DataFrame([[5, 1], [0, 4]], index=['Gemini Neg', 'Gemini Pos'], columns=['Qwen Neg', 'Qwen Pos'])
    df_plain = pd.DataFrame({'Metrica': ['r'], 'Valor': [0.9]})

    guardar_paquete_resultados(
        carpeta_salida=str(tmp_path),
        nombre_base='prueba',
        reporte_lineas=['Linea 1', 'Linea 2'],
        resumen_json=objeto,
        tablas={'matriz_confusion': df_cm, 'resumen': df_plain},
        tablas_con_indice=('matriz_confusion',),
    )

    assert (tmp_path / 'prueba_reporte.txt').exists()
    assert (tmp_path / 'prueba_resumen.json').exists()

    # La matriz debe conservar sus etiquetas de fila al leerla con index_col=0
    cm_leida = pd.read_csv(tmp_path / 'tablas_csv' / 'matriz_confusion.csv', index_col=0)
    assert cm_leida.index.tolist() == ['Gemini Neg', 'Gemini Pos']

    # La tabla plana no debe añadir columna de índice numérica extra
    plain_leida = pd.read_csv(tmp_path / 'tablas_csv' / 'resumen.csv')
    assert plain_leida.columns.tolist() == ['Metrica', 'Valor']


# ============================================================================
# 3. TESTS DE `src/metricas_validacion.py`
# ============================================================================

def test_correlaciones_ccc_y_krippendorff_valores_analiticos_exactos():
    # Desplazamiento puro y = x + 1: Pearson=1.0, pero CCC y Krippendorff deben penalizar el sesgo
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = np.array([1.0, 2.0, 3.0, 4.0])

    r, _ = safe_pearsonr(x, y)
    rho, _ = safe_spearmanr(x, y)
    assert r == pytest.approx(1.0, abs=1e-12)
    assert rho == pytest.approx(1.0, abs=1e-12)

    # Analítico: vx=vy=1.25, cov=1.25, (mx-my)^2=1 -> CCC = 2.5 / 3.5 = 5/7
    assert lin_ccc(x, y) == pytest.approx(5.0 / 7.0, abs=1e-12)
    assert lin_ccc(x, y) == pytest.approx(lin_ccc(y, x), abs=1e-12)

    # Analítico: Do=1.0, var(concat, ddof=1)=12/7 -> De=24/7 -> alpha = 1 - 7/24 = 17/24
    assert krippendorff_alpha_interval(x, y) == pytest.approx(17.0 / 24.0, abs=1e-12)
    assert krippendorff_alpha_interval(x, y) == pytest.approx(krippendorff_alpha_interval(y, x), abs=1e-12)

    # Acuerdo perfecto
    assert lin_ccc(x, x) == pytest.approx(1.0, abs=1e-12)
    assert krippendorff_alpha_interval(x, x) == pytest.approx(1.0, abs=1e-12)

    # Casos degenerados (constantes o muestras demasiado pequeñas): deben devolver NaN sin lanzar error
    const = np.array([0.0, 0.0, 0.0, 0.0])
    assert np.isnan(safe_pearsonr(const, const)[0])
    assert np.isnan(safe_spearmanr(const, const)[0])
    assert np.isnan(lin_ccc(const, const))
    assert np.isnan(krippendorff_alpha_interval(const, const))
    assert np.isnan(safe_pearsonr(np.array([0.0, 1.0]), np.array([0.0, 1.0]))[0])


def test_metricas_booleano_ground_truth_y_caso_degenerado():
    # TP=3, FP=1, FN=2, TN=4 -> Acc=70%, Prec=0.75, Rec=0.60, F1=2/3, Kappa=0.40
    y_g = np.array([True, True, True, False, True, True, False, False, False, False])
    y_q = np.array([True, True, True, True, False, False, False, False, False, False])

    m = metricas_booleano(y_g, y_q, 'elegible')
    assert m['N'] == 10
    assert m['Acuerdo (%)'] == pytest.approx(70.0)
    assert m['Precision (True)'] == pytest.approx(0.75)
    assert m['Recall (True)'] == pytest.approx(0.60)
    assert m['F1 (True)'] == pytest.approx(2.0 / 3.0)
    assert m['Kappa'] == pytest.approx(0.40)
    assert m['Tasa True Qwen (%)'] == pytest.approx(40.0)
    assert m['Tasa True Gemini (%)'] == pytest.approx(50.0)

    # Todos False en ambos: no debe dividir por cero ni fallar en cohen_kappa_score
    todos_false = np.zeros(8, dtype=bool)
    m_deg = metricas_booleano(todos_false, todos_false, 'elegible')
    assert m_deg['Acuerdo (%)'] == 100.0
    assert m_deg['Kappa'] == 1.0
    assert m_deg['F1 (True)'] == 0.0


def test_calcular_resumen_continuo_acuerdo_perfecto_y_desplazamiento_constante():
    base = np.array([-1.0, -0.5, 0.0, 0.0, 0.5, 1.0] * 4)

    # 1. Acuerdo perfecto Q == G: no debe haber ruido numérico en HC3/Wald ni NaN en test t
    res_perf = calcular_resumen_continuo(base, base, n_boot=100, seed=42)
    assert res_perf['r'] == pytest.approx(1.0)
    assert res_perf['ccc'] == pytest.approx(1.0)
    assert res_perf['k_alpha'] == pytest.approx(1.0)
    assert res_perf['mae'] == 0.0
    assert res_perf['bland_altman']['t_sesgo'] == 0.0
    assert res_perf['bland_altman']['p_sesgo'] == 1.0
    assert res_perf['calibracion']['intercepto_a'] == 0.0
    assert res_perf['calibracion']['pendiente_b'] == 1.0
    assert res_perf['calibracion']['p_b_eq_1'] == 1.0
    assert res_perf['calibracion']['wald_chi2'] == 0.0
    assert res_perf['calibracion']['wald_p'] == 1.0

    # 2. Desplazamiento constante Q = G + 0.5 -> G = -0.5 + 1.0 * Q
    g_shift = np.array([-1.0, -0.5, 0.0, 0.5] * 6)
    q_shift = g_shift + 0.5
    res_shift = calcular_resumen_continuo(q_shift, g_shift, n_boot=100, seed=42)
    assert res_shift['bland_altman']['sesgo_medio_q_menos_g'] == pytest.approx(0.5)
    assert res_shift['bland_altman']['sd_diferencia'] == pytest.approx(0.0)
    assert res_shift['bland_altman']['p_sesgo'] == 0.0
    assert res_shift['calibracion']['intercepto_a'] == pytest.approx(-0.5)
    assert res_shift['calibracion']['pendiente_b'] == pytest.approx(1.0)
    assert res_shift['calibracion']['wald_p'] == 0.0


def test_calcular_resumen_continuo_calibracion_con_ruido_y_serie_constante():
    rng = np.random.default_rng(123)
    q = rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0], size=200)
    # Relación lineal conocida con ruido: G = 0.10 + 0.60 * Q + eps
    g = 0.10 + 0.60 * q + rng.normal(0.0, 0.05, size=200)

    res = calcular_resumen_continuo(q, g, n_boot=200, seed=42)
    cal = res['calibracion']
    ba = res['bland_altman']

    assert cal['intercepto_a'] == pytest.approx(0.10, abs=0.03)
    assert cal['pendiente_b'] == pytest.approx(0.60, abs=0.05)
    assert cal['p_b_eq_1'] < 0.001
    assert cal['wald_p'] < 0.001
    assert ba['limite_acuerdo_superior_95'] == pytest.approx(
        ba['sesgo_medio_q_menos_g'] + 1.96 * ba['sd_diferencia']
    )

    # Serie constante en Q -> calibración en NaN sin lanzar excepción
    res_const = calcular_resumen_continuo(np.zeros(10), np.linspace(-1, 1, 10), n_boot=50, seed=42)
    assert np.isnan(res_const['calibracion']['pendiente_b'])


def test_calcular_polaridad_inversion_signo_y_sin_ceros_conjuntos():
    # 10 casos controlados:
    # 2 pares (0,0), 2 acuerdos (-,-), 2 acuerdos (+,+),
    # 2 desacuerdos con cero (-0.5 vs 0 y 0 vs +0.5 -> NO son inversión de signo),
    # 2 inversiones reales (+1 vs -0.5 y -1 vs +0.5 -> 20% del total)
    q = np.array([0.0, 0.0, -1.0, -0.5, 0.5, 1.0, -0.5, 0.0, 1.0, -1.0])
    g = np.array([0.0, 0.0, -0.5, -0.5, 1.0, 1.0,  0.0, 0.5, -0.5, 0.5])

    df_cm, res = calcular_polaridad(q, g)
    assert df_cm.values.sum() == 10
    assert res['acuerdo_exacto_3clases_pct'] == pytest.approx(60.0)
    assert res['inversion_signo_pct'] == pytest.approx(20.0)
    assert res['n_sin_ceros_conjuntos'] == 8
    assert res['mae_sin_ceros_conjuntos'] == pytest.approx(np.mean(np.abs(q[2:] - g[2:])))


def test_correlacion_cruzada_detecta_lag_exacto_muestra_comun_y_huecos():
    idx = pd.date_range('2022-02-01', periods=25, freq='D')
    t = np.arange(25, dtype=float)
    f = lambda u: np.sin(u * 0.7) + 0.4 * np.cos(u * 1.3)

    # Gemini va retrasado 2 días respecto a Qwen: Gemini(t) = Qwen(t - 2) -> Gemini(t + 2) = Qwen(t)
    # La CCF evalúa corr(Qwen(t), Gemini(t + lag)), luego el máximo exacto (r=1.0) debe estar en lag = +2.
    sq = pd.Series(f(t), index=idx)
    sg = pd.Series(f(t - 2.0), index=idx)

    df_ccf = calcular_correlacion_cruzada(sq, sg, max_lag=3, muestra_comun=True)
    assert df_ccf['N'].nunique() == 1
    assert int(df_ccf['N'].iloc[0]) == 25 - 2 * 3

    fila_max = df_ccf.loc[df_ccf['Pearson_r'].idxmax()]
    assert int(fila_max['Lag_dias']) == 2
    assert float(fila_max['Pearson_r']) == pytest.approx(1.0, abs=1e-12)

    # Con hueco de calendario (eliminamos 2 días intermedios): reindex('D') preserva lag=+2 exacto
    sq_hueco = sq.drop(idx[[10, 11]])
    sg_hueco = sg.drop(idx[[10, 11]])
    df_ccf_hueco = calcular_correlacion_cruzada(sq_hueco, sg_hueco, max_lag=3, muestra_comun=True)
    fila_max_h = df_ccf_hueco.loc[df_ccf_hueco['Pearson_r'].idxmax()]
    assert int(fila_max_h['Lag_dias']) == 2
    assert float(fila_max_h['Pearson_r']) == pytest.approx(1.0, abs=1e-12)


def test_graficas_dispersion_y_bland_altman_exportan_svg_y_png(tmp_path: Path):
    q = np.array([-1.0, -0.5, 0.0, 0.0, 0.5, 1.0])
    g = np.array([-0.5, -0.5, 0.0, 0.0, 0.5, 1.0])

    r_disp = graficar_dispersion(
        q=q, g=g, alpha_cal=0.0, beta_cal=0.95, r_val=0.95,
        ccc_val=0.94, k_alpha=0.94, mae=0.08,
        carpeta_salida=str(tmp_path), mostrar=False,
    )
    r_ba = graficar_bland_altman(
        q=q, g=g, carpeta_salida=str(tmp_path), mostrar=False, jitter=0.015,
    )

    for rutas in (r_disp, r_ba):
        for ext in ('svg', 'png'):
            p = Path(rutas[ext])
            assert p.exists() and p.stat().st_size > 0


# ============================================================================
# 4. TESTS DE `src/clientes_llm.py` (CON MOCKS, SIN OLLAMA NI API REAL)
# ============================================================================

def test_helpers_clientes_llm_limpieza_json_y_deteccion_rpd():
    assert _es_limite_diario('Quota exceeded: GenerateRequestsPerDayPerProject') is True
    assert _es_limite_diario('requests per day limit reached') is True
    assert _es_limite_diario('Rate limit exceeded: requests per minute (RPM)') is False

    envuelto = '```json\n{"a": 1}\n```'
    assert _limpiar_json_bruto(envuelto) == '{"a": 1}'
    assert _limpiar_json_bruto('  {"a": 1}  ') == '{"a": 1}'


def test_cliente_qwen_evaluar_ok_y_error_con_mock(monkeypatch, csv_few_shot_2018: Path):
    json_valido = json.dumps({
        'razonamiento': 'El empleo industrial crece con fuerza en Espana.',
        'involucra_espana': True,
        'describe_actividad_actual': True,
        'impacto_economia_real': True,
        'direccion': 'positiva',
        'intensidad': 'fuerte',
    })
    respuestas = iter([
        {'response': f'```json\n{json_valido}\n```'},
        {'response': '{json_roto'},
    ])

    class FakeOllamaClient:
        def generate(self, model, prompt, format, options, think=False):
            return next(respuestas)

    monkeypatch.setattr('src.clientes_llm.ollama.Client', FakeOllamaClient)
    monkeypatch.setattr(
        'src.clientes_llm.construir_prompt',
        lambda texto: construir_prompt(texto, str(csv_few_shot_2018)),
    )

    cliente = ClienteQwen()
    ok = cliente.evaluar('Noticia positiva.')
    assert ok['error'] is False
    assert ok['elegible'] is True
    assert ok['puntuacion'] == 1.0

    err = cliente.evaluar('Noticia que provoca json roto.')
    assert err['error'] is True
    assert np.isnan(err['puntuacion'])
    assert err['detalle_error'].startswith('QWEN_ERROR:')


def test_cliente_gemini_reintento_503_y_corte_cuota_diaria(monkeypatch, csv_few_shot_2018: Path):
    class FakeAPIError(APIError):
        def __init__(self, code: int, mensaje: str):
            Exception.__init__(self, mensaje)
            self.code = code

    json_valido = json.dumps({
        'razonamiento': 'Contracción industrial moderada en España.',
        'involucra_espana': True,
        'describe_actividad_actual': True,
        'impacto_economia_real': True,
        'direccion': 'negativa',
        'intensidad': 'moderada',
    })

    # Escenario A: 503 transitorio en intento 1 -> éxito en intento 2
    llamadas = {'n': 0}

    class FakeModels503:
        def generate_content(self, model, contents, config):
            llamadas['n'] += 1
            if llamadas['n'] == 1:
                raise FakeAPIError(503, '503 Service Unavailable')
            return SimpleNamespace(text=json_valido)

    class FakeGenaiClient503:
        def __init__(self, api_key):
            self.models = FakeModels503()

    monkeypatch.setenv(GEMINI_API_KEY_ENV, 'clave-falsa-test')
    monkeypatch.setattr('src.clientes_llm.genai.Client', FakeGenaiClient503)
    monkeypatch.setattr('src.clientes_llm.time.sleep', lambda _s: None)
    monkeypatch.setattr(
        'src.clientes_llm.construir_prompt',
        lambda texto: construir_prompt(texto, str(csv_few_shot_2018)),
    )

    cli_ok = ClienteGemini(max_reintentos=3)
    res = cli_ok.evaluar('Noticia con 503 inicial.', id_etiqueta='test:1')
    assert llamadas['n'] == 2
    assert res['error'] is False
    assert res['puntuacion'] == -0.5

    # Escenario B: 429 de límite diario (perDay) -> debe cortar en el primer intento con CuotaDiariaAgotadaError
    llamadas_rpd = {'n': 0}

    class FakeModelsRPD:
        def generate_content(self, model, contents, config):
            llamadas_rpd['n'] += 1
            raise FakeAPIError(429, '429 RESOURCE_EXHAUSTED GenerateRequestsPerDay')

    class FakeGenaiClientRPD:
        def __init__(self, api_key):
            self.models = FakeModelsRPD()

    monkeypatch.setattr('src.clientes_llm.genai.Client', FakeGenaiClientRPD)
    cli_rpd = ClienteGemini(max_reintentos=4)
    with pytest.raises(CuotaDiariaAgotadaError):
        cli_rpd.evaluar('Noticia sin cuota.', id_etiqueta='test:2')
    assert llamadas_rpd['n'] == 1


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))