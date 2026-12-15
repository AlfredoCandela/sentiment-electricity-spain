"""
Unit and integration tests for validation scripts (01-04):
stratified sampling without overlap, resumable Qwen/Gemini scoring with URL caching,
API quota handling, strict id-to-URL integrity checks, and micro-agreement metrics.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.esquema_llm import aplicar_sufijo_evaluacion, fila_error_evaluacion


# ============================================================================
# 1. TESTS DEL SCRIPT 01 (`01_crear_muestras_validacion.py`)
# ============================================================================

def test_01_muestreo_estratificado_equilibrado_y_determinista(cargador_script):
    mod01 = cargador_script('01_crear_muestras_validacion.py')

    filas = []
    for anio in (2019, 2020, 2021):
        for dia in range(1, 21):
            filas.append({
                'fecha': f'{anio}-01-{dia:02d}',
                'anio': anio,
                'url': f'https://ej.es/{anio}/{dia}',
                'titulo': f'  Titular {anio}-{dia}  ',
                'cuerpo': f'Primer parrafo {anio}-{dia}.\nSegundo parrafo ignorado.',
            })
    df = pd.DataFrame(filas)

    m1 = mod01.muestrear_estratificado_por_anio(df, n_total=10, semilla=42)
    m2 = mod01.muestrear_estratificado_por_anio(df, n_total=10, semilla=42)

    assert len(m1) == 10
    assert m1['anio'].value_counts().sort_index().to_dict() == {2019: 4, 2020: 3, 2021: 3}
    assert m1['id_noticia'].tolist() == list(range(10))
    assert m1['fecha'].is_monotonic_increasing
    assert m1['url'].tolist() == m2['url'].tolist()
    assert 'Segundo parrafo ignorado.' not in m1['texto_evaluar'].iloc[0]


def test_01_main_conjuntos_disjuntos_y_proteccion_sobrescritura(
    tmp_path, monkeypatch, cargador_script, escribir_corpus_sintetico
):
    mod01 = cargador_script('01_crear_muestras_validacion.py')

    datos_anios = {}
    for anio in (2019, 2020, 2021):
        datos_anios[anio] = [
            {
                'fecha': f'{anio}-02-{dia:02d}',
                'url': f'https://ej.es/{anio}/d{dia:02d}',
                'titulo': f'Noticia {anio} dia {dia}',
                'cuerpo': f'Cuerpo del dia {dia} en {anio}.\nLinea 2.',
            }
            for dia in range(1, 21)
        ]
    carpeta_corpus = escribir_corpus_sintetico(datos_anios)

    conjuntos = {
        'piloto': str(tmp_path / 'val' / 'piloto'),
        'formal': str(tmp_path / 'val' / 'formal_1000'),
        'movil': str(tmp_path / 'val' / 'movil_60d'),
    }
    monkeypatch.setattr(mod01, 'CONJUNTOS_VALIDACION', conjuntos)
    monkeypatch.setattr(mod01, 'PATH_BASE', str(carpeta_corpus))
    monkeypatch.setattr(mod01, 'FECHA_INICIO_VALIDACION', '2019-01-01')
    monkeypatch.setattr(mod01, 'FECHA_FIN_VALIDACION', '2021-12-31')
    monkeypatch.setattr(mod01, 'MOVIL_60D_INICIO', '2020-02-05')
    monkeypatch.setattr(mod01, 'MOVIL_60D_FIN', '2020-02-14')
    monkeypatch.setattr(mod01, 'N_MUESTRA_PILOTO', 9)
    monkeypatch.setattr(mod01, 'N_MUESTRA_FORMAL', 15)
    monkeypatch.setattr(mod01, 'FORZAR_REGENERACION', False)

    mod01.main()

    df_p = pd.read_csv(Path(conjuntos['piloto']) / 'muestra.csv')
    df_f = pd.read_csv(Path(conjuntos['formal']) / 'muestra.csv')
    df_m = pd.read_csv(Path(conjuntos['movil']) / 'muestra.csv')

    assert len(df_p) == 9
    assert len(df_f) == 15
    assert set(df_p['url']).isdisjoint(set(df_f['url']))
    assert df_m['fecha'].min() == '2020-02-05'
    assert df_m['fecha'].max() == '2020-02-14'
    assert len(df_m) == 10

    # Con FORZAR_REGENERACION = False no debe sobrescribir los muestra.csv congelados
    ruta_piloto = Path(conjuntos['piloto']) / 'muestra.csv'
    df_centinela = df_p.head(2).copy()
    df_centinela.to_csv(ruta_piloto, index=False)

    mod01.main()
    assert len(pd.read_csv(ruta_piloto)) == 2

    # Con FORZAR_REGENERACION = True sí debe regenerarlos completos
    monkeypatch.setattr(mod01, 'FORZAR_REGENERACION', True)
    mod01.main()
    assert len(pd.read_csv(ruta_piloto)) == 9


# ============================================================================
# 2. TESTS DEL SCRIPT 02 (`02_puntuar_validacion_qwen.py`)
# ============================================================================

def test_02_reanudacion_errores_cache_y_limite_sesion(
    tmp_path, monkeypatch, cargador_script, fabrica_evaluacion
):
    mod02 = cargador_script('02_puntuar_validacion_qwen.py')

    carpeta_piloto = tmp_path / 'piloto'
    carpeta_movil = tmp_path / 'movil'
    carpeta_piloto.mkdir()
    carpeta_movil.mkdir()

    conjuntos = {'piloto': str(carpeta_piloto), 'movil': str(carpeta_movil)}
    monkeypatch.setattr(mod02, 'CONJUNTOS_VALIDACION', conjuntos)

    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2022-02-01', 'anio': 2022, 'url': 'https://ej.es/0', 'titulo': 'T0', 'texto_evaluar': 'Texto 0'},
        {'id_noticia': 1, 'fecha': '2022-02-02', 'anio': 2022, 'url': 'https://ej.es/1', 'titulo': 'T1', 'texto_evaluar': 'Texto 1'},
        {'id_noticia': 2, 'fecha': '2022-02-03', 'anio': 2022, 'url': 'https://ej.es/2', 'titulo': 'T2', 'texto_evaluar': 'Texto 2'},
        {'id_noticia': 3, 'fecha': '2022-02-04', 'anio': 2022, 'url': 'https://ej.es/3', 'titulo': 'T3', 'texto_evaluar': 'Texto 3'},
    ]).to_csv(carpeta_piloto / 'muestra.csv', index=False)

    # Estado previo en piloto: id=0 ya válido (+0.5), id=1 falló antes (NaN -> debe reintentarse)
    fila_ok = {
        'id_noticia': 0, 'fecha': '2022-02-01', 'url': 'https://ej.es/0',
        **fabrica_evaluacion(direccion='positiva', intensidad='moderada', sufijo='qwen'),
    }
    fila_err = {
        'id_noticia': 1, 'fecha': '2022-02-02', 'url': 'https://ej.es/1',
        **aplicar_sufijo_evaluacion(fila_error_evaluacion('timeout previo'), 'qwen'),
    }
    pd.DataFrame([fila_ok, fila_err], columns=mod02.COLS_SALIDA).to_csv(
        carpeta_piloto / 'resultados_qwen.csv', index=False
    )

    # Muestra movil comparte la URL https://ej.es/0 (caché) + 1 URL nueva
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2022-02-01', 'anio': 2022, 'url': 'https://ej.es/0', 'titulo': 'T0', 'texto_evaluar': 'Texto 0'},
        {'id_noticia': 1, 'fecha': '2022-02-05', 'anio': 2022, 'url': 'https://ej.es/nueva', 'titulo': 'TN', 'texto_evaluar': 'Texto nueva'},
    ]).to_csv(carpeta_movil / 'muestra.csv', index=False)

    llamadas_llm: list[str] = []

    class FakeClienteQwen:
        def evaluar(self, texto: str) -> dict:
            llamadas_llm.append(texto)
            return fabrica_evaluacion(direccion='negativa', intensidad='moderada')

    monkeypatch.setattr(mod02, 'ClienteQwen', FakeClienteQwen)

    # 1) Con limite=2 sobre piloto: salta id=0, reintenta id=1 y evalúa id=2; deja id=3 pendiente
    mod02.puntuar_conjunto('piloto', limite=2, usar_cache=True)
    assert llamadas_llm == ['Texto 1', 'Texto 2']

    # 2) Sin límite sobre piloto: evalúa únicamente id=3
    mod02.puntuar_conjunto('piloto', limite=None, usar_cache=True)
    assert llamadas_llm == ['Texto 1', 'Texto 2', 'Texto 3']

    # 3) Sobre movil: https://ej.es/0 debe copiarse desde caché (+0.5) sin llamar al LLM
    mod02.puntuar_conjunto('movil', limite=None, usar_cache=True)
    assert llamadas_llm == ['Texto 1', 'Texto 2', 'Texto 3', 'Texto nueva']

    df_res_movil = pd.read_csv(carpeta_movil / 'resultados_qwen.csv')
    assert len(df_res_movil) == 2
    assert df_res_movil.loc[df_res_movil['id_noticia'] == 0, 'puntuacion_qwen'].iloc[0] == pytest.approx(0.5)
    assert df_res_movil.loc[df_res_movil['id_noticia'] == 1, 'puntuacion_qwen'].iloc[0] == pytest.approx(-0.5)


# ============================================================================
# 3. TESTS DEL SCRIPT 03 (`03_puntuar_validacion_gemini.py`)
# ============================================================================

def test_03_cache_sin_gasto_api_presupuesto_y_corte_cuota_diaria(
    tmp_path, monkeypatch, cargador_script, fabrica_evaluacion
):
    mod03 = cargador_script('03_puntuar_validacion_gemini.py')

    c_piloto = tmp_path / 'piloto'
    c_formal = tmp_path / 'formal'
    c_movil = tmp_path / 'movil'
    for c in (c_piloto, c_formal, c_movil):
        c.mkdir()

    conjuntos = {'piloto': str(c_piloto), 'formal': str(c_formal), 'movil': str(c_movil)}
    monkeypatch.setattr(mod03, 'CONJUNTOS_VALIDACION', conjuntos)
    monkeypatch.setattr(mod03, 'PAUSA_SEGUNDOS', 6.5)

    # Piloto ya tiene 1 noticia completada en caché (+1.0)
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2022-02-01', 'anio': 2022, 'url': 'https://ej.es/cache', 'titulo': 'TC', 'texto_evaluar': 'Cache'},
    ]).to_csv(c_piloto / 'muestra.csv', index=False)
    pd.DataFrame([{
        'id_noticia': 0, 'fecha': '2022-02-01', 'url': 'https://ej.es/cache',
        **fabrica_evaluacion(direccion='positiva', intensidad='fuerte', sufijo='gemini'),
    }], columns=mod03.COLS_SALIDA).to_csv(c_piloto / 'resultados_gemini.csv', index=False)

    # Formal: id=0 viene de caché; id=1, 2, 3 requieren API real
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2022-02-01', 'anio': 2022, 'url': 'https://ej.es/cache', 'titulo': 'TC', 'texto_evaluar': 'Cache'},
        {'id_noticia': 1, 'fecha': '2022-02-02', 'anio': 2022, 'url': 'https://ej.es/a1', 'titulo': 'A1', 'texto_evaluar': 'API 1'},
        {'id_noticia': 2, 'fecha': '2022-02-03', 'anio': 2022, 'url': 'https://ej.es/a2', 'titulo': 'A2', 'texto_evaluar': 'API 2'},
        {'id_noticia': 3, 'fecha': '2022-02-04', 'anio': 2022, 'url': 'https://ej.es/a3', 'titulo': 'A3', 'texto_evaluar': 'API 3'},
    ]).to_csv(c_formal / 'muestra.csv', index=False)

    # Movil: 1 noticia nueva (no debería tocarse si formal agota cuota en modo 'todos')
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2022-02-05', 'anio': 2022, 'url': 'https://ej.es/m0', 'titulo': 'M0', 'texto_evaluar': 'Movil 0'},
    ]).to_csv(c_movil / 'muestra.csv', index=False)

    sleeps: list[float] = []
    monkeypatch.setattr(mod03.time, 'sleep', lambda seg: sleeps.append(seg))

    # Escenario A: presupuesto_api=1 -> debe resolver id=0 (caché, sin sleep) + id=1 (API, sin sleep al ser la última)
    llamadas_a: list[str] = []

    class FakeGeminiOK:
        def evaluar(self, texto: str, id_etiqueta: str = '') -> dict:
            llamadas_a.append(id_etiqueta)
            return fabrica_evaluacion(direccion='positiva', intensidad='moderada')

    monkeypatch.setattr(mod03, 'ClienteGemini', FakeGeminiOK)

    usadas, cuota_ag, interr, _ = mod03.puntuar_conjunto('formal', presupuesto_api=1, usar_cache=True)
    assert usadas == 1
    assert cuota_ag is False
    assert interr is False
    assert llamadas_a == ['formal:id=1']
    assert sleeps == []  # La caché no duerme y tras la única llamada API tampoco duerme

    df_f_a = pd.read_csv(c_formal / 'resultados_gemini.csv')
    assert df_f_a['id_noticia'].tolist() == [0, 1]
    assert df_f_a.loc[df_f_a['id_noticia'] == 0, 'puntuacion_gemini'].iloc[0] == pytest.approx(1.0)

    # Escenario B: en main() con CONJUNTO='todos', id=2 acierta y id=3 dispara CuotaDiariaAgotadaError
    llamadas_b: list[str] = []

    class FakeGeminiCuota:
        def evaluar(self, texto: str, id_etiqueta: str = '') -> dict:
            llamadas_b.append(id_etiqueta)
            if id_etiqueta == 'formal:id=3':
                raise mod03.CuotaDiariaAgotadaError('RPD agotado en prueba')
            return fabrica_evaluacion(direccion='negativa', intensidad='moderada')

    monkeypatch.setattr(mod03, 'ClienteGemini', FakeGeminiCuota)
    monkeypatch.setattr(mod03, 'CONJUNTO', 'todos')
    monkeypatch.setattr(mod03, 'MAX_PETICIONES_SESION', 10)
    monkeypatch.setattr(mod03, 'USAR_CACHE', True)

    mod03.main()

    assert llamadas_b == ['formal:id=2', 'formal:id=3']
    assert len(sleeps) == 1  # Una pausa entre la llamada API exitosa (id=2) y el intento siguiente (id=3)

    df_f_b = pd.read_csv(c_formal / 'resultados_gemini.csv')
    # id=3 NO debe quedar escrito como error en el CSV y movil no debe haberse evaluado
    assert df_f_b['id_noticia'].tolist() == [0, 1, 2]
    assert not (c_movil / 'resultados_gemini.csv').exists()


# ============================================================================
# 4. TESTS DEL SCRIPT 04 (`04_evaluar_validacion_micro.py`)
# ============================================================================

def test_04_deduplicacion_integridad_url_y_escala_discreta(tmp_path, monkeypatch, cargador_script):
    mod04 = cargador_script('04_evaluar_validacion_micro.py')

    # 1. Deduplicación: prioriza última válida sobre error posterior; entre dos válidas, última
    df_raw = pd.DataFrame([
        {'id_noticia': 1, 'puntuacion_qwen': 0.5},
        {'id_noticia': 1, 'puntuacion_qwen': np.nan},  # Error posterior no debe pisar la válida
        {'id_noticia': 2, 'puntuacion_qwen': 0.5},
        {'id_noticia': 2, 'puntuacion_qwen': -0.5},    # Segunda válida sí reemplaza a la primera
        {'id_noticia': 3, 'puntuacion_qwen': np.nan},  # Solo error -> se conserva como NaN
    ])
    df_ded = mod04._deduplicar_resultados(df_raw, 'puntuacion_qwen').set_index('id_noticia')
    assert df_ded.loc[1, 'puntuacion_qwen'] == pytest.approx(0.5)
    assert df_ded.loc[2, 'puntuacion_qwen'] == pytest.approx(-0.5)
    assert pd.isna(df_ded.loc[3, 'puntuacion_qwen'])

    # 2. Integridad id_noticia <-> url: debe lanzar ValueError si no coinciden
    carpeta = tmp_path / 'piloto'
    carpeta.mkdir()
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2021-01-01', 'anio': 2021, 'url': 'https://ej.es/correcta', 'titulo': 'T0'},
    ]).to_csv(carpeta / 'muestra.csv', index=False)
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2021-01-01', 'url': 'https://ej.es/DISTINTA', 'puntuacion_qwen': 0.0, 'elegible_qwen': False},
    ]).to_csv(carpeta / 'resultados_qwen.csv', index=False)
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2021-01-01', 'url': 'https://ej.es/correcta', 'puntuacion_gemini': 0.0, 'elegible_gemini': False},
    ]).to_csv(carpeta / 'resultados_gemini.csv', index=False)

    monkeypatch.setattr(mod04, 'CONJUNTO', 'piloto')
    with pytest.raises(ValueError, match='Desajuste de integridad'):
        mod04.cargar_datos_emparejados(str(carpeta))

    # 3. Corrigiendo URL e inyectando valor no discreto (0.25): debe registrarlo en calidad
    pd.DataFrame([
        {'id_noticia': 0, 'fecha': '2021-01-01', 'url': 'https://ej.es/correcta', 'puntuacion_qwen': 0.25, 'elegible_qwen': True},
    ]).to_csv(carpeta / 'resultados_qwen.csv', index=False)

    _, calidad, lineas = mod04.cargar_datos_emparejados(str(carpeta))
    assert calidad['fuera_escala_discreta_qwen'] == 1
    assert calidad['fuera_escala_discreta_gemini'] == 0
    assert any('fuera de [-1.0, -0.5, 0.0, 0.5, 1.0]' in lin for lin in lineas)


def test_04_booleanos_mixtos_y_filtro_min_elegibles_periodo(cargador_script):
    mod04 = cargador_script('04_evaluar_validacion_micro.py')

    # Booleanos con strings, números, NaN y texto corrupto: NaN/corrupto NO deben volverse True
    s = mod04._a_bool_seguro(pd.Series(['True', 'false', '1.0', '0', np.nan, 'desconocido', True, False]))
    assert s.iloc[0] is True
    assert s.iloc[1] is False
    assert s.iloc[2] is True
    assert s.iloc[3] is False
    assert pd.isna(s.iloc[4])
    assert pd.isna(s.iloc[5])
    # Sobre 6 observaciones válidas hay 3 True -> 50.0%
    assert mod04._tasa_true_pct(s) == pytest.approx(50.0)

    df_bool_test = pd.DataFrame({
        'elegible_gemini': mod04._a_bool_seguro(pd.Series(['True', 'False', 'True', np.nan, 'False'])),
        'elegible_qwen': mod04._a_bool_seguro(pd.Series(['True', 'True', 'True', 'True', 'False'])),
    })
    df_res_b = mod04.evaluar_filtros_booleanos(df_bool_test)
    assert len(df_res_b) == 1
    assert int(df_res_b.loc[0, 'N']) == 4  # La fila con NaN se excluye limpiamente
    assert df_res_b.loc[0, 'Acuerdo (%)'] == pytest.approx(75.0)

    # Agregación mensual: 3 meses con N=5 cada uno, pero solo 2 meses tienen >=3 elegibles
    filas = []
    patrones_mes = [
        ('2021-01', [1.0, 0.5, 0.5, 0.0, 0.0], [True, True, True, False, False]),   # 3 elegibles
        ('2021-02', [-1.0, -0.5, -0.5, 0.0, 0.0], [True, True, True, False, False]), # 3 elegibles
        ('2021-03', [0.5, 0.0, 0.0, 0.0, 0.0], [True, False, False, False, False]),  # solo 1 elegible
    ]
    for mes, scores, elegs in patrones_mes:
        for i, (sc, el) in enumerate(zip(scores, elegs), start=1):
            filas.append({
                'fecha': f'{mes}-{i:02d}',
                'puntuacion_qwen': sc,
                'puntuacion_gemini': sc,
                'elegible_qwen': el,
                'elegible_gemini': el,
            })
    df_agg, res_agg = mod04.evaluar_agregacion_periodo(
        pd.DataFrame(filas), freq='M', min_noticias=5, min_elegibles=3
    )
    assert len(df_agg) == 3
    assert res_agg['n_periodos'] == 3
    assert res_agg['n_periodos_elegibles'] == 2
    assert res_agg['global_pearson_r'] == pytest.approx(1.0)
    assert np.isnan(res_agg['elegibles_pearson_r'])  # Solo 2 periodos elegibles (< 3)


def test_04_main_exporta_paquete_completo_y_matrices_con_indice(
    tmp_path, monkeypatch, cargador_script, fabrica_evaluacion
):
    mod04 = cargador_script('04_evaluar_validacion_micro.py')

    carpeta_piloto = tmp_path / 'val' / 'piloto'
    carpeta_res = tmp_path / 'resultados'
    carpeta_piloto.mkdir(parents=True)

    # 20 noticias sintéticas (2 años) con señal variada y 2 discrepancias conocidas
    specs = [
        # (anio, mes, dia, dir_q, int_q, el_q, dir_g, int_g, el_g)
        (2021, 1, 1, 'positiva', 'fuerte', True, 'positiva', 'fuerte', True),
        (2021, 1, 2, 'positiva', 'moderada', True, 'positiva', 'moderada', True),
        (2021, 1, 3, 'negativa', 'fuerte', True, 'negativa', 'fuerte', True),
        (2021, 1, 4, 'negativa', 'moderada', True, 'negativa', 'moderada', True),
        (2021, 1, 5, 'negativa', 'moderada', True, 'negativa', 'fuerte', True),   # diff_abs = 0.5
        (2021, 2, 1, 'positiva', 'fuerte', True, 'neutra', 'nula', False),        # diff_abs = 1.0 (top 1)
        (2021, 2, 2, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2021, 2, 3, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2021, 2, 4, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2021, 2, 5, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2022, 3, 1, 'positiva', 'fuerte', True, 'positiva', 'fuerte', True),
        (2022, 3, 2, 'negativa', 'fuerte', True, 'negativa', 'fuerte', True),
        (2022, 3, 3, 'positiva', 'moderada', True, 'positiva', 'moderada', True),
        (2022, 3, 4, 'negativa', 'moderada', True, 'negativa', 'moderada', True),
        (2022, 3, 5, 'neutra', 'nula', True, 'neutra', 'nula', True),
        (2022, 4, 1, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2022, 4, 2, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2022, 4, 3, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2022, 4, 4, 'neutra', 'nula', False, 'neutra', 'nula', False),
        (2022, 4, 5, 'neutra', 'nula', False, 'neutra', 'nula', False),
    ]

    filas_m, filas_q, filas_g = [], [], []
    for i, (anio, mes, dia, dq, iq, eq, dg, ig, eg) in enumerate(specs):
        fecha = f'{anio}-{mes:02d}-{dia:02d}'
        url = f'https://ej.es/{i}'
        filas_m.append({'id_noticia': i, 'fecha': fecha, 'anio': anio, 'url': url, 'titulo': f'Titular {i}'})
        filas_q.append({
            'id_noticia': i, 'fecha': fecha, 'url': url,
            **fabrica_evaluacion(
                involucra_espana=eq, describe_actividad_actual=eq, impacto_economia_real=eq,
                direccion=dq, intensidad=iq, sufijo='qwen',
            ),
        })
        filas_g.append({
            'id_noticia': i, 'fecha': fecha, 'url': url,
            **fabrica_evaluacion(
                involucra_espana=eg, describe_actividad_actual=eg, impacto_economia_real=eg,
                direccion=dg, intensidad=ig, sufijo='gemini',
            ),
        })

    pd.DataFrame(filas_m).to_csv(carpeta_piloto / 'muestra.csv', index=False)
    pd.DataFrame(filas_q).to_csv(carpeta_piloto / 'resultados_qwen.csv', index=False)
    pd.DataFrame(filas_g).to_csv(carpeta_piloto / 'resultados_gemini.csv', index=False)

    monkeypatch.setattr(mod04, 'CONJUNTO', 'piloto')
    monkeypatch.setattr(mod04, 'CONJUNTOS_VALIDACION', {'piloto': str(carpeta_piloto)})
    monkeypatch.setattr(mod04, 'CARPETA_RESULTADOS', str(carpeta_res))
    monkeypatch.setattr(mod04, 'N_BOOT', 50)
    monkeypatch.setattr(mod04, 'TOP_N_DISCREPANCIAS', 5)

    mod04.main()

    out = carpeta_res / 'validacion_piloto'
    assert (out / 'validacion_micro_reporte.txt').exists()
    resumen = json.loads((out / 'validacion_micro_resumen.json').read_text(encoding='utf-8'))
    assert resumen['calidad_muestra']['noticias_validas_analisis'] == 20


    # Matrices de confusión deben conservar etiquetas de fila (tablas_con_indice)
    cm3 = pd.read_csv(out / 'tablas_csv' / 'matriz_confusion_3clases.csv', index_col=0)
    cm5 = pd.read_csv(out / 'tablas_csv' / 'matriz_confusion_5niveles.csv', index_col=0)
    assert cm3.index.tolist() == ['Gemini Neg (<0)', 'Gemini Neu (=0)', 'Gemini Pos (>0)']
    assert cm5.index.tolist() == ['Gemini -1.0', 'Gemini -0.5', 'Gemini 0.0', 'Gemini +0.5', 'Gemini +1.0']

    # La mayor discrepancia (id=5, |Q-G|=1.0) debe ir primera en auditoría
    df_disc = pd.read_csv(out / 'tablas_csv' / 'auditoria_discrepancias_top5.csv')
    assert int(df_disc.loc[0, 'id_noticia']) == 5
    assert df_disc.loc[0, 'diferencia_abs'] == pytest.approx(1.0)





if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))