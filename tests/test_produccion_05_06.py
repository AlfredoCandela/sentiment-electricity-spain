"""
Unit and integration tests for full-corpus production scripts (05-06):
atomic error cleanup, validation cache reuse, consecutive-error circuit breaker,
interrupt buffer flushing, and strictly past-looking [d-W, d-1] rolling aggregation.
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

from src.esquema_llm import (
    CAMPOS_BASE_EVALUACION,
    aplicar_sufijo_evaluacion,
    fila_error_evaluacion,
)


# ============================================================================
# 1. TESTS DEL SCRIPT 06 (`05_puntuar_corpus_qwen.py`)
# ============================================================================

def test_06_limpiar_csv_anio_elimina_errores_duplicados_y_sin_tmp(
    tmp_path, cargador_script, fabrica_evaluacion
):
    mod06 = cargador_script('05_puntuar_corpus_qwen.py')
    ruta = tmp_path / 'puntuaciones_El Economista_2018.csv'

    def _fila(url, datos):
        return {'fecha': '2018-12-01', 'url': url, 'titulo': f'Tit {url}', **datos}

    filas = [
        # u1: válida (+0.5) seguida de error posterior -> debe sobrevivir la válida (+0.5)
        _fila('  https://ej.es/1  ', fabrica_evaluacion(direccion='positiva', intensidad='moderada')),
        _fila('https://ej.es/1', fila_error_evaluacion('Failed to connect to Ollama')),
        # u2: dos válidas distintas -> debe conservarse la última (-0.5)
        _fila('https://ej.es/2', fabrica_evaluacion(direccion='positiva', intensidad='moderada')),
        _fila('https://ej.es/2', fabrica_evaluacion(direccion='negativa', intensidad='moderada')),
        # u3: solo error -> debe eliminarse
        _fila('https://ej.es/3', fila_error_evaluacion('timeout')),
        # u4: puntuación fuera de [-1, 1] -> debe eliminarse
        _fila('https://ej.es/4', fabrica_evaluacion(overrides={'puntuacion': 1.5})),
        # u5: válida neutra no elegible (0.0) -> debe conservarse
        _fila(
            'https://ej.es/5',
            fabrica_evaluacion(
                involucra_espana=False,
                describe_actividad_actual=False,
                impacto_economia_real=False,
                direccion='neutra',
                intensidad='nula',
            ),
        ),
    ]
    pd.DataFrame(filas, columns=mod06.COLS_SALIDA).to_csv(ruta, index=False, quoting=1)

    eliminadas, restantes = mod06.limpiar_csv_anio(str(ruta))
    assert eliminadas == 4
    assert restantes == 3
    assert not Path(f'{ruta}.tmp').exists()

    df_limpio = pd.read_csv(ruta).set_index('url')
    assert set(df_limpio.index) == {'https://ej.es/1', 'https://ej.es/2', 'https://ej.es/5'}
    assert df_limpio.loc['https://ej.es/1', 'puntuacion'] == pytest.approx(0.5)
    assert df_limpio.loc['https://ej.es/2', 'puntuacion'] == pytest.approx(-0.5)
    assert df_limpio.loc['https://ej.es/5', 'puntuacion'] == pytest.approx(0.0)

    # Idempotencia: una segunda limpieza no elimina nada
    elim2, rest2 = mod06.limpiar_csv_anio(str(ruta))
    assert (elim2, rest2) == (0, 3)


def test_06_cargar_cache_desde_validacion_quita_sufijo_y_filtra_errores(
    tmp_path, monkeypatch, cargador_script, fabrica_evaluacion
):
    mod06 = cargador_script('05_puntuar_corpus_qwen.py')

    c_piloto = tmp_path / 'piloto'
    c_movil = tmp_path / 'movil'
    c_piloto.mkdir()
    c_movil.mkdir()

    pd.DataFrame([
        {
            'id_noticia': 0, 'fecha': '2019-01-10', 'url': 'https://ej.es/v1',
            **fabrica_evaluacion(direccion='positiva', intensidad='fuerte', sufijo='qwen'),
        },
        {
            'id_noticia': 1, 'fecha': '2019-01-11', 'url': 'https://ej.es/err',
            **aplicar_sufijo_evaluacion(fila_error_evaluacion('json roto'), 'qwen'),
        },
    ]).to_csv(c_piloto / 'resultados_qwen.csv', index=False)

    pd.DataFrame([
        {
            'id_noticia': 0, 'fecha': '2022-02-05', 'url': 'https://ej.es/v2',
            **fabrica_evaluacion(direccion='negativa', intensidad='moderada', sufijo='qwen'),
        },
    ]).to_csv(c_movil / 'resultados_qwen.csv', index=False)

    monkeypatch.setattr(mod06, 'CONJUNTOS_VALIDACION', {'piloto': str(c_piloto), 'movil': str(c_movil)})

    cache = mod06.cargar_cache_desde_validacion()
    assert set(cache.keys()) == {'https://ej.es/v1', 'https://ej.es/v2'}
    assert set(cache['https://ej.es/v1'].keys()) == set(CAMPOS_BASE_EVALUACION)
    assert cache['https://ej.es/v1']['puntuacion'] == pytest.approx(1.0)
    assert cache['https://ej.es/v2']['puntuacion'] == pytest.approx(-0.5)


def test_06_main_limpieza_cache_lotes_y_reanudacion_entre_anios(
    tmp_path, monkeypatch, cargador_script, escribir_corpus_sintetico, fabrica_evaluacion
):
    mod06 = cargador_script('05_puntuar_corpus_qwen.py')

    carpeta_corpus = escribir_corpus_sintetico({
        2018: [
            {'fecha': '2018-11-20', 'url': 'https://ej.es/18_ok', 'titulo': 'T18_0', 'cuerpo': 'Cuerpo 18_0.'},
            {'fecha': '2018-11-21', 'url': 'https://ej.es/18_err', 'titulo': 'T18_1', 'cuerpo': 'Cuerpo 18_1.'},
            {'fecha': '2018-11-22', 'url': 'https://ej.es/18_cache', 'titulo': 'T18_2', 'cuerpo': 'Cuerpo 18_2.'},
        ],
        2019: [
            {'fecha': '2019-01-05', 'url': 'https://ej.es/19_a', 'titulo': 'T19_0', 'cuerpo': 'Cuerpo 19_0.'},
            {'fecha': '2019-01-06', 'url': 'https://ej.es/19_b', 'titulo': 'T19_1', 'cuerpo': 'Cuerpo 19_1.'},
        ],
    })

    carpeta_punt = tmp_path / 'puntuaciones_qwen'
    carpeta_punt.mkdir()
    carpeta_val = tmp_path / 'val' / 'piloto'
    carpeta_val.mkdir(parents=True)

    # Pre-estado 2018: 18_ok ya válido (+1.0), 18_err con fila de error previa (debe limpiarse y reevaluarse)
    pd.DataFrame([
        {
            'fecha': '2018-11-20', 'url': 'https://ej.es/18_ok', 'titulo': 'T18_0',
            **fabrica_evaluacion(direccion='positiva', intensidad='fuerte'),
        },
        {
            'fecha': '2018-11-21', 'url': 'https://ej.es/18_err', 'titulo': 'T18_1',
            **fila_error_evaluacion('Ollama caido'),
        },
    ], columns=mod06.COLS_SALIDA).to_csv(
        carpeta_punt / 'puntuaciones_El Economista_2018.csv', index=False, quoting=1
    )

    # Caché de validación contiene 18_cache (-1.0)
    pd.DataFrame([{
        'id_noticia': 0, 'fecha': '2018-11-22', 'url': 'https://ej.es/18_cache',
        **fabrica_evaluacion(direccion='negativa', intensidad='fuerte', sufijo='qwen'),
    }]).to_csv(carpeta_val / 'resultados_qwen.csv', index=False)

    llamadas_llm: list[str] = []

    class FakeClienteQwen:
        def evaluar(self, texto: str) -> dict:
            llamadas_llm.append(texto)
            return fabrica_evaluacion(direccion='positiva', intensidad='moderada')

    monkeypatch.setattr(mod06, 'PATH_BASE', str(carpeta_corpus))
    monkeypatch.setattr(mod06, 'CARPETA_PUNTUACIONES_QWEN', str(carpeta_punt))
    monkeypatch.setattr(mod06, 'CONJUNTOS_VALIDACION', {'piloto': str(carpeta_val)})
    monkeypatch.setattr(mod06, 'FECHA_INICIO_CORPUS', '2018-11-01')
    monkeypatch.setattr(mod06, 'FECHA_FIN_CORPUS', '2019-12-31')
    monkeypatch.setattr(mod06, 'ANIOS_PROCESAR', None)
    monkeypatch.setattr(mod06, 'REUTILIZAR_CACHE_VALIDACION', True)
    monkeypatch.setattr(mod06, 'TAMANO_LOTE_GUARDADO', 2)
    monkeypatch.setattr(mod06, 'LIMPIAR_ERRORES_AL_INICIO', True)
    monkeypatch.setattr(mod06, 'GUARDAR_FILAS_CON_ERROR', False)
    monkeypatch.setattr(mod06, 'ClienteQwen', FakeClienteQwen)

    # Sesión 1 con límite de 3 pendientes: resuelve 18_err (LLM), 18_cache (caché) y 19_a (LLM); deja 19_b
    monkeypatch.setattr(mod06, 'LIMITE_NOTICIAS_SESION', 3)
    mod06.main()

    assert len(llamadas_llm) == 2  # 18_err y 19_a (18_cache vino de caché, 18_ok ya estaba)
    df18 = pd.read_csv(carpeta_punt / 'puntuaciones_El Economista_2018.csv').set_index('url')
    df19 = pd.read_csv(carpeta_punt / 'puntuaciones_El Economista_2019.csv')
    assert len(df18) == 3
    assert df18.loc['https://ej.es/18_ok', 'puntuacion'] == pytest.approx(1.0)
    assert df18.loc['https://ej.es/18_err', 'puntuacion'] == pytest.approx(0.5)
    assert df18.loc['https://ej.es/18_cache', 'puntuacion'] == pytest.approx(-1.0)
    assert df19['url'].tolist() == ['https://ej.es/19_a']

    # Sesión 2 sin límite: solo debe procesar 19_b
    monkeypatch.setattr(mod06, 'LIMITE_NOTICIAS_SESION', None)
    mod06.main()

    assert len(llamadas_llm) == 3
    df19_fin = pd.read_csv(carpeta_punt / 'puntuaciones_El Economista_2019.csv')
    assert df19_fin['url'].tolist() == ['https://ej.es/19_a', 'https://ej.es/19_b']


def test_06_main_corte_errores_consecutivos_y_reinicio_contador(
    tmp_path, monkeypatch, cargador_script, escribir_corpus_sintetico, fabrica_evaluacion
):
    mod06 = cargador_script('05_puntuar_corpus_qwen.py')

    carpeta_corpus = escribir_corpus_sintetico({
        2019: [
            {'fecha': f'2019-01-{d:02d}', 'url': f'https://ej.es/{d}', 'titulo': f'T{d}', 'cuerpo': f'C{d}.'}
            for d in range(1, 11)
        ]
    })
    carpeta_punt = tmp_path / 'puntuaciones_qwen'

    # Secuencia: OK, ERR, ERR, OK (reinicia contador), ERR, ERR, ERR (3 seguidos -> aborta en #7)
    secuencia = [True, False, False, True, False, False, False, True, True, True]
    llamadas = {'n': 0}

    class FakeClienteSecuencia:
        def evaluar(self, texto: str) -> dict:
            idx = llamadas['n']
            llamadas['n'] += 1
            if secuencia[idx]:
                return fabrica_evaluacion(direccion='positiva', intensidad='moderada')
            return fila_error_evaluacion(f'fallo #{idx + 1}')

    monkeypatch.setattr(mod06, 'PATH_BASE', str(carpeta_corpus))
    monkeypatch.setattr(mod06, 'CARPETA_PUNTUACIONES_QWEN', str(carpeta_punt))
    monkeypatch.setattr(mod06, 'FECHA_INICIO_CORPUS', '2019-01-01')
    monkeypatch.setattr(mod06, 'FECHA_FIN_CORPUS', '2019-12-31')
    monkeypatch.setattr(mod06, 'REUTILIZAR_CACHE_VALIDACION', False)
    monkeypatch.setattr(mod06, 'TAMANO_LOTE_GUARDADO', 25)
    monkeypatch.setattr(mod06, 'LIMITE_NOTICIAS_SESION', None)
    monkeypatch.setattr(mod06, 'GUARDAR_FILAS_CON_ERROR', False)
    monkeypatch.setattr(mod06, 'MAX_ERRORES_CONSECUTIVOS', 3)
    monkeypatch.setattr(mod06, 'ClienteQwen', FakeClienteSecuencia)

    mod06.main()

    assert llamadas['n'] == 7
    df_out = pd.read_csv(carpeta_punt / 'puntuaciones_El Economista_2019.csv')
    # Solo deben haberse guardado los 2 aciertos (#1 y #4), cero filas con error
    assert df_out['url'].tolist() == ['https://ej.es/1', 'https://ej.es/4']
    assert (df_out['error'] == False).all()  # noqa: E712


def test_06_main_interrupcion_keyboard_vuelca_bufer_pendiente(
    tmp_path, monkeypatch, cargador_script, escribir_corpus_sintetico, fabrica_evaluacion
):
    mod06 = cargador_script('05_puntuar_corpus_qwen.py')

    carpeta_corpus = escribir_corpus_sintetico({
        2018: [
            {'fecha': f'2018-12-{d:02d}', 'url': f'https://ej.es/18_{d}', 'titulo': f'T18_{d}', 'cuerpo': f'C{d}.'}
            for d in range(1, 8)
        ],
        2019: [
            {'fecha': '2019-01-01', 'url': 'https://ej.es/19_1', 'titulo': 'T19_1', 'cuerpo': 'C19.'},
        ],
    })
    carpeta_punt = tmp_path / 'puntuaciones_qwen'
    llamadas = {'n': 0}

    class FakeClienteCtrlC:
        def evaluar(self, texto: str) -> dict:
            llamadas['n'] += 1
            if llamadas['n'] == 5:
                raise KeyboardInterrupt()
            return fabrica_evaluacion(direccion='negativa', intensidad='moderada')

    monkeypatch.setattr(mod06, 'PATH_BASE', str(carpeta_corpus))
    monkeypatch.setattr(mod06, 'CARPETA_PUNTUACIONES_QWEN', str(carpeta_punt))
    monkeypatch.setattr(mod06, 'FECHA_INICIO_CORPUS', '2018-11-01')
    monkeypatch.setattr(mod06, 'FECHA_FIN_CORPUS', '2019-12-31')
    monkeypatch.setattr(mod06, 'REUTILIZAR_CACHE_VALIDACION', False)
    monkeypatch.setattr(mod06, 'TAMANO_LOTE_GUARDADO', 25)  # Mayor que 4: todo está en búfer al interrumpir
    monkeypatch.setattr(mod06, 'LIMITE_NOTICIAS_SESION', None)
    monkeypatch.setattr(mod06, 'ClienteQwen', FakeClienteCtrlC)

    mod06.main()

    df18 = pd.read_csv(carpeta_punt / 'puntuaciones_El Economista_2018.csv')
    df19 = pd.read_csv(carpeta_punt / 'puntuaciones_El Economista_2019.csv')
    assert len(df18) == 4  # Búfer volcado íntegramente por el bloque finally
    assert len(df19) == 0  # Se detuvo el bucle exterior sin iniciar 2019


# ============================================================================
# 2. TESTS DEL SCRIPT 06 (`06_agregar_series_sentimiento.py`)
# ============================================================================

def test_07_ventana_estricta_45d_frontera_few_shot_y_ventanas_vacias(monkeypatch, cargador_script):
    mod07 = cargador_script('06_agregar_series_sentimiento.py')

    monkeypatch.setattr(mod07, 'FECHA_INICIO_CORPUS', '2018-11-01')
    monkeypatch.setattr(mod07, 'FECHA_FIN_CORPUS', '2019-01-05')
    monkeypatch.setattr(mod07, 'FECHA_INICIO_SALIDA', '2019-01-01')
    monkeypatch.setattr(mod07, 'FECHA_FIN_SALIDA', '2019-01-05')
    monkeypatch.setattr(mod07, 'VALOR_VENTANA_VACIA', 0.0)

    # Construcción con valores analíticos exactos:
    # - 2018-11-16 (último día few-shot): 10 elegibles -1.0 -> NO debe entrar en la 45d del 2019-01-01
    # - 2018-11-17 (primer día de [2018-11-17, 2018-12-31]): 2 elegibles +1.0 + 2 no elegibles 0.0
    # - 2018-12-31 (d-1 respecto a 2019-01-01): 1 elegible -0.5 + 1 elegible neutra 0.0
    # - 2019-01-01 (propio día objetivo): 5 elegibles -1.0 -> NO debe contaminar 2019-01-01; sí 2019-01-02
    # - 2019-01-02..05: sin noticias -> diario en 2019-01-03..05 queda vacío (3 días) y se rellena con 0.0
    filas = []
    for _ in range(10):
        filas.append({'fecha_dt': pd.Timestamp('2018-11-16'), 'puntuacion': -1.0, 'elegible': True})
    for _ in range(2):
        filas.append({'fecha_dt': pd.Timestamp('2018-11-17'), 'puntuacion': 1.0, 'elegible': True})
    for _ in range(2):
        filas.append({'fecha_dt': pd.Timestamp('2018-11-17'), 'puntuacion': 0.0, 'elegible': False})
    filas.append({'fecha_dt': pd.Timestamp('2018-12-31'), 'puntuacion': -0.5, 'elegible': True})
    filas.append({'fecha_dt': pd.Timestamp('2018-12-31'), 'puntuacion': 0.0, 'elegible': True})
    for _ in range(5):
        filas.append({'fecha_dt': pd.Timestamp('2019-01-01'), 'puntuacion': -1.0, 'elegible': True})

    df_todo = pd.DataFrame(filas)

    s_eleg, cnt_eleg, vac_eleg = mod07.construir_series_modo(df_todo, modo='elegibles')
    s_glob, cnt_glob, vac_glob = mod07.construir_series_modo(df_todo, modo='global')

    d1 = pd.Timestamp('2019-01-01')
    d2 = pd.Timestamp('2019-01-02')
    d3 = pd.Timestamp('2019-01-03')

    # En 2019-01-01:
    # - diario/semanal/15d/mensual solo ven 2018-12-31 -> (-0.5 + 0.0) / 2 = -0.25
    assert s_eleg.loc[d1, 'media_sentimiento_diario'] == pytest.approx(-0.25)
    assert s_eleg.loc[d1, 'media_sentimiento_mensual'] == pytest.approx(-0.25)
    # - 45d ve exactamente [2018-11-17, 2018-12-31] (ignora 2018-11-16 y 2019-01-01):
    #   elegibles: (+2.0 - 0.5 + 0.0) / 4 = +0.375 | global: +1.5 / 6 = +0.25
    assert cnt_eleg.loc[d1, 'n_articulos_elegibles_45d'] == 4
    assert s_eleg.loc[d1, 'media_sentimiento_45d'] == pytest.approx(0.375)
    assert cnt_glob.loc[d1, 'n_articulos_global_45d'] == 6
    assert s_glob.loc[d1, 'media_sentimiento_45d'] == pytest.approx(0.25)

    # En 2019-01-02: diario entra 2019-01-01 (-1.0); en 45d sale 2018-11-17 y entra 2019-01-01 -> -5.5/7
    assert s_eleg.loc[d2, 'media_sentimiento_diario'] == pytest.approx(-1.0)
    assert s_eleg.loc[d2, 'media_sentimiento_45d'] == pytest.approx(-5.5 / 7.0)

    # En 2019-01-03..05: ventana diario vacía -> rellena con 0.0 sin NaNs y contabiliza 3 días vacíos
    assert s_eleg.loc[d3, 'media_sentimiento_diario'] == 0.0
    assert vac_eleg['diario'] == 3
    assert vac_glob['diario'] == 3
    assert vac_eleg['45d'] == 0
    assert not s_eleg.isna().any().any()
    assert not s_glob.isna().any().any()


def test_07_cargar_puntuaciones_anuales_deduplica_url_y_descarta_errores(
    tmp_path, monkeypatch, cargador_script
):
    mod07 = cargador_script('06_agregar_series_sentimiento.py')

    carpeta_punt = tmp_path / 'puntuaciones_qwen'
    carpeta_punt.mkdir()

    pd.DataFrame([
        # u1: válida seguida de error -> debe prevalecer la válida (+1.0)
        {'fecha': '2018-11-20', 'url': 'https://ej.es/u1', 'puntuacion': 1.0, 'elegible': 'True'},
        {'fecha': '2018-11-20', 'url': 'https://ej.es/u1', 'puntuacion': np.nan, 'elegible': np.nan},
        # u2: dos válidas -> prevalece la última (-0.5)
        {'fecha': '2018-11-21', 'url': 'https://ej.es/u2', 'puntuacion': 0.5, 'elegible': '1'},
        {'fecha': '2018-11-21', 'url': 'https://ej.es/u2', 'puntuacion': -0.5, 'elegible': 'true'},
        # u3: fuera de rango [-1, 1] -> se contabiliza como error y se excluye
        {'fecha': '2018-11-22', 'url': 'https://ej.es/u3', 'puntuacion': 2.0, 'elegible': 'True'},
        # u_old: fecha anterior a FECHA_INICIO_CORPUS -> se excluye
        {'fecha': '2018-10-15', 'url': 'https://ej.es/u_old', 'puntuacion': 0.5, 'elegible': 'True'},
    ]).to_csv(carpeta_punt / 'puntuaciones_El Economista_2018.csv', index=False)

    pd.DataFrame([
        {'fecha': '2019-01-02', 'url': 'https://ej.es/u4', 'puntuacion': 0.0, 'elegible': 'false'},
        {'fecha': '2019-01-03', 'url': 'https://ej.es/u5', 'puntuacion': 0.5, 'elegible': 'True'},
    ]).to_csv(carpeta_punt / 'puntuaciones_El Economista_2019.csv', index=False)

    monkeypatch.setattr(mod07, 'CARPETA_PUNTUACIONES_QWEN', str(carpeta_punt))
    monkeypatch.setattr(mod07, 'FECHA_INICIO_CORPUS', '2018-11-01')
    monkeypatch.setattr(mod07, 'FECHA_FIN_CORPUS', '2019-12-31')

    df_todo, df_res = mod07.cargar_puntuaciones_anuales()

    por_url = df_todo.set_index('url')
    assert set(por_url.index) == {'https://ej.es/u1', 'https://ej.es/u2', 'https://ej.es/u4', 'https://ej.es/u5'}
    assert por_url.loc['https://ej.es/u1', 'puntuacion'] == pytest.approx(1.0)
    assert por_url.loc['https://ej.es/u2', 'puntuacion'] == pytest.approx(-0.5)
    assert bool(por_url.loc['https://ej.es/u4', 'elegible']) is False
    assert bool(por_url.loc['https://ej.es/u5', 'elegible']) is True

    res_2018 = df_res.set_index('Año').loc[2018]
    assert int(res_2018['Errores']) == 1
    assert int(res_2018['Elegibles']) == 2



def test_07_main_exporta_series_y_paquete_diagnostico_completo(tmp_path, monkeypatch, cargador_script):
    mod07 = cargador_script('06_agregar_series_sentimiento.py')

    carpeta_punt = tmp_path / 'puntuaciones_qwen'
    carpeta_series = tmp_path / 'series_sentimiento'
    carpeta_res = tmp_path / 'resultados'
    carpeta_punt.mkdir()

    # Genera datos diarios desde 2018-11-01 hasta 2019-01-31 (dos archivos anuales: 2018 y 2019)
    fechas = pd.date_range('2018-11-01', '2019-01-31', freq='D')
    filas_por_anio: dict[int, list[dict]] = {2018: [], 2019: []}
    for i, d in enumerate(fechas):
        f_str = d.strftime('%Y-%m-%d')
        # Señal variable para garantizar varianza no nula y correlaciones finitas
        sc_el = 1.0 if (i % 11) in (0, 1, 2, 3) else (-0.5 if (i % 11) in (4, 5, 6) else 0.5)
        filas_por_anio[d.year].append({
            'fecha': f_str, 'url': f'https://ej.es/{f_str}_el', 'titulo': 'El',
            'puntuacion': sc_el, 'elegible': True,
        })
        filas_por_anio[d.year].append({
            'fecha': f_str, 'url': f'https://ej.es/{f_str}_no', 'titulo': 'NoEl',
            'puntuacion': 0.0, 'elegible': False,
        })

    for anio, filas in filas_por_anio.items():
        pd.DataFrame(filas).to_csv(
            carpeta_punt / f'puntuaciones_El Economista_{anio}.csv', index=False
        )

    ruta_princ = carpeta_series / 'media_sentimientos_elegibles.csv'
    ruta_rob = carpeta_series / 'media_sentimientos_global.csv'

    monkeypatch.setattr(mod07, 'CARPETA_PUNTUACIONES_QWEN', str(carpeta_punt))
    monkeypatch.setattr(mod07, 'CARPETA_SERIES_SENTIMIENTO', str(carpeta_series))
    monkeypatch.setattr(mod07, 'CARPETA_RESULTADOS', str(carpeta_res))
    monkeypatch.setattr(mod07, 'ARCHIVO_SENTIMIENTO_PRINCIPAL', str(ruta_princ))
    monkeypatch.setattr(mod07, 'ARCHIVO_SENTIMIENTO_ROBUSTEZ', str(ruta_rob))
    monkeypatch.setattr(mod07, 'FECHA_INICIO_CORPUS', '2018-11-01')
    monkeypatch.setattr(mod07, 'FECHA_FIN_CORPUS', '2019-01-31')
    monkeypatch.setattr(mod07, 'FECHA_INICIO_SALIDA', '2019-01-01')
    monkeypatch.setattr(mod07, 'FECHA_FIN_SALIDA', '2019-01-31')
    monkeypatch.setattr(mod07, 'MOSTRAR_FIGS', False)

    mod07.main()

    cols_esperadas = [
        'Fecha',
        'media_sentimiento_diario',
        'media_sentimiento_semanal',
        'media_sentimiento_15d',
        'media_sentimiento_mensual',
        'media_sentimiento_45d',
    ]
    for ruta_s in (ruta_princ, ruta_rob):
        assert ruta_s.exists()
        df_s = pd.read_csv(ruta_s)
        assert df_s.columns.tolist() == cols_esperadas
        assert len(df_s) == 31
        assert df_s['Fecha'].iloc[0] == '2019-01-01'
        assert df_s['Fecha'].iloc[-1] == '2019-01-31'
        assert not df_s.isna().any().any()

    # Con 1 elegible + 1 no elegible (0.0) cada día, la serie global debe ser exactamente la mitad que la de elegibles
    df_el = pd.read_csv(ruta_princ)
    df_gl = pd.read_csv(ruta_rob)
    assert np.allclose(df_gl['media_sentimiento_mensual'].values, df_el['media_sentimiento_mensual'].values / 2.0)

    out_diag = carpeta_res / 'series_sentimiento'
    assert (out_diag / 'agregacion_sentimiento_reporte.txt').exists()
    assert (out_diag / 'comparativa_elegibles_vs_global.svg').exists()
    assert (out_diag / 'comparativa_elegibles_vs_global.png').exists()
    resumen = json.loads((out_diag / 'agregacion_sentimiento_resumen.json').read_text(encoding='utf-8'))
    assert len(resumen['resumen_anual_corpus']) == 2
    assert len(resumen['correlacion_elegibles_vs_global']) == 5


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))