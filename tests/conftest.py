"""
Shared pytest configuration and synthetic fixtures for isolated unit and integration tests
(headless Agg Matplotlib backend, LRU cache cleanup, dynamic numbered-script loader,
synthetic 2018 few-shot CSV, evaluation factory, and synthetic annual corpus generator).
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use('Agg')

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.esquema_llm import (
    ESPECIFICACION_FEW_SHOT,
    EvaluacionEconomica,
    aplicar_sufijo_evaluacion,
    calcular_puntuacion,
    cargar_bloque_few_shot,
)


def cargar_modulo_script(nombre_archivo: str, alias: str | None = None) -> ModuleType:
    """
    Importa dinámicamente un script numerado de `scripts/` (p. ej. '04_evaluar_validacion_micro.py'),
    que no puede importarse con sintaxis estándar por empezar con dígitos.
    """
    ruta = RAIZ_PROYECTO / 'scripts' / nombre_archivo
    nombre_mod = alias or f"mod_{ruta.stem}"
    spec = importlib.util.spec_from_file_location(nombre_mod, ruta)
    if spec is None or spec.loader is None:
        raise ImportError(f'No se pudo crear spec para {ruta}')
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.fixture(autouse=True)
def limpiar_cache_few_shot():
    """Evita que `lru_cache` de `cargar_bloque_few_shot` arrastre rutas entre tests."""
    cargar_bloque_few_shot.cache_clear()
    yield
    cargar_bloque_few_shot.cache_clear()


@pytest.fixture
def cargador_script():
    """Devuelve la función `cargar_modulo_script` para reutilizarla en todos los tests."""
    return cargar_modulo_script


@pytest.fixture
def csv_few_shot_2018(tmp_path: Path) -> Path:
    """
    Genera un CSV sintético mínimo de 2018 con las 6 URLs exactas de `ESPECIFICACION_FEW_SHOT`
    y fechas estrictamente anteriores al 2018-11-17. Cada cuerpo incluye dos párrafos
    para poder comprobar que solo se extrae el primer párrafo.
    """
    filas = []
    for i, item in enumerate(ESPECIFICACION_FEW_SHOT, start=1):
        filas.append({
            'fecha': f'2018-11-{i:02d}',
            'url': item['url'],
            'titulo': f'  Titular sintetico ejemplo {i}  ',
            'cuerpo': (
                f'  Primer parrafo sintetico del ejemplo {i}.  \n'
                f'SEGUNDO_PARRAFO_QUE_NO_DEBE_APARECER_{i}'
            ),
        })
    ruta = tmp_path / 'noticias_de_El Economista_2018.csv'
    pd.DataFrame(filas).to_csv(ruta, index=False, encoding='utf-8', quoting=1)
    return ruta


@pytest.fixture
def fabrica_evaluacion():
    """
    Fábrica de diccionarios de evaluación completos y coherentes con `EvaluacionEconomica`.
    Permite añadir sufijo ('qwen', 'gemini') o sobreescribir cualquier campo concreto.
    """
    def _crear(
        involucra_espana: bool = True,
        describe_actividad_actual: bool = True,
        impacto_economia_real: bool = True,
        direccion: str = 'positiva',
        intensidad: str = 'moderada',
        razonamiento: str = 'Hecho economico sintetico de prueba.',
        sufijo: str | None = None,
        overrides: dict | None = None,
    ) -> dict:
        ev = EvaluacionEconomica(
            razonamiento=razonamiento,
            involucra_espana=involucra_espana,
            describe_actividad_actual=describe_actividad_actual,
            impacto_economia_real=impacto_economia_real,
            direccion=direccion,
            intensidad=intensidad,
        )
        base = calcular_puntuacion(ev)
        if overrides:
            base.update(overrides)
        return aplicar_sufijo_evaluacion(base, sufijo)

    return _crear


@pytest.fixture
def escribir_corpus_sintetico(tmp_path: Path):
    """
    Crea archivos anuales sintéticos `noticias_de_El Economista_YYYY.csv` en `tmp_path`
    a partir de un diccionario `{anio: lista_de_dicts}` para pruebas de carga y muestreo.
    """
    def _escribir(
        datos_por_anio: dict[int, list[dict]],
        prefijo: str = 'noticias_de_El Economista_',
    ) -> Path:
        carpeta = tmp_path / 'corpus_sintetico'
        carpeta.mkdir(parents=True, exist_ok=True)
        for anio, filas in datos_por_anio.items():
            ruta = carpeta / f'{prefijo}{anio}.csv'
            pd.DataFrame(filas).to_csv(ruta, index=False, encoding='utf-8', quoting=1)
        return carpeta

    return _escribir