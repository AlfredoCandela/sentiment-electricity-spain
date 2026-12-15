"""
Structured Pydantic JSON schema, Spanish classification prompt, deterministic
5-level sentiment scoring rules ({-1.0, -0.5, 0.0, +0.5, +1.0}), and few-shot
reference loader (from the local pre-sample 2018 press archive).
"""

import json
from functools import lru_cache
from typing import Literal
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.config import ARCHIVO_NOTICIAS_2018


class EvaluacionEconomica(BaseModel):
    razonamiento: str = Field(
        description='Explicación concisa en 1-2 frases sobre qué hecho económico concreto refleja la noticia.'
    )
    involucra_espana: bool = Field(
        description='True solo si la noticia aporta datos o impacto directo y explícito sobre la economía de España.'
    )
    describe_actividad_actual: bool = Field(
        description=(
            'True solo si reporta hechos o datos de actividad económica actuales o recién ocurridos; '
            'False si se basa en previsiones futuras, proyecciones o escenarios hipotéticos.'
        )
    )
    impacto_economia_real: bool = Field(
        description=(
            'True si refleja economía real (industria, energía, empleo, consumo, inversión, costes productivos); '
            'False si es ruido corporativo, político o institucional sin reflejo económico directo.'
        )
    )
    direccion: Literal['negativa', 'neutra', 'positiva'] = Field(
        description='Sentido del impacto sobre la actividad económica española.'
    )
    intensidad: Literal['nula', 'moderada', 'fuerte'] = Field(
        description=(
            "Magnitud del impacto: 'nula' si direccion es neutra o no supera los filtros; "
            "'moderada' para variaciones leves o sectoriales; "
            "'fuerte' para contracciones severas o expansiones robustas a nivel nacional."
        )
    )


MAPA_INTENSIDAD = {
    'nula': 0,
    'moderada': 1,
    'fuerte': 2,
}

CAMPOS_BASE_EVALUACION = [
    'puntuacion',
    'elegible',
    'involucra_espana',
    'describe_actividad_actual',
    'impacto_economia_real',
    'direccion',
    'intensidad',
    'intensidad_num',
    'razonamiento',
    'error',
    'detalle_error',
]

# 6 artículos reales estrictamente anteriores al 2018-11-17 (cero fuga)
ESPECIFICACION_FEW_SHOT: list[dict] = [
    {
        'url': 'https://www.eleconomista.es/economia/noticias/9517550/11/18/La-economia-alemana-registra-un-decrecimiento-del-02-en-el-tercer-trimestre.html',
        'etiqueta': {
            'razonamiento': 'La noticia reporta una contracción del PIB exclusivamente en Alemania sin aportar datos directos de España.',
            'involucra_espana': False,
            'describe_actividad_actual': True,
            'impacto_economia_real': True,
            'direccion': 'neutra',
            'intensidad': 'nula',
        },
    },
    {
        'url': 'https://www.eleconomista.es/economia/noticias/9505893/11/18/Bruselas-rebaja-sus-previsiones-de-crecimiento-para-Espana-en-2018-y-2019.html',
        'etiqueta': {
            'razonamiento': 'La noticia se basa únicamente en previsiones futuras de PIB y déficit publicadas por la Comisión Europea, no en actividad actual.',
            'involucra_espana': True,
            'describe_actividad_actual': False,
            'impacto_economia_real': True,
            'direccion': 'neutra',
            'intensidad': 'nula',
        },
    },
    {
        'url': 'https://www.eleconomista.es/economia/noticias/9499156/11/18/Josep-Sanchez-Llibre-proclamado-nuevo-presidente-de-Foment-del-Treball.html',
        'etiqueta': {
            'razonamiento': 'Se trata de un nombramiento institucional en una organización patronal sin reflejo directo en producción, empleo o consumo.',
            'involucra_espana': True,
            'describe_actividad_actual': True,
            'impacto_economia_real': False,
            'direccion': 'neutra',
            'intensidad': 'nula',
        },
    },
    {
        'url': 'https://www.eleconomista.es/economia/noticias/9493155/11/18/La-llegada-de-turistas-se-estanca-Espana-recibio-662-millones-de-visitantes-hasta-septiembre.html',
        'etiqueta': {
            'razonamiento': 'Las llegadas acumuladas de turistas internacionales a España se mantienen sin variación interanual, indicando estancamiento.',
            'involucra_espana': True,
            'describe_actividad_actual': True,
            'impacto_economia_real': True,
            'direccion': 'neutra',
            'intensidad': 'nula',
        },
    },
    {
        'url': 'https://www.eleconomista.es/economia/noticias/9505626/11/18/La-produccion-industrial-cayo-en-septiembre-un-28.html',
        'etiqueta': {
            'razonamiento': 'La producción industrial española publicada por el INE retrocedió un 2,8% interanual, reflejando debilidad moderada en la industria.',
            'involucra_espana': True,
            'describe_actividad_actual': True,
            'impacto_economia_real': True,
            'direccion': 'negativa',
            'intensidad': 'moderada',
        },
    },
    {
        'url': 'https://www.eleconomista.es/economia/noticias/9497149/11/18/La-seguridad-social-gano-130360-afiliados-en-octubre.html',
        'etiqueta': {
            'razonamiento': 'La Seguridad Social sumó 130.360 afiliados en octubre en España, logrando el mejor registro histórico del mes y fuerte dinamismo laboral.',
            'involucra_espana': True,
            'describe_actividad_actual': True,
            'impacto_economia_real': True,
            'direccion': 'positiva',
            'intensidad': 'fuerte',
        },
    },
]

INSTRUCCIONES_BASE = """Eres un analista macroeconómico que clasifica noticias de prensa económica para medir la actividad económica real actual en España (industria, energía, empleo, consumo, inversión y tejido empresarial).

Evalúa la noticia siguiendo estrictamente estas reglas:
1. involucra_espana: true SOLO si la noticia aporta hechos o datos directos y explícitos sobre España. Si habla solo de otro país (Alemania, EEUU, China, etc.) o de la Eurozona/OCDE sin dato específico de España, marca false.
2. describe_actividad_actual: true SOLO si reporta hechos o datos recientes/actuales. Si la noticia trata sobre previsiones, proyecciones a futuro, presupuestos propuestos o escenarios hipotéticos, marca false.
3. impacto_economia_real: true si refleja actividad económica real; false si es un nombramiento, premio, disputa política o noticia corporativa aislada sin reflejo macroeconómico.
4. direccion e intensidad:
   - Si cualquiera de los tres booleanos anteriores es false, responde siempre direccion="neutra" e intensidad="nula".
   - Si los tres son true, elige direccion ("negativa", "neutra" o "positiva") e intensidad:
     * "nula": solo cuando direccion es "neutra" (estancamiento o normalidad).
     * "moderada": debilidad o expansión leve/sectorial.
     * "fuerte": contracción severa generalizada (recesión, paradas de producción, desplome del empleo) o crecimiento robusto a nivel nacional (récords de empleo o producción).
   - El contexto macroeconómico general debe dominar sobre empresas aisladas.

Responde ÚNICAMENTE con un objeto JSON válido que respete el esquema solicitado.

EJEMPLOS DE REFERENCIA:
"""


@lru_cache(maxsize=1)
def cargar_bloque_few_shot(ruta_csv_2018: str = ARCHIVO_NOTICIAS_2018) -> str:
    """Carga los 6 artículos de ejemplo desde el CSV local de 2018 y formatea el bloque few-shot."""
    df18 = pd.read_csv(ruta_csv_2018).drop_duplicates(subset=['url'])
    indexado = df18.set_index('url')

    bloques = []
    for i, item in enumerate(ESPECIFICACION_FEW_SHOT, start=1):
        url = item['url']
        if url not in indexado.index:
            raise KeyError(f'No se encontró la URL de ejemplo few-shot en {ruta_csv_2018}: {url}')
        fila = indexado.loc[url]
        primer_parrafo = str(fila['cuerpo']).split('\n')[0].strip()
        texto = f"{str(fila['titulo']).strip()}.\n{primer_parrafo}"
        # Validar la etiqueta con Pydantic para asegurar consistencia con el esquema
        etiqueta_validada = EvaluacionEconomica(**item['etiqueta']).model_dump()
        bloques.append(
            f"Ejemplo {i}:\n"
            f"Noticia:\n{texto}\n"
            f"Respuesta JSON:\n{json.dumps(etiqueta_validada, ensure_ascii=False)}"
        )

    return '\n\n'.join(bloques)


def construir_prompt(texto_noticia: str, ruta_csv_2018: str = ARCHIVO_NOTICIAS_2018) -> str:
    bloque_ejemplos = cargar_bloque_few_shot(ruta_csv_2018)
    return (
        f"{INSTRUCCIONES_BASE}\n"
        f"{bloque_ejemplos}\n\n"
        f"AHORA EVALÚA LA SIGUIENTE NOTICIA:\n"
        f"{texto_noticia}"
    )


def calcular_puntuacion(ev: EvaluacionEconomica) -> dict:
    """Aplica las reglas deterministas de elegibilidad y escala cerrada {-1.0, -0.5, 0.0, +0.5, +1.0}."""
    elegible = bool(
        ev.involucra_espana
        and ev.describe_actividad_actual
        and ev.impacto_economia_real
    )
    intensidad_num = MAPA_INTENSIDAD[ev.intensidad]

    if (not elegible) or (ev.direccion == 'neutra') or (intensidad_num == 0):
        puntuacion = 0.0
    else:
        signo = 1.0 if ev.direccion == 'positiva' else -1.0
        magnitud = 0.5 if intensidad_num == 1 else 1.0
        puntuacion = signo * magnitud

    return {
        'puntuacion': float(puntuacion),
        'elegible': elegible,
        'involucra_espana': bool(ev.involucra_espana),
        'describe_actividad_actual': bool(ev.describe_actividad_actual),
        'impacto_economia_real': bool(ev.impacto_economia_real),
        'direccion': ev.direccion,
        'intensidad': ev.intensidad,
        'intensidad_num': int(intensidad_num),
        'razonamiento': ev.razonamiento.strip(),
        'error': False,
        'detalle_error': '',
    }


def fila_error_evaluacion(detalle_error: str) -> dict:
    return {
        'puntuacion': np.nan,
        'elegible': np.nan,
        'involucra_espana': np.nan,
        'describe_actividad_actual': np.nan,
        'impacto_economia_real': np.nan,
        'direccion': '',
        'intensidad': '',
        'intensidad_num': np.nan,
        'razonamiento': '',
        'error': True,
        'detalle_error': str(detalle_error)[:300],
    }


def columnas_evaluacion(sufijo: str | None = None) -> list[str]:
    if not sufijo:
        return list(CAMPOS_BASE_EVALUACION)
    return [f'{col}_{sufijo}' for col in CAMPOS_BASE_EVALUACION]


def aplicar_sufijo_evaluacion(datos: dict, sufijo: str | None = None) -> dict:
    if not sufijo:
        return dict(datos)
    return {f'{k}_{sufijo}': v for k, v in datos.items()}