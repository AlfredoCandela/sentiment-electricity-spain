"""
Deterministic LLM client wrappers for local Ollama inference (Qwen3-8B) and
Gemini API auditing with structured Pydantic JSON outputs and retry logic.
"""

import inspect
import os
import random
import time
import ollama
from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.config import (
    GEMINI_API_KEY_ENV,
    GEMINI_TEMPERATURE,
    MAX_REINTENTOS_GEMINI,
    MODELO_GEMINI,
    MODELO_QWEN,
    QWEN_NUM_CTX,
    QWEN_TEMPERATURE,
    QWEN_THINK,
)
from src.esquema_llm import (
    EvaluacionEconomica,
    calcular_puntuacion,
    construir_prompt,
    fila_error_evaluacion,
)


class CuotaDiariaAgotadaError(RuntimeError):
    """Se lanza cuando la API de Gemini alcanza su límite diario (RPD)."""


def _es_limite_diario(mensaje_error: str) -> bool:
    texto = mensaje_error.lower()
    patrones = ('perday', 'per_day', 'requests per day', 'daily', 'rpd')
    return any(p in texto for p in patrones)


def _limpiar_json_bruto(texto: str) -> str:
    limpio = texto.strip()
    if limpio.startswith('```'):
        lineas = limpio.splitlines()
        if len(lineas) >= 3 and lineas[-1].strip().startswith('```'):
            limpio = '\n'.join(lineas[1:-1]).strip()
    return limpio


class ClienteQwen:
    def __init__(
        self,
        modelo: str = MODELO_QWEN,
        num_ctx: int = QWEN_NUM_CTX,
        temperature: float = QWEN_TEMPERATURE,
        think: bool = QWEN_THINK,
    ):
        self.modelo = modelo
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.think = think
        self.client = ollama.Client()
        self.schema = EvaluacionEconomica.model_json_schema()

        params = inspect.signature(self.client.generate).parameters
        self._soporta_think = 'think' in params
        if not self._soporta_think and not self.think:
            print(
                '⚠️  Tu versión del paquete Python "ollama" no admite el parámetro think=False. '
                'Considera actualizar con "pip install -U ollama" para desactivar el pensamiento interno.'
            )

    def evaluar(self, texto_noticia: str) -> dict:
        prompt = construir_prompt(texto_noticia)
        kwargs = {
            'model': self.modelo,
            'prompt': prompt,
            'format': self.schema,
            'options': {
                'temperature': self.temperature,
                'num_ctx': self.num_ctx,
            },
        }
        if self._soporta_think:
            kwargs['think'] = self.think

        try:
            response = self.client.generate(**kwargs)
            raw = _limpiar_json_bruto(response['response'])
            ev = EvaluacionEconomica.model_validate_json(raw)
            return calcular_puntuacion(ev)
        except Exception as e:
            return fila_error_evaluacion(f'QWEN_ERROR: {e}')


class ClienteGemini:
    def __init__(
        self,
        modelo: str = MODELO_GEMINI,
        api_key_env: str = GEMINI_API_KEY_ENV,
        temperature: float = GEMINI_TEMPERATURE,
        max_reintentos: int = MAX_REINTENTOS_GEMINI,
    ):
        api_key = os.getenv(api_key_env, '').strip()
        if not api_key:
            raise RuntimeError(
                f'No se encontró la variable de entorno "{api_key_env}". '
                'Comprueba su nombre en Variables de entorno y reinicia la terminal/IDE.'
            )
        self.modelo = modelo
        self.max_reintentos = max_reintentos
        self.client = genai.Client(api_key=api_key)
        self.config = types.GenerateContentConfig(
            temperature=temperature,
            response_mime_type='application/json',
            response_schema=EvaluacionEconomica,
        )

    def evaluar(self, texto_noticia: str, id_etiqueta: str = '') -> dict:
        prompt = construir_prompt(texto_noticia)

        for intento in range(1, self.max_reintentos + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.modelo,
                    contents=prompt,
                    config=self.config,
                )
                raw = _limpiar_json_bruto(response.text or '')
                ev = EvaluacionEconomica.model_validate_json(raw)
                return calcular_puntuacion(ev)

            except APIError as e:
                msg = str(e)
                codigo = getattr(e, 'code', None)

                if codigo == 429 or '429' in msg or 'RESOURCE_EXHAUSTED' in msg:
                    if _es_limite_diario(msg) or intento == self.max_reintentos:
                        raise CuotaDiariaAgotadaError(
                            f'Cuota diaria alcanzada ({id_etiqueta}): {msg[:180]}'
                        ) from e
                    espera = 20 * intento + random.uniform(1.0, 4.0)
                    print(
                        f'⏳ [Gemini] Rate limit temporal en {id_etiqueta} '
                        f'(intento {intento}/{self.max_reintentos}). Pausando {espera:.1f}s...'
                    )
                    time.sleep(espera)

                elif codigo in (500, 503, 504) and intento < self.max_reintentos:
                    espera = min(10 * (2 ** (intento - 1)), 120) + random.uniform(1.0, 5.0)
                    print(
                        f'⚠️  [Gemini] Error servidor {codigo} en {id_etiqueta} '
                        f'(intento {intento}/{self.max_reintentos}). Reintentando en {espera:.1f}s...'
                    )
                    time.sleep(espera)

                else:
                    print(f'❌ [Gemini] Error definitivo en {id_etiqueta}: {msg[:180]}')
                    return fila_error_evaluacion(f'API_ERROR: {msg}')

            except Exception as e:
                if intento < self.max_reintentos:
                    espera = 5 * intento + random.uniform(0.5, 2.0)
                    print(
                        f'⚠️  [Gemini] Error de parseo en {id_etiqueta} '
                        f'(intento {intento}/{self.max_reintentos}): {e}. Reintentando en {espera:.1f}s...'
                    )
                    time.sleep(espera)
                else:
                    print(f'❌ [Gemini] Error definitivo de parseo en {id_etiqueta}: {e}')
                    return fila_error_evaluacion(f'ERROR_PARSE: {e}')

        return fila_error_evaluacion('MAX_REINTENTOS_AGOTADOS')