"""
Script 02: Deterministic local scoring of validation samples using Qwen3-8B via Ollama.

Requires Ollama running locally with the qwen3:8b model and a local muestra.csv containing
article text (texto_evaluar). Pre-computed outputs for formal_1000 are already included in
validacion_llm/formal_1000/resultados_qwen.csv.
"""

import os
import sys
import time
from pathlib import Path
import pandas as pd
import shutil

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.clientes_llm import ClienteQwen
from src.config import CONJUNTOS_VALIDACION, MODELO_QWEN
from src.esquema_llm import aplicar_sufijo_evaluacion, columnas_evaluacion
from src.io_datos import (
    anexar_fila_csv,
    cargar_cache_validacion,
    cargar_claves_validas,
)

# -------------------- CONFIGURACIÓN DE EJECUCIÓN -------------------- #
CONJUNTO = 'todos'    # Opciones: 'piloto', 'formal', 'movil', 'todos'
LIMITE_SESION = None   # Entero (ej. 20) para pruebas rápidas, o None para puntuar todas las pendientes
USAR_CACHE = True      # True para reutilizar puntuaciones válidas por URL entre conjuntos
# -------------------------------------------------------------------- #

NOMBRE_SALIDA = 'resultados_qwen.csv'
COLS_EVAL_QWEN = columnas_evaluacion('qwen')
COLS_SALIDA = ['id_noticia', 'fecha', 'url'] + COLS_EVAL_QWEN


def formatear_eta(segundos: float) -> str:
    seg_int = max(int(segundos), 0)
    mins, segs = divmod(seg_int, 60)
    horas, mins = divmod(mins, 60)
    if horas > 0:
        return f'{horas:02d}h {mins:02d}m {segs:02d}s'
    return f'{mins:02d}m {segs:02d}s'

def imprimir_progreso(
    procesadas_sesion: int,
    total_sesion: int,
    inferidas_llm: int,
    desde_cache: int,
    errores: int,
    t_inicio: float,
) -> None:
    if total_sesion <= 0:
        return
    pct = (procesadas_sesion / total_sesion) * 100.0
    ancho_barra = 12
    lleno = int(ancho_barra * procesadas_sesion // total_sesion)
    barra = '#' * lleno + '-' * (ancho_barra - lleno)

    transcurrido = max(time.time() - t_inicio, 1e-6)
    vel = inferidas_llm / transcurrido if inferidas_llm > 0 else 0.0
    restantes = total_sesion - procesadas_sesion
    eta_str = formatear_eta(restantes / vel) if vel > 0 else '--:--'

    texto = (
        f'[Qwen] [{barra}] {pct:5.1f}% {procesadas_sesion}/{total_sesion} '
        f'E:{errores} {vel:.2f}/s ETA {eta_str}'
    )
    max_cols = max(shutil.get_terminal_size((80, 20)).columns - 2, 40)
    print(f'\r\x1b[2K{texto[:max_cols]}', end='', flush=True)

def puntuar_conjunto(
    nombre_conjunto: str,
    limite: int | None = None,
    usar_cache: bool = True,
) -> None:
    carpeta = CONJUNTOS_VALIDACION[nombre_conjunto]
    ruta_muestra = os.path.join(carpeta, 'muestra.csv')
    ruta_salida = os.path.join(carpeta, NOMBRE_SALIDA)

    if not (os.path.exists(ruta_muestra) and os.path.getsize(ruta_muestra) > 0):
        raise FileNotFoundError(
            f'No se encontró {ruta_muestra}. '
            'Ejecuta primero scripts/01_crear_muestras_validacion.py.'
        )

    df_muestra = pd.read_csv(ruta_muestra)
    ids_completados = {
        int(x)
        for x in cargar_claves_validas(
            ruta_csv=ruta_salida,
            col_clave='id_noticia',
            col_puntuacion='puntuacion_qwen',
            columnas_si_nuevo=COLS_SALIDA,
        )
    }

    pendientes = df_muestra[~df_muestra['id_noticia'].astype(int).isin(ids_completados)].copy()
    if pendientes.empty:
        print(f'✅ [{nombre_conjunto.upper()}] Qwen ({MODELO_QWEN}): las {len(df_muestra)} noticias ya están puntuadas.')
        return

    if limite is not None and limite > 0:
        pendientes = pendientes.head(limite).copy()

    cache_url = (
        cargar_cache_validacion(
            carpetas_conjuntos=CONJUNTOS_VALIDACION,
            nombre_archivo=NOMBRE_SALIDA,
            col_puntuacion='puntuacion_qwen',
            columnas_valor=COLS_EVAL_QWEN,
        )
        if usar_cache
        else {}
    )

    total_sesion = len(pendientes)
    print(
        f'\n--- [{nombre_conjunto.upper()}] Puntuando {total_sesion} noticias con {MODELO_QWEN} '
        f'(ya completadas: {len(ids_completados)}/{len(df_muestra)}) ---'
    )

    cliente: ClienteQwen | None = None
    procesadas = 0
    inferidas_llm = 0
    desde_cache = 0
    errores = 0
    t_inicio = time.time()

    try:
        for fila in pendientes.itertuples(index=False):
            id_not = int(fila.id_noticia)
            url = str(getattr(fila, 'url', '')).strip()

            if usar_cache and url and url in cache_url:
                datos_qwen = dict(cache_url[url])
                desde_cache += 1
            else:
                if cliente is None:
                    cliente = ClienteQwen()
                    t_inicio = time.time()
                eval_base = cliente.evaluar(str(fila.texto_evaluar))
                datos_qwen = aplicar_sufijo_evaluacion(eval_base, 'qwen')
                inferidas_llm += 1
                if datos_qwen.get('error_qwen', False):
                    errores += 1
                    print(f'\n⚠️  [Qwen] Error en id={id_not}: {datos_qwen.get("detalle_error_qwen", "")}')
                elif url:
                    cache_url[url] = dict(datos_qwen)

            registro = {
                'id_noticia': id_not,
                'fecha': str(fila.fecha),
                'url': url,
                **datos_qwen,
            }
            anexar_fila_csv(ruta_salida, registro, COLS_SALIDA)
            procesadas += 1

            imprimir_progreso(
                procesadas_sesion=procesadas,
                total_sesion=total_sesion,
                inferidas_llm=inferidas_llm,
                desde_cache=desde_cache,
                errores=errores,
                t_inicio=t_inicio,
            )

    except KeyboardInterrupt:
        print(f'\n\n⏹️  Ejecución interrumpida manualmente tras {procesadas}/{total_sesion} noticias.')

    print()
    restantes = len(df_muestra) - len(ids_completados) - (procesadas - errores)
    print(
        f'📌 [{nombre_conjunto.upper()}] Sesión Qwen finalizada -> '
        f'guardadas: {procesadas} (LLM: {inferidas_llm}, caché: {desde_cache}, errores: {errores}) | '
        f'pendientes válidas aprox.: {max(restantes, 0)}'
    )
    print(f'   Archivo: {ruta_salida}')


def main() -> None:
    opciones_validas = {'piloto', 'formal', 'movil', 'todos'}
    if CONJUNTO not in opciones_validas:
        raise ValueError(f'CONJUNTO inválido: "{CONJUNTO}". Usa uno de: {sorted(opciones_validas)}')

    objetivos = ['piloto', 'formal', 'movil'] if CONJUNTO == 'todos' else [CONJUNTO]
    for nombre in objetivos:
        puntuar_conjunto(
            nombre_conjunto=nombre,
            limite=LIMITE_SESION,
            usar_cache=USAR_CACHE,
        )


if __name__ == '__main__':
    main()