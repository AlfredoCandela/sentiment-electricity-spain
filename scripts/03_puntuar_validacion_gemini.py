"""
Script 03: External frontier-LLM audit of validation samples using Gemini (temperature = 0).

Requires the GEMINI_API_KEY environment variable and a local muestra.csv containing article
text (texto_evaluar). Pre-computed outputs for formal_1000 are already included in
validacion_llm/formal_1000/resultados_gemini.csv.
"""

import os
import shutil
import sys
import time
from pathlib import Path
import pandas as pd

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.clientes_llm import ClienteGemini, CuotaDiariaAgotadaError
from src.config import (
    CONJUNTOS_VALIDACION,
    MAX_PETICIONES_GEMINI_SESION,
    MODELO_GEMINI,
    PAUSA_SEGUNDOS_GEMINI,
)
from src.esquema_llm import aplicar_sufijo_evaluacion, columnas_evaluacion
from src.io_datos import (
    anexar_fila_csv,
    cargar_cache_validacion,
    cargar_claves_validas,
)

# -------------------- CONFIGURACIÓN DE EJECUCIÓN -------------------- #
CONJUNTO = 'todos'                                    # Opciones: 'piloto', 'formal', 'movil', 'todos'
MAX_PETICIONES_SESION = MAX_PETICIONES_GEMINI_SESION   # Límite de llamadas reales a la API por sesión (o None)
PAUSA_SEGUNDOS = PAUSA_SEGUNDOS_GEMINI                 # Pausa mínima entre llamadas reales a la API (RPM)
USAR_CACHE = True                                      # True para reutilizar puntuaciones válidas por URL entre conjuntos
# -------------------------------------------------------------------- #

NOMBRE_SALIDA = 'resultados_gemini.csv'
COLS_EVAL_GEMINI = columnas_evaluacion('gemini')
COLS_SALIDA = ['id_noticia', 'fecha', 'url'] + COLS_EVAL_GEMINI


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
    llamadas_api: int,
    total_api_previsto: int,
    desde_cache: int,
    errores: int,
    t_inicio_api: float | None,
) -> None:
    if total_sesion <= 0:
        return
    pct = (procesadas_sesion / total_sesion) * 100.0
    ancho_barra = 16
    lleno = int(ancho_barra * procesadas_sesion // total_sesion)
    barra = '█' * lleno + '░' * (ancho_barra - lleno)

    if t_inicio_api is not None and llamadas_api > 0:
        transcurrido = max(time.time() - t_inicio_api, 1e-6)
        vel = llamadas_api / transcurrido
        restantes_api = max(total_api_previsto - llamadas_api, 0)
        eta_str = formatear_eta(restantes_api / vel) if vel > 0 else '--:--'
        vel_str = f'{vel:.2f}/s'
    else:
        vel_str = '--/s'
        eta_str = '--:--'

    texto = (
        f'[Gemini] [{barra}] {pct:5.1f}% | {procesadas_sesion}/{total_sesion} '
        f'| API:{llamadas_api} C:{desde_cache} E:{errores} '
        f'| {vel_str} | ETA {eta_str}'
    )
    max_cols = max(shutil.get_terminal_size((100, 20)).columns - 1, 40)
    print('\r' + texto[:max_cols].ljust(max_cols), end='', flush=True)


def puntuar_conjunto(
    nombre_conjunto: str,
    presupuesto_api: int | None,
    usar_cache: bool,
    cliente_compartido: ClienteGemini | None = None,
) -> tuple[int, bool, bool, ClienteGemini | None]:
    """
    Puntúa un conjunto con Gemini.
    Devuelve: (llamadas_api_realizadas, cuota_diaria_agotada, interrumpido, cliente_gemini).
    """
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
            col_puntuacion='puntuacion_gemini',
            columnas_si_nuevo=COLS_SALIDA,
        )
    }

    pendientes = df_muestra[~df_muestra['id_noticia'].astype(int).isin(ids_completados)].copy()
    if pendientes.empty:
        print(
            f'✅ [{nombre_conjunto.upper()}] Gemini ({MODELO_GEMINI}): '
            f'las {len(df_muestra)} noticias ya están puntuadas.'
        )
        return 0, False, False, cliente_compartido

    cache_url = (
        cargar_cache_validacion(
            carpetas_conjuntos=CONJUNTOS_VALIDACION,
            nombre_archivo=NOMBRE_SALIDA,
            col_puntuacion='puntuacion_gemini',
            columnas_valor=COLS_EVAL_GEMINI,
        )
        if usar_cache
        else {}
    )

    urls_pendientes = pendientes['url'].fillna('').astype(str).str.strip()
    en_cache_mask = urls_pendientes.isin(cache_url) if usar_cache else pd.Series(False, index=pendientes.index)
    n_cache_esperadas = int(en_cache_mask.sum())
    n_api_disponibles = len(pendientes) - n_cache_esperadas
    total_api_previsto = (
        min(n_api_disponibles, presupuesto_api)
        if presupuesto_api is not None
        else n_api_disponibles
    )
    total_sesion = n_cache_esperadas + total_api_previsto

    if total_sesion == 0:
        print(f'⏸️  [{nombre_conjunto.upper()}] Presupuesto de API de esta sesión agotado (0 llamadas restantes).')
        return 0, False, False, cliente_compartido

    print(
        f'\n--- [{nombre_conjunto.upper()}] Puntuando hasta {total_sesion} de {len(pendientes)} pendientes '
        f'con {MODELO_GEMINI} (API máx: {total_api_previsto}, caché: {n_cache_esperadas} | '
        f'completadas previas: {len(ids_completados)}/{len(df_muestra)}) ---'
    )

    cliente = cliente_compartido
    procesadas = 0
    llamadas_api = 0
    desde_cache = 0
    errores = 0
    cuota_agotada = False
    interrumpido = False
    t_inicio_api: float | None = None

    try:
        for fila in pendientes.itertuples(index=False):
            id_not = int(fila.id_noticia)
            url = str(getattr(fila, 'url', '')).strip()
            fue_llamada_api = False
            t_llamada = time.time()

            if usar_cache and url and url in cache_url:
                datos_gemini = dict(cache_url[url])
                desde_cache += 1
            else:
                if presupuesto_api is not None and llamadas_api >= presupuesto_api:
                    break

                if cliente is None:
                    cliente = ClienteGemini()
                if t_inicio_api is None:
                    t_inicio_api = time.time()

                fue_llamada_api = True
                t_llamada = time.time()
                try:
                    eval_base = cliente.evaluar(
                        str(fila.texto_evaluar),
                        id_etiqueta=f'{nombre_conjunto}:id={id_not}',
                    )
                except CuotaDiariaAgotadaError as e:
                    print(f'\n\n🛑 {e}')
                    print('   Progreso guardado. La noticia actual NO se marcó como error y se reintentará en la próxima sesión.')
                    cuota_agotada = True
                    break

                datos_gemini = aplicar_sufijo_evaluacion(eval_base, 'gemini')
                llamadas_api += 1

                if datos_gemini.get('error_gemini', False):
                    errores += 1
                elif url:
                    cache_url[url] = dict(datos_gemini)

            registro = {
                'id_noticia': id_not,
                'fecha': str(fila.fecha),
                'url': url,
                **datos_gemini,
            }
            anexar_fila_csv(ruta_salida, registro, COLS_SALIDA)
            procesadas += 1

            imprimir_progreso(
                procesadas_sesion=procesadas,
                total_sesion=total_sesion,
                llamadas_api=llamadas_api,
                total_api_previsto=total_api_previsto,
                desde_cache=desde_cache,
                errores=errores,
                t_inicio_api=t_inicio_api,
            )

            # Respetar límite RPM únicamente entre llamadas reales a la API
            if fue_llamada_api and llamadas_api < total_api_previsto:
                transcurrido = time.time() - t_llamada
                if transcurrido < PAUSA_SEGUNDOS:
                    time.sleep(PAUSA_SEGUNDOS - transcurrido)

    except KeyboardInterrupt:
        interrumpido = True
        print(f'\n\n⏹️  Ejecución interrumpida manualmente tras {procesadas}/{total_sesion} noticias.')

    print()
    validas_nuevas = procesadas - errores
    restantes = len(df_muestra) - len(ids_completados) - validas_nuevas
    print(
        f'📌 [{nombre_conjunto.upper()}] Sesión Gemini finalizada -> '
        f'guardadas: {procesadas} (API: {llamadas_api}, caché: {desde_cache}, errores: {errores}) | '
        f'pendientes válidas aprox.: {max(restantes, 0)}'
    )
    print(f'   Archivo: {ruta_salida}')

    return llamadas_api, cuota_agotada, interrumpido, cliente


def main() -> None:
    opciones_validas = {'piloto', 'formal', 'movil', 'todos'}
    if CONJUNTO not in opciones_validas:
        raise ValueError(f'CONJUNTO inválido: "{CONJUNTO}". Usa uno de: {sorted(opciones_validas)}')

    objetivos = ['piloto', 'formal', 'movil'] if CONJUNTO == 'todos' else [CONJUNTO]
    presupuesto_restante = MAX_PETICIONES_SESION
    cliente_compartido: ClienteGemini | None = None

    for nombre in objetivos:
        usadas, cuota_agotada, interrumpido, cliente_compartido = puntuar_conjunto(
            nombre_conjunto=nombre,
            presupuesto_api=presupuesto_restante,
            usar_cache=USAR_CACHE,
            cliente_compartido=cliente_compartido,
        )
        if presupuesto_restante is not None:
            presupuesto_restante = max(presupuesto_restante - usadas, 0)

        if cuota_agotada or interrumpido:
            break


if __name__ == '__main__':
    main()