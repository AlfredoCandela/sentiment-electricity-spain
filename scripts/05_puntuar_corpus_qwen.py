"""
Script 05: Full-corpus deterministic scoring (2018-2025) with local Qwen3-8B via Ollama.

NOTE: Requires the raw press archive (noticias_de_El Economista_YYYY.csv), which is not
distributed due to copyright restrictions. Pre-computed article-level structured annotations
(without copyrighted headlines/text) are provided in puntuaciones_qwen/puntuaciones_El Economista_YYYY.csv.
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

from src.clientes_llm import ClienteQwen
from src.config import (
    CARPETA_PUNTUACIONES_QWEN,
    CONJUNTOS_VALIDACION,
    DOMINIO,
    FECHA_FIN_CORPUS,
    FECHA_INICIO_CORPUS,
    MODELO_QWEN,
    PATH_BASE,
    PREFIJO_NOTICIAS,
)
from src.esquema_llm import CAMPOS_BASE_EVALUACION, columnas_evaluacion
from src.io_datos import (
    cargar_cache_validacion,
    cargar_claves_validas,
    cargar_noticias_anuales,
    construir_texto_noticia,
)

# -------------------- CONFIGURACIÓN DE EJECUCIÓN -------------------- #
ANIOS_PROCESAR = None                # Lista de años (ej. [2018, 2019]) o None para procesar 2018–2025
DEDUPLICAR_TITULO_DIA = True         # Evita puntuar dos veces el mismo titular en un mismo día
REUTILIZAR_CACHE_VALIDACION = True   # Reutiliza puntuaciones válidas ya hechas en 02_puntuar_validacion_qwen.py
TAMANO_LOTE_GUARDADO = 25            # Filas acumuladas antes de escribir en disco (reduce escrituras SSD)
LIMITE_NOTICIAS_SESION = None        # Entero para limitar esta ejecución (ej. 9500), o None sin límite
LIMPIAR_ERRORES_AL_INICIO = True     # Elimina filas con error y URLs duplicadas antes de reanudar
GUARDAR_FILAS_CON_ERROR = False      # False evita ensuciar el CSV; las fallidas se reintentarán al relanzar
MAX_ERRORES_CONSECUTIVOS = 5         # Detiene el script si Ollama falla N veces seguidas (p. ej. cerrado)
# -------------------------------------------------------------------- #

PREFIJO_SALIDA = f'puntuaciones_{DOMINIO}_'
COLS_SALIDA = ['fecha', 'url', 'titulo'] + list(CAMPOS_BASE_EVALUACION)


def formatear_eta(segundos: float) -> str:
    seg_int = max(int(segundos), 0)
    mins, segs = divmod(seg_int, 60)
    horas, mins = divmod(mins, 60)
    dias, horas = divmod(horas, 24)
    if dias > 0:
        return f'{dias}d {horas:02d}h {mins:02d}m'
    if horas > 0:
        return f'{horas:02d}h {mins:02d}m {segs:02d}s'
    return f'{mins:02d}m {segs:02d}s'


def imprimir_progreso(
    anio: int,
    fecha_actual: str,
    procesadas_anio: int,
    total_anio: int,
    inferidas_llm_sesion: int,
    restantes_totales_sesion: int,
    errores_anio: int,
    t_inicio_llm: float | None,
) -> None:
    if total_anio <= 0:
        return
    pct = (procesadas_anio / total_anio) * 100.0
    ancho_barra = 12
    lleno = int(ancho_barra * procesadas_anio // total_anio)
    barra = '#' * lleno + '-' * (ancho_barra - lleno)

    if t_inicio_llm is not None and inferidas_llm_sesion > 0:
        transcurrido = max(time.time() - t_inicio_llm, 1e-6)
        vel = inferidas_llm_sesion / transcurrido
        vel_str = f'{vel:.2f}/s'
        eta_str = formatear_eta(restantes_totales_sesion / vel) if vel > 0 else '--:--'
    else:
        vel_str = '--/s'
        eta_str = '--:--'

    texto = (
        f'[{anio} {fecha_actual}] [{barra}] {pct:5.1f}% '
        f'{procesadas_anio}/{total_anio} E:{errores_anio} {vel_str} ETA {eta_str}'
    )
    max_cols = max(shutil.get_terminal_size((80, 20)).columns - 2, 40)
    print('\r' + texto[:max_cols].ljust(max_cols), end='', flush=True)


def anexar_lote_csv(ruta_csv: str, filas: list[dict]) -> None:
    if not filas:
        return
    pd.DataFrame(filas, columns=COLS_SALIDA).to_csv(
        ruta_csv, mode='a', header=False, index=False, sep=',', encoding='utf-8', quoting=1
    )


def limpiar_csv_anio(ruta_csv: str) -> tuple[int, int]:
    """
    Elimina filas con error/NaN y duplicados de URL conservando la última evaluación válida.
    Usa archivo temporal + os.replace para evitar corrupción si se interrumpe a mitad.
    Devuelve: (filas_eliminadas, filas_validas_restantes).
    """
    if not (os.path.exists(ruta_csv) and os.path.getsize(ruta_csv) > 0):
        return 0, 0

    df = pd.read_csv(ruta_csv)
    n_antes = len(df)
    if n_antes == 0:
        return 0, 0

    punt = pd.to_numeric(df['puntuacion'], errors='coerce')
    df_val = df[punt.notna() & punt.between(-1.0, 1.0)].copy()
    if 'url' in df_val.columns:
        df_val['url'] = df_val['url'].astype(str).str.strip()
        df_val = df_val.drop_duplicates(subset=['url'], keep='last')

    eliminadas = n_antes - len(df_val)
    if eliminadas > 0:
        ruta_tmp = f'{ruta_csv}.tmp'
        df_val.reindex(columns=COLS_SALIDA).to_csv(
            ruta_tmp, index=False, sep=',', encoding='utf-8', quoting=1
        )
        os.replace(ruta_tmp, ruta_csv)

    return eliminadas, len(df_val)


def cargar_cache_desde_validacion() -> dict[str, dict]:
    """Carga puntuaciones válidas de Qwen desde validacion_llm/ y quita el sufijo '_qwen'."""
    cols_qwen = columnas_evaluacion('qwen')
    cache_raw = cargar_cache_validacion(
        carpetas_conjuntos=CONJUNTOS_VALIDACION,
        nombre_archivo='resultados_qwen.csv',
        col_puntuacion='puntuacion_qwen',
        columnas_valor=cols_qwen,
    )
    cache_limpio: dict[str, dict] = {}
    for url, vals in cache_raw.items():
        cache_limpio[url] = {
            campo: vals.get(f'{campo}_qwen')
            for campo in CAMPOS_BASE_EVALUACION
        }
    return cache_limpio


def main() -> None:
    os.makedirs(CARPETA_PUNTUACIONES_QWEN, exist_ok=True)

    df_corpus = cargar_noticias_anuales(
        path_carpeta=PATH_BASE,
        prefijo=PREFIJO_NOTICIAS,
        fecha_inicio=FECHA_INICIO_CORPUS,
        fecha_fin=FECHA_FIN_CORPUS,
        deduplicar_titulo_dia=DEDUPLICAR_TITULO_DIA,
    )

    anios_disponibles = sorted(df_corpus['anio'].unique().tolist())
    anios_objetivo = (
        [int(a) for a in ANIOS_PROCESAR if int(a) in anios_disponibles]
        if ANIOS_PROCESAR is not None
        else anios_disponibles
    )
    if not anios_objetivo:
        raise ValueError(
            f'Ninguno de los años en ANIOS_PROCESAR={ANIOS_PROCESAR} está disponible ({anios_disponibles}).'
        )

    cache_validacion = cargar_cache_desde_validacion() if REUTILIZAR_CACHE_VALIDACION else {}
    if cache_validacion:
        print(f'♻️  Caché de validación cargada: {len(cache_validacion)} URLs válidas de Qwen reutilizables.')

    # Limpiar errores previos (si aplica) y calcular pendientes por año antes de iniciar inferencia
    pendientes_por_anio: dict[int, pd.DataFrame] = {}
    rutas_por_anio: dict[int, str] = {}
    total_pendientes_global = 0

    print('\n================ ESTADO DEL CORPUS POR AÑO ================')
    for anio in anios_objetivo:
        df_anio = df_corpus[df_corpus['anio'] == anio].copy()
        ruta_csv = os.path.join(CARPETA_PUNTUACIONES_QWEN, f'{PREFIJO_SALIDA}{anio}.csv')
        rutas_por_anio[anio] = ruta_csv

        if LIMPIAR_ERRORES_AL_INICIO:
            n_elim, _ = limpiar_csv_anio(ruta_csv)
            if n_elim > 0:
                print(
                    f'  🧹 {anio}: eliminadas {n_elim} filas con error/duplicadas '
                    f'en {os.path.basename(ruta_csv)}'
                )

        urls_validas = {
            str(u).strip()
            for u in cargar_claves_validas(
                ruta_csv=ruta_csv,
                col_clave='url',
                col_puntuacion='puntuacion',
                columnas_si_nuevo=COLS_SALIDA,
            )
        }
        df_pend = df_anio[~df_anio['url'].isin(urls_validas)].copy()
        pendientes_por_anio[anio] = df_pend
        total_pendientes_global += len(df_pend)

        estado = 'COMPLETO' if df_pend.empty else f'{len(df_pend)} pendientes'
        print(f'  {anio}: {len(urls_validas):5d}/{len(df_anio):5d} completadas -> {estado}')
    print('===========================================================\n')

    if total_pendientes_global == 0:
        print(f'✅ Todos los años seleccionados ({anios_objetivo}) están completamente puntuados.')
        return

    objetivo_sesion = (
        min(total_pendientes_global, LIMITE_NOTICIAS_SESION)
        if LIMITE_NOTICIAS_SESION is not None and LIMITE_NOTICIAS_SESION > 0
        else total_pendientes_global
    )
    print(f'🚀 Iniciando puntuación con {MODELO_QWEN} | Objetivo sesión: {objetivo_sesion} noticias')

    cliente: ClienteQwen | None = None
    procesadas_sesion = 0
    guardadas_sesion = 0
    inferidas_llm_sesion = 0
    desde_cache_sesion = 0
    errores_sesion = 0
    t_inicio_llm: float | None = None
    interrumpido = False

    for anio in anios_objetivo:
        df_pend = pendientes_por_anio[anio]
        if df_pend.empty:
            continue
        if procesadas_sesion >= objetivo_sesion:
            break

        restantes_cuota = objetivo_sesion - procesadas_sesion
        df_lote_anio = df_pend.head(restantes_cuota)
        ruta_csv = rutas_por_anio[anio]

        print(f'\n--- Año {anio}: {len(df_lote_anio)} noticias a procesar -> {os.path.basename(ruta_csv)} ---')

        buffer_filas: list[dict] = []
        procesadas_anio = 0
        guardadas_anio = 0
        cache_anio = 0
        errores_anio = 0
        errores_consecutivos = 0
        total_anio = len(df_lote_anio)

        try:
            for fila in df_lote_anio.itertuples(index=False):
                url = str(fila.url).strip()
                fecha_str = str(fila.fecha)
                titulo_str = str(fila.titulo)
                guardar_fila = True

                if REUTILIZAR_CACHE_VALIDACION and url in cache_validacion:
                    datos_eval = dict(cache_validacion[url])
                    cache_anio += 1
                    desde_cache_sesion += 1
                    errores_consecutivos = 0
                else:
                    if cliente is None:
                        cliente = ClienteQwen()
                    if t_inicio_llm is None:
                        t_inicio_llm = time.time()

                    texto_eval = construir_texto_noticia(titulo_str, str(fila.cuerpo))
                    datos_eval = cliente.evaluar(texto_eval)
                    inferidas_llm_sesion += 1

                    if datos_eval.get('error', False):
                        errores_anio += 1
                        errores_sesion += 1
                        errores_consecutivos += 1
                        print(
                            f'\n⚠️  [{anio} {fecha_str}] Error en URL={url[:70]}: '
                            f'{datos_eval.get("detalle_error", "")}'
                        )
                        if errores_consecutivos >= MAX_ERRORES_CONSECUTIVOS:
                            print(
                                f'\n🛑 Abortando sesión: {errores_consecutivos} errores consecutivos. '
                                'Comprueba que Ollama esté abierto y respondiendo.'
                            )
                            interrumpido = True
                            break
                        if not GUARDAR_FILAS_CON_ERROR:
                            guardar_fila = False
                    else:
                        errores_consecutivos = 0

                if guardar_fila:
                    buffer_filas.append({
                        'fecha': fecha_str,
                        'url': url,
                        'titulo': titulo_str,
                        **datos_eval,
                    })
                    guardadas_anio += 1
                    guardadas_sesion += 1

                procesadas_anio += 1
                procesadas_sesion += 1

                if len(buffer_filas) >= TAMANO_LOTE_GUARDADO:
                    anexar_lote_csv(ruta_csv, buffer_filas)
                    buffer_filas.clear()

                imprimir_progreso(
                    anio=anio,
                    fecha_actual=fecha_str,
                    procesadas_anio=procesadas_anio,
                    total_anio=total_anio,
                    inferidas_llm_sesion=inferidas_llm_sesion,
                    restantes_totales_sesion=max(objetivo_sesion - procesadas_sesion, 0),
                    errores_anio=errores_anio,
                    t_inicio_llm=t_inicio_llm,
                )

        except KeyboardInterrupt:
            interrumpido = True
            print(f'\n\n⏹️  Interrupción manual detectada en año {anio}. Guardando búfer pendiente...')
        finally:
            if buffer_filas:
                anexar_lote_csv(ruta_csv, buffer_filas)
                buffer_filas.clear()

        print()
        print(
            f'💾 Año {anio} guardado -> procesadas: {procesadas_anio}/{total_anio} '
            f'(guardadas: {guardadas_anio}, caché: {cache_anio}, errores: {errores_anio})'
        )
        if interrumpido:
            break

    validas_nuevas = guardadas_sesion - (errores_sesion if GUARDAR_FILAS_CON_ERROR else 0)
    pendientes_final = max(total_pendientes_global - max(validas_nuevas, 0), 0)
    print('\n================ RESUMEN DE SESIÓN (CORPUS QWEN) ================')
    print(f'Noticias procesadas : {procesadas_sesion} (LLM: {inferidas_llm_sesion}, caché: {desde_cache_sesion})')
    print(f'Filas guardadas     : {guardadas_sesion}')
    print(f'Errores registrados : {errores_sesion}')
    print(f'Pendientes aprox.   : {pendientes_final}')
    print(f'Carpeta de salida   : {CARPETA_PUNTUACIONES_QWEN}')
    print('=================================================================')


if __name__ == '__main__':
    main()