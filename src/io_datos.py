"""
Data I/O utilities for the press corpus, resumable LLM scoring caches,
JSON serialization, and standardized export of tables and reports.
"""

import json
import os
from datetime import datetime
import numpy as np
import pandas as pd


def construir_texto_noticia(titulo: str, cuerpo: str) -> str:
    """Construye el texto estándar (titular + primer párrafo) evaluado por ambos modelos."""
    primer_parrafo = str(cuerpo).split('\n')[0].strip()
    return f'{str(titulo).strip()}.\n{primer_parrafo}'


def cargar_noticias_anuales(
    path_carpeta: str,
    prefijo: str,
    fecha_inicio: str,
    fecha_fin: str,
    deduplicar_titulo_dia: bool = True,
) -> pd.DataFrame:
    """Carga, concatena y limpia los CSV anuales de noticias dentro del rango de fechas."""
    f_ini = pd.to_datetime(fecha_inicio)
    f_fin = pd.to_datetime(fecha_fin)

    dfs = []
    cargados = []
    for anio in range(f_ini.year, f_fin.year + 1):
        ruta = os.path.join(path_carpeta, f'{prefijo}{anio}.csv')
        if os.path.exists(ruta) and os.path.getsize(ruta) > 0:
            dfs.append(pd.read_csv(ruta))
            cargados.append(os.path.basename(ruta))
        else:
            print(f'⚠️  Aviso: no se encontró o está vacío {os.path.basename(ruta)}')

    if not dfs:
        raise FileNotFoundError(
            f'No se encontraron archivos "{prefijo}YYYY.csv" entre {f_ini.year} y {f_fin.year} en {path_carpeta}.'
        )

    df = pd.concat(dfs, ignore_index=True)
    df = df.dropna(subset=['fecha', 'titulo', 'cuerpo']).copy()
    df['fecha_dt'] = pd.to_datetime(df['fecha'], errors='coerce')
    df = df.dropna(subset=['fecha_dt'])
    df = df[(df['fecha_dt'] >= f_ini) & (df['fecha_dt'] <= f_fin)].copy()
    df['fecha'] = df['fecha_dt'].dt.strftime('%Y-%m-%d')
    df['anio'] = df['fecha_dt'].dt.year.astype(int)
    df['titulo'] = df['titulo'].astype(str).str.strip()
    df['cuerpo'] = df['cuerpo'].astype(str)

    if 'url' in df.columns:
        df['url'] = df['url'].astype(str).str.strip()
        df = df.drop_duplicates(subset=['url'], keep='first')

    if deduplicar_titulo_dia:
        df = df.drop_duplicates(subset=['fecha', 'titulo'], keep='first')

    df = df.sort_values(['fecha_dt', 'url'] if 'url' in df.columns else ['fecha_dt']).reset_index(drop=True)
    print(f'📚 Cargados {len(cargados)} archivos anuales -> {len(df)} noticias limpias ({fecha_inicio} a {fecha_fin})')
    return df


def cargar_claves_validas(
    ruta_csv: str,
    col_clave: str,
    col_puntuacion: str,
    columnas_si_nuevo: list[str],
) -> set:
    """
    Devuelve el conjunto de claves que ya tienen puntuación numérica válida.
    Las filas con error o NaN (p. ej. tras error 503) NO se consideran completadas y se reintentarán.
    """
    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    if not (os.path.exists(ruta_csv) and os.path.getsize(ruta_csv) > 0):
        pd.DataFrame(columns=columnas_si_nuevo).to_csv(
            ruta_csv, index=False, sep=',', encoding='utf-8', quoting=1
        )
        return set()

    df_prev = pd.read_csv(ruta_csv)
    if col_clave not in df_prev.columns or col_puntuacion not in df_prev.columns:
        return set()

    punt = pd.to_numeric(df_prev[col_puntuacion], errors='coerce')
    df_ok = df_prev[punt.notna() & punt.between(-1.0, 1.0)]
    return set(df_ok[col_clave].dropna().tolist())


def anexar_fila_csv(ruta_csv: str, fila: dict, columnas: list[str]) -> None:
    pd.DataFrame([fila], columns=columnas).to_csv(
        ruta_csv, mode='a', header=False, index=False, sep=',', encoding='utf-8', quoting=1
    )


def cargar_cache_validacion(
    carpetas_conjuntos: dict[str, str],
    nombre_archivo: str,
    col_puntuacion: str,
    columnas_valor: list[str],
) -> dict[str, dict]:
    """
    Recorre las carpetas de validación para reutilizar puntuaciones válidas ya obtenidas
    por URL (evita consumir cuota doble cuando una noticia coincide entre conjuntos).
    """
    cache: dict[str, dict] = {}
    for carpeta in carpetas_conjuntos.values():
        ruta = os.path.join(carpeta, nombre_archivo)
        if not (os.path.exists(ruta) and os.path.getsize(ruta) > 0):
            continue
        df = pd.read_csv(ruta)
        if 'url' not in df.columns or col_puntuacion not in df.columns:
            continue
        punt = pd.to_numeric(df[col_puntuacion], errors='coerce')
        df_ok = df[punt.notna() & punt.between(-1.0, 1.0)].drop_duplicates(subset=['url'], keep='last')
        for row in df_ok.to_dict(orient='records'):
            url = str(row['url']).strip()
            if url:
                cache[url] = {col: row.get(col) for col in columnas_valor}
    return cache


def limpiar_para_json(obj):
    if isinstance(obj, dict):
        return {k: limpiar_para_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [limpiar_para_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return limpiar_para_json(obj.tolist())
    return obj


def guardar_paquete_resultados(
    carpeta_salida: str,
    nombre_base: str,
    reporte_lineas: list[str],
    resumen_json: dict,
    tablas: dict[str, pd.DataFrame],
    tablas_con_indice: tuple[str, ...] = (),
) -> None:
    """Guarda reporte TXT, resumen JSON y todas las tablas en CSV dentro de tablas_csv/."""
    carpeta_csv = os.path.join(carpeta_salida, 'tablas_csv')
    os.makedirs(carpeta_salida, exist_ok=True)
    os.makedirs(carpeta_csv, exist_ok=True)

    ruta_txt = os.path.join(carpeta_salida, f'{nombre_base}_reporte.txt')
    encabezado = [
        f'Fecha de ejecución: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        '',
    ]
    with open(ruta_txt, 'w', encoding='utf-8') as f:
        f.write('\n'.join(encabezado + reporte_lineas) + '\n')

    ruta_json = os.path.join(carpeta_salida, f'{nombre_base}_resumen.json')
    with open(ruta_json, 'w', encoding='utf-8') as f:
        json.dump(limpiar_para_json(resumen_json), f, ensure_ascii=False, indent=2)

    for nombre_tabla, df_tabla in tablas.items():
        ruta_csv = os.path.join(carpeta_csv, f'{nombre_tabla}.csv')
        incluir_idx = nombre_tabla in tablas_con_indice
        quoting = 1 if 'discrepancias' in nombre_tabla else 0
        df_tabla.to_csv(ruta_csv, index=incluir_idx, sep=',', encoding='utf-8', quoting=quoting)

    print('\n================ ARCHIVOS GUARDADOS ================')
    print(f'📁 Carpeta      : {carpeta_salida}')
    print(f'📄 Reporte TXT  : {os.path.basename(ruta_txt)}')
    print(f'🧾 Resumen JSON : {os.path.basename(ruta_json)}')
    print(f'📑 Tablas CSV   : {len(tablas)} archivos en {carpeta_csv}')
    print('====================================================')