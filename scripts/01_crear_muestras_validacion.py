"""
Script 01: Stratified validation sample construction (pilot, formal N=1,000, and 60-day block).

NOTE: Requires the raw press archive (noticias_de_El Economista_YYYY.csv), which is not
distributed in this repository due to copyright restrictions. Pre-sampled metadata and
LLM annotations for the formal_1000 audit sample are already provided in validacion_llm/formal_1000/.
"""

import os
import sys
from pathlib import Path
import pandas as pd

# Permite ejecutar el script desde cualquier directorio de trabajo
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))

from src.config import (
    CONJUNTOS_VALIDACION,
    FECHA_FIN_VALIDACION,
    FECHA_INICIO_VALIDACION,
    MOVIL_60D_FIN,
    MOVIL_60D_INICIO,
    N_MUESTRA_FORMAL,
    N_MUESTRA_PILOTO,
    PATH_BASE,
    PREFIJO_NOTICIAS,
    SEMILLA,
)
from src.io_datos import cargar_noticias_anuales, construir_texto_noticia

# -------------------- CONFIGURACIÓN DE EJECUCIÓN -------------------- #
FORZAR_REGENERACION = False  # True para sobrescribir los muestra.csv ya existentes
# -------------------------------------------------------------------- #

COLUMNAS_MUESTRA = ['id_noticia', 'fecha', 'anio', 'url', 'titulo', 'texto_evaluar']


def preparar_dataframe_muestra(df: pd.DataFrame) -> pd.DataFrame:
    """Ordena cronológicamente, asigna id_noticia y genera texto_evaluar estándar."""
    df_out = df.copy()
    cols_orden = ['fecha', 'url'] if 'url' in df_out.columns else ['fecha', 'titulo']
    df_out = df_out.sort_values(cols_orden).reset_index(drop=True)
    df_out.insert(0, 'id_noticia', df_out.index.astype(int))
    df_out['texto_evaluar'] = [
        construir_texto_noticia(t, c)
        for t, c in zip(df_out['titulo'], df_out['cuerpo'])
    ]
    cols_finales = [c for c in COLUMNAS_MUESTRA if c in df_out.columns]
    return df_out[cols_finales]


def muestrear_estratificado_por_anio(
    df: pd.DataFrame,
    n_total: int,
    semilla: int,
) -> pd.DataFrame:
    """Extrae una muestra estratificada equilibrada por año con semilla determinista."""
    anios = sorted(df['anio'].unique())
    if not anios:
        raise ValueError('No hay noticias disponibles para el muestreo estratificado.')

    cuota_base = n_total // len(anios)
    resto = n_total % len(anios)

    partes = []
    for i, anio in enumerate(anios):
        grupo = df[df['anio'] == anio]
        n_objetivo = cuota_base + (1 if i < resto else 0)
        if len(grupo) < n_objetivo:
            print(
                f'⚠️  Año {anio}: solo hay {len(grupo)} noticias disponibles '
                f'(objetivo: {n_objetivo}).'
            )
        n_real = min(n_objetivo, len(grupo))
        partes.append(grupo.sample(n=n_real, random_state=semilla + int(anio)))

    return preparar_dataframe_muestra(pd.concat(partes, ignore_index=True))


def guardar_muestra(df_muestra: pd.DataFrame, ruta_csv: str) -> None:
    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    df_muestra.to_csv(ruta_csv, index=False, sep=',', encoding='utf-8', quoting=1)


def mostrar_resumen_estratificado(nombre: str, df_muestra: pd.DataFrame, ruta_csv: str) -> None:
    conteo = df_muestra['anio'].value_counts().sort_index().to_dict()
    print(f'\n📌 [{nombre.upper()}] {len(df_muestra)} noticias -> {ruta_csv}')
    print(f'   Rango fechas : {df_muestra["fecha"].min()} a {df_muestra["fecha"].max()}')
    print(f'   Por año      : {conteo}')


def mostrar_resumen_movil(df_movil: pd.DataFrame, ruta_csv: str) -> None:
    rango = pd.date_range(start=MOVIL_60D_INICIO, end=MOVIL_60D_FIN, freq='D')
    conteo_diario = (
        pd.to_datetime(df_movil['fecha'])
        .value_counts()
        .reindex(rango, fill_value=0)
    )
    n_dias = len(rango)
    dias_vacios = int((conteo_diario == 0).sum())
    print(f'\n📌 [MOVIL_60D] {len(df_movil)} noticias ({n_dias} días) -> {ruta_csv}')
    print(f'   Rango fechas : {MOVIL_60D_INICIO} a {MOVIL_60D_FIN}')
    print(
        f'   Cobertura    : media={conteo_diario.mean():.1f} not/día | '
        f'mín={int(conteo_diario.min())} | máx={int(conteo_diario.max())} | '
        f'días sin noticias={dias_vacios}'
    )
    print(
        f'   Puntos útiles: MA15={n_dias - 14} días | '
        f'MA30={n_dias - 29} días | MA45={n_dias - 44} días'
    )


def main() -> None:
    rutas = {
        nombre: os.path.join(carpeta, 'muestra.csv')
        for nombre, carpeta in CONJUNTOS_VALIDACION.items()
    }
    existen = {
        nombre: (os.path.exists(ruta) and os.path.getsize(ruta) > 0)
        for nombre, ruta in rutas.items()
    }

    if all(existen.values()) and not FORZAR_REGENERACION:
        print('✅ Las tres muestras de validación ya existen y están congeladas:')
        for nombre, ruta in rutas.items():
            df_prev = pd.read_csv(ruta)
            print(f'   - {nombre:7s}: {len(df_prev):4d} noticias ({ruta})')
        print('   Cambia FORZAR_REGENERACION = True solo si quieres regenerarlas desde cero.')
        return

    df_corpus = cargar_noticias_anuales(
        path_carpeta=PATH_BASE,
        prefijo=PREFIJO_NOTICIAS,
        fecha_inicio=FECHA_INICIO_VALIDACION,
        fecha_fin=FECHA_FIN_VALIDACION,
        deduplicar_titulo_dia=True,
    )

    # 1. Piloto (N = 150)
    if existen['piloto'] and not FORZAR_REGENERACION:
        df_piloto = pd.read_csv(rutas['piloto'])
        print(f'📂 [PILOTO] Conservada muestra existente ({len(df_piloto)} noticias).')
    else:
        df_piloto = muestrear_estratificado_por_anio(df_corpus, N_MUESTRA_PILOTO, semilla=SEMILLA)
        guardar_muestra(df_piloto, rutas['piloto'])
        mostrar_resumen_estratificado('piloto', df_piloto, rutas['piloto'])

    urls_piloto = set(df_piloto['url'].dropna().astype(str))

    # 2. Validación formal (N = 1000, estrictamente disjunta del piloto)
    if existen['formal'] and not FORZAR_REGENERACION:
        df_formal = pd.read_csv(rutas['formal'])
        print(f'📂 [FORMAL] Conservada muestra existente ({len(df_formal)} noticias).')
    else:
        df_disponible = df_corpus[~df_corpus['url'].isin(urls_piloto)].copy()
        df_formal = muestrear_estratificado_por_anio(
            df_disponible,
            N_MUESTRA_FORMAL,
            semilla=SEMILLA + 1000,
        )
        guardar_muestra(df_formal, rutas['formal'])
        mostrar_resumen_estratificado('formal', df_formal, rutas['formal'])

    urls_formal = set(df_formal['url'].dropna().astype(str))

    # 3. Tramo continuo de 60 días naturales para validación de medias móviles
    if existen['movil'] and not FORZAR_REGENERACION:
        df_movil = pd.read_csv(rutas['movil'])
        print(f'📂 [MOVIL] Conservada muestra existente ({len(df_movil)} noticias).')
    else:
        df_bloque = df_corpus[
            (df_corpus['fecha'] >= MOVIL_60D_INICIO) & (df_corpus['fecha'] <= MOVIL_60D_FIN)
        ].copy()
        df_movil = preparar_dataframe_muestra(df_bloque)
        guardar_muestra(df_movil, rutas['movil'])
        mostrar_resumen_movil(df_movil, rutas['movil'])

    urls_movil = set(df_movil['url'].dropna().astype(str))

    # Comprobación explícita de integridad y solapes
    solape_pf = len(urls_piloto & urls_formal)
    solape_mp = len(urls_movil & urls_piloto)
    solape_mf = len(urls_movil & urls_formal)

    print('\n================ CONTROL DE SOLAPES ================')
    print(f'Piloto ∩ Formal_1000 : {solape_pf} (debe ser 0)')
    print(f'Movil  ∩ Piloto      : {solape_mp} (se reutilizarán desde caché en 02/03)')
    print(f'Movil  ∩ Formal_1000 : {solape_mf} (se reutilizarán desde caché en 02/03)')
    print('====================================================')
    if solape_pf > 0:
        raise RuntimeError(
            f'Se detectó solape ({solape_pf} URLs) entre piloto y formal_1000. '
            'Pon FORZAR_REGENERACION = True para regenerarlas de forma limpia.'
        )


if __name__ == '__main__':
    main()