"""
Script 10: Cross-architecture triangulation (Qwen3-8B vs. Gemini vs. FinBERT) on the
formal_1000 stratified audit sample, reproducing Table 2 (Panels B and C).

INPUTS:
    - validacion_llm/formal_1000/resultados_{qwen,gemini,finbert}.csv

OUTPUTS (in resultados/validacion_finbert/):
    - validacion_finbert_resumen.json and tablas_csv/*.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score


# =============================================================================
# CONFIGURACIÓN
# =============================================================================
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_VALIDACION = RAIZ_PROYECTO / "validacion_llm" / "formal_1000"
CARPETA_SALIDA = RAIZ_PROYECTO / "resultados" / "validacion_finbert"
CARPETA_TABLAS = CARPETA_SALIDA / "tablas_csv"

RUTA_QWEN = CARPETA_VALIDACION / "resultados_qwen.csv"
RUTA_GEMINI = CARPETA_VALIDACION / "resultados_gemini.csv"
RUTA_FINBERT = CARPETA_VALIDACION / "resultados_finbert.csv"
RUTA_PRIVADA = CARPETA_VALIDACION / "traducciones_en_privado.csv"

N_BOOTSTRAP = 2000
SEMILLA = 42
UMBRAL_POLARIDAD_FUERTE = 0.50




def a_booleano(serie: pd.Series) -> pd.Series:
    return serie.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "si", "sí"})


def cargar_y_unificar() -> pd.DataFrame:
    for ruta in (RUTA_QWEN, RUTA_GEMINI, RUTA_FINBERT):
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontró el archivo requerido: {ruta}")

    df_q = pd.read_csv(RUTA_QWEN)
    df_g = pd.read_csv(RUTA_GEMINI)
    df_f = pd.read_csv(RUTA_FINBERT)

    # Limpieza de errores técnicos y deduplicación por id_noticia
    df_q = df_q.loc[~a_booleano(df_q["error_qwen"])].drop_duplicates(
        subset=["id_noticia"], keep="last"
    ).copy()
    df_g = df_g.loc[~a_booleano(df_g["error_gemini"])].drop_duplicates(
        subset=["id_noticia"], keep="last"
    ).copy()
    df_f = df_f.loc[~a_booleano(df_f["error_tecnico"])].drop_duplicates(
        subset=["id_noticia"], keep="last"
    ).copy()

    for col in (
        "elegible_qwen",
        "involucra_espana_qwen",
        "describe_actividad_actual_qwen",
        "impacto_economia_real_qwen",
    ):
        df_q[col] = a_booleano(df_q[col])

    for col in (
        "elegible_gemini",
        "involucra_espana_gemini",
        "describe_actividad_actual_gemini",
        "impacto_economia_real_gemini",
    ):
        df_g[col] = a_booleano(df_g[col])

    df_q["puntuacion_qwen"] = pd.to_numeric(df_q["puntuacion_qwen"], errors="coerce")
    df_g["puntuacion_gemini"] = pd.to_numeric(df_g["puntuacion_gemini"], errors="coerce")
    df_f["score_finbert"] = pd.to_numeric(df_f["score_finbert"], errors="coerce")

    cols_g = [c for c in df_g.columns if c not in {"fecha", "url"}]
    cols_f = [c for c in df_f.columns if c not in {"fecha", "url"}]

    df = pd.merge(df_q, df_g[cols_g], on="id_noticia", how="inner")
    df = pd.merge(df, df_f[cols_f], on="id_noticia", how="inner")
    df = df.dropna(
        subset=["puntuacion_qwen", "puntuacion_gemini", "score_finbert"]
    ).sort_values("id_noticia").reset_index(drop=True)

    return df


def clase_3_desde_score(valores: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return np.where(valores > eps, 1, np.where(valores < -eps, -1, 0))


def clase_3_desde_label_finbert(labels: pd.Series) -> np.ndarray:
    mapa = {"positive": 1, "neutral": 0, "negative": -1}
    return labels.astype(str).str.strip().str.lower().map(mapa).fillna(0).astype(int).values


def ic_bootstrap_correlaciones(
    x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOTSTRAP, semilla: int = SEMILLA
) -> tuple[tuple[float, float], tuple[float, float]]:
    rng = np.random.default_rng(semilla)
    n = len(x)
    rs = []
    rhos = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb, yb = x[idx], y[idx]
        if np.std(xb) == 0 or np.std(yb) == 0:
            continue
        r_b, _ = stats.pearsonr(xb, yb)
        rho_b, _ = stats.spearmanr(xb, yb)
        if np.isfinite(r_b):
            rs.append(r_b)
        if np.isfinite(rho_b):
            rhos.append(rho_b)

    ic_r = (float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))) if rs else (np.nan, np.nan)
    ic_rho = (
        (float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5)))
        if rhos
        else (np.nan, np.nan)
    )
    return ic_r, ic_rho


def evaluar_par(
    nombre_subconjunto: str,
    nombre_par: str,
    x: np.ndarray,
    y: np.ndarray,
    clases_x: np.ndarray,
    clases_y: np.ndarray,
) -> dict:
    r_val, p_r = stats.pearsonr(x, y)
    rho_val, p_rho = stats.spearmanr(x, y)
    (r_inf, r_sup), (rho_inf, rho_sup) = ic_bootstrap_correlaciones(x, y)

    acuerdo_3clases = float(np.mean(clases_x == clases_y) * 100.0)
    kappa_ponderado = float(
        cohen_kappa_score(clases_x, clases_y, labels=[-1, 0, 1], weights="linear")
    )
    inversion_signo = float(
        np.mean(((clases_x == 1) & (clases_y == -1)) | ((clases_x == -1) & (clases_y == 1))) * 100.0
    )

    # Acuerdo de signo condicionado a que ambos modelos emitan señal no neutra
    ambos_no_neutros = (clases_x != 0) & (clases_y != 0)
    n_no_neutros = int(ambos_no_neutros.sum())
    acuerdo_signo_no_neutros = (
        float(np.mean(clases_x[ambos_no_neutros] == clases_y[ambos_no_neutros]) * 100.0)
        if n_no_neutros > 0
        else np.nan
    )

    return {
        "Subconjunto": nombre_subconjunto,
        "Comparacion": nombre_par,
        "N": int(len(x)),
        "Pearson_r": float(r_val),
        "Pearson_IC95_inf": r_inf,
        "Pearson_IC95_sup": r_sup,
        "Pearson_p": float(p_r),
        "Spearman_rho": float(rho_val),
        "Spearman_IC95_inf": rho_inf,
        "Spearman_IC95_sup": rho_sup,
        "Spearman_p": float(p_rho),
        "Acuerdo_3clases_pct": acuerdo_3clases,
        "Kappa_ponderado_3clases": kappa_ponderado,
        "Inversion_signo_pct": inversion_signo,
        "N_ambos_no_neutros": n_no_neutros,
        "Acuerdo_signo_no_neutros_pct": acuerdo_signo_no_neutros,
    }


def evaluar_triangulacion(df: pd.DataFrame) -> pd.DataFrame:
    subconjuntos = [
        ("Conjuntamente elegibles (Qwen ∩ Gemini)", df["elegible_qwen"] & df["elegible_gemini"]),
        ("Elegibles Qwen", df["elegible_qwen"]),
        ("Elegibles Gemini", df["elegible_gemini"]),
        ("Muestra completa (N=1000)", pd.Series(True, index=df.index)),
    ]

    filas = []
    for nombre_sub, mask in subconjuntos:
        sub = df.loc[mask]
        q_s = sub["puntuacion_qwen"].values
        g_s = sub["puntuacion_gemini"].values
        f_s = sub["score_finbert"].values

        c_q = clase_3_desde_score(q_s)
        c_g = clase_3_desde_score(g_s)
        c_f = clase_3_desde_label_finbert(sub["label_finbert"])

        filas.append(evaluar_par(nombre_sub, "Qwen vs. FinBERT", q_s, f_s, c_q, c_f))
        filas.append(evaluar_par(nombre_sub, "Gemini vs. FinBERT", g_s, f_s, c_g, c_f))
        filas.append(evaluar_par(nombre_sub, "Qwen vs. Gemini (ref.)", q_s, g_s, c_q, c_g))

    return pd.DataFrame(filas)


def diagnosticar_no_elegibles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cuantifica cuánta polaridad fuerte asigna FinBERT a noticias descartadas por
    los filtros de actividad económica real española (extranjeras, previsiones o ruido corporativo).
    """
    no_eleg = ~df["elegible_qwen"]
    grupos = [
        ("Todas las no elegibles (Qwen)", no_eleg),
        ("Falla involucra_espana (extranjero/global)", ~df["involucra_espana_qwen"]),
        (
            "España pero falla actividad_actual (previsiones/futuro)",
            df["involucra_espana_qwen"] & (~df["describe_actividad_actual_qwen"]),
        ),
        (
            "España y actual pero falla economia_real (corporativo/político)",
            df["involucra_espana_qwen"]
            & df["describe_actividad_actual_qwen"]
            & (~df["impacto_economia_real_qwen"]),
        ),
        ("Elegibles Qwen (referencia)", df["elegible_qwen"]),
    ]

    filas = []
    for nombre, mask in grupos:
        sub = df.loc[mask]
        abs_s = sub["score_finbert"].abs()
        no_neu = sub["label_finbert"].str.lower() != "neutral"
        filas.append(
            {
                "Grupo": nombre,
                "N": int(len(sub)),
                "Porcentaje_muestra": float(100.0 * len(sub) / len(df)),
                "FinBERT_no_neutro_pct": float(100.0 * no_neu.mean()),
                "FinBERT_abs_gt_050_pct": float(100.0 * (abs_s > UMBRAL_POLARIDAD_FUERTE).mean()),
                "FinBERT_media_abs": float(abs_s.mean()),
                "FinBERT_media": float(sub["score_finbert"].mean()),
                "FinBERT_SD": float(sub["score_finbert"].std()),
            }
        )
    return pd.DataFrame(filas)


def exportar_top_discrepancias(df: pd.DataFrame, ruta_csv: Path) -> None:
    sub = df.loc[df["elegible_qwen"]].copy()
    sub["diff_qwen_finbert"] = sub["puntuacion_qwen"] - sub["score_finbert"]
    sub["abs_diff_qwen_finbert"] = sub["diff_qwen_finbert"].abs()

    if RUTA_PRIVADA.exists():
        priv = pd.read_csv(RUTA_PRIVADA)[["id_noticia", "texto_es", "texto_en"]].drop_duplicates(
            subset=["id_noticia"], keep="last"
        )
        sub = pd.merge(sub, priv, on="id_noticia", how="left")

    cols = [
        c
        for c in [
            "id_noticia",
            "fecha",
            "url",
            "puntuacion_qwen",
            "puntuacion_gemini",
            "score_finbert",
            "label_finbert",
            "diff_qwen_finbert",
            "abs_diff_qwen_finbert",
            "texto_es",
            "texto_en",
            "razonamiento_qwen",
        ]
        if c in sub.columns
    ]
    top20 = sub.sort_values("abs_diff_qwen_finbert", ascending=False).head(20)[cols]
    top20.to_csv(ruta_csv, index=False, encoding="utf-8")



def main() -> None:
    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)
    CARPETA_TABLAS.mkdir(parents=True, exist_ok=True)

    df = cargar_y_unificar()
    print(f"Artículos emparejados válidos (Qwen ∩ Gemini ∩ FinBERT): {len(df)}")

    df_tri = evaluar_triangulacion(df)
    df_no_eleg = diagnosticar_no_elegibles(df)

    df_tri.to_csv(CARPETA_TABLAS / "triangulacion_elegibles.csv", index=False, encoding="utf-8")
    df_no_eleg.to_csv(CARPETA_TABLAS / "diagnostico_no_elegibles.csv", index=False, encoding="utf-8")
    exportar_top_discrepancias(df, CARPETA_TABLAS / "discrepancias_finbert_top20.csv")

    resumen = {
        "n_emparejados_validos": int(len(df)),
        "n_bootstrap": N_BOOTSTRAP,
        "semilla": SEMILLA,
        "triangulacion": df_tri.to_dict(orient="records"),
        "diagnostico_no_elegibles": df_no_eleg.to_dict(orient="records"),
    }
    with open(CARPETA_SALIDA / "validacion_finbert_resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, indent=2, ensure_ascii=False)

    print("\n=== TRIANGULACIÓN (SUBCONJUNTOS ELEGIBLES) ===")
    cols_print = [
        "Subconjunto",
        "Comparacion",
        "N",
        "Pearson_r",
        "Spearman_rho",
        "Acuerdo_3clases_pct",
        "Kappa_ponderado_3clases",
        "Inversion_signo_pct",
    ]
    print(df_tri[cols_print].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== DIAGNÓSTICO DE RUIDO EN NO ELEGIBLES (FinBERT sin filtros) ===")
    print(df_no_eleg.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nResultados guardados en: {CARPETA_SALIDA}")


if __name__ == "__main__":
    main()