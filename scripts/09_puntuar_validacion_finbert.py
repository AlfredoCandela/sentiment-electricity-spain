"""
Script 09: Deterministic local Spanish-to-English neural translation (Helsinki-NLP/opus-mt-es-en)
and FinBERT financial sentiment scoring (ProsusAI/finbert) on the formal_1000 audit sample.

NOTE: Requires a local muestra.csv containing article text. Pre-computed public scores
(without copyrighted text) are already provided in validacion_llm/formal_1000/resultados_finbert.csv.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    MarianMTModel,
    MarianTokenizer,
)


# =============================================================================
# CONFIGURACIÓN
# =============================================================================
RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
CARPETA_VALIDACION = RAIZ_PROYECTO / "validacion_llm" / "formal_1000"
RUTA_MUESTRA = CARPETA_VALIDACION / "muestra.csv"

RUTA_SALIDA_PUBLICA = CARPETA_VALIDACION / "resultados_finbert.csv"
RUTA_SALIDA_PRIVADA = CARPETA_VALIDACION / "traducciones_en_privado.csv"
RUTA_METADATA = CARPETA_VALIDACION / "finbert_metadata_ejecucion.json"

MODELO_TRADUCCION = "Helsinki-NLP/opus-mt-es-en"
MODELO_FINBERT = "ProsusAI/finbert"

SEMILLA = 42
BATCH_SIZE_TRADUCCION = 16
BATCH_SIZE_FINBERT = 32
MAX_TOKENS_ENTRADA_TRADUCCION = 512
MAX_TOKENS_SALIDA_TRADUCCION = 512
MAX_TOKENS_FINBERT = 512
NUM_BEAMS_TRADUCCION = 4

SOLO_PRIMER_PARRAFO_SI_CUERPO = True


def fijar_semillas(semilla: int) -> None:
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def buscar_columna(columnas: list[str], candidatos: list[str]) -> str | None:
    mapa_lower = {c.lower().strip(): c for c in columnas}
    for cand in candidatos:
        if cand.lower() in mapa_lower:
            return mapa_lower[cand.lower()]
    return None


def normalizar_espacios(texto: str) -> str:
    """Colapsa saltos de línea y espacios múltiples sin alterar el contenido léxico."""
    return re.sub(r"\s+", " ", str(texto)).strip()


def extraer_primer_parrafo(texto: str) -> str:
    if not texto:
        return ""
    partes = [p.strip() for p in str(texto).splitlines() if p.strip()]
    return partes[0] if partes else ""


def construir_textos_entrada(df: pd.DataFrame) -> tuple[list[str], dict]:
    """
    Prioriza la columna de texto ya ensamblada para los LLMs (`texto_evaluar`),
    garantizando que FinBERT evalúe exactamente el mismo texto (titular + entradilla)
    que Qwen3-8B y Gemini.
    """
    cols = list(df.columns)

    col_texto_unico = buscar_columna(
        cols,
        [
            "texto_evaluar",
            "texto_llm",
            "texto_entrada",
            "texto_noticia",
            "texto_completo",
            "text",
        ],
    )
    if col_texto_unico is not None:
        textos = [
            "" if pd.isna(v) else normalizar_espacios(v)
            for v in df[col_texto_unico].tolist()
        ]
        info = {
            "modo_texto": "columna_unica",
            "col_texto": col_texto_unico,
            "normalizacion_saltos_linea": True,
        }
        return textos, info

    col_titular = buscar_columna(cols, ["titular", "titulo", "headline", "title"])
    col_lead = buscar_columna(
        cols,
        [
            "primer_parrafo",
            "entradilla",
            "subtitulo",
            "lead",
            "resumen",
            "summary",
            "descripcion",
            "cuerpo",
            "contenido",
            "texto",
            "body",
        ],
    )

    if col_titular is not None:
        es_cuerpo_largo = col_lead is not None and col_lead.lower() in {
            "cuerpo",
            "contenido",
            "texto",
            "body",
        }
        textos: list[str] = []
        for _, row in df.iterrows():
            tit = "" if pd.isna(row[col_titular]) else normalizar_espacios(row[col_titular])
            lead = ""
            if col_lead is not None and not pd.isna(row[col_lead]):
                lead_raw = str(row[col_lead]).strip()
                lead = (
                    extraer_primer_parrafo(lead_raw)
                    if (es_cuerpo_largo and SOLO_PRIMER_PARRAFO_SI_CUERPO)
                    else lead_raw
                )
                lead = normalizar_espacios(lead)
            if tit and lead and lead != tit:
                sep = " " if tit.endswith((".", "!", "?", ":")) else ". "
                textos.append(f"{tit}{sep}{lead}")
            else:
                textos.append(tit or lead)

        info = {
            "modo_texto": "titular_mas_lead",
            "col_titular": col_titular,
            "col_lead": col_lead,
            "recorte_primer_parrafo": bool(es_cuerpo_largo and SOLO_PRIMER_PARRAFO_SI_CUERPO),
        }
        return textos, info

    raise ValueError(
        "No se pudieron detectar columnas de texto en muestra.csv. "
        f"Columnas encontradas: {cols}"
    )


def seleccionar_columnas_identificadoras(df: pd.DataFrame) -> list[str]:
    """
    Retiene columnas de identificación/metadatos para la salida pública,
    excluyendo cualquier columna de texto protegido por derechos de autor.
    """
    palabras_texto_copyright = (
        "titular",
        "titulo",
        "headline",
        "title",
        "entradilla",
        "subtitulo",
        "primer_parrafo",
        "lead",
        "resumen",
        "summary",
        "descripcion",
        "cuerpo",
        "contenido",
        "texto",
        "body",
        "text",
        "snippet",
    )
    return [
        c
        for c in df.columns
        if not any(p in c.lower().strip() for p in palabras_texto_copyright)
    ]


def traducir_es_a_en(
    textos_es: list[str], dispositivo: torch.device
) -> tuple[list[str], list[int], list[bool]]:
    print(f"\n[1/2] Cargando traductor local: {MODELO_TRADUCCION} ...")
    tokenizer = MarianTokenizer.from_pretrained(MODELO_TRADUCCION)
    model = MarianMTModel.from_pretrained(MODELO_TRADUCCION).to(dispositivo)
    model.eval()

    traducciones: list[str] = []
    n_tokens_es: list[int] = []
    truncados_es: list[bool] = []

    total = len(textos_es)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for ini in range(0, total, BATCH_SIZE_TRADUCCION):
            fin = min(ini + BATCH_SIZE_TRADUCCION, total)
            lote = textos_es[ini:fin]

            tok_sin_truncar = tokenizer(
                lote, truncation=False, padding=False, add_special_tokens=True
            )
            for ids in tok_sin_truncar["input_ids"]:
                n_tok = len(ids)
                n_tokens_es.append(int(n_tok))
                truncados_es.append(bool(n_tok > MAX_TOKENS_ENTRADA_TRADUCCION))

            lote_seguro = [t if t.strip() else "." for t in lote]
            enc = tokenizer(
                lote_seguro,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS_ENTRADA_TRADUCCION,
            ).to(dispositivo)

            generados = model.generate(
                **enc,
                max_length=MAX_TOKENS_SALIDA_TRADUCCION,
                num_beams=NUM_BEAMS_TRADUCCION,
                do_sample=False,
            )
            decodificados = tokenizer.batch_decode(generados, skip_special_tokens=True)

            for orig, trad in zip(lote, decodificados):
                traducciones.append(trad.strip() if orig.strip() else "")

            if fin == total or (ini // BATCH_SIZE_TRADUCCION) % 8 == 0:
                transcurrido = time.perf_counter() - t0
                print(
                    f"  Traducción: {fin:4d}/{total} artículos "
                    f"({100.0 * fin / total:5.1f}%) | {transcurrido:5.1f}s"
                )

    del model
    if dispositivo.type == "cuda":
        torch.cuda.empty_cache()

    return traducciones, n_tokens_es, truncados_es


def puntuar_con_finbert(
    textos_en: list[str], dispositivo: torch.device
) -> tuple[pd.DataFrame, dict]:
    print(f"\n[2/2] Cargando clasificador financiero: {MODELO_FINBERT} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODELO_FINBERT)
    model = AutoModelForSequenceClassification.from_pretrained(MODELO_FINBERT).to(
        dispositivo
    )
    model.eval()

    id2label = {int(k): str(v).lower().strip() for k, v in model.config.id2label.items()}
    print(f"  Mapa id2label detectado: {id2label}")

    idx_pos = next((i for i, lbl in id2label.items() if "pos" in lbl), None)
    idx_neg = next((i for i, lbl in id2label.items() if "neg" in lbl), None)
    idx_neu = next((i for i, lbl in id2label.items() if "neu" in lbl), None)
    if None in (idx_pos, idx_neg, idx_neu):
        raise RuntimeError(f"No se reconocieron las 3 clases de FinBERT en {id2label}")

    filas = []
    total = len(textos_en)
    t0 = time.perf_counter()

    with torch.inference_mode():
        for ini in range(0, total, BATCH_SIZE_FINBERT):
            fin = min(ini + BATCH_SIZE_FINBERT, total)
            lote = textos_en[ini:fin]

            tok_sin_truncar = tokenizer(
                lote, truncation=False, padding=False, add_special_tokens=True
            )
            longitudes = [len(ids) for ids in tok_sin_truncar["input_ids"]]

            lote_seguro = [t if t.strip() else "." for t in lote]
            enc = tokenizer(
                lote_seguro,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_TOKENS_FINBERT,
            ).to(dispositivo)

            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()

            for txt, n_tok, p_vec in zip(lote, longitudes, probs):
                if not txt.strip():
                    filas.append(
                        {
                            "p_pos": np.nan,
                            "p_neu": np.nan,
                            "p_neg": np.nan,
                            "score_finbert": np.nan,
                            "label_finbert": "",
                            "n_tokens_en": 0,
                            "truncado_finbert": False,
                            "error_tecnico": True,
                        }
                    )
                    continue

                p_pos = float(p_vec[idx_pos])
                p_neu = float(p_vec[idx_neu])
                p_neg = float(p_vec[idx_neg])
                score = p_pos - p_neg
                label = id2label[int(np.argmax(p_vec))]

                filas.append(
                    {
                        "p_pos": p_pos,
                        "p_neu": p_neu,
                        "p_neg": p_neg,
                        "score_finbert": score,
                        "label_finbert": label,
                        "n_tokens_en": int(n_tok),
                        "truncado_finbert": bool(n_tok > MAX_TOKENS_FINBERT),
                        "error_tecnico": False,
                    }
                )

            if fin == total or (ini // BATCH_SIZE_FINBERT) % 8 == 0:
                transcurrido = time.perf_counter() - t0
                print(
                    f"  FinBERT   : {fin:4d}/{total} artículos "
                    f"({100.0 * fin / total:5.1f}%) | {transcurrido:5.1f}s"
                )

    del model
    if dispositivo.type == "cuda":
        torch.cuda.empty_cache()

    return pd.DataFrame(filas), id2label


def main() -> None:
    t_inicio = time.perf_counter()
    fijar_semillas(SEMILLA)

    if not RUTA_MUESTRA.exists():
        raise FileNotFoundError(f"No se encontró la muestra de validación: {RUTA_MUESTRA}")

    dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nombre_gpu = torch.cuda.get_device_name(0) if dispositivo.type == "cuda" else "CPU"
    print(f"Dispositivo activo: {dispositivo} ({nombre_gpu})")

    df_muestra = pd.read_csv(RUTA_MUESTRA)
    print(f"Muestra cargada: {len(df_muestra)} artículos | Columnas: {list(df_muestra.columns)}")

    textos_es, info_texto = construir_textos_entrada(df_muestra)
    cols_id = seleccionar_columnas_identificadoras(df_muestra)
    print(f"Configuración de texto detectada: {info_texto}")
    print(f"Columnas identificadoras conservadas en salida pública: {cols_id}")

    t1 = time.perf_counter()
    textos_en, n_tokens_es, truncados_es = traducir_es_a_en(textos_es, dispositivo)
    tiempo_trad = time.perf_counter() - t1

    t2 = time.perf_counter()
    df_scores, id2label = puntuar_con_finbert(textos_en, dispositivo)
    tiempo_finbert = time.perf_counter() - t2

    df_scores.insert(0, "n_tokens_es", n_tokens_es)
    df_scores.insert(1, "truncado_traduccion", truncados_es)
    df_scores["modelo_traduccion"] = MODELO_TRADUCCION
    df_scores["modelo_sentimiento"] = MODELO_FINBERT

    # 1) Salida pública (sin texto con copyright)
    df_publico = pd.concat(
        [df_muestra[cols_id].reset_index(drop=True), df_scores.reset_index(drop=True)],
        axis=1,
    )
    df_publico.to_csv(RUTA_SALIDA_PUBLICA, index=False, encoding="utf-8")

    # 2) Salida privada (con texto ES y traducción EN para auditoría local)
    df_privado = df_muestra[cols_id].reset_index(drop=True).copy()
    df_privado["texto_es"] = textos_es
    df_privado["texto_en"] = textos_en
    df_privado["score_finbert"] = df_scores["score_finbert"].values
    df_privado["label_finbert"] = df_scores["label_finbert"].values
    df_privado["p_pos"] = df_scores["p_pos"].values
    df_privado["p_neu"] = df_scores["p_neu"].values
    df_privado["p_neg"] = df_scores["p_neg"].values
    df_privado.to_csv(RUTA_SALIDA_PRIVADA, index=False, encoding="utf-8")

    # 3) Metadatos de ejecución
    import transformers

    distribucion_clases = df_scores["label_finbert"].value_counts().to_dict()
    metadata = {
        "archivo_muestra": str(RUTA_MUESTRA),
        "n_articulos": int(len(df_muestra)),
        "dispositivo": str(dispositivo),
        "nombre_dispositivo": nombre_gpu,
        "semilla": SEMILLA,
        "version_torch": torch.__version__,
        "version_transformers": transformers.__version__,
        "modelo_traduccion": MODELO_TRADUCCION,
        "modelo_sentimiento": MODELO_FINBERT,
        "id2label_finbert": id2label,
        "info_texto": info_texto,
        "columnas_publicas": list(df_publico.columns),
        "errores_tecnicos": int(df_scores["error_tecnico"].sum()),
        "truncados_traduccion_es": int(sum(truncados_es)),
        "truncados_finbert_en": int(df_scores["truncado_finbert"].sum()),
        "max_tokens_es": int(max(n_tokens_es)),
        "max_tokens_en": int(df_scores["n_tokens_en"].max()),
        "media_score_finbert": float(df_scores["score_finbert"].mean()),
        "sd_score_finbert": float(df_scores["score_finbert"].std()),
        "distribucion_clases_finbert": distribucion_clases,
        "tiempo_traduccion_seg": round(tiempo_trad, 2),
        "tiempo_finbert_seg": round(tiempo_finbert, 2),
        "tiempo_total_seg": round(time.perf_counter() - t_inicio, 2),
    }
    with open(RUTA_METADATA, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN FINAL SCRIPT 09 ===")
    print(f"Artículos procesados      : {metadata['n_articulos']}")
    print(f"Errores técnicos          : {metadata['errores_tecnicos']}")
    print(
        f"Max tokens (ES / EN)      : {metadata['max_tokens_es']} / {metadata['max_tokens_en']} "
        f"(truncados: {metadata['truncados_traduccion_es']} / {metadata['truncados_finbert_en']})"
    )
    print(f"Distribución FinBERT      : {distribucion_clases}")
    print(f"Score medio (SD)          : {metadata['media_score_finbert']:+.4f} ({metadata['sd_score_finbert']:.4f})")
    print(f"Tiempo total              : {metadata['tiempo_total_seg']} s")
    print(f"Guardado (público)        : {RUTA_SALIDA_PUBLICA}")
    print(f"Guardado (privado)        : {RUTA_SALIDA_PRIVADA}")


if __name__ == "__main__":
    main()