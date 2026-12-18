# Does Economic Press Sentiment Drive Electricity Demand, or Does the Grid Lead the News? Evidence from Spain

Replication package for:

> **Alfredo Candela Esclapez
> *Institute of Engineering Research of Elche (I3E), Universidad Miguel Hernández de Elche (Spain)*

## Overview

This repository contains the complete econometric pipeline, structured LLM scoring code, pre-computed article-level annotations, public grid/weather datasets, and automated unit/integration test suite used to test bidirectional timing between Spanish economic press sentiment and hourly peninsular electricity demand (2021–2025):

1. **News → Demand (Hourly Double Machine Learning):** Estimates 24 separate hourly Partially Linear Regression (PLR) models with 111 operational covariates, annual block cross-fitting with a symmetric ±45-day embargo, Newey–West HAC standard errors (including 24-hour-average and hourly-envelope 95% confidence intervals), Benjamini–Hochberg FDR correction, Diebold–Mariano tests, and HAC Wald tests.
2. **Demand → News (Bidirectional Jordà Local Projections):** Maps forward impulse responses and backward placebos across hourly load residuals and press sentiment, including 24-hour diurnal profiles, year-by-year stability, Leave-One-Year-Out (LOYO) checks, and sensitivity to multi-day window aggregation schemes.
3. **External LLM Audit & Cross-Architecture Triangulation:** Evaluates agreement between local **Qwen3-8B**, **Gemini 3.5 Flash Lite**, and **FinBERT** on a stratified 1,000-article sample (2019–2025).

> **Code naming note:** To preserve exact traceability with the audited codebase and test suite, internal script names, function identifiers, and CSV column headers remain in Spanish. All script headers, documentation, figures, and the companion [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) are provided in English.

---

## Repository Structure

```text
sentiment-electricity-spain/
├── datos/                          # Public grid, weather, calendar, and threshold inputs
│   ├── crudos/                     # Raw ESIOS/REData and AEMET station exports
│   ├── demandas.csv
│   ├── GeneracionMedidaEolica.csv
│   ├── GeneracionTRealSolarFotovoltaica.csv
│   ├── temperaturas_medidas.csv
│   ├── tipo_dia.csv
│   └── umbrales_coeficientes.json
├── puntuaciones_qwen/              # Pre-computed Qwen3-8B annotations (2018–2025, no press text)
├── series_sentimiento/             # Aggregated strictly past-looking daily indices (Eligible & Global)
├── validacion_llm/
│   └── formal_1000/                # Stratified N=1,000 audit metadata & Qwen/Gemini/FinBERT scores
├── src/                            # Shared configuration, I/O, LLM schema/clients, and metrics
│   ├── __init__.py
│   ├── config.py
│   ├── esquema_llm.py
│   ├── clientes_llm.py
│   ├── io_datos.py
│   ├── leer_csv_con_fechas.py
│   └── metricas_validacion.py
├── scripts/                        # End-to-end sequential pipeline (00a–11)
├── tests/                          # Isolated synthetic pytest suite (no network/GPU/real data needed)
├── DATA_DICTIONARY.md              # English glossary of all files and Spanish column names
├── LICENSE                         # MIT License
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## Data Availability & Copyright Policy

* **Electricity & weather data (`datos/`):** Hourly peninsular electricity demand, wind generation, and utility-scale solar PV generation were obtained from Redeia's public [REData / ESIOS API](https://www.ree.es/en/datos/apidata). Daily minimum and maximum temperatures for the five climatic hubs (Bizkaia, Sevilla, Madrid, Zaragoza, Barcelona) were obtained from [AEMET OpenData](https://opendata.aemet.es/centrodedescargas/inicio).
* **Press corpus (*El Economista*):** Raw article headlines and body texts (42,956 unique articles from the *economía* section, November 1, 2018 – December 31, 2025, deduplicated by URL, body hash, and same-day headline) are **not distributed** in this repository due to publisher copyright restrictions, nor is the web scraping script included.
* **What IS included for full replication:**
  * All article-level structured annotations (`puntuaciones_qwen/puntuaciones_El Economista_2018..2025.csv`, containing date, URL, eligibility gates, polarity, intensity, and LLM reasoning, with headlines/text stripped).
  * The complete stratified validation sample metadata and model annotations (`validacion_llm/formal_1000/muestra.csv`, `resultados_qwen.csv`, `resultados_gemini.csv`, and `resultados_finbert.csv`, without copyrighted text).
  * The exact Pydantic JSON schema, Spanish classification prompt, and canonical URLs and reference labels for the six pre-sample few-shot examples (`src/esquema_llm.py`).
* **Re-running LLM inference on a local press archive:** Researchers with lawful access to local annual CSV files named `noticias_de_El Economista_YYYY.csv` in the repository root (columns: `fecha, url, titulo, cuerpo`) can also re-execute Scripts `01`, `02`, `03`, `05`, and `09`.
* **Obtaining the original press texts:** Researchers wishing to re-run the upstream LLM/FinBERT scoring scripts (`01`, `02`, `03`, `05`, and `09`) from scratch can retrieve the original articles through the canonical URLs included in `puntuaciones_qwen/` and `validacion_llm/formal_1000/muestra.csv`, the publisher's online archive (*El Economista*), or licensed press aggregators (e.g., Factiva).

---

## Installation

Requires **Python 3.11** (tested on Python `3.11.0`).

```bash
git clone [https://github.com/AlfredoCandela/sentiment-electricity-spain.git](https://github.com/AlfredoCandela/sentiment-electricity-spain.git)
cd sentiment-electricity-spain

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

If you plan to re-run Script `03` (Gemini API) or Scripts `02`/`05` (local Ollama), export the environment variables listed in `.env.example` (`GEMINI_API_KEY`, optional `OLLAMA_HOST`) in your shell before running the scripts (the pipeline reads them directly via `os.environ`). Re-running Script `09` (MarianMT + FinBERT) additionally requires `torch`, `transformers`, and `sentencepiece`.

---

## Pipeline Execution

All scripts are non-interactive, use relative paths resolved from the repository root, and can be executed from the project root directory.

### Standard Replication (from included annotations and public grid/weather data)

To regenerate all empirical tables and figures reported in the paper in a single command (no API keys, GPU, or raw press text required; runtime ~1–2 minutes on a standard CPU):

```bash
python scripts/04_evaluar_validacion_micro.py && python scripts/10_evaluar_validacion_finbert.py && python scripts/06_agregar_series_sentimiento.py && python scripts/07_entrenar_doubleml.py && python scripts/08_analizar_resultados_dml.py && python scripts/11_verificar_lp_ponderado_articulos.py
```

Or run each step individually:

```bash
# 1. External LLM audit: Qwen3-8B vs. Gemini (Table 2, Panel A)
python scripts/04_evaluar_validacion_micro.py

# 2. Cross-architecture triangulation: Qwen3-8B vs. Gemini vs. FinBERT (Table 2, Panels B & C)
python scripts/10_evaluar_validacion_finbert.py

# 3. Aggregate article-level scores into Eligible & Global daily indices (Table 3 Panel B, Figure 1)
python scripts/06_agregar_series_sentimiento.py

# 4. Train 24 hourly DML PLR & asymmetric nuisance models with +/-45-day embargo (Eligible & Global)
python scripts/07_entrenar_doubleml.py

# 5. Run DML HAC/FDR/CI95/DM/Wald inference & bidirectional Jorda Local Projections
#    (Tables 4, 5, 6, 7 and Figures 3, 4, 5)
python scripts/08_analizar_resultados_dml.py

# 6. Multi-day window aggregation sensitivity for Direction A Local Projections (Table 8)
python scripts/11_verificar_lp_ponderado_articulos.py
```

To verify the descriptive statistics of hourly electricity demand in **Table 3 (Panel A)** directly from `datos/demandas.csv` (2021–2025 excluding April 28, 2025):

```bash
python -c "import pandas as pd; df=pd.read_csv('datos/demandas.csv', parse_dates=['Fecha'], index_col='Fecha').loc['2021-01-01':'2025-12-31'].drop(pd.Timestamp('2025-04-28')); print('24h mean / mean SD:', round(df.mean().mean(), 1), round(df.std().mean(), 1)); print(df[['demanda_a_la_hora_5','demanda_a_la_hora_8','demanda_a_la_hora_13','demanda_a_la_hora_20','demanda_a_la_hora_21','demanda_a_la_hora_23']].agg(['mean','std']).T.round(1))"
```

### Optional Pre-Processing & Raw-Text Scoring Steps

If starting from raw ESIOS/AEMET exports (`datos/crudos/`) or a local press archive (`noticias_de_El Economista_YYYY.csv`):

| Script | Purpose | Additional Requirements |
| :--- | :--- | :--- |
| `scripts/00a_tratar_datos_esios.py` | Format raw hourly ESIOS wind and solar PV CSVs & linearly interpolate the April 28–29, 2025 blackout | Raw wind/solar CSVs in `datos/crudos/` |
| `scripts/00b_guardar_temps_formato_estandar.py` | Merge the five hub AEMET station files (Bizkaia, Sevilla, Madrid, Zaragoza, Barcelona) into `temperaturas_medidas.csv` | Raw AEMET CSVs in `datos/crudos/` |
| `scripts/00c_calcular_umbrales_coeficientes_temp.py` | Calibrate 2019–2020 CDD/HDD comfort thresholds (`umbrales_coeficientes.json`) | `datos/temperaturas_medidas.csv`, `datos/demandas.csv` |
| `scripts/01_crear_muestras_validacion.py` | Draw stratified validation samples (`muestra.csv`) | Local press archive `noticias_de_El Economista_YYYY.csv` |
| `scripts/02_puntuar_validacion_qwen.py` | Score validation samples locally with `qwen3:8b` | Local Ollama (`ollama pull qwen3:8b`) + text in `muestra.csv` + `noticias_de_El Economista_2018.csv` (for few-shot examples) |
| `scripts/03_puntuar_validacion_gemini.py` | Score validation samples with `gemini-3.5-flash-lite` | `GEMINI_API_KEY` + text in `muestra.csv` + `noticias_de_El Economista_2018.csv` (for few-shot examples) |
| `scripts/05_puntuar_corpus_qwen.py` | Score full 2018–2025 corpus locally with `qwen3:8b` | Local Ollama + press archive |
| `scripts/09_puntuar_validacion_finbert.py` | Translate ES→EN (`opus-mt-es-en`) & score with `ProsusAI/finbert` | `torch`, `transformers`, `sentencepiece` + text in `muestra.csv` |

*Note:* Scripts `02` and `03` default to `CONJUNTO = 'todos'` (`piloto`, `formal`, and `movil`). To re-score only the formal audit sample without running Script `01` first, set `CONJUNTO = 'formal'`.

---

## Mapping Paper Tables and Figures to Code

| Manuscript Item | Generating Script | Output File(s) |
| :--- | :--- | :--- |
| **Table 2 (Panel A)** — Qwen3-8B vs. Gemini audit | `scripts/04_evaluar_validacion_micro.py` | `resultados/validacion_formal/validacion_micro_resumen.json` & `tablas_csv/*.csv` |
| **Table 2 (Panels B & C)** — FinBERT triangulation & noise diagnostic | `scripts/10_evaluar_validacion_finbert.py` | `resultados/validacion_finbert/tablas_csv/triangulacion_elegibles.csv`, `diagnostico_no_elegibles.csv` |
| **Table 3 (Panel A)** — Hourly electricity demand descriptives | Computed directly from `datos/demandas.csv` (2021–2025 excl. 2025-04-28; command above) | `datos/demandas.csv` |
| **Table 3 (Panel B)** — Sentiment index descriptives (2019–2025) | `scripts/06_agregar_series_sentimiento.py` | `resultados/series_sentimiento/tablas_csv/estadisticos_series.csv` |
| **Figure 1** — Eligible vs. Global 30-day sentiment trajectory | `scripts/06_agregar_series_sentimiento.py` | `resultados/series_sentimiento/comparativa_elegibles_vs_global.{svg,png,pdf}` |
| **Figure 3** — Hourly out-of-sample $R^2$ for demand learner | `scripts/08_analizar_resultados_dml.py` | `resultados/econometria_principal/xgb_lineal_R2_demanda_mensual.{svg,png,pdf}` |
| **Table 4** — Hourly DML, 95% HAC CIs (24h-avg & envelope), DM & Wald | `scripts/08_analizar_resultados_dml.py` | `resultados/econometria_{principal,robustez}/tablas_csv/dml_resumen_tabla4.csv`, `dml_hac_fdr_*.csv`, `diebold_mariano_*.csv`, `wald_tipos_dia_*.csv`, `r2_fuera_muestra_*.csv`, `asimetrico_wald_mensual.csv` |
| **Table 5 & Figure 4** — Bidirectional Jordà Local Projections & placebos | `scripts/08_analizar_resultados_dml.py` | `resultados/econometria_{principal,robustez}/tablas_csv/lp_demanda_a_prensa_resumen.csv`, `lp_prensa_a_demanda_resumen.csv`, `lp_bidireccional_horizontes.{svg,png,pdf}` |
| **Table 6** — Diurnal 24h profile at Weeks +3 to +4 | `scripts/08_analizar_resultados_dml.py` | `resultados/econometria_{principal,robustez}/tablas_csv/lp_demanda_a_prensa_horario_sem3_4.csv` |
| **Table 7 & Figure 5** — Year-by-year & LOYO temporal stability | `scripts/08_analizar_resultados_dml.py` | `resultados/econometria_{principal,robustez}/tablas_csv/lp_estabilidad_anual.csv`, `lp_estabilidad_loyo.csv`, `lp_estabilidad_anual_loyo.{svg,png,pdf}` |
| **Table 8** — Multi-day window aggregation sensitivity | `scripts/11_verificar_lp_ponderado_articulos.py` | `resultados/verificar_lp_ponderado_articulos.txt` |

*(Table 1 is a conceptual literature comparison and Figure 2 presents the conceptual DAGs.)*

---

## Running the Automated Test Suite

The `tests/` directory contains synthetic, self-contained unit and integration tests covering deterministic LLM scoring, leak-free feature engineering, rolling/block cross-fitting, Newey–West HAC inference, BH-FDR correction, Diebold–Mariano tests, HAC Wald tests, and the 24h-average/hourly-envelope 95% CI calculations. No external APIs, Ollama server, or real datasets are required:

```bash
pytest -v
```

---

## License

Code in this repository is released under the MIT License (see `LICENSE`). Underlying electricity and meteorological series remain subject to the open-data terms of Redeia (REData/ESIOS) and AEMET OpenData.