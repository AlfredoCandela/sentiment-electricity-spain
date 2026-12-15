"""
Unit and integration tests for econometric scripts (07-08):
leak-free feature construction, annual block cross-fitting with embargo, Newey-West HAC
inference, BH-FDR adjustment, Diebold-Mariano tests, HAC Wald tests, and 24h-average /
hourly-envelope 95% HAC confidence intervals.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from xgboost import XGBRegressor

RAIZ_PROYECTO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROYECTO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROYECTO))


# ============================================================================
# UTILIDADES SERIALIZABLES (NIVEL MÓDULO PARA COMPATIBILIDAD CON JOBLIB)
# ============================================================================

class FakeDMLData:
    """Réplica mínima serializable de `dml_plr._dml_data` para tests del script 08."""
    def __init__(self, data: pd.DataFrame, y_col: str, d_cols: list[str]):
        self.data = data
        self.y_col = y_col
        self.d_cols = list(d_cols)


class FakeDMLPLR:
    """Réplica mínima serializable de `DoubleMLPLR` con `_dml_data` y `predictions`."""

    def __init__(self, data: pd.DataFrame, y_col: str, d_cols: list[str], ml_l: np.ndarray, ml_m: np.ndarray):
        self._dml_data = FakeDMLData(data=data, y_col=y_col, d_cols=d_cols)
        self.predictions = {
            'ml_l': np.asarray(ml_l, dtype=float),
            'ml_m': np.asarray(ml_m, dtype=float),
        }


def _generar_ar1(n: int, phi: float, escala: float, semilla: int) -> np.ndarray:
    rng = np.random.default_rng(semilla)
    ruido = rng.normal(0.0, escala, size=n)
    serie = np.empty(n, dtype=float)
    serie[0] = ruido[0]
    for t in range(1, n):
        serie[t] = phi * serie[t - 1] + ruido[t]
    return serie


# ============================================================================
# 1. TESTS DEL SCRIPT 07 (`07_entrenar_doubleml.py`)
# ============================================================================

def test_08_calendario_lags_demanda_y_media_anual_sin_fuga(cargador_script):
    mod08 = cargador_script('07_entrenar_doubleml.py')

    # 1. Día de la semana: 2021-01-04 es lunes (todos ceros); 2021-01-10 es domingo
    semana = pd.date_range('2021-01-04', '2021-01-10', freq='D')
    df_dow = mod08.calcular_dia_semana(semana)
    assert df_dow.columns.tolist() == ['martes', 'miercoles', 'jueves', 'viernes', 'sabado', 'domingo']
    assert (df_dow.loc['2021-01-04'] == 0).all()
    assert df_dow.loc['2021-01-05', 'martes'] == 1
    assert df_dow.loc['2021-01-10', 'domingo'] == 1
    assert (df_dow.iloc[1:].sum(axis=1) == 1).all()

    # 2. Meses: enero = todos ceros; diciembre = 1 solo en 'diciembre'
    meses = pd.DatetimeIndex([pd.Timestamp(2021, m, 15) for m in range(1, 13)])
    df_mes = mod08.generar_df_mes(meses)
    assert df_mes.shape == (12, 11)
    assert (df_mes.iloc[0] == 0).all()
    assert df_mes.iloc[11]['diciembre'] == 1
    assert (df_mes.iloc[1:].sum(axis=1) == 1).all()

    # 3. Lags de demanda y media anual [d - 371, d - 7]
    idx_ext = pd.date_range('2019-12-01', '2021-01-20', freq='D')
    # Valor diario lineal igual al ordinal del día -> verificación analítica trivial
    vals = np.arange(len(idx_ext), dtype=float)
    df_dem = pd.DataFrame({f'demanda_a_la_hora_{h}': vals + h for h in range(24)}, index=idx_ext)

    rango_obj = pd.date_range('2021-01-10', '2021-01-14', freq='D')
    df_lags = mod08.generar_demanda_con_lags(hora=5, rango_fechas=rango_obj, df_demandas=df_dem, lags=7)
    d0 = pd.Timestamp('2021-01-10')
    for lag in range(1, 8):
        esperado = df_dem.loc[d0 - pd.Timedelta(days=lag), 'demanda_a_la_hora_5']
        assert df_lags.loc[d0, f'lag_{lag}'] == pytest.approx(esperado)

    df_ma = mod08.obtener_medias_anual(df_dem, rango_obj)
    for fecha in rango_obj:
        ventana = df_dem.loc[fecha - pd.Timedelta(days=371): fecha - pd.Timedelta(days=7)]
        esperado_ma = float(ventana.mean().mean())
        assert df_ma.loc[fecha, 'media_anual'] == pytest.approx(esperado_ma, abs=1e-12)


def test_08_cdd_hdd_energia_y_preparar_sentimiento(tmp_path, monkeypatch, cargador_script):
    mod08 = cargador_script('07_entrenar_doubleml.py')

    # 1. Temperaturas medias y CDD/HDD con lags 0, 1, 2
    idx_temp = pd.date_range('2021-01-01', '2021-01-07', freq='D')
    # Medias por día: [10, 16, 22, 12, 20, 17, 8] con THC=15, THH=18
    # Frío (THC - T)+ = [5, 0, 0, 3, 0, 0, 7]
    # Calor (T - THH)+ = [0, 0, 4, 0, 2, 0, 0]
    medias = np.array([10.0, 16.0, 22.0, 12.0, 20.0, 17.0, 8.0])
    df_temps = pd.DataFrame({
        'maxima_en_Madrid': medias + 2.0,
        'minima_en_Madrid': medias - 2.0,
    }, index=idx_temp)

    df_tmed = mod08.calcular_temperaturas_medias(df_temps, ('Madrid',))
    assert np.allclose(df_tmed['Madrid'].values, medias)

    rango = pd.date_range('2021-01-03', '2021-01-07', freq='D')
    umbrales = {'estacion_Madrid': {'umbrales': {'THC': 15.0, 'THH': 18.0}}}
    monkeypatch.setattr(mod08, 'ESTACIONES', ('Madrid',))
    monkeypatch.setattr(mod08, 'FIN_ENTRENAR', rango[-1])

    df_cdd, df_hdd = mod08.calcular_cdd_hdd(umbrales, df_tmed, rango, lags=2)
    # Día 2021-01-03 (T=22): lag0 -> cdd=0, hdd=4; lag1 (2021-01-02, T=16 en banda) -> 0, 0; lag2 (2021-01-01, T=10) -> cdd=5, hdd=0
    d3 = pd.Timestamp('2021-01-03')
    assert df_cdd.loc[d3, 'cdd_Madrid_lag0'] == pytest.approx(0.0)
    assert df_hdd.loc[d3, 'hdd_Madrid_lag0'] == pytest.approx(4.0)
    assert df_cdd.loc[d3, 'cdd_Madrid_lag1'] == pytest.approx(0.0)
    assert df_hdd.loc[d3, 'hdd_Madrid_lag1'] == pytest.approx(0.0)
    assert df_cdd.loc[d3, 'cdd_Madrid_lag2'] == pytest.approx(5.0)
    assert df_hdd.loc[d3, 'hdd_Madrid_lag2'] == pytest.approx(0.0)
    assert (df_cdd.values >= 0.0).all()
    assert (df_hdd.values >= 0.0).all()

    # 2. Covariables de energía: spot_lag1_h usa d-1, spot_ma7_diario usa [d-7, d-1]
    idx_en = pd.date_range('2021-01-01', '2021-01-12', freq='D')
    df_eol = pd.DataFrame({'hora_3': np.arange(len(idx_en), dtype=float) * 100.0}, index=idx_en)
    df_sol = pd.DataFrame({'hora_3': np.arange(len(idx_en), dtype=float) * 10.0}, index=idx_en)
    df_spot = pd.DataFrame({'hora_3': np.arange(1, len(idx_en) + 1, dtype=float) * 5.0}, index=idx_en)
    spot_ma7 = df_spot.mean(axis=1).shift(1).rolling(window=7).mean()

    rango_en = pd.date_range('2021-01-09', '2021-01-12', freq='D')
    df_en = mod08.generar_covariables_energia(3, rango_en, df_eol, df_sol, df_spot, spot_ma7)
    d9 = pd.Timestamp('2021-01-09')
    assert df_en.loc[d9, 'eolica_h'] == pytest.approx(df_eol.loc[d9, 'hora_3'])
    assert df_en.loc[d9, 'spot_lag1_h'] == pytest.approx(df_spot.loc[d9 - pd.Timedelta(days=1), 'hora_3'])
    assert df_en.loc[d9, 'spot_ma7_diario'] == pytest.approx(
        df_spot.loc[d9 - pd.Timedelta(days=7): d9 - pd.Timedelta(days=1), 'hora_3'].mean()
    )

    # 3. preparar_sentimiento: descomposición asimétrica y entre semana / fin de semana
    idx_s = pd.date_range('2021-01-04', '2021-01-10', freq='D')  # lun..dom
    vals_s = np.array([0.4, -0.3, 0.0, 0.2, -0.5, 0.6, -0.1])
    ruta_s = tmp_path / 'sent.csv'
    pd.DataFrame({'Fecha': idx_s.strftime('%Y-%m-%d'), 'media_sentimiento_mensual': vals_s}).to_csv(
        ruta_s, index=False
    )
    monkeypatch.setattr(
        mod08,
        'leer_csv_con_fechas',
        lambda p: pd.read_csv(p, parse_dates=['Fecha'], index_col='Fecha'),
    )
    df_s = mod08.preparar_sentimiento(str(ruta_s), idx_s)
    col = 'media_sentimiento_mensual'
    assert (df_s[f'{col}_positivo'] >= 0.0).all()
    assert (df_s[f'{col}_negativo'] <= 0.0).all()
    assert np.allclose(df_s[f'{col}_positivo'] + df_s[f'{col}_negativo'], df_s[col])
    # Sábado y domingo (2021-01-09, 2021-01-10) -> entre_semana=0 y fin_semana=valor
    assert np.allclose(df_s.loc['2021-01-09':, f'{col}_entre_semana'].values, [0.0, 0.0])
    assert np.allclose(df_s.loc['2021-01-09':, f'{col}_fin_semana'].values, [0.6, -0.1])
    assert np.allclose(df_s.loc[:'2021-01-08', f'{col}_fin_semana'].values, np.zeros(5))


def test_08_desescalado_exacto_pipeline_lineal_con_columna_constante(cargador_script):
    mod08 = cargador_script('07_entrenar_doubleml.py')

    rng = np.random.default_rng(42)
    X = np.column_stack([
        rng.normal(25000.0, 3000.0, 300),
        rng.normal(10.0, 5.0, 300),
        np.zeros(300),  # Columna constante (scale_ == 0 -> guarda a 1.0 sin NaN/Inf)
        rng.integers(0, 2, 300).astype(float),
    ])
    y = 5000.0 + 0.85 * X[:, 0] + 120.0 * X[:, 1] - 450.0 * X[:, 3] + rng.normal(0.0, 10.0, 300)

    nombres = ['media_anual', 'cdd_Madrid_lag0', 'constante_cero', 'domingo']
    pipe = make_pipeline(StandardScaler(), LinearRegression()).fit(X, y)
    reg_bruta = LinearRegression().fit(X, y)

    filas = mod08._extraer_coefs_pipeline_lineal(pipe, nombres, hora=12, anio_eval=2023)
    df_c = pd.DataFrame(filas).set_index('Feature')

    assert (df_c['Hour'] == 12).all()
    assert (df_c['Anio_eval'] == 2023).all()
    assert np.allclose(
        df_c.loc[nombres, 'Coef_escala_original'].values,
        reg_bruta.coef_,
        atol=1e-10,
    )
    assert df_c.loc['constante_cero', 'Coef_escala_original'] == pytest.approx(0.0)


def test_08_entrenar_doubleml_cero_fuga_hacia_atras_y_recuperacion_theta(
    tmp_path, monkeypatch, cargador_script
):
    mod08 = cargador_script('07_entrenar_doubleml.py')

    monkeypatch.setattr(mod08, 'ANIOS_EVALUACION', range(2021, 2023))  # 2021 y 2022
    monkeypatch.setattr(mod08, 'ANIOS_VENTANA_TRAIN', 2)               # Train: 2019–2020 y 2020–2021

    idx = pd.date_range('2019-01-01', '2022-12-31', freq='D')
    rng = np.random.default_rng(77)
    n = len(idx)

    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(25000.0, 1500.0, n)
    v_ort = rng.normal(0.0, 0.35, n)
    d = 0.4 * x1 + v_ort
    theta_real = 400.0
    y = 2000.0 + 150.0 * x1 + 0.9 * x2 + theta_real * d + rng.normal(0.0, 15.0, n)

    df = pd.DataFrame({
        'x1': x1,
        'media_anual': x2,
        'media_sentimiento_mensual': d,
        'lag0_demanda_a_la_hora_10': y,
    }, index=idx)

    feature_names = ['x1', 'media_anual']
    cols_sent = ['media_sentimiento_mensual']

    ml_l = make_pipeline(StandardScaler(), LinearRegression())
    ml_m = make_pipeline(XGBRegressor(
        n_estimators=25, max_depth=3, learning_rate=0.1, random_state=42, n_jobs=1
    ))

    carpeta_a = tmp_path / 'run_base'
    carpeta_b = tmp_path / 'run_2022_perturbado'
    carpeta_a.mkdir()
    carpeta_b.mkdir()

    regs_a = mod08.entrenar_doubleml(
        hora=10, df=df, ml_l=ml_l, ml_m=ml_m,
        cols_sentimiento=cols_sent, nombre_modelo='xgb_lineal',
        feature_names=feature_names, carpeta_destino=str(carpeta_a),
        registrar_coefs_ml_l=True,
        esquema_validacion='rodante',
    )

    dml_a = joblib.load(carpeta_a / 'xgb_lineal_10.joblib')
    assert len(regs_a) == 2 * len(feature_names)  # 2 años de evaluación × 2 features
    assert float(dml_a.coef[0]) == pytest.approx(theta_real, abs=30.0)

    # Perturbación masiva SOLO en 2022: las predicciones fuera de muestra de 2021 no pueden cambiar
    df_pert = df.copy()
    mask_2022 = df_pert.index.year == 2022
    df_pert.loc[mask_2022, 'lag0_demanda_a_la_hora_10'] += 50000.0
    df_pert.loc[mask_2022, 'media_sentimiento_mensual'] -= 25.0

    mod08.entrenar_doubleml(
        hora=10, df=df_pert, ml_l=ml_l, ml_m=ml_m,
        cols_sentimiento=cols_sent, nombre_modelo='xgb_lineal',
        feature_names=feature_names, carpeta_destino=str(carpeta_b),
        registrar_coefs_ml_l=False,
        esquema_validacion='rodante',
    )

    dml_b = joblib.load(carpeta_b / 'xgb_lineal_10.joblib')
    mask_eval_2021 = dml_a._dml_data.data.index.year == 2021

    assert np.allclose(
        dml_a.predictions['ml_l'][mask_eval_2021, 0, 0],
        dml_b.predictions['ml_l'][mask_eval_2021, 0, 0],
        atol=1e-12,
    )
    assert np.allclose(
        dml_a.predictions['ml_m'][mask_eval_2021, 0, 0],
        dml_b.predictions['ml_m'][mask_eval_2021, 0, 0],
        atol=1e-12,
    )


# ============================================================================
# 2. TESTS DEL SCRIPT 09 (`08_analizar_resultados_dml.py`)
# ============================================================================

def test_09_dml_base_hac_fdr_y_diebold_mariano_con_dgp_conocido(
    tmp_path, monkeypatch, cargador_script
):
    mod09 = cargador_script('08_analizar_resultados_dml.py')
    monkeypatch.setattr(mod09, 'MOSTRAR_FIGS', False)

    idx = pd.date_range('2021-01-01', periods=730, freq='D')
    n = len(idx)
    col_sent = 'media_sentimiento_15d'

    # 24 modelos sintéticos: horas 0..11 tienen theta = +500 MWh/SP; horas 12..23 tienen theta = 0
    modelos = {}
    t = np.arange(n, dtype=float)
    for h in range(24):
        y_col = f'lag0_demanda_a_la_hora_{h}'
        y_hat = 25000.0 + 1800.0 * np.sin(2.0 * np.pi * t / 365.0 + h * 0.1)
        d_hat = 0.20 * np.cos(2.0 * np.pi * t / 180.0 + h * 0.1)
        res_d = _generar_ar1(n, phi=0.60, escala=0.20, semilla=1000 + h)
        eps = _generar_ar1(n, phi=0.30, escala=25.0, semilla=2000 + h)
        theta_true = 500.0 if h < 12 else 0.0
        res_y = theta_true * res_d + eps

        df_h = pd.DataFrame({y_col: y_hat + res_y, col_sent: d_hat + res_d}, index=idx)
        modelos[h] = FakeDMLPLR(
            data=df_h,
            y_col=y_col,
            d_cols=[col_sent],
            ml_l=y_hat.reshape(-1, 1, 1),
            ml_m=d_hat.reshape(-1, 1, 1),
        )

    tablas, resumen, _ = mod09.analizar_frecuencia_base(
        modelos_base=modelos,
        col_sentimiento=col_sent,
        frecuencia='15d',
        carpeta_salida=str(tmp_path),
    )

    df_dml = tablas['dml_hac_fdr_15d']
    df_dm = tablas['diebold_mariano_15d']

    # Recuperación exacta de señal vs nulo y control FDR
    assert resumen['horas_significativas_fdr'] == 12
    assert resumen['min_q_fdr'] == pytest.approx(float(df_dml['Q-val (FDR)'].min()))
    assert resumen['horas_dm_significativas_fdr'] == int((df_dm['Sig DM (5%)'] == '*').sum())
    assert resumen['min_q_dm_fdr'] == pytest.approx(float(df_dm['Q-val DM (FDR)'].min()))
    assert (df_dml.iloc[:12]['Sig (5%)'] == '*').all()
    assert (df_dml.iloc[12:]['Sig (5%)'] == '').all()
    assert df_dml.iloc[:12]['Theta'].mean() == pytest.approx(500.0, abs=15.0)
    assert df_dml.iloc[12:]['Theta'].abs().max() < 35.0

    # Columnas nuevas de IC 95% HAC en la tabla horaria y coherencia con Z_{0.975} * SE
    z_crit = float(norm.ppf(1.0 - mod09.ALFA_IC / 2.0))
    assert {'CI95_low (HAC)', 'CI95_high (HAC)'}.issubset(df_dml.columns)
    assert (df_dml['CI95_low (HAC)'] < df_dml['Theta']).all()
    assert (df_dml['Theta'] < df_dml['CI95_high (HAC)']).all()
    assert np.allclose(
        df_dml['CI95_high (HAC)'].values - df_dml['CI95_low (HAC)'].values,
        2.0 * z_crit * df_dml['SE (HAC)'].values,
        rtol=1e-6,
    )
    # Sin ruta_sentimiento, la estandarización de evaluación existe y la de Tabla 3 es None
    assert resumen['estandarizado_pct_carga']['ventana_eval'] is not None
    assert resumen['estandarizado_pct_carga']['serie_2019_2025_tabla3'] is None

    # En las horas con efecto real, incorporar sentimiento reduce el MAPE y pasa Diebold-Mariano
    assert (df_dm.iloc[:12]['MAPE (%) reduction'] > 0.0).all()
    assert (df_dm.iloc[:12]['Sig DM (5%)'] == '*').all()
    assert Path(resumen['graficas']['r2_demanda']['png']).exists()

    # Comprobación específica de HAC: con residuos fuertemente AR(1), SE(maxlags=30) > SE(maxlags=0)
    modelos_ar1 = {}
    for h in range(24):
        y_col = f'lag0_demanda_a_la_hora_{h}'
        y_hat = np.full(n, 25000.0)
        d_hat = np.linspace(-0.2, 0.2, n)
        res_d = _generar_ar1(n, phi=0.85, escala=0.15, semilla=101)
        eps = _generar_ar1(n, phi=0.85, escala=30.0, semilla=202)
        df_h = pd.DataFrame({y_col: y_hat + 500.0 * res_d + eps, col_sent: d_hat + res_d}, index=idx)
        modelos_ar1[h] = FakeDMLPLR(
            data=df_h, y_col=y_col, d_cols=[col_sent],
            ml_l=y_hat.reshape(-1, 1, 1), ml_m=d_hat.reshape(-1, 1, 1),
        )

    monkeypatch.setattr(mod09, 'MAXLAGS_HAC', {'15d': 0, 'mensual': 30})
    tab_lag0, _, _ = mod09.analizar_frecuencia_base(modelos_ar1, col_sent, '15d', str(tmp_path / 'lag0'))
    tab_lag30, _, _ = mod09.analizar_frecuencia_base(modelos_ar1, col_sent, 'mensual', str(tmp_path / 'lag30'))

    se_0 = float(tab_lag0['dml_hac_fdr_15d'].loc[0, 'SE (HAC)'])
    se_30 = float(tab_lag30['dml_hac_fdr_mensual'].loc[0, 'SE (HAC)'])
    assert se_30 > se_0 * 1.5


def test_09_ic95_hac_24havg_envolvente_y_estandarizacion_tabla4(
    tmp_path, monkeypatch, cargador_script
):
    """
    Valida las novedades del script 09 para la Tabla 4:
      - Identidad exacta theta_24hAvg == mean(theta_h) cuando D_tilde es común a las 24 horas.
      - Coincidencia exacta de SE, Z, P e IC 95% Newey-West HAC de 24hAvg frente a OLS directo.
      - Envolvente horaria (límites, horas extremas, contención de los 24 IC y del IC 24hAvg,
        anchura mediana/media).
      - Estandarización (% de carga media por +1 SD) sobre ventana de evaluación y sobre serie
        completa 2019–2025 (Tabla 3).
      - Guarda de seguridad ante índices de fechas desalineados entre horas y demanda <= 0.
    """
    mod09 = cargador_script('08_analizar_resultados_dml.py')
    monkeypatch.setattr(mod09, 'MOSTRAR_FIGS', False)

    idx_eval = pd.date_range('2021-01-01', periods=730, freq='D')
    n = len(idx_eval)
    t = np.arange(n, dtype=float)
    col_sent = 'media_sentimiento_mensual'
    maxlags = mod09.MAXLAGS_HAC['mensual']

    # Mismo sentimiento observado y predicho en las 24 horas (replica ml_m = ridge_estacionario)
    d_hat_comun = 0.05 * np.cos(2.0 * np.pi * t / 180.0)
    res_d_comun = _generar_ar1(n, phi=0.55, escala=0.12, semilla=9001)
    d_real_comun = d_hat_comun + res_d_comun

    modelos = {}
    res_y_horas = []
    demandas_reales = []
    for h in range(24):
        y_col = f'lag0_demanda_a_la_hora_{h}'
        y_hat = 25000.0 + 200.0 * h + 1000.0 * np.sin(2.0 * np.pi * t / 365.0)
        # Hora 00:00 más positiva y hora 13:00 más negativa/ruidosa para forzar extremos claros
        theta_true = 250.0 if h == 0 else (-300.0 if h == 13 else -50.0)
        escala_eps = 180.0 if h == 13 else 40.0
        eps = _generar_ar1(n, phi=0.35, escala=escala_eps, semilla=9100 + h)
        res_y = theta_true * res_d_comun + eps
        y_real = y_hat + res_y

        res_y_horas.append(res_y)
        demandas_reales.append(y_real)

        df_h = pd.DataFrame({y_col: y_real, col_sent: d_real_comun}, index=idx_eval)
        modelos[h] = FakeDMLPLR(
            data=df_h,
            y_col=y_col,
            d_cols=[col_sent],
            ml_l=y_hat.reshape(-1, 1, 1),
            ml_m=d_hat_comun.reshape(-1, 1, 1),
        )

    # Serie completa sintética 2019–2025 con SD deliberadamente distinta a la de 2021–2022
    idx_full = pd.date_range('2019-01-01', '2025-12-31', freq='D')
    rng_full = np.random.default_rng(9500)
    serie_full_vals = rng_full.normal(-0.08, 0.22, size=len(idx_full))
    ruta_sent_full = tmp_path / 'sentimiento_completo_2019_2025.csv'
    pd.DataFrame({'Fecha': idx_full.strftime('%Y-%m-%d'), col_sent: serie_full_vals}).to_csv(
        ruta_sent_full, index=False
    )
    monkeypatch.setattr(
        mod09,
        'leer_csv_con_fechas',
        lambda p: pd.read_csv(p, parse_dates=['Fecha'], index_col='Fecha'),
    )

    tablas, resumen, lineas = mod09.analizar_frecuencia_base(
        modelos_base=modelos,
        col_sentimiento=col_sent,
        frecuencia='mensual',
        carpeta_salida=str(tmp_path / 'out_ic'),
        ruta_sentimiento=str(ruta_sent_full),
    )

    df_dml = tablas['dml_hac_fdr_mensual']
    dml_24 = resumen['dml_24h_avg']
    env = resumen['envolvente_ic95_horario']
    est_eval = resumen['estandarizado_pct_carga']['ventana_eval']
    est_t3 = resumen['estandarizado_pct_carga']['serie_2019_2025_tabla3']

    # 1) Identidad algebraica 24hAvg == media de los 24 theta_h
    assert dml_24['N'] == n
    assert dml_24['d_comun_24h'] is True
    assert dml_24['coincide_media_horaria'] is True
    assert dml_24['Theta'] == pytest.approx(float(df_dml['Theta'].mean()), abs=1e-10)
    assert dml_24['mean_theta_24h'] == pytest.approx(dml_24['Theta'], abs=1e-10)

    # 2) Verificación independiente del ajuste OLS + Newey-West HAC de 24hAvg
    controles = mod09._construir_controles_nivel(idx_eval, mod09.AJUSTE_NIVEL_RESIDUOS)
    X_ref = np.column_stack([res_d_comun.reshape(-1, 1), controles])
    ry_24h_ref = np.mean(np.column_stack(res_y_horas), axis=1)
    mod_ref = sm.OLS(ry_24h_ref, X_ref).fit(cov_type='HAC', cov_kwds={'maxlags': maxlags})
    ci_ref = mod_ref.conf_int(alpha=mod09.ALFA_IC)

    assert dml_24['Theta'] == pytest.approx(float(mod_ref.params[0]), abs=1e-10)
    assert dml_24['SE (HAC)'] == pytest.approx(float(mod_ref.bse[0]), abs=1e-10)
    assert dml_24['CI95_low (HAC)'] == pytest.approx(float(ci_ref[0, 0]), abs=1e-10)
    assert dml_24['CI95_high (HAC)'] == pytest.approx(float(ci_ref[0, 1]), abs=1e-10)
    assert dml_24['Z-stat (HAC)'] == pytest.approx(float(mod_ref.tvalues[0]), abs=1e-10)
    assert dml_24['P-val (HAC)'] == pytest.approx(float(mod_ref.pvalues[0]), abs=1e-10)

    # 3) Envolvente horaria: extremos exactos, contención total y anchuras
    assert env['env_ci95_low'] == pytest.approx(float(df_dml['CI95_low (HAC)'].min()), abs=1e-10)
    assert env['env_ci95_high'] == pytest.approx(float(df_dml['CI95_high (HAC)'].max()), abs=1e-10)
    assert env['hora_env_low'] == '13:00'
    assert env['hora_env_high'] == '00:00'
    assert df_dml.loc[df_dml['Hour'] == env['hora_env_low'], 'CI95_low (HAC)'].iloc[0] == pytest.approx(
        env['env_ci95_low']
    )
    assert df_dml.loc[df_dml['Hour'] == env['hora_env_high'], 'CI95_high (HAC)'].iloc[0] == pytest.approx(
        env['env_ci95_high']
    )
    # Contención: la envolvente contiene todos los IC horarios y el IC agrupado 24hAvg
    assert (env['env_ci95_low'] <= df_dml['CI95_low (HAC)']).all()
    assert (df_dml['CI95_high (HAC)'] <= env['env_ci95_high']).all()
    assert env['env_ci95_low'] <= dml_24['CI95_low (HAC)'] <= dml_24['CI95_high (HAC)'] <= env['env_ci95_high']

    anchuras = df_dml['CI95_high (HAC)'] - df_dml['CI95_low (HAC)']
    assert env['anchura_mediana_ic95'] == pytest.approx(float(anchuras.median()), abs=1e-10)
    assert env['anchura_media_ic95'] == pytest.approx(float(anchuras.mean()), abs=1e-10)

    # 4) Estandarización (% de carga media por +1 SD): ventana eval y serie 2019–2025 (Tabla 3)
    demanda_media_esp = float(np.mean(np.column_stack(demandas_reales)))
    sd_eval_esp = float(np.std(d_real_comun, ddof=1))
    sd_t3_esp = float(np.std(serie_full_vals, ddof=1))

    assert est_eval['demanda_media_24h_mwh'] == pytest.approx(demanda_media_esp, rel=1e-10)
    assert est_eval['sd_sentimiento'] == pytest.approx(sd_eval_esp, rel=1e-10)
    assert est_eval['theta_24h_pct_por_1sd'] == pytest.approx(
        (dml_24['Theta'] * sd_eval_esp / demanda_media_esp) * 100.0, abs=1e-10
    )
    assert est_eval['ci95_24h_low_pct_por_1sd'] == pytest.approx(
        (dml_24['CI95_low (HAC)'] * sd_eval_esp / demanda_media_esp) * 100.0, abs=1e-10
    )
    assert est_eval['ci95_24h_high_pct_por_1sd'] == pytest.approx(
        (dml_24['CI95_high (HAC)'] * sd_eval_esp / demanda_media_esp) * 100.0, abs=1e-10
    )
    assert est_eval['env_ci95_low_pct_por_1sd'] == pytest.approx(
        (env['env_ci95_low'] * sd_eval_esp / demanda_media_esp) * 100.0, abs=1e-10
    )
    assert est_eval['env_ci95_high_pct_por_1sd'] == pytest.approx(
        (env['env_ci95_high'] * sd_eval_esp / demanda_media_esp) * 100.0, abs=1e-10
    )

    assert est_t3 is not None
    assert est_t3['sd_sentimiento'] == pytest.approx(sd_t3_esp, rel=1e-10)
    assert est_t3['sd_sentimiento'] != pytest.approx(est_eval['sd_sentimiento'], rel=1e-2)
    assert est_t3['ci95_24h_low_pct_por_1sd'] == pytest.approx(
        (dml_24['CI95_low (HAC)'] * sd_t3_esp / demanda_media_esp) * 100.0, abs=1e-10
    )
    assert est_t3['env_ci95_high_pct_por_1sd'] == pytest.approx(
        (env['env_ci95_high'] * sd_t3_esp / demanda_media_esp) * 100.0, abs=1e-10
    )

    # El bloque de texto incluye las líneas de acotación y ambos escalados
    texto_rep = '\n'.join(lineas)
    assert 'DML agrupado 24hAvg' in texto_rep
    assert 'Envolvente 24h' in texto_rep
    assert 'Estandarizado eval' in texto_rep
    assert 'Estandarizado 19-25' in texto_rep

    # 5) Guardas de borde: demanda media <= 0 devuelve NaN y fechas desalineadas lanzan ValueError
    assert np.isnan(mod09._estandarizar_efecto_pct_carga(-100.0, 0.12, 0.0))

    modelos_desalineados = dict(modelos)
    df_h23_corto = modelos[23]._dml_data.data.iloc[:-1].copy()
    modelos_desalineados[23] = FakeDMLPLR(
        data=df_h23_corto,
        y_col='lag0_demanda_a_la_hora_23',
        d_cols=[col_sent],
        ml_l=modelos[23].predictions['ml_l'][:-1],
        ml_m=modelos[23].predictions['ml_m'][:-1],
    )
    with pytest.raises(ValueError, match='mismo índice de fechas'):
        mod09.analizar_frecuencia_base(
            modelos_base=modelos_desalineados,
            col_sentimiento=col_sent,
            frecuencia='mensual',
            carpeta_salida=str(tmp_path / 'out_err'),
        )


def test_09_wald_tipos_dia_asimetrico_y_ejecutar_variante(
    tmp_path, monkeypatch, cargador_script
):
    mod09 = cargador_script('08_analizar_resultados_dml.py')
    monkeypatch.setattr(mod09, 'MOSTRAR_FIGS', False)

    idx = pd.date_range('2021-01-01', periods=730, freq='D')
    n = len(idx)
    es_wd = (idx.dayofweek < 5).astype(float)
    es_we = (idx.dayofweek >= 5).astype(float)

    carpeta_modelos = tmp_path / 'double_ml' / 'modelos'
    carpeta_var = carpeta_modelos / 'principal'
    carpeta_var.mkdir(parents=True)
    carpeta_res = tmp_path / 'resultados'

    col_m = 'media_sentimiento_mensual'
    cols_asim = [f'{col_m}_positivo', f'{col_m}_negativo']

    # Archivo sintético de sentimiento 2019–2025 para aislar completamente de datos reales
    idx_sent_full = pd.date_range('2019-01-01', '2025-12-31', freq='D')
    ruta_sent_sint = tmp_path / 'media_sentimientos_principal_sint.csv'
    pd.DataFrame({
        'Fecha': idx_sent_full.strftime('%Y-%m-%d'),
        col_m: np.random.default_rng(5555).normal(-0.05, 0.15, size=len(idx_sent_full)),
    }).to_csv(ruta_sent_sint, index=False)

    for h in range(24):
        y_col = f'lag0_demanda_a_la_hora_{h}'
        y_hat = 26000.0 + 1000.0 * np.sin(2.0 * np.pi * np.arange(n) / 365.0)

        # Modelo base: horas 0..11 tienen theta_wd=600, theta_we=0 (Wald rechaza); 12..23 tienen 300 vs 300
        d_hat = 0.1 * np.cos(2.0 * np.pi * np.arange(n) / 180.0)
        res_d = _generar_ar1(n, phi=0.50, escala=0.20, semilla=3000 + h)
        eps_d = np.random.default_rng(4000 + h).normal(0.0, 20.0, n)
        twd = 600.0 if h < 12 else 300.0
        twe = 0.0 if h < 12 else 300.0
        res_y_dias = twd * (res_d * es_wd) + twe * (res_d * es_we) + eps_d

        df_base = pd.DataFrame({y_col: y_hat + res_y_dias, col_m: d_hat + res_d}, index=idx)
        mod_base = FakeDMLPLR(
            data=df_base, y_col=y_col, d_cols=[col_m],
            ml_l=y_hat.reshape(-1, 1, 1), ml_m=d_hat.reshape(-1, 1, 1),
        )
        joblib.dump(mod_base, carpeta_var / f'xgb_lineal_{h}.joblib')

        # Modelo asimétrico: horas 0..11 tienen theta_pos=100, theta_neg=700; 12..23 tienen 350 vs 350
        s_base = _generar_ar1(n, phi=0.40, escala=0.25, semilla=7500 + h)
        d_pos = np.clip(s_base, 0.0, None)
        d_neg = np.clip(s_base, None, 0.0)
        d_pos_hat = np.full(n, float(d_pos.mean()))
        d_neg_hat = np.full(n, float(d_neg.mean()))
        r_pos = d_pos - d_pos_hat
        r_neg = d_neg - d_neg_hat
        eps_a = np.random.default_rng(7000 + h).normal(0.0, 15.0, n)
        tpos = 100.0 if h < 12 else 350.0
        tneg = 700.0 if h < 12 else 350.0
        res_y_asim = tpos * r_pos + tneg * r_neg + eps_a

        df_asim = pd.DataFrame({
            y_col: y_hat + res_y_asim,
            cols_asim[0]: d_pos,
            cols_asim[1]: d_neg,
        }, index=idx)
        ml_l_2 = np.repeat(y_hat.reshape(-1, 1, 1), 2, axis=2)
        ml_m_2 = np.stack([d_pos_hat, d_neg_hat], axis=1).reshape(-1, 1, 2)
        mod_asim = FakeDMLPLR(data=df_asim, y_col=y_col, d_cols=cols_asim, ml_l=ml_l_2, ml_m=ml_m_2)
        joblib.dump(mod_asim, carpeta_var / f'xgb_lineal_asimetrico_{h}.joblib')

    monkeypatch.setattr(mod09, 'CARPETA_MODELOS_DML', str(carpeta_modelos))
    monkeypatch.setattr(mod09, 'CARPETA_RESULTADOS', str(carpeta_res))
    monkeypatch.setattr(mod09, 'MAPA_ARCHIVOS_SENTIMIENTO', {'principal': str(ruta_sent_sint)})
    monkeypatch.setattr(
        mod09,
        'leer_csv_con_fechas',
        lambda p: pd.read_csv(p, parse_dates=['Fecha'], index_col='Fecha'),
    )
    monkeypatch.setattr(mod09, 'FRECUENCIAS_ANALIZAR', ['mensual'])
    monkeypatch.setattr(mod09, 'ANALIZAR_VENTANAS', True)
    monkeypatch.setattr(mod09, 'ANALIZAR_ASIMETRICO', True)
    monkeypatch.setattr(mod09, 'ANALIZAR_DIRECCION_CAUSAL', False)

    mod09.ejecutar_variante('principal')

    out = carpeta_res / 'econometria_principal'
    ruta_reporte = out / 'analisis_dml_reporte.txt'
    assert ruta_reporte.exists()
    texto_reporte = ruta_reporte.read_text(encoding='utf-8')
    assert 'RESUMEN CONSOLIDADO PARA TABLA 4' in texto_reporte
    assert 'Acotación de magnitud' in texto_reporte

    resumen = json.loads((out / 'analisis_dml_resumen.json').read_text(encoding='utf-8'))
    assert resumen['configuracion']['alfa_ic'] == pytest.approx(mod09.ALFA_IC)

    # Validación de la tabla consolidada de Tabla 4 (CSV + JSON)
    ruta_t4 = out / 'tablas_csv' / 'dml_resumen_tabla4.csv'
    assert ruta_t4.exists()
    df_t4 = pd.read_csv(ruta_t4)
    assert len(df_t4) == 1
    assert df_t4.loc[0, 'Frecuencia'] == 'mensual'
    cols_requeridas_t4 = {
        'Mean_Theta_24h_MWh_SP',
        'Theta_24hAvg_MWh_SP',
        'SE_24hAvg_HAC',
        'CI95_24hAvg_low_MWh_SP',
        'CI95_24hAvg_high_MWh_SP',
        'Env_CI95_low_MWh_SP',
        'Hora_Env_low',
        'Env_CI95_high_MWh_SP',
        'Hora_Env_high',
        'CI95_24hAvg_low_pct_1SD_eval',
        'CI95_24hAvg_high_pct_1SD_eval',
        'CI95_24hAvg_low_pct_1SD_19_25',
        'CI95_24hAvg_high_pct_1SD_19_25',
    }
    assert cols_requeridas_t4.issubset(df_t4.columns)
    assert df_t4.loc[0, 'CI95_24hAvg_low_MWh_SP'] < df_t4.loc[0, 'CI95_24hAvg_high_MWh_SP']
    assert df_t4.loc[0, 'Env_CI95_low_MWh_SP'] < df_t4.loc[0, 'Env_CI95_high_MWh_SP']
    assert pd.notna(df_t4.loc[0, 'SD_sent_2019_2025'])
    assert len(resumen['resumen_tabla4']) == 1
    assert resumen['resumen_tabla4'][0]['Theta_24hAvg_MWh_SP'] == pytest.approx(
        float(df_t4.loc[0, 'Theta_24hAvg_MWh_SP'])
    )

    # Validación de tipos de día (laborable vs fin de semana)
    df_wald_d = pd.read_csv(out / 'tablas_csv' / 'wald_tipos_dia_mensual.csv')

    # 1) Verificación exacta e independiente del ajuste FDR (Benjamini-Hochberg) y consistencia JSON/CSV
    sig_bh_esp, q_bh_esp, _, _ = multipletests(df_wald_d['P-val Wald'].values, alpha=0.05, method='fdr_bh')
    assert np.allclose(df_wald_d['Q-val Wald (FDR)'].values, q_bh_esp, atol=1e-12)
    assert np.array_equal((df_wald_d['Sig (5%)'] == '*').values, sig_bh_esp)
    assert resumen['frecuencias']['mensual']['tipos_dia']['horas_diferencia_significativa_fdr'] == int(sig_bh_esp.sum())

    # 2) Horas heterogéneas (00:00–11:00, theta_wd=600 vs theta_we=0): 100% de potencia y recuperación exacta
    assert (df_wald_d.iloc[:12]['Sig (5%)'] == '*').all()
    assert df_wald_d.iloc[:12]['Q-val Wald (FDR)'].max() < 1e-3
    assert df_wald_d.iloc[:12]['Theta_wd'].mean() == pytest.approx(600.0, abs=25.0)
    assert df_wald_d.iloc[:12]['Theta_we'].mean() == pytest.approx(0.0, abs=25.0)

    # 3) Horas nulas (12:00–23:00, theta_wd=theta_we=300): diferencia centrada en 0 y baja tasa de falsos positivos bajo BH
    assert df_wald_d.iloc[12:]['Diff (wd-we)'].mean() == pytest.approx(0.0, abs=10.0)
    assert df_wald_d.iloc[12:]['P-val Wald'].median() > 0.20
    assert int((df_wald_d.iloc[12:]['Sig (5%)'] == '*').sum()) <= 2

    assert np.allclose(
        df_wald_d['Diff (wd-we)'].values,
        df_wald_d['Theta_wd'].values - df_wald_d['Theta_we'].values,
    )

    # Validación del modelo asimétrico (positivo vs negativo)
    df_as = pd.read_csv(out / 'tablas_csv' / 'asimetrico_wald_mensual.csv')
    assert resumen['asimetrico_mensual']['horas_asimetria_significativa_fdr'] == 12
    assert (df_as.iloc[:12]['Asim (5%)'] == '*').all()
    assert df_as.iloc[12:]['Asim (5%)'].isna().all()
    assert df_as.iloc[:12]['Theta_pos'].mean() == pytest.approx(100.0, abs=25.0)
    assert df_as.iloc[:12]['Theta_neg'].mean() == pytest.approx(700.0, abs=25.0)


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-v']))