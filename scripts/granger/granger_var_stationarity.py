# VAR Granger tests and level stationarity (Table 7, Tables S15b, S22b)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import warnings

import numpy as np
import pandas as pd
from scipy.stats import f as f_distribution
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss

# --- Input and analysis settings
SOURCE = RP.FROZEN / "granger" / "source_4site_2001_2021.csv"
OUTPUT = RP.RESULTS / "granger"
SERIES = ("AB_anom_imp", "PMM", "ONI", "CPENSO")
MAX_LAG = 4


# --- VAR stability
def companion_radius(coefficients):
    order, size, _ = coefficients.shape
    companion = np.zeros((order * size, order * size))
    companion[:size, :] = np.concatenate(coefficients, axis=1)
    if order > 1:
        companion[size:, :-size] = np.eye(size * (order - 1))
    return float(max(abs(np.linalg.eigvals(companion))))


# --- Chronological VAR
def var_tables(source):
    rows, orders = [], []
    for controls in ("none", "ONI"):
        columns = ["AB_anom_imp", "PMM"] + (["ONI"] if controls == "ONI" else [])
        data = source[columns].rename(columns={"AB_anom_imp": "AB"}).reset_index(drop=True)
        model = VAR(data)
        selection = model.select_order(maxlags=MAX_LAG)
        bic_order = int(selection.selected_orders["bic"])
        for order in range(MAX_LAG + 1):
            orders.append(dict(controls=controls, candidate_lag=order, bic=selection.ics["bic"][order],
                               aic=selection.ics["aic"][order], bic_selected=order == bic_order))
        for order in range(1, MAX_LAG + 1):
            fitted = model.fit(order)
            radius = companion_radius(fitted.coefs)
            portmanteau = float(fitted.test_whiteness(nlags=8, adjusted=True).pvalue)
            for response, predictor in (("AB", "PMM"), ("PMM", "AB")):
                statistic = float(fitted.test_causality(response, predictor, kind="f").test_statistic)
                df2 = int(fitted.nobs - fitted.neqs * order - 1)
                rows.append(dict(controls=controls, direction=f"{predictor}_to_{response}", tested_lag=order,
                                 n=fitted.nobs, stat_value=statistic, df1=order, df2=df2,
                                 p_value=f_distribution.sf(statistic, order, df2),
                                 system_portmanteau8_p=portmanteau, companion_radius=radius,
                                 stable=radius < 1, bic_selected=order == bic_order))
    return pd.DataFrame(rows), pd.DataFrame(orders)


# --- Level stationarity
def stationarity_table(source):
    rows = []
    for order in ("source", "reversed"):
        ordered = source if order == "source" else source.iloc[::-1]
        for name in SERIES:
            values = ordered[name].dropna()
            adf = adfuller(values, maxlag=8, regression="c", autolag="AIC")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", InterpolationWarning)
                statistic, p_value, bandwidth, _ = kpss(values, regression="c", nlags="auto")
            rows.append(dict(order=order, series=name, input_n=len(values), adf_stat=adf[0],
                             adf_p=adf[1], adf_lag=adf[2], adf_effective_n=adf[3],
                             kpss_stat=statistic, kpss_p=p_value, kpss_bandwidth=bandwidth))
    return pd.DataFrame(rows)


# --- Outputs
def main():
    source = pd.read_csv(SOURCE)
    assert len(source) == 84 and source[list(SERIES[:3])].notna().all().all()
    sensitivity, lag_selection = var_tables(source)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "VAR_Table7_S22b.csv": sensitivity.loc[sensitivity.bic_selected],
        "VAR_lag_sensitivity.csv": sensitivity,
        "VAR_lag_selection.csv": lag_selection,
        "stationarity_S15b.csv": stationarity_table(source),
    }
    for filename, table in tables.items():
        table.to_csv(OUTPUT / filename, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
