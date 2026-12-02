# Single-equation Granger analyses (Table 7, Tables S21, S22a)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f as f_distribution
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, acorr_ljungbox
from statsmodels.stats.multitest import multipletests

# --- Input and model specifications
SOURCE = RP.FROZEN / "granger" / "source_4site_2001_2021.csv"
OUTPUT = RP.RESULTS / "granger"
DIRECTIONS = {"PMM_to_AB": ("AB_anom_imp", "PMM"), "AB_to_PMM": ("PMM", "AB_anom_imp")}
MODELS = {
    1: (1, 0), 2: (1, 1), 3: (2, 1), 4: (1, 2), 5: (3, 1),
    6: (2, 2), 7: (1, 3), 8: (3, 2), 9: (2, 3), 10: (3, 3),
}
COMPARISONS = [
    (1, 2), (2, 3), (2, 4), (3, 5), (3, 6), (4, 6), (4, 7),
    (5, 8), (6, 8), (6, 9), (7, 9), (8, 10), (9, 10),
]


# --- Past-season predictor alignment
def lagged_data(source, response, predictor):
    data = pd.DataFrame({"y": source[response]})
    for lag in range(1, 5):
        data[f"y{lag}"] = source[response].shift(lag)
        data[f"x{lag}"] = source[predictor].shift(lag)
        data[f"z{lag}"] = source.ONI.shift(lag)
    return data


# --- Nested fits and diagnostics
def fit(data, own_lags, cross_lags, controls):
    own_terms = [f"y{i}" for i in range(1, own_lags + 1)]
    control_terms = [f"z{i}" for i in range(1, own_lags + 1)] if controls == "ONI" else []
    cross_terms = [f"x{i}" for i in range(1, cross_lags + 1)]
    restricted_terms = own_terms + control_terms
    restricted = sm.OLS(data.y, sm.add_constant(data[restricted_terms])).fit()
    full = sm.OLS(data.y, sm.add_constant(data[restricted_terms + cross_terms])).fit()
    statistic, p_value, df1 = (np.nan, np.nan, 0)
    if cross_terms:
        statistic, p_value, df1 = full.compare_f_test(restricted)
        rss_f = ((restricted.ssr - full.ssr) / len(cross_terms)) / (full.ssr / full.df_resid)
        assert np.isclose(statistic, rss_f, atol=1e-10)
        assert np.isclose(p_value, f_distribution.sf(rss_f, df1, full.df_resid), atol=1e-12)
    companion = np.zeros((own_lags, own_lags))
    companion[0, :] = full.params[own_terms]
    if own_lags > 1:
        companion[1:, :-1] = np.eye(own_lags - 1)
    return dict(
        own_lags=own_lags, cross_lags=cross_lags, n=int(full.nobs), bic=full.bic,
        f=statistic, p_value=p_value, df1=int(df1), df2=int(full.df_resid),
        lb8_p=acorr_ljungbox(full.resid, lags=[8], return_df=True).lb_pvalue.iloc[0],
        bg8_lm_p=acorr_breusch_godfrey(full, nlags=8)[1],
        own_companion_radius=float(max(abs(np.linalg.eigvals(companion)))),
    )


# --- Stepwise candidate graph
def stepwise(data, direction):
    fits = {}
    for model, (p, q) in MODELS.items():
        terms = [f"y{k}" for k in range(1, p + 1)] + [f"x{k}" for k in range(1, q + 1)]
        fits[model] = sm.OLS(data.y, sm.add_constant(data[terms])).fit()
    rows = []
    for base, extended in COMPARISONS:
        null, full = fits[base], fits[extended]
        statistic, p_value, df1 = full.compare_f_test(null)
        added_term, = set(full.params.index) - set(null.params.index)
        rows.append(dict(direction=direction, base_model=f"mod{base}",
                         extended_model=f"mod{extended}", added_term=added_term,
                         n=len(data), f=statistic, p_value=p_value,
                         df1=int(df1), df2=int(full.df_resid)))
    table = pd.DataFrame(rows)
    table["holm_p13"] = multipletests(table.p_value, method="holm")[1]
    return table


# --- Model selection and outputs
def main():
    source = pd.read_csv(SOURCE)
    assert len(source) == 84
    steps, candidates, terminal, comparisons = [], [], [], []
    for direction, (response, predictor) in DIRECTIONS.items():
        data = lagged_data(source, response, predictor)
        original_window = data.iloc[3:].dropna(subset=["y", "y1", "y2", "y3", "x1", "x2", "x3", "z1", "z2", "z3"])
        common_window = data.iloc[4:].dropna()
        assert len(original_window) == 81 and len(common_window) == 80
        steps.append(stepwise(original_window, direction))
        for controls in ("none", "ONI"):
            terminal.append(dict(direction=direction, controls=controls, sample="original_window",
                                 **fit(original_window, 3, 1, controls)))
            grid = pd.DataFrame([
                dict(direction=direction, controls=controls, **fit(common_window, p, q, controls))
                for p in range(1, 5) for q in range(5)
            ])
            best_index = grid.bic.idxmin()
            grid["bic_best"] = grid.index == best_index
            grid["holm_p16"] = np.nan
            included = grid.cross_lags > 0
            grid.loc[included, "holm_p16"] = multipletests(grid.loc[included, "p_value"], method="holm")[1]
            candidates.append(grid)
            original = grid.loc[(grid.own_lags == 3) & (grid.cross_lags == 1)].iloc[0]
            best = grid.loc[best_index]
            for name, row in (("Original", original), ("BIC selected", best)):
                comparisons.append(dict(model=name, **row.to_dict(), delta_bic=row.bic - best.bic))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = {
        "stepwise_S21.csv": pd.concat(steps),
        "BIC_candidate_grid.csv": pd.concat(candidates),
        "terminal_model_Table7.csv": pd.DataFrame(terminal),
        "common_sample_Table7_S22a.csv": pd.DataFrame(comparisons),
    }
    for filename, table in tables.items():
        table.to_csv(OUTPUT / filename, index=False, float_format="%.12g")


if __name__ == "__main__":
    main()
