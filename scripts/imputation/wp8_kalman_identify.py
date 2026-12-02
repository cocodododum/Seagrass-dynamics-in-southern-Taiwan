# Identify the Kalman specification behind the imputed AB series
import sys, warnings, itertools
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import statsmodels.api as sm
from wp8_common import *

# --- Load data
warnings.filterwarnings('ignore')

d = load_full(); w = d[window(d)].reset_index(drop=True)
miss = w.AB_anom.isna().values
labs = w.lab[miss].tolist()
imp_sheet = pd.read_excel(TNOW, sheet_name='插補')
assert (imp_sheet.year.values == w.year.values).all()
tgt_anom = imp_sheet['地上乾距平'].values[miss]
tgt_raw = imp_sheet['地上乾'].values[miss]
paper = w.AB_anom_imp.values[miss]
clim = w.groupby('season').AB.mean()
clim_v = w.season.map(clim).values


# --- Candidate models
def sm_signal(res):
    st = res.smoothed_state; Z = res.model.ssm['design']
    Z = Z[0, :, 0] if Z.ndim == 3 else Z[0]
    return Z @ st + (res.model.ssm['obs_intercept'].ravel()[0] if res.model.ssm['obs_intercept'].size else 0)


def candidates(y):
    out = {}
    for k in ['level', 'trend', 'BSM']:
        f = fit_structts(y, k)
        out[f'R-StructTS clone: {k}'] = (smooth_signal(y, f)[0], f)
    for nm, kw in [('UC local level', dict(level='llevel')),
                   ('UC local linear trend', dict(level='lltrend')),
                   ('UC local level + seasonal(4)', dict(level='llevel', seasonal=4)),
                   ('UC BSM (lltrend + seasonal(4))', dict(level='lltrend', seasonal=4))]:
        r = sm.tsa.UnobservedComponents(y, **kw).fit(disp=False, maxiter=2000)
        out['statsmodels ' + nm] = (sm_signal(r), r)
    for seas in [False, True]:
        best = None
        for p_, dd, q in itertools.product(range(4), range(2), range(4)):
            for P, D, Q in ([(0, 0, 0)] if not seas else [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 0)]):
                try:
                    tr = 'c' if dd + D == 0 else 'n'
                    r = sm.tsa.SARIMAX(y, order=(p_, dd, q), seasonal_order=(P, D, Q, 4 if seas else 0),
                                       trend=tr).fit(disp=False)
                    k = len(r.params); n = np.sum(~np.isnan(y))
                    aicc = r.aic + 2 * k * (k + 1) / max(1, n - k - 1)
                    if best is None or aicc < best[0]:
                        best = (aicc, (p_, dd, q, P, D, Q), r)
                except Exception:
                    pass
        r = best[2]
        sig = r.smoother_results.smoothed_forecasts[0]
        out[f'SARIMAX auto ({"seasonal" if seas else "non-seasonal"}) {best[1]}'] = (sig, r)
    return out


# --- Fit candidates to the AB anomaly
rows = []
fits = {}
y_anom = w.AB_anom.values.astype(float)
for nm, (sig, f) in candidates(y_anom).items():
    fits[nm] = f
    rows.append(dict(input='AB_anom (2001-2021, n=84)', model=nm,
                     maxabs_vs_sheet_kalman=np.max(np.abs(sig[miss] - tgt_anom)),
                     maxabs_vs_sheet_kalman_2004_05=np.max(np.abs(sig[miss][:8] - tgt_anom[:8])),
                     maxabs_vs_paper_AB_anom_imp=np.max(np.abs(sig[miss] - paper)),
                     **{f'imp_{l}': sig[miss][i] for i, l in enumerate(labs)}))
yfull = d.AB_anom.values.astype(float)
f = fit_structts(yfull, 'trend'); sig = smooth_signal(yfull, f)[0][window(d).values]
rows.append(dict(input='AB_anom (1997-2024 frame, n=112)', model='R-StructTS clone: trend',
                 maxabs_vs_sheet_kalman=np.max(np.abs(sig[miss] - tgt_anom)),
                 maxabs_vs_sheet_kalman_2004_05=np.max(np.abs(sig[miss][:8] - tgt_anom[:8])),
                 maxabs_vs_paper_AB_anom_imp=np.max(np.abs(sig[miss] - paper)),
                 **{f'imp_{l}': sig[miss][i] for i, l in enumerate(labs)}))

# --- Fit candidates to raw AB
y_raw = w.AB.values.astype(float)
for nm, (sig, f) in candidates(y_raw).items():
    an = sig - clim_v
    rows.append(dict(input='AB raw -> anomaly', model=nm,
                     maxabs_vs_sheet_kalman=np.max(np.abs(an[miss] - tgt_anom)),
                     maxabs_vs_sheet_kalman_2004_05=np.max(np.abs(an[miss][:8] - tgt_anom[:8])),
                     maxabs_vs_paper_AB_anom_imp=np.max(np.abs(an[miss] - paper)),
                     maxabs_raw_vs_sheet_raw=np.max(np.abs(sig[miss] - tgt_raw)),
                     **{f'imp_{l}': an[miss][i] for i, l in enumerate(labs)}))
rows.append(dict(input='TARGET', model='sheet 插補 地上乾距平 (Kalman output)',
                 **{f'imp_{l}': tgt_anom[i] for i, l in enumerate(labs)}))
rows.append(dict(input='TARGET', model='paper AB_anom_imp (插補大表 biomass距平)',
                 **{f'imp_{l}': paper[i] for i, l in enumerate(labs)}))

# --- Save
res = pd.DataFrame(rows)
res.to_csv(f'{RES}/wp8_kalman_identification.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 60)
print(res[['input', 'model', 'maxabs_vs_sheet_kalman', 'maxabs_vs_sheet_kalman_2004_05',
           'maxabs_vs_paper_AB_anom_imp', 'maxabs_raw_vs_sheet_raw']].round(5).to_string())
for k in ['R-StructTS clone: level', 'R-StructTS clone: trend', 'R-StructTS clone: BSM']:
    print(k, 'variances (level, [slope], [seas], eps):', np.round(fits[k]['coef'], 6), 'nll', round(fits[k]['nll'], 5))
