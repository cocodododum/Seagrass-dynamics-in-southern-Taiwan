# Fig. 5e: annual AB-PMM correlation with autocorrelation-aware p values
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import numpy as np, pandas as pd
from f_lib import *

# --- Run
rows = []
for n in (4, 5):
    A = pd.read_csv(RP.RESULTS / 'composites' / f'Fig5e_data_{n}site.csv', index_col=0)
    d = load(n); d = d[d.year.between(2001, 2021)]
    pmm_seas = d.groupby('year').PMM.mean()
    rng = np.random.default_rng(SEED + 70 + n)
    for lab, x in [('PMMANN0 (annual PMM index)', A.PMMANN0.values), ('annual mean of seasonal PMM (SENS)', pmm_seas.reindex(A.index).values)]:
        y = A.AB_annual.values.astype(float); x = np.asarray(x, float)
        ok = ~np.isnan(x) & ~np.isnan(y)
        r = float(np.corrcoef(x[ok], y[ok])[0, 1]); nn = int(ok.sum())
        res = three_way(r, x, y, 0, rng)
        rows.append(dict(sites=n, annual_PMM=lab, n=nn, r=r, p_naive=r_inf(r, nn)[0], r1_AB=ac(y, 1), r1_PMM=ac(x, 1), **res))

# --- Save
R = pd.DataFrame(rows)
R.to_csv(f'{F}/results/step7_fig5e_annual.csv', index=False)
pd.set_option('display.width', 250)
print(R.round(4).to_string())
