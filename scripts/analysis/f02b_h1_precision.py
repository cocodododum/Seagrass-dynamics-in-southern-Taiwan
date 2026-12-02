# H1 one-sided phase randomisation with 100,000 surrogates
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd
from f_lib import *

# --- Run
rows = []
for n in (4, 5):
    d = load(n); W = d.year.between(2001, 2021).values
    rng = np.random.default_rng(SEED + 1000 + n)
    y = d.AB_anom.values[W]
    for k in range(5):
        x = d.PMM.shift(k).values[W]; ok = ~np.isnan(y)
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        p2, p1 = 0, 0
        for _ in range(10):
            a, b = phase_p(x, y, None, r, rng, 10000)
            p2 += a / 10; p1 += b / 10
        rows.append(dict(sites=n, lead=k, r=r, p_c_100k=p2, p_c_onesided_100k=p1))

# --- Corrections and output
R = pd.DataFrame(rows)
for n, g in R.groupby('sites'):
    R.loc[g.index, 'q_BH_two'] = bh(g.p_c_100k); R.loc[g.index, 'holm_two'] = holm(g.p_c_100k)
    R.loc[g.index, 'q_BH_one_SENS'] = bh(g.p_c_onesided_100k); R.loc[g.index, 'holm_one_SENS'] = holm(g.p_c_onesided_100k)
R.to_csv(f'{F}/results/H1_phase_precision_100k.csv', index=False)
print(R.round(4).to_string())
