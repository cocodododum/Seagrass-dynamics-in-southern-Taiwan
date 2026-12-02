# Table 5 layout from the 30-path grid
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd
from f_lib import *

# --- Load grid
G = pd.read_csv(f'{F}/results/step5_table5_grid30.csv')
MEDS = {'Temp': 'TX_anom', 'Sal': 'Sal_anom'}
CR = {'ONI': ['ONI'], 'CP': ['CPENSO'], 'ONI+CP': ['ONI', 'CPENSO']}

# --- a, b and c coefficients
rows = []

# --- Table layout
for n in (4, 5):
    d = load(n); W = d.year.between(2001, 2021).values
    for _, r in G[G.sites == n].iterrows():
        D = pd.DataFrame({'Y': d.AB_anom, 'X': d.PMM.shift(r.i), 'M': d[MEDS[r.mediator]].shift(r.j), 'Y1': d.AB_anom.shift(1)})
        cols = ['Y', 'X', 'M'] + (['Y1'] if 'AR' in r.spec else [])
        if r.control in CR:
            for c in CR[r.control]:
                D[c] = d[c].shift(r.i); cols.append(c)
        DD = D[W][cols].dropna()
        assert len(DD) == r.n, (n, r.spec, r.i, r.j, len(DD), r.n)
        rows.append(dict(r, ab_cs=r.ab * DD.X.std() / DD.Y.std()))
L = pd.DataFrame(rows)
L.to_csv(f'{F}/results/step5_table5_grid30_with_abcs.csv', index=False)

for n in (4, 5):
    out = []
    for spec, ctrl in [('none', 'none'), ('AR+control', 'ONI'), ('AR+control', 'CP'), ('AR+control', 'ONI+CP')]:
        g = L[(L.sites == n) & (L.spec == spec) & (L.control == ctrl)]
        for med in ['Temp', 'Sal']:
            for i in range(1, 6):
                row = dict(specification='unconditioned (R1 specification)' if spec == 'none' else f'AR + {ctrl} control',
                           mediator=med, PMM=f'PMM-{i}')
                for j in range(1, 6):
                    s = g[(g.mediator == med) & (g.i == i) & (g.j == j)]
                    if len(s) == 0:
                        row[f'{med}-{j}'] = 'N/A'; continue
                    s = s.iloc[0]
                    row[f'{med}-{j}'] = (f'EST = {s.ab:.4f}; S.E. = {s.sobel_se:.4f}; p = {s.sobel_p:.3f}; ab_cs = {s.ab_cs:.3f}; '
                                         f'95% CI [{s.lo95:.4f}, {s.hi95:.4f}]; time-grid block-bootstrap 95% CI '
                                         f'[{s.mbb8_lo95:.4f}, {s.mbb8_hi95:.4f}]; n = {int(s.n)}')
                out.append(row)
    O = pd.DataFrame(out)
    O = O[['specification', 'mediator', 'PMM'] + [f'Temp-{j}' for j in range(1, 6)] + [f'Sal-{j}' for j in range(1, 6)]]
    O.to_csv(f'{F}/results/Table5_layout_{n}site.csv', index=False)
print(L[(L.spec == 'none') & (L.sites == 4)][['mediator', 'i', 'j', 'ab', 'ab_cs', 'sobel_p']].round(4).head(8).to_string())
