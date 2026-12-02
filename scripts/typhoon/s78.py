# Typhoon-excluded lead-lag tests (Table S11)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd
from f_lib import *

# --- Load data
OUT = RP.RESULTS / 'typhoon'; OUT.mkdir(exist_ok=True)
fin = pd.read_csv(RP.DERIVED / 'final_4site.csv').sort_values('t').reset_index(drop=True)
a = pd.read_csv(RP.DERIVED / 'season_4site_1997_2024.csv').sort_values('t').reset_index(drop=True)
assert (fin.year.values == a.year.values).all() and (fin.season.values == a.season.values).all()
assert np.nanmax(np.abs(fin.AB_ty_anom.values - a.AB_ty_anom.values)) < 1e-9
d = fin.copy(); d['Sal_ty'] = a.Sal_ty; d['Sal_ty_anom'] = a.Sal_ty_anom
w = d[d.year.between(2001, 2021)]
print('Sal_ty_anom n', w.Sal_ty_anom.notna().sum(), 'season means', w.groupby('season').Sal_ty_anom.mean().round(12).to_dict())

# --- Tests
rng = np.random.default_rng(SEED + 7)
LAB = {'AB_ty_anom': 'AB', 'PMM': 'PMM', 'TX_anom': 'Temp', 'PP_anom': 'Rain', 'Sal_ty_anom': 'Sal'}
TESTS = [('S7', 'TX_anom', 'PMM', 'all'), ('S7', 'PP_anom', 'PMM', 'all'), ('S7', 'Sal_ty_anom', 'PMM', 'w2001')] + \
        [('S8', 'AB_ty_anom', x, 'w2001') for x in ['TX_anom', 'PP_anom', 'Sal_ty_anom']]
def mark(p): return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else '＋' if p < .10 else ''
rows = []
for tab, y, x, wn in TESTS:
    W = d.year.between(2001, 2021).values if wn == 'w2001' else d.year.between(1999, 2022).values
    for k in range(5):
        xg = d[x].shift(k).values[W]; yg = d[y].values[W]
        ok = ~np.isnan(xg) & ~np.isnan(yg)
        r = float(np.corrcoef(xg[ok], yg[ok])[0, 1]); nn = int(ok.sum())
        p_naive = r_inf(r, nn)[0]
        res = three_way(r, xg, yg, 0, rng)
        rows.append(dict(table=tab, response=LAB[y], predictor=LAB[x], lead=k, n=nn, r=r, p_naive=p_naive,
                         r1_y=ac(yg, 1), r1_x=ac(xg, 1), **res))

# --- Corrections within the 30 tests
R = pd.DataFrame(rows)
for v in 'abc':
    R[f'q30_{v}'] = bh(R[f'p_{v}'])
    R[f'holm30_{v}'] = holm(R[f'p_{v}'])

# --- BH q in the full 105-test inventory
L = pd.read_csv(RP.RESULTS / 'leadlag_all_4site.csv')
R['tb'] = R.table.map({'S7': 'Table3', 'S8': 'Table4'})
k = ['table', 'response', 'predictor', 'lead']
pv = L.set_index(k).p_a.copy()
for _, r in R.iterrows():
    pv.loc[(r.tb, r.response, r.predictor, r.lead)] = r.p_a
qv = pd.Series(multipletests(pv.values, method='fdr_bh')[1], index=pv.index)
R['q105_ty'] = [qv.loc[(r.tb, r.response, r.predictor, r.lead)] for _, r in R.iterrows()]
R['q105_main'] = R.merge(L, left_on=['tb', 'response', 'predictor', 'lead'], right_on=k, how='left')['q_full105_a'].values
R = R.drop(columns='tb')

# --- Save
R.to_csv(f'{OUT}/S7_S8_all.csv', index=False)
pd.set_option('display.width', 250)
print(R[['table', 'response', 'predictor', 'lead', 'n', 'r', 'neff_a', 'lo_a', 'hi_a', 'p_naive', 'p_a', 'q30_a', 'p_b', 'p_c']].round(3).to_string())
