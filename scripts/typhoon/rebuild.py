# Sensitivity of the typhoon-excluded series to the exclusion rule (Table S11b)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd
from f_lib import *
import f06_phase as f06

# --- Load station data
OUT = RP.RESULTS / 'typhoon'; OUT.mkdir(exist_ok=True)
X = pd.read_excel(RP.RAW / 'KT_seagrass_lin.xlsx', sheet_name=['T_NO_W', 'NO_W_typhoon'])
SITES = ['DH', 'DL', 'NH', 'NL']
a = X['T_NO_W'].rename(columns={'測站': 'st'}); b = X['NO_W_typhoon'].rename(columns={'測站': 'st'})
for d in (a, b): d['date'] = pd.to_datetime(d['Time']).dt.normalize()
a = a[a.st.isin(SITES)].copy(); b = b[b.st.isin(SITES)].copy()
lab = b.groupby('date').agg(year=('year', 'first'), season=('season', 'first'))
a = a.merge(lab.rename(columns={'year': 'yb', 'season': 'sb'}), left_on='date', right_index=True, how='left')
a['yr'] = np.where(a.yb.notna(), a.yb, a.year); a['se'] = np.where(a.sb.notna(), a.sb, a.season)
a.loc[a.se == 'f', 'se'] = 'Autumn'
fin = pd.read_csv(RP.DERIVED / 'final_4site.csv').sort_values('t').reset_index(drop=True)
win = fin.year.between(2001, 2021).values

# --- Rebuild typhoon-excluded series
def series(keep_dates):
    r = a[a.date.isin(keep_dates)]
    out = {}
    for nm, col in (('AB', '地上乾(g100cm-2)'), ('Sal', 'Salinity')):
        s = r.dropna(subset=[col]).groupby(['yr', 'se'])[col].mean()
        key = pd.MultiIndex.from_arrays([fin.year.values, fin.season.values])
        v = s.reindex(key).values.astype(float)
        clim = pd.Series(np.where(win, v, np.nan)).groupby(fin.season.values).transform('mean').values
        out[nm] = np.where(win, v - clim, np.nan)
    return out

# --- Exclusion rules
dates = np.array(sorted(a.date.unique()))
auth = set(b.date.unique())
def rule_keep(tau):
    keep = set(); last = None; first_trip = None
    for dt in dates:
        if dt < pd.Timestamp('2006-01-01'):
            if dt in auth or True: keep.add(dt)
            continue
        if last is not None and (dt - last).days <= 3:
            if tripkept: keep.add(dt)
            last = dt; continue
        gap = None if last is None else (dt - last_trip).days
        tripkept = (last is None) or gap > tau
        if tripkept: keep.add(dt)
        last = dt; last_trip = dt
    return keep
def versions():
    V = {'authors': auth}
    for tau in (30, 40, 60):
        k = rule_keep(tau); k = {d for d in k if d >= pd.Timestamp('2006-01-01') or d in auth}; V[f'rule{tau}'] = k
    return V

# --- Validate and compare versions
V = versions()
ref = pd.read_csv(RP.DERIVED / 'season_4site_1997_2024.csv').sort_values('t').reset_index(drop=True)
sa = series(V['authors'])
print('validate AB_ty_anom max|diff|', np.nanmax(np.abs(sa['AB'] - fin.AB_ty_anom.values)), ' Sal_ty_anom', np.nanmax(np.abs(sa['Sal'] - ref.Sal_ty_anom.values)),
      ' NaN pattern equal', (np.isnan(sa['AB']) == np.isnan(fin.AB_ty_anom.values)).all(), (np.isnan(sa['Sal']) == np.isnan(ref.Sal_ty_anom.values)).all())
tab = []
for nm, k in V.items():
    s = series(k); tab.append((nm, len(k & set(dates[dates >= pd.Timestamp('2006-01-01')])), int(np.isfinite(s['AB']).sum()), int(np.isfinite(s['Sal']).sum()),
                               np.corrcoef(s['AB'][np.isfinite(s['AB']) & np.isfinite(sa['AB'])], sa['AB'][np.isfinite(s['AB']) & np.isfinite(sa['AB'])])[0, 1]))
print(pd.DataFrame(tab, columns=['version', 'surveys_kept_2006+', 'n_AB_seasons', 'n_Sal_seasons', 'r_AB_with_authors']).to_string(index=False))
T = [d for d in dates if d >= pd.Timestamp('2006-01-01')]
for nm, k in V.items():
    print(nm, 'agreement of kept/dropped (survey dates, 2006+):', np.mean([(d in k) == (d in auth) for d in T]).round(3))

# --- Lead-lag tests and phase composites for each version
LAB = {'AB_ty_anom': 'AB', 'PMM': 'PMM', 'TX_anom': 'Temp', 'PP_anom': 'Rain', 'Sal_ty_anom': 'Sal'}
TESTS = [('S7', 'TX_anom', 'PMM', 'all'), ('S7', 'PP_anom', 'PMM', 'all'), ('S7', 'Sal_ty_anom', 'PMM', 'w2001')] + \
        [('S8', 'AB_ty_anom', x, 'w2001') for x in ['TX_anom', 'PP_anom', 'Sal_ty_anom']]
L105 = pd.read_csv(RP.RESULTS / 'leadlag_all_4site.csv')
allS, allP = [], []
for nm, k in V.items():
    s = series(k); d = fin.copy(); d['AB_ty_anom'] = s['AB']; d['Sal_ty_anom'] = s['Sal']
    rng = np.random.default_rng(SEED + 7); rows = []
    for tab_, y, x, wn in TESTS:
        W = d.year.between(2001, 2021).values if wn == 'w2001' else d.year.between(1999, 2022).values
        for kk in range(5):
            xg = d[x].shift(kk).values[W]; yg = d[y].values[W]; ok = ~np.isnan(xg) & ~np.isnan(yg)
            r = float(np.corrcoef(xg[ok], yg[ok])[0, 1]); n = int(ok.sum()); res = three_way(r, xg, yg, 0, rng)
            rows.append(dict(version=nm, table=tab_, response=LAB[y], predictor=LAB[x], lead=kk, n=n, r=r, **res))
    R = pd.DataFrame(rows)
    L2 = L105.copy()
    for i, rr in L2.iterrows():
        if (rr.table == 'Table3' and rr.response == 'Sal') or (rr.table == 'Table4' and rr.response == 'AB'):
            m = R[(R.response == rr.response) & (R.predictor == rr.predictor) & (R.lead == rr.lead) & (R.table == ('S7' if rr.table == 'Table3' else 'S8'))]
            L2.loc[i, 'p_a'] = m.p_a.values[0]
    L2['q'] = bh(L2.p_a)
    R = R.merge(L2[L2.table.isin(['Table3', 'Table4'])][['response', 'predictor', 'lead', 'table', 'q']].assign(tab=lambda z: z.table.map({'Table3': 'S7', 'Table4': 'S8'})).drop(columns='table').rename(columns={'tab': 'table'}),
                on=['table', 'response', 'predictor', 'lead'], how='left')
    allS.append(R)
    f06.load = lambda n_, d=d: d.copy()
    rng2 = np.random.default_rng(SEED + 64)
    P, _, _ = f06.run(4, 'AB_ty_anom', rng2); P.insert(0, 'version', nm); allP.append(P)
    print(nm, 'done', flush=True)

# --- Save
pd.concat(allS).to_csv(f'{OUT}/S7_S8_versions.csv', index=False)
pd.concat(allP).to_csv(f'{OUT}/phase_versions.csv', index=False)
