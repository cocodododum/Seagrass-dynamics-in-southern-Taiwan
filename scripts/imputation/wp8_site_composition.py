# AB-PMM correlation under different meadow compositions
import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from wp8_common import *

# --- Load data
d = load_full(); win = window(d).values; w = d[win].reset_index(drop=True)
T = pd.read_excel(RAW, sheet_name='T_all')
T['AB'] = T['地上乾(g100cm-2)']
T = T[T.AB.notna()].copy()
T['syear'] = np.where(T.month == 12, T.year + 1, T.year)
T['lab'] = T.syear.astype(str) + ' ' + T.season


# --- Helpers
def seasonal(df):
    s = df.groupby(['lab', 'month']).AB.mean().groupby('lab').mean()
    return s.reindex(w.lab).values


def anom(v):
    s = pd.Series(v); clim = s.groupby(w.season.values).transform('mean')
    return (s - clim).values


# --- Alternative composites
series = {}
ALL5 = ['DH', 'DL', 'NH', 'NL', 'WN']
series['(a) all 5 meadows (paper definition)'] = anom(seasonal(T[T.station.isin(ALL5)]))
series['(b) 4 meadows without WN (constant composition 2001-2021)'] = anom(seasonal(T[T.station.isin(['DH', 'DL', 'NH', 'NL'])]))
from cfg import SITES as _SITES
_chk = series['(a) all 5 meadows (paper definition)'] if _SITES == 5 else series['(b) 4 meadows without WN (constant composition 2001-2021)']
assert np.nanmax(np.abs(_chk - w.AB_anom.values)) < 1e-10
st_an = pd.DataFrame({st: anom(seasonal(T[T.station == st])) for st in ALL5})
series['(c) mean of per-meadow anomalies'] = st_an.mean(axis=1, skipna=True).where(st_an.notna().any(axis=1)).values
for st in ALL5:
    series[f'(e) leave-one-out: without {st}'] = anom(seasonal(T[T.station.isin([s for s in ALL5 if s != st])]))
for st in ALL5:
    series[f'(f) single meadow {st}'] = st_an[st].values
ty = pd.read_excel(TNOW, sheet_name='颱風大表')
ty = ty[ty.year.notna()]; ty['lab'] = ty.year.astype(int).astype(str) + ' ' + ty.season
tyv = ty.set_index('lab')['地上乾距平'].reindex(w.lab).values
series['(d) typhoon-excluded (sheet 颱風大表, 76 seasons incl. 2006 Spring)'] = tyv
tyv75 = tyv.copy(); tyv75[w.AB_anom.isna().values] = np.nan
series['(d2) typhoon-excluded, same 75 seasons as AB_anom'] = tyv75

# --- Correlations and output
rows = []
ref = series['(a) all 5 meadows (paper definition)']
for nm, v in series.items():
    s = pd.Series(np.nan, index=d.index); s[win] = v
    ok = ~np.isnan(v) & ~np.isnan(ref)
    r_ref = np.corrcoef(v[ok], ref[ok])[0, 1]
    for k in range(5):
        c = corr_stats(d.PMM.shift(k)[win].values, s[win].values)
        rows.append(dict(series=nm, lead=k, r=c['r'], lo=c['lo'], hi=c['hi'], p_neff=c['p'], n=c['n'],
                         neff=round(c['neff'], 1), r_with_paper_series=r_ref))
out = pd.DataFrame(rows)
out.to_csv(f'{RES}/wp8_site_composition.csv', index=False)
wide = out.pivot(index='series', columns='lead', values='r').round(2)
wide['n'] = out.groupby('series').n.first(); wide['r_vs_(a)'] = out.groupby('series').r_with_paper_series.first().round(3)
pd.set_option('display.width', 250); print(wide.to_string())
print(out[out.series.str.startswith(('(a)', '(b)', '(c)', '(d)'))][['series', 'lead', 'r', 'lo', 'hi', 'p_neff', 'neff']].round(3).to_string(index=False))
