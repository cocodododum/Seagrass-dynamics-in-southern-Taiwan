# Missing-data inventory (Table S5a)
import sys
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from wp8_common import *

# --- Missing pattern by variable
d = load_full(); w = d[window(d)].reset_index(drop=True)
VARS = ['AB', 'BB', 'cover', 'DIN', 'DIP', 'PMM', 'ONI', 'CPENSO', 'NINO4', 'TX_anom', 'PP_anom', 'Sal_anom', 'WNP']

pat = pd.DataFrame({v: w[v].notna().astype(int).values for v in VARS}, index=w.lab)
pat.T.to_csv(f'{RES}/wp8_missing_pattern_wide.csv')
rows = []
for v in VARS:
    r = dict(variable=v, n_total=84, n_missing=int((pat[v] == 0).sum()))
    r['pct_missing'] = round(100 * r['n_missing'] / 84, 1)
    for s in SEASONS:
        r[f'missing_{s}'] = int(((pat[v] == 0) & (w.season.values == s)).sum())
    mis_years = sorted(set(w.year[pat[v].values == 0]))
    r['years_with_missing'] = ', '.join(map(str, mis_years))
    r['used_in_paper'] = 'no (ignored)' if v == 'WNP' else 'yes'
    rows.append(r)
summ = pd.DataFrame(rows)
summ.to_csv(f'{RES}/wp8_missing_by_variable.csv', index=False)

# --- Joint missing patterns
main = ['AB', 'BB', 'cover', 'DIN', 'DIP', 'PMM', 'ONI', 'CPENSO', 'TX_anom', 'PP_anom', 'Sal_anom']
jp = pat[main].astype(str).agg(''.join, axis=1)
jpt = (pd.DataFrame({'pattern': jp.values, 'season': pat.index}).groupby('pattern')
       .agg(n_seasons=('season', 'size'), seasons=('season', lambda s: '; '.join(s))).reset_index()
       .sort_values('n_seasons', ascending=False))
for i, v in enumerate(main):
    jpt[v] = jpt.pattern.str[i].astype(int)
jpt['n_vars_missing'] = (jpt[main] == 0).sum(axis=1)
jpt[['n_seasons', 'n_vars_missing'] + main + ['seasons']].to_csv(f'{RES}/wp8_missing_joint_patterns.csv', index=False)
cells = pat[main].size; miss_cells = int((pat[main] == 0).sum().sum())
core = ['AB', 'PMM', 'ONI', 'CPENSO', 'TX_anom', 'PP_anom', 'Sal_anom']
print(summ[['variable', 'n_missing', 'pct_missing'] + [f'missing_{s}' for s in SEASONS]].to_string(index=False))
print(f'all {len(main)} analysed variables: {miss_cells}/{cells} cells missing = {100*miss_cells/cells:.1f}%')
cc = int((pat[core] == 0).sum().sum())
print(f'core AB-climate set {core}: {cc}/{pat[core].size} = {100*cc/pat[core].size:.1f}%; complete seasons '
      f'{int((pat[core]==1).all(axis=1).sum())}/84')
print(jpt[['n_seasons', 'n_vars_missing', 'pattern']].to_string(index=False))

# --- Station sampling coverage
T = pd.read_excel(RAW, sheet_name='T_all')
T['AB'] = T['地上乾(g100cm-2)']
nn = T[T.AB.notna()].copy()
cnt = pd.crosstab(nn.year, nn.station).reindex(range(2001, 2022), fill_value=0)
cnt.to_csv(f'{RES}/wp8_station_samples_per_year.csv')
nn['syear'] = np.where(nn.month == 12, nn.year + 1, nn.year)
nn['slab'] = nn.syear.astype(str) + ' ' + nn.season
info = []
for st, g in nn.groupby('station'):
    info.append(dict(station=st, first_sample=g.Time.min().date(), last_sample=g.Time.max().date(),
                     n_sampling_dates=g.Time.nunique(),
                     n_seasons_covered_of_84=g.slab[(g.syear >= 2001) & (g.syear <= 2021)].nunique(),
                     years_without_samples=', '.join(str(y) for y in range(2001, 2022) if cnt.loc[y, st] == 0),
                     in_paper_series='no (tide pool, excluded)' if st == 'W' else 'yes'))
info = pd.DataFrame(info)
info.to_csv(f'{RES}/wp8_station_coverage.csv', index=False)
print(cnt.T.to_string()); print(info.to_string(index=False))
five = nn[nn.station != 'W']
per_season = five.groupby('slab').agg(n_stations=('station', 'nunique'), n_dates=('Time', 'nunique'),
                                      stations=('station', lambda s: ','.join(sorted(set(s)))))
per_season = per_season.reindex(w.lab).fillna({'n_stations': 0, 'n_dates': 0})
per_season.index.name = 'season'
per_season.to_csv(f'{RES}/wp8_stations_per_season.csv')
print(per_season.n_stations.value_counts().sort_index())

# --- Figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
fig, axs = plt.subplots(2, 1, figsize=(10, 6.2), gridspec_kw=dict(height_ratios=[1.25, 1]))
ax = axs[0]
show = ['AB', 'BB', 'cover', 'DIN', 'DIP', 'PMM', 'ONI', 'CPENSO', 'TX_anom', 'PP_anom', 'Sal_anom']
M_ = pat[show].T.values
ax.imshow(M_, aspect='auto', cmap=ListedColormap(['#d9534f', '#e8ecf3']), interpolation='none', vmin=0, vmax=1)
ax.set_yticks(range(len(show))); ax.set_yticklabels([f'{v} ({int((pat[v]==0).sum())})' for v in show], fontsize=8)
xt = [i for i, l in enumerate(w.lab) if l.endswith('Winter')]
ax.set_xticks(xt); ax.set_xticklabels([w.year[i] for i in xt], fontsize=7, rotation=90)
ax.set_xticks(np.arange(-.5, 84, 1), minor=True); ax.tick_params(which='minor', length=0)
ax.set_title('(a) Missing seasons 2001–2021 (red = missing; number of missing seasons out of 84 in brackets)', fontsize=9, loc='left')
ax = axs[1]
C = cnt[['DH', 'DL', 'NH', 'NL', 'WN', 'W']].T.values
im = ax.imshow(C, aspect='auto', cmap='Blues', vmin=0, vmax=C.max())
for i in range(C.shape[0]):
    for j in range(C.shape[1]):
        ax.text(j, i, C[i, j], ha='center', va='center', fontsize=6.5, color='white' if C[i, j] > 5 else '#333333')
ax.set_yticks(range(6)); ax.set_yticklabels(['DH', 'DL', 'NH', 'NL', 'WN', 'W (excluded)'], fontsize=8)
ax.set_xticks(range(21)); ax.set_xticklabels(range(2001, 2022), fontsize=7, rotation=90)
ax.set_title('(b) Aboveground-biomass sampling dates per meadow and year (raw station data)', fontsize=9, loc='left')
fig.tight_layout(); fig.savefig(f'{RES}/wp8_missing_pattern.png', dpi=200)
