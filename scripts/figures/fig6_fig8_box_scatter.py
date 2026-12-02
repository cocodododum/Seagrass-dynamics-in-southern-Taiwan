# Fig. 6 and Fig. 8 boxplots with composite and meadow-level points (4 meadows)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# --- Settings
SITES = ['DH', 'DL', 'NH', 'NL']; ORDER = ['Spring', 'Summer', 'Autumn', 'Winter']
rng = np.random.default_rng(3)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.linewidth': .9})

# --- Read station data
X = pd.read_excel(RP.RAW / 'KT_seagrass_lin.xlsx', sheet_name=['T_NO_W', 'NO_W_typhoon'])
raw = X['T_NO_W'].rename(columns={'測站': 'station'}); raw = raw[raw.station.isin(SITES)]
ty = X['NO_W_typhoon'].rename(columns={'測站': 'station'}); ty = ty[ty.station.isin(SITES)]
bad = ~ty.season.isin(['Winter', 'Spring', 'Summer', 'Autumn']); ty.loc[bad, 'season'] = 'Autumn'; ty.loc[bad, 'month'] = 10

# --- Meadow-level seasonal anomalies
def station_season(df, col, how):
    g = df.groupby(['station', 'year', 'season', 'month'])[col].mean() if how == 'month' else None
    if how == 'month': return g.groupby(['station', 'year', 'season']).mean()
    return df.groupby(['station', 'year', 'season'])[col].mean()

def clim_of(df, col, how):
    if how == 'month': c = df.groupby(['year', 'season', 'month'])[col].mean().groupby(['year', 'season']).mean()
    else: c = df.groupby(['year', 'season'])[col].mean()
    c = c.reset_index(); c = c[c.year.between(2001, 2021)]
    return c.groupby('season')[col].mean()

# --- Boxplot with points
def draw(ax, comp, stn, cols, ylab, fs=None):
    for i, s in enumerate(ORDER):
        for j, p in enumerate(['Negative', 'Positive']):
            v = np.asarray(comp.get((s, p), []), float); u = np.asarray(stn.get((s, p), []), float)
            if not len(v): continue
            x0 = i + (j - .5) * .4
            bp = ax.boxplot(v, positions=[x0], widths=.36, patch_artist=True, showfliers=False,
                            medianprops=dict(color='.3'), whiskerprops=dict(color='.3'), capprops=dict(color='.3'), boxprops=dict(color='.3'))
            bp['boxes'][0].set(facecolor=cols[p], edgecolor='.3', alpha=.45)
            ax.scatter(x0 + rng.uniform(-.12, .12, len(u)), u, s=11, color=cols[p], edgecolor='.35', linewidth=.4, alpha=.75, zorder=3)
            ax.scatter(x0 + rng.uniform(-.06, .06, len(v)), v, s=38, color=cols[p], edgecolor='k', linewidth=1.0, zorder=4)
    ax.set_xticks(range(4)); ax.set_xticklabels(ORDER, fontsize=11)
    ax.set_ylabel(ylab, fontweight='bold'); ax.grid(axis='y', color='.88'); ax.set_axisbelow(True)
    for sp in ['top', 'right']: ax.spines[sp].set_visible(False)
    l1 = ax.legend(handles=[Patch(facecolor=cols[k], edgecolor='.3', label=k) for k in cols], title='PMM Phase', loc='upper right', fontsize=fs)
    ax.add_artist(l1)
    ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='.85', mec='k', mew=1.0, ms=6.5, label='4-meadow composite'),
                       Line2D([], [], marker='o', ls='', mfc='.85', mec='.35', mew=.4, ms=3.5, alpha=.8, label='Individual meadow')],
              loc='upper right', bbox_to_anchor=(1, .80 if fs is None else .82), fontsize=fs or 9, frameon=True)

# --- Fig. 6: AB anomaly by PMM phase
d = pd.read_csv(RP.DERIVED / 'season_4site_1997_2024.csv')
ph = pd.read_excel(RP.RAW / 'PMM相位.xlsx', sheet_name='season'); ph = ph[ph.year.notna()].assign(year=lambda x: x.year.astype(int))[['year', 'season', 'PMM_STD']]
d = d[d.year.between(2001, 2021)].merge(ph, on=['year', 'season'], how='left')
d['phase'] = np.where(d.PMM_STD <= -.5, 'Negative', np.where(d.PMM_STD >= .5, 'Positive', None))
d = d.dropna(subset=['AB_ty_anom', 'phase'])
col = 'aboveground.biomass'; ss = station_season(ty, col, 'pooled'); clim = clim_of(ty, col, 'pooled')
chk = ty.groupby(['year', 'season'])[col].mean().reset_index(); chk['a'] = chk[col] - chk.season.map(clim)
m = d.merge(chk, on=['year', 'season']); print('Fig6 composite check max|diff|:', (m.AB_ty_anom - m.a).abs().max())
st = ss.reset_index(); st['anom'] = st[col] - st.season.map(clim)
st = st.merge(d[['year', 'season', 'phase']], on=['year', 'season'])
comp = {k: g.AB_ty_anom.values for k, g in d.groupby(['season', 'phase'])}
stn = {k: g.anom.values for k, g in st.groupby(['season', 'phase'])}
print('Fig6 n composite / station:', {k: (len(comp[k]), len(stn[k])) for k in comp})
fig, ax = plt.subplots(figsize=(10, 6))
draw(ax, comp, stn, {'Negative': '#66C2A5', 'Positive': '#FC8D62'}, 'Aboveground Biomass Anomaly')
ax.set_xlabel('Season', fontweight='bold'); ax.set_title('4 meadows', loc='left', fontsize=10)
fig.savefig(RP.FIGURES / 'Fig6_4meadows_scatter_stations.png', dpi=300, bbox_inches='tight'); plt.close(fig)

# --- Fig. 8: DIN and DIP by PMM phase
f = pd.read_csv(RP.RESULTS / 'nutrients' / 'Fig8_plot_data.csv', encoding='utf-8-sig'); f = f[f.sites == 4]
fig, axs = plt.subplots(2, 1, figsize=(7.3, 9.0), layout='constrained')
for ax, nut, tag in zip(axs, ['DIN', 'DIP'], ['(a)', '(b)']):
    c = nut + ' (μM)'; ss = station_season(raw, c, 'month').rename('v').reset_index(); clim = clim_of(raw, c, 'month')
    ss['anom'] = ss.v - ss.season.map(clim)
    g = f[f.nutrient == nut].merge(ss, left_on=['nutrient_actual_year', 'season'], right_on=['year', 'season'], how='left')
    cm = f[f.nutrient == nut].copy()
    comp_chk = g.groupby(['assigned_year', 'season', 'phase']).agg(v=('value', 'first'), m=('anom', 'mean')).reset_index()
    print(nut, 'composite vs mean of meadow anomalies, max|diff|:', (comp_chk.v - comp_chk.m).abs().max().round(3), ' station pts:', g.anom.notna().sum(), 'composite pts:', len(cm))
    comp = {k: q.value.values for k, q in cm.groupby(['season', 'phase'])}
    stn = {k: q.anom.dropna().values for k, q in g.groupby(['season', 'phase'])}
    draw(ax, comp, stn, {'Negative': '#72B3A0', 'Positive': '#E99573'}, nut + ' anomaly (μmol/L)', fs=8)
    ax.set_title(tag, loc='left', fontsize=14)
fig.savefig(RP.FIGURES / 'Fig8_4meadows_scatter_stations.png', dpi=300); plt.close(fig)
