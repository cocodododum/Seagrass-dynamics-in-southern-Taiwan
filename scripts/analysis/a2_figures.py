# Figures 3, 4 and Fig. 5e data (4 and 5 meadows)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats

# --- Settings
np.random.seed(20261109)
S = str(RP.RAW) + '/'
FIG = str(RP.FIGURES)
RC = RP.RESULTS / 'composites'; RC.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.linewidth': 0.9})
SEAS = ['Winter', 'Spring', 'Summer', 'Autumn']

# --- Load composites
D = {n: pd.read_csv(RP.DERIVED / f'season_{n}site_1997_2024.csv') for n in (5, 4)}
A = {n: pd.read_csv(RP.DERIVED / f'annual_{n}site_2001_2021.csv', index_col=0) for n in (5, 4)}
R = {n: pd.read_csv(RP.DERIVED / f'station_rows_AB_{n}site.csv') for n in (5, 4)}
ph = pd.read_excel(S + 'PMM相位.xlsx', sheet_name='season')
ph = ph[ph.year.notna()].assign(year=lambda d: d.year.astype(int))[['year', 'season', 'PMM_STD']]
stats_rows = []


# --- Helpers
def stars(p):
    return '****' if p <= 1e-4 else '***' if p <= 1e-3 else '**' if p <= .01 else '*' if p <= .05 else ''


# --- Fig. 3: annual series and correlation matrix
ATTR = [('AB', 'AB'), ('Shoot AB', 'shootAB'), ('AB Turnover', 'turnover'), ('Canopy height', 'canopy'),
        ('Leaf Productivity', 'relleafprod'), ('BB', 'BB'), ('Shoot BB', 'shootBB'), ('Cover', 'cover'),
        ('Shoot Density', 'density'), ('R/S ratio', 'RS'), ('Periphyton biomass', 'periphyton')]
BLUE, ORANGE = '#3A78B5', '#E1A836'
corr_out = {}
for n in (5, 4):
    a = A[n]
    years = np.arange(2001, 2022)
    M = pd.DataFrame({s: a[c].reindex(years).values for s, c in ATTR}, index=years)
    Z = (M - M.mean()) / M.std()
    C = M.corr()
    corr_out[n] = C
    C.round(3).to_csv(f'{RC}/Fig3b_corr_{n}site.csv')
    labels = [s for s, _ in ATTR]
    fig = plt.figure(figsize=(9, 13))
    axa = fig.add_axes([0.2, 0.56, 0.72, 0.4])
    nlab = len(labels); GAP = 1.95; scale = 0.42
    for i, lab in enumerate(labels):
        base = (nlab - 1 - i) * GAP
        z = Z[lab].values.astype(float)
        y = base + np.clip(z, -2, 2) * scale
        axa.axhline(base, color='0.85', lw=0.6, zorder=1)
        axa.fill_between(years, base, y, where=(z >= 0), color=BLUE, lw=0, zorder=2)
        axa.fill_between(years, base, y, where=(z < 0), color=ORANGE, lw=0, zorder=2)
        axa.plot(years, y, color='0.35', lw=0.8, zorder=3)
    axa.set_yticks([k * GAP for k in range(nlab)]); axa.set_yticklabels(labels[::-1], fontsize=10)
    axa.set_xticks(years); axa.set_xticklabels(years, rotation=90, fontsize=8)
    axa.set_xlim(2000.5, 2021.5); axa.set_ylim(-0.95, (nlab - 1) * GAP + 0.95)
    for sp in ['top', 'right', 'left']:
        axa.spines[sp].set_visible(False)
    axa.tick_params(left=False)
    axa.set_title(f'(a) Standardized annual time series ({n} meadows)', loc='left', fontsize=12, fontweight='bold')
    axa.legend(handles=[Patch(facecolor=BLUE, label='above mean (+)'), Patch(facecolor=ORANGE, label='below mean (–)')],
               loc='lower left', bbox_to_anchor=(0, -0.13), ncol=2, frameon=False, fontsize=9)
    axb = fig.add_axes([0.2, 0.05, 0.6, 0.42])
    Cm = C.values.copy(); mask = np.triu(np.ones_like(Cm, bool), k=1)
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('white')
    im = axb.imshow(np.ma.masked_where(mask, Cm), cmap=cmap, vmin=-1, vmax=1)
    for i in range(nlab):
        for j in range(i + 1):
            axb.text(j, i, f'{Cm[i, j]:.2f}', ha='center', va='center', fontsize=7.5, color='white' if abs(Cm[i, j]) > .6 else 'black')
    axb.set_xticks(range(nlab)); axb.set_xticklabels(labels, rotation=90, fontsize=9)
    axb.set_yticks(range(nlab)); axb.set_yticklabels(labels, fontsize=9)
    axb.set_xticks(np.arange(-.5, nlab, 1), minor=True); axb.set_yticks(np.arange(-.5, nlab, 1), minor=True)
    axb.grid(which='minor', color='white', lw=1.5); axb.tick_params(which='minor', length=0)
    for sp in axb.spines.values():
        sp.set_visible(False)
    axb.set_title('(b) Correlation matrix (yearly)', loc='left', fontsize=12, fontweight='bold')
    cb = fig.colorbar(im, ax=axb, fraction=0.046, pad=0.04, ticks=[-1, -.5, 0, .5, 1]); cb.set_label('Pearson r')
    fig.savefig(f'{FIG}/Fig3_{n}site.png', dpi=300, bbox_inches='tight'); plt.close(fig)

# --- Fig. 3: 4- vs 5-meadow correlation differences
iu = np.tril_indices(11, -1)
dC = (corr_out[4] - corr_out[5]).values[iu]
pd.DataFrame({'pair': [f'{corr_out[5].index[i]} x {corr_out[5].columns[j]}' for i, j in zip(*iu)],
              'r_5site': corr_out[5].values[iu].round(3), 'r_4site': corr_out[4].values[iu].round(3),
              'delta': dC.round(3)}).to_csv(f'{RC}/Fig3b_corr_compare_5site_vs_4site.csv', index=False)

# --- Fig. 4: AB overview
for n in (5, 4):
    d = D[n][D[n].year.between(2001, 2021)]
    rows = R[n]
    yrs = np.arange(2001, 2022)
    mean = A[n]['AB'].reindex(yrs)
    mn = rows.groupby('year').AB.min().reindex(yrs); mx = rows.groupby('year').AB.max().reindex(yrs)
    cnt = rows.groupby('year').cover.count().reindex(yrs).fillna(0)
    cnt_ab = rows.groupby('year').AB.count().reindex(yrs).fillna(0)
    pd.DataFrame({'annual_mean_AB': mean, 'min': mn, 'max': mx, 'n_records': cnt, 'n_AB_records': cnt_ab}).to_csv(f'{RC}/Fig4_data_{n}site.csv')
    fig = plt.figure(figsize=(13, 5.2))
    ax1 = fig.add_axes([0.04, 0.47, 0.47, 0.45]); ax2 = fig.add_axes([0.04, 0.08, 0.47, 0.3])
    ax3 = fig.add_axes([0.58, 0.2, 0.36, 0.72]); cax = fig.add_axes([0.80, 0.07, 0.14, 0.035])
    ax1.fill_between(yrs, mn, mx, color='#7B7BFF', alpha=0.6, lw=0)
    ax1.plot(yrs, mean, color='k', lw=1.4)
    ax1.set_ylim(0, 5); ax1.set_xlim(1999.5, 2022.5); ax1.set_xticks([2000, 2005, 2010, 2015, 2021])
    ax1.text(0.97, 0.9, 'g 100 cm$^{-2}$', transform=ax1.transAxes, ha='right', fontweight='bold')
    ax1.set_title(f'(a) Seagrass aboveground biomass ({n} meadows)', loc='left', fontweight='bold')
    ax2.bar(yrs, cnt, color='#FFB84D', width=0.8)
    ax2.set_ylim(0, 50); ax2.set_xlim(1999.5, 2022.5); ax2.set_xticks([2000, 2005, 2010, 2015, 2021])
    ax2.set_title('(b) # of records', loc='left', fontweight='bold')
    H = d.pivot(index='season', columns='year', values='AB').reindex(['Autumn', 'Spring', 'Summer', 'Winter'])
    im = ax3.imshow(H.values, aspect='auto', cmap='Spectral_r', vmin=0.3, vmax=1.8,
                    extent=[2000.5, 2021.5, 3.5, -0.5])
    ax3.set_yticks(range(4)); ax3.set_yticklabels(['SON', 'MAM', 'JJA', 'DJF'], fontweight='bold')
    ax3.set_xticks([2005, 2010, 2015, 2020]); ax3.set_xlabel('Year', fontweight='bold')
    ax3.set_title('(c) Seasons', loc='left', fontweight='bold')
    fig.colorbar(im, cax=cax, orientation='horizontal', ticks=[0.4, 0.8, 1.2, 1.6])
    fig.savefig(f'{FIG}/Fig4_{n}site.png', dpi=300, bbox_inches='tight'); plt.close(fig)

# --- Fig. 5e: annual PMM and AB
for n in (5, 4):
    a = A[n]
    yrs = np.arange(2001, 2022)
    pmm = a['PMMANN0'].reindex(yrs)
    ab = a['AB'].reindex(yrs)
    abz = (ab - ab.mean()) / ab.std()
    m = abz.notna()
    r, p = stats.pearsonr(pmm[m], abz[m])
    stats_rows.append(dict(figure='Fig5e', series=f'{n}site', comparison='annual PMM vs annual AB', n=int(m.sum()), r=round(r, 3), p=round(p, 4)))
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.set_facecolor('#EBEBEB'); ax.grid(color='white', lw=0.8); ax.set_axisbelow(True)
    ax.bar(yrs, pmm, color='blue', width=0.5, label='PMM')
    seg = abz.copy()
    ax.plot(yrs, seg, color='#F8766D', lw=2.5, label='aboveground biomass\n anomaly STD')
    ax.set_ylim(-5.3, 5); ax.set_xlim(2000, 2022); ax.set_ylabel('PMM'); ax.set_xlabel('year')
    ax.text(2016, -4.3, f'R = {r:.2f}, p = {p:.2g}', color='#F8766D', fontsize=11)
    ax.set_title(f'(e) PMM and seagrass index ({n} meadows)', loc='left', fontweight='bold')
    ax.legend(loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.savefig(f'{FIG}/Fig5e_{n}site.png', dpi=300, bbox_inches='tight'); plt.close(fig)
    pd.DataFrame({'PMMANN0': pmm, 'AB_annual': ab, 'AB_annual_z': abz}).to_csv(f'{RC}/Fig5e_data_{n}site.csv')
