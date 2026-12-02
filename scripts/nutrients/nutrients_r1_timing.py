# Nutrient analysis (Section 3.7, Figure 8, Figure S1, Table S23)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import json
import hashlib
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# --- Input and output paths
ROOT = RP.ROOT
DATA = RP.FROZEN / 'nutrients'
RAW = DATA / 'nutrient_measurements.csv'
SALINITY = DATA / 'salinity_measurements.csv'
BIG = DATA / 'r1_season_grid.csv'
PHASE = DATA / 'r1_pmm_phase.csv'
OUT = RP.RESULTS / 'nutrients'
FIG = RP.FIGURES

# --- Seasonal and site definitions
SEAS = ['Winter', 'Spring', 'Summer', 'Autumn']
FIGSEAS = ['Spring', 'Summer', 'Autumn', 'Winter']
SITES = ['DH', 'DL', 'NH', 'NL']


# --- Output formatting
def star(p, table=False):
    if not np.isfinite(p):
        return ''
    if table:
        return '**' if p < .01 else '*' if p < .05 else ''
    return '****' if p <= .0001 else '***' if p <= .001 else '**' if p <= .01 else '*' if p <= .05 else ''


def save(df, name): df.to_csv(OUT/(name+'.csv'), index=False, encoding='utf-8-sig', float_format='%.12g')


# --- Seasonal aggregation
def seasonal(raw, sites, col, season='season'):
    a = raw[raw['測站'].isin(sites)]
    return a.groupby(['year', season, 'month'])[col].mean().groupby(['year', season]).mean()


# --- Nutrient and climate alignment
def build():
    big = pd.read_csv(BIG)
    raw = pd.read_csv(RAW)
    env = pd.read_csv(SALINITY)
    phase = pd.read_csv(PHASE).dropna(subset=['year'])
    grid = big[['year', 'seasonⅠ']].rename(columns={'seasonⅠ': 'season'}).copy()
    grid.year = grid.year.astype(int)
    grid['t'] = np.arange(len(grid))
    key = pd.MultiIndex.from_frame(grid[['year', 'season']])
    frames = {}
    for n, sites in [(5, SITES+['WN']), (4, SITES)]:
        f = grid.copy()
        w = f.year.between(2001, 2021)
        for nut in ['DIN', 'DIP']:
            v = seasonal(raw, sites, nut+' (μM)').reindex(key).to_numpy(float)
            f[nut+'_raw'] = v
            means = pd.Series(np.where(w, v, np.nan)).groupby(f.season).transform('mean')
            f[nut+'_anom'] = v-means
        f['Salinity'] = seasonal(env, sites, 'Salinity', season='seasonⅠ').reindex(key).to_numpy(float)
        clim = f.Salinity.where(w).groupby(f.season).transform('mean')
        f['Salinity_anom'] = f.Salinity-clim
        # --- Salinity interpolation
        f['Salinity_interp'] = f.Salinity_anom.copy()
        for s in SEAS:
            idx = f.index[w & (f.season == s)]
            f.loc[idx, 'Salinity_interp'] = f.loc[idx, 'Salinity_anom'].interpolate(limit_area='inside').values
        f['Temp'] = big['TX距平0']
        f['Rainfall'] = big['PP距平0']
        # --- Meteorological lags
        for k in range(5):
            f[f'Temp_m{k}'] = big[f'TX距平{-k}']
            f[f'Rainfall_m{k}'] = big[f'PP距平{-k}']
            f[f'Salinity_m{k}'] = f.Salinity_interp.shift(k)
        f = f.merge(phase[['year', 'season', 'PMM_STD']], on=[
                    'year', 'season'], how='left', validate='one_to_one')
        f['phase'] = np.select([f.PMM_STD <= -.5, f.PMM_STD >= .5],
                               ['Negative', 'Positive'], default='Neutral')
        f['sites'] = n
        frames[n] = f
        save(f, f'analysis_series_{n}site')
    return frames


# --- Lead-lag correlations for Table S23
def nutrient_correlations(frames):
    rows = []
    pairings = []
    for nut, env in [(a, b) for a in ['DIP', 'DIN'] for b in ['Temp', 'Rainfall', 'Salinity']]:
        for k in range(5):
            row = dict(nutrient=nut, environment=env, lag=-k)
            keys = {}
            for n, f in frames.items():
                cols = [nut+'_anom', f'{env}_m{k}']
                z = f.dropna(subset=cols)
                r, p = stats.pearsonr(z[cols[0]], z[cols[1]])
                row.update({f'n_{n}site': len(z), f'r_{n}site': r,
                           f'p_{n}site': p, f'stars_{n}site': star(p, True)})
                keys[n] = list(z.t)
                for _, v in z.iterrows():
                    idx = int(v.t)-k
                    pairings.append(dict(sites=n, nutrient=nut, environment=env, lag=-k,
                                         assigned_year=v.year, assigned_season=v.season,
                                         environment_year=f.loc[idx, 'year'] if idx >= 0 else np.nan,
                                         environment_season=f.loc[idx, 'season'] if idx >= 0 else '',
                                         nutrient_value=v[cols[0]], environment_value=v[cols[1]]))
            assert keys[4] == keys[5], (nut, env, k)
            row['delta_r_4minus5'] = row['r_4site']-row['r_5site']
            row['significance_changed_4vs5'] = star(row['p_4site'], True) != star(row['p_5site'], True)
            rows.append(row)
    res = pd.DataFrame(rows)
    save(res, 'TableS23_correlations_4vs5site')
    save(pd.DataFrame(pairings), 'TableS23_pair_level_audit')
    # --- Manuscript table layout
    for n in [5, 4]:
        layout = []
        for nut in ['DIP', 'DIN']:
            for env in ['Temp', 'Rainfall', 'Salinity']:
                g = res[(res.nutrient == nut) & (res.environment == env)].set_index('lag')
                layout.append(dict(nutrient=nut,
                                   environment=env,
                                   **{str(-k): f'{g.loc[-k,f"r_{n}site"]:.3f}{g.loc[-k,f"stars_{n}site"]}' for k in [4,
                                                                                                                     3,
                                                                                                                     2,
                                                                                                                     1,
                                                                                                                     0]}))
        save(pd.DataFrame(layout), f'TableS23_{n}site_layout')
    return res


# --- Seasonal phase contrasts
def phase_stats(frames):
    records = []
    boxdata = []
    for n, f in frames.items():
        f = f[f.year.between(2001, 2021)]
        for nut in ['DIN', 'DIP']:
            for s in FIGSEAS:
                groups = {p: f.loc[(f.season == s) & (f.phase == p), nut +
                                   '_anom'].dropna().to_numpy() for p in ['Negative', 'Positive']}
                a, b = groups['Negative'], groups['Positive']
                test = stats.f_oneway(a, b)
                # --- ANOVA cross-check
                check = stats.ttest_ind(a, b, equal_var=True)
                assert np.isclose(test.statistic, check.statistic**2, atol=1e-10)
                records.append(dict(sites=n, nutrient=nut, season=s, n_negative=len(a), n_positive=len(b),
                                    mean_negative=a.mean(), mean_positive=b.mean(), difference=a.mean()-b.mean(),
                                    F=test.statistic, df1=1, df2=len(a)+len(b)-2, p=test.pvalue,
                                    stars=star(test.pvalue)))
                for p in groups:
                    q = f[(f.season == s) & (f.phase == p)].dropna(subset=[nut+'_anom'])
                    for _, v in q.iterrows():
                        boxdata.append(dict(sites=n, nutrient=nut, season=s, phase=p,
                                            assigned_year=v.year, value=v[nut+'_anom']))
    res = pd.DataFrame(records)
    save(res, 'Fig8_ANOVA')
    save(pd.DataFrame(boxdata), 'Fig8_plot_data')
    return res


# --- Composite phase boxplots
def panel(ax, f, nut, n, an):
    colors = {'Negative': '#72B3A0', 'Positive': '#E99573'}
    for i, s in enumerate(FIGSEAS):
        for j, p in enumerate(colors):
            v = f.loc[(f.season == s) & (f.phase == p), nut+'_anom'].dropna()
            bp = ax.boxplot(v, positions=[i+(j-.5)*.4], widths=.35, patch_artist=True,
                            flierprops=dict(
                marker='d',
                markerfacecolor='.35',
                markeredgecolor='.35',
                markersize=4),
                medianprops=dict(color='.4'), whiskerprops=dict(color='.35'), capprops=dict(color='.35'))
            bp['boxes'][0].set(facecolor=colors[p], edgecolor='.35')
    g = an[(an.sites == n) & (an.nutrient == nut)].set_index('season')
    ax.set_xticks(range(4))
    ax.set_xticklabels([s+str(g.loc[s, 'stars']) for s in FIGSEAS])
    ax.set_ylabel(nut+' anomaly (μmol/L)', fontweight='bold')
    ax.grid(axis='y', color='.87')
    ax.set_axisbelow(True)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.legend(handles=[Patch(facecolor=c, edgecolor='.4', label=p)
              for p, c in colors.items()], title='PMM Phase', loc='upper right', fontsize=8)


# --- Phase and time series figures
def plots(frames, an):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                        'axes.linewidth': .8, 'svg.fonttype': 'none'})
    for n in [5, 4]:
        f = frames[n]
        f = f[f.year.between(2001, 2021)]
        fig, axs = plt.subplots(2, 1, figsize=(7.3, 9.0), layout='constrained')
        for ax, nut, tag in zip(axs, ['DIN', 'DIP'], ['(a)', '(b)']):
            panel(ax, f, nut, n, an)
            ax.set_title(tag, loc='left', fontsize=14)
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(FIG/f'Fig8_{n}site_composite_only.{ext}', dpi=400)
        plt.close(fig)
        # --- Figure S1
        save(f[['year', 'season', 'DIN_anom', 'DIP_anom']], f'FigS1_{n}site_plot_data')
        fig, axs = plt.subplots(2, 1, figsize=(18, 10), sharex=True, layout='constrained')
        for ax, nut, c in zip(axs, ['DIN', 'DIP'], ['#1F77B4', '#FF7F0E']):
            ax.scatter(np.arange(len(f)), f[nut+'_anom'], marker='x', s=50, color=c, lw=1.8)
            ax.set_ylabel(nut+' anomaly (μmol/L)', fontsize=13)
            ax.set_title(
                ('(a) ' if nut == 'DIN' else '(b) ') +
                nut +
                ' anomaly over time',
                fontweight='bold',
                fontsize=17)
            ax.grid(ls='--', color='.8')
            ax.set_axisbelow(True)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        axs[1].set_xticks(np.arange(len(f)))
        axs[1].set_xticklabels(f.year.astype(str)+' '+f.season, rotation=90, fontsize=8)
        axs[1].set_xlabel('Year and Season', fontsize=14)
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(FIG/f'FigS1_{n}site.{ext}', dpi=300)
        plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), layout='constrained', sharey='row')
    for j, n in enumerate([5, 4]):
        f = frames[n]
        f = f[f.year.between(2001, 2021)]
        for i, nut in enumerate(['DIN', 'DIP']):
            panel(axs[i, j], f, nut, n, an)
        axs[0, j].set_title(f'{n} meadows')
    for ext in ['png', 'pdf']:
        fig.savefig(FIG/f'Fig8_5site_vs_4site.{ext}', dpi=300)
    plt.close(fig)


# --- Analysis outputs
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    frames = build()
    s5 = nutrient_correlations(frames)
    anova = phase_stats(frames)
    plots(frames, anova)
    meta = {'sites_four': SITES,
            'aggregation': 'mean across station rows within month, then unweighted mean across months within season',
            'anomalies': 'seasonal composite minus corresponding seasonal mean over actual 2001–2021 data',
            'PMM_phase': 'PMM相位.xlsx season PMM_STD; negative <=-0.5, positive >=0.5; neutral omitted in ANOVA',
            'TableS23': 'pairwise Pearson with ordinary two-sided p; salinity anomalies interpolated within season',
            'Fig8': 'one-way two-group ANOVA per season; one data point per quarter, no station pseudoreplication',
            'FigS1': 'seasonal anomalies plotted',
            'files_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob('*.csv'))}}
    (OUT/'analysis_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(s5[s5.lag == 0][['nutrient', 'environment', 'r_5site',
          'p_5site', 'r_4site', 'p_4site']].to_string(index=False))
    print(anova[anova.sites == 4][['nutrient', 'season', 'n_negative',
          'n_positive', 'F', 'p']].to_string(index=False))


if __name__ == '__main__':
    main()
