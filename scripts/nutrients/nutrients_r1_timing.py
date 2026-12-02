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
PRINTED = {('DIP', 'Temp'): [-.501, -.308, -.206, -.254, -.163], ('DIP', 'Rainfall'): [.023, -.036, .173, -.064, -.108],
           ('DIP', 'Salinity'): [-.021, -.255, -.035, -.039, .055], ('DIN', 'Temp'): [-.028, .025, -.018, -.032, .169],
           ('DIN', 'Rainfall'): [-.404, .045, .184, -.063, -.104], ('DIN', 'Salinity'): [.112, .040, -.011, -.075, -.135]}
OLDSTARS = {'DIN': ['****', '*', '*', ''], 'DIP': ['*', '**', '*', '']}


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
    checks = []
    for n, sites in [(5, SITES+['WN']), (4, SITES)]:
        f = grid.copy()
        w = f.year.between(2001, 2021)
        for nut in ['DIN', 'DIP']:
            v = seasonal(raw, sites, nut+' (μM)').reindex(key).to_numpy(float)
            f[nut+'_calendar_raw'] = v
            means = pd.Series(np.where(w, v, np.nan)).groupby(f.season).transform('mean')
            f[nut+'_calendar_anom'] = v-means
            f[nut+'_R1_raw'] = f[nut+'_calendar_raw'].shift(-16)
            f[nut+'_R1_anom'] = f[nut+'_calendar_anom'].shift(-16)
            frozen = pd.read_csv(DATA/f'reference_nutrients_{n}site.csv')
            a = f[nut+'_R1_anom']
            b = frozen[nut+'_anom_shift16']
            assert a.isna().equals(b.isna())
            error = float(np.nanmax(abs(a-b)))
            assert error < 1e-10
            checks.append(
                dict(
                    check='rebuilt_vs_frozen_R1_timing',
                    sites=n,
                    variable=nut,
                    n=int(
                        a.notna().sum()),
                    max_abs_error=error))
            if n == 5:
                phase_ref = grid[['year', 'season']].merge(
                    phase[['year', 'season', nut+'距平']], on=['year', 'season'], how='left')[nut+'距平']
                for refname, ref in [('R1_bigtable', big[nut+'距平']), ('R1_phase_workbook', phase_ref)]:
                    assert a.isna().equals(ref.isna())
                    error = float(np.nanmax(abs(a-ref)))
                    assert error < 1e-10
                    checks.append(
                        dict(
                            check=refname,
                            sites=n,
                            variable=nut,
                            n=int(
                                a.notna().sum()),
                            max_abs_error=error))
        f['Salinity'] = seasonal(env, sites, 'Salinity', season='seasonⅠ').reindex(key).to_numpy(float)
        clim = f.Salinity.where(w).groupby(f.season).transform('mean')
        f['Salinity_anom'] = f.Salinity-clim
        # --- Salinity interpolation
        f['Salinity_R1'] = f.Salinity_anom.copy()
        for s in SEAS:
            idx = f.index[w & (f.season == s)]
            f.loc[idx, 'Salinity_R1'] = f.loc[idx, 'Salinity_anom'].interpolate(limit_area='inside').values
        f['Temp'] = big['TX距平0']
        f['Rainfall'] = big['PP距平0']
        # --- Meteorological lags
        for k in range(5):
            f[f'Temp_m{k}'] = big[f'TX距平{-k}']
            f[f'Rainfall_m{k}'] = big[f'PP距平{-k}']
            f[f'Salinity_m{k}'] = f.Salinity_R1.shift(k)
        f = f.merge(phase[['year', 'season', 'PMM_STD']], on=[
                    'year', 'season'], how='left', validate='one_to_one')
        f['phase'] = np.select([f.PMM_STD <= -.5, f.PMM_STD >= .5],
                               ['Negative', 'Positive'], default='Neutral')
        f['nutrient_source_year'] = f.year.shift(-16)
        f['nutrient_source_season'] = f.season.shift(-16)
        f['sites'] = n
        frames[n] = f
        save(f, f'analysis_series_{n}site_R1_timing')
    save(pd.DataFrame(checks), 'data_rebuild_checks')
    # --- Quarter pairing audit
    a = frames[4][['year', 'season', 't', 'nutrient_source_year',
                   'nutrient_source_season', 'PMM_STD', 'phase']].copy()
    for n in [5, 4]:
        for nut in ['DIN', 'DIP']:
            a[f'{nut}_{n}site_anom'] = frames[n][nut+'_R1_anom']
            a[f'{nut}_{n}site_raw'] = frames[n][nut+'_R1_raw']
            assert frames[4][nut+'_R1_anom'].isna().equals(frames[5][nut+'_R1_anom'].isna())
    save(a, 'R1_timing_pairing_audit')
    return frames


# --- Lead-lag correlations for Table S23
def nutrient_correlations(frames):
    rows = []
    pairings = []
    for (nut, env), pr in PRINTED.items():
        for k in range(5):
            row = dict(nutrient=nut, environment=env, lag=-k, R1_printed_r=pr[k])
            keys = {}
            for n, f in frames.items():
                cols = [nut+'_R1_anom', f'{env}_m{k}']
                z = f.dropna(subset=cols)
                r, p = stats.pearsonr(z[cols[0]], z[cols[1]])
                row.update({f'n_{n}site': len(z), f'r_{n}site': r,
                           f'p_{n}site': p, f'stars_{n}site': star(p, True)})
                keys[n] = list(z.t)
                for _, v in z.iterrows():
                    idx = int(v.t)-k
                    pairings.append(dict(sites=n, nutrient=nut, environment=env, lag=-k,
                                         assigned_year=v.year, assigned_season=v.season,
                                         nutrient_actual_year=v.nutrient_source_year, nutrient_actual_season=v.nutrient_source_season,
                                         environment_year=f.loc[idx, 'year'] if idx >= 0 else np.nan,
                                         environment_season=f.loc[idx, 'season'] if idx >= 0 else '',
                                         nutrient_value=v[cols[0]], environment_value=v[cols[1]]))
            assert keys[4] == keys[5], (nut, env, k)
            row['delta_r_4minus5'] = row['r_4site']-row['r_5site']
            row['R1_printed_r_reproduced_3dp'] = round(row['r_5site'], 3) == pr[k]
            row['significance_changed_4vs5'] = star(row['p_4site'], True) != star(row['p_5site'], True)
            row['R1_printed_marker'] = '*' if (nut,
                                               env,
                                               k) == ('DIP',
                                                      'Salinity',
                                                      2) else star(row['p_5site'],
                                                                   True) if row['R1_printed_r_reproduced_3dp'] else ''
            rows.append(row)
    res = pd.DataFrame(rows)
    save(res, 'TableS5_R1_vs_5site_recomputed_vs_4site')
    save(pd.DataFrame(pairings), 'TableS5_pair_level_audit')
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
        save(pd.DataFrame(layout), f'TableS23_{n}site_R1_layout')
    return res


# --- Seasonal phase contrasts
def phase_stats(frames):
    records = []
    boxdata = []
    for n, f in frames.items():
        f = f[f.year.between(2001, 2021)]
        for nut in ['DIN', 'DIP']:
            for i, s in enumerate(FIGSEAS):
                groups = {p: f.loc[(f.season == s) & (f.phase == p), nut +
                                   '_R1_anom'].dropna().to_numpy() for p in ['Negative', 'Positive']}
                a, b = groups['Negative'], groups['Positive']
                test = stats.f_oneway(a, b)
                # --- ANOVA cross-check
                check = stats.ttest_ind(a, b, equal_var=True)
                assert np.isclose(test.statistic, check.statistic**2, atol=1e-10)
                records.append(dict(sites=n, nutrient=nut, season=s, n_negative=len(a), n_positive=len(b),
                                    mean_negative=a.mean(), mean_positive=b.mean(), difference=a.mean()-b.mean(),
                                    F=test.statistic, df1=1, df2=len(a)+len(b)-2, p=test.pvalue,
                                    recomputed_stars=star(test.pvalue), R1_printed_stars=OLDSTARS[nut][i],
                                    printed_stars_reproduced=star(test.pvalue) == OLDSTARS[nut][i]))
                for p in groups:
                    q = f[(f.season == s) & (f.phase == p)].dropna(subset=[nut+'_R1_anom'])
                    for _, v in q.iterrows():
                        boxdata.append(dict(sites=n, nutrient=nut, season=s, phase=p,
                                            assigned_year=v.year, nutrient_actual_year=v.nutrient_source_year, value=v[nut+'_R1_anom']))
    res = pd.DataFrame(records)
    save(res, 'Fig8_ANOVA_R1_vs_4site')
    save(pd.DataFrame(boxdata), 'Fig8_plot_data')
    return res


# --- Composite phase boxplots
def panel(ax, f, nut, n, an):
    colors = {'Negative': '#72B3A0', 'Positive': '#E99573'}
    for i, s in enumerate(FIGSEAS):
        for j, p in enumerate(colors):
            v = f.loc[(f.season == s) & (f.phase == p), nut+'_R1_anom'].dropna()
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
    ax.set_xticklabels([s+str(g.loc[s, 'recomputed_stars']) for s in FIGSEAS])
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
        # --- Figure S1 display window
        f = f[((f.year > 2001) | ((f.year == 2001) & (f.season != 'Winter'))) & (
            (f.year < 2018) | ((f.year == 2018) & (f.season == 'Winter')))].copy()
        save(f[['year', 'season', 'nutrient_source_year', 'nutrient_source_season',
             'DIN_R1_anom', 'DIP_R1_anom']], f'FigS1_{n}site_plot_data')
        fig, axs = plt.subplots(2, 1, figsize=(18, 10), sharex=True, layout='constrained')
        for ax, nut, c in zip(axs, ['DIN', 'DIP'], ['#1F77B4', '#FF7F0E']):
            ax.scatter(np.arange(len(f)), f[nut+'_R1_anom'], marker='x', s=50, color=c, lw=1.8)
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
            fig.savefig(FIG/f'FigS1_{n}site_R1_timing.{ext}', dpi=300)
        plt.close(fig)
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), layout='constrained', sharey='row')
    for j, n in enumerate([5, 4]):
        f = frames[n]
        f = f[f.year.between(2001, 2021)]
        for i, nut in enumerate(['DIN', 'DIP']):
            panel(axs[i, j], f, nut, n, an)
        axs[0, j].set_title(f'{n} meadows | R1 timing')
    for ext in ['png', 'pdf']:
        fig.savefig(FIG/f'Fig8_5site_vs_4site_R1_timing.{ext}', dpi=300)
    plt.close(fig)


# --- Analysis outputs
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    frames = build()
    s5 = nutrient_correlations(frames)
    anova = phase_stats(frames)
    plots(frames, anova)
    meta = {'sites_four': SITES, 'nutrient_timing': 'source nutrient at t+16 placed on R1 row t; original calendar keys retained separately',
            'aggregation': 'mean across station rows within month, then unweighted mean across months within season',
            'anomalies': 'seasonal composite minus corresponding seasonal mean over actual 2001–2021 data, before 16-quarter shift',
            'PMM_phase': 'unchanged PMM相位.xlsx season PMM_STD; negative <=-0.5, positive >=0.5; neutral omitted in ANOVA',
            'TableS5': 'pairwise Pearson with ordinary two-sided p; env_k from original -k climate columns; site-specific salinity anomalies interpolated within season to match R1 procedure',
            'Fig8': 'one-way two-group ANOVA per season; one data point per quarter, no station pseudoreplication',
            'R1_reproduced_tableS5_cells': int(s5.R1_printed_r_reproduced_3dp.sum()), 'R1_TableS5_total_cells': len(s5),
            'exceptions': 'DIN–salinity printed coefficients (5 cells) and printed Figure 8 stars cannot be reproduced from original supplied workbooks; original values and recomputation retained separately',
            'FigS1': 'same displayed row interval as R1: 2001 Spring–2018 Winter; seasonal anomalies plotted, despite original caption concentration wording',
            'files_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(DATA.glob('*.csv'))}}
    (OUT/'analysis_metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print('R1 Table S5 reproduction:', meta['R1_reproduced_tableS5_cells'], '/', len(s5))
    print(s5[s5.lag == 0][['nutrient', 'environment', 'r_5site',
          'p_5site', 'r_4site', 'p_4site']].to_string(index=False))
    print(anova[anova.sites == 4][['nutrient', 'season', 'n_negative',
          'n_positive', 'F', 'p']].to_string(index=False))


if __name__ == '__main__':
    main()
