# Final seasonal analysis dataset (4 and 5 meadows)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import numpy as np, pandas as pd

# --- Paths and settings
F = str(RP.ROOT)
S = str(RP.RAW) + '/'
SEAS = ['Winter', 'Spring', 'Summer', 'Autumn']

# --- Read raw data
X = pd.read_excel(S + 'KT_seagrass_lin.xlsx', sheet_name=None)
st0 = X['T_NO_W'].rename(columns={'測站': 'station'})
env0 = X['環境因子Mean'].rename(columns={'測站': 'station', 'seasonⅠ': 'season'})
ty0 = X['NO_W_typhoon'].rename(columns={'測站': 'station'})
bad = ~ty0.season.isin(SEAS)
assert bad.sum() == 1
ty0.loc[bad, 'season'] = 'Autumn'; ty0.loc[bad, 'month'] = 10
big = pd.read_excel(S + 'T_NO_W_season.xlsx', sheet_name='原始大表')
ph = pd.read_excel(S + 'PMM相位.xlsx', sheet_name='season').dropna(subset=['year'])
ph['year'] = ph.year.astype(int)

# --- Salinity: 2007-12-27 survey filed as 2008 Winter
env_fix = env0.copy()
m = pd.to_datetime(env_fix.Time).dt.strftime('%Y-%m-%d') == '2007-12-27'
assert m.sum() == 6, m.sum()
env_fix.loc[m, 'year'] = 2008; env_fix.loc[m, 'month'] = 1; env_fix.loc[m, 'season'] = 'Winter'
tb = st0[pd.to_datetime(st0.Time).dt.strftime('%Y-%m-%d') == '2008-01-01']
assert len(tb) == 5 and (tb.year == 2008).all() and (tb.season == 'Winter').all()


# --- Build one site set
def build(n):
    sites = ['DH', 'DL', 'NH', 'NL', 'WN'] if n == 5 else ['DH', 'DL', 'NH', 'NL']

    def seasonal(df, col, how='month'):
        d = df[df.station.isin(sites)]
        if how == 'month':
            return d.groupby(['year', 'season', 'month'])[col].mean().groupby(['year', 'season']).mean()
        return d.groupby(['year', 'season'])[col].mean()

    grid = big[['year', 'seasonⅠ']].rename(columns={'seasonⅠ': 'season'}).copy()
    grid['year'] = grid.year.astype(int)
    grid['sidx'] = grid.season.map({s: i + 1 for i, s in enumerate(SEAS)})
    grid['t'] = np.arange(len(grid))
    key = pd.MultiIndex.from_frame(grid[['year', 'season']])
    win = grid.year.between(2001, 2021).values
    out = grid.copy()
    out['in_window_2001_2021'] = win

    def add(name, ser, anom=True):
        v = ser.reindex(key).values.astype(float)
        out[name] = v
        if anom:
            clim = pd.Series(np.where(win, v, np.nan)).groupby(out.season.values).transform('mean').values
            out[name + '_anom'] = np.where(win, v - clim, np.nan)

    # --- Seagrass attributes and salinity
    add('AB', seasonal(st0, '地上乾(g100cm-2)'))
    add('BB', seasonal(st0, '地下乾(g100cm-2)'))
    add('cover', seasonal(st0, '覆蓋度(%)'))
    add('Sal', seasonal(env_fix, 'Salinity'))
    add('Sal_unfixed', seasonal(env0, 'Salinity'))
    # --- Salinity interpolation (sensitivity only)
    a = pd.Series(out['Sal_anom'].values.copy()); res = a.copy()
    for s in SEAS:
        idx = np.where((out.season == s).values & win)[0]
        res.iloc[idx] = a.iloc[idx].interpolate(limit_area='inside').values
    out['Sal_anom_interp_SENS'] = res.values
    # --- Typhoon-excluded AB and nutrients
    add('AB_ty', seasonal(ty0, 'aboveground.biomass', how='pooled'))
    add('DIN', seasonal(st0, 'DIN (μM)')); add('DIP', seasonal(st0, 'DIP (μM)'))
    # --- Climate indices
    for k, c in {'PMM': 'PMM0', 'ONI': 'ONI0', 'CPENSO': 'CPENSO0', 'TX_anom': 'TX距平0', 'PP_anom': 'PP距平0'}.items():
        out[k] = big[c].values
    # --- Kalman-imputed AB anomaly
    b = pd.read_csv(RP.FROZEN / f'season_full_{n}site_1997_2024.csv')[['year', 'season', 'AB_anom_imp']]
    out = out.merge(b, on=['year', 'season'], how='left')
    # --- PMM phase
    out = out.merge(ph[['year', 'season', 'PMM_STD']], on=['year', 'season'], how='left')
    out['PMM_phase'] = np.where(out.PMM_STD <= -0.5, 'Negative', np.where(out.PMM_STD >= 0.5, 'Positive',
                                np.where(out.PMM_STD.notna(), 'Neutral', '')))

    # --- Composite indices (leads 1-4)
    def comp(v, lo, hi):
        M = pd.concat([out[v].shift(k) for k in range(lo, hi + 1)], axis=1)
        return M.mean(axis=1).where(M.notna().all(axis=1))
    for v, nm in [('PMM', 'PMMc14'), ('ONI', 'ONIc14'), ('CPENSO', 'CPc14')]:
        out[nm] = comp(v, 1, 4)
    out = out.sort_values('t').reset_index(drop=True)
    return out


# --- Save datasets
if __name__ == '__main__':
    log = []
    for n in (4, 5):
        o = build(n)
        cols = ['year', 'season', 'sidx', 't', 'in_window_2001_2021', 'AB', 'AB_anom', 'AB_anom_imp', 'BB', 'BB_anom',
                'cover', 'cover_anom', 'Sal', 'Sal_anom', 'Sal_anom_interp_SENS', 'Sal_unfixed_anom', 'AB_ty', 'AB_ty_anom',
                'PMM', 'ONI', 'CPENSO', 'TX_anom', 'PP_anom', 'PMMc14', 'ONIc14', 'CPc14', 'PMM_STD', 'PMM_phase',
                'DIN', 'DIN_anom', 'DIP', 'DIP_anom']
        o = o[cols]
        o.to_csv(RP.DERIVED / f'final_{n}site.csv', index=False)
        o[o.in_window_2001_2021].to_csv(RP.DERIVED / f'final_{n}site_2001_2021.csv', index=False)
        # --- Consistency checks
        A = pd.read_csv(RP.DERIVED / f'season_{n}site_1997_2024.csv')
        B = pd.read_csv(RP.FROZEN / f'season_full_{n}site_1997_2024.csv')
        mA = o.merge(A, on=['year', 'season'], suffixes=('', '_A'))
        mB = o.merge(B, on=['year', 'season'], suffixes=('', '_B'))
        for v in ['AB', 'AB_anom', 'BB', 'BB_anom', 'cover', 'cover_anom', 'AB_ty_anom', 'PMM', 'ONI', 'CPENSO', 'TX_anom', 'PP_anom', 'DIN_anom']:
            log.append((n, f'{v} vs A_original', np.nanmax(np.abs(mA[v] - mA[v + '_A'])), int((mA[v].isna() != mA[v + '_A'].isna()).sum())))
        log.append((n, 'Sal_unfixed_anom vs A_original Sal_anom', np.nanmax(np.abs(mA.Sal_unfixed_anom - mA.Sal_anom_A)), 0))
        log.append((n, 'Sal_anom (fixed) vs A_original Sal_anom', np.nanmax(np.abs(mA.Sal_anom - mA.Sal_anom_A)), int((mA.Sal_anom.isna() != mA.Sal_anom_A.isna()).sum())))
        w = o.in_window_2001_2021 & o.AB_anom.notna()
        log.append((n, 'AB_anom_imp - AB_anom on observed rows', float(np.abs(o.AB_anom_imp[w] - o.AB_anom[w]).max()), 0))
        log.append((n, 'BB vs B_reviewer sites (audit blocker: B used 5-site BB in sites4)', np.nanmax(np.abs(mB.BB - mB.BB_B)), 0))
        ww = o[o.in_window_2001_2021]
        log.append((n, 'n non-missing 2001-2021: AB/BB/cover/Sal/AB_ty/CPENSO',
                    '/'.join(str(int(ww[c].notna().sum())) for c in ['AB_anom', 'BB_anom', 'cover_anom', 'Sal_anom', 'AB_ty_anom', 'CPENSO']), ''))
        log.append((n, 'imputed AB rows in window', int((ww.AB_anom.isna() & ww.AB_anom_imp.notna()).sum()), ''))
    L = pd.DataFrame(log, columns=['sites', 'check', 'max_abs_diff_or_value', 'nan_mismatch'])
    L.to_csv(f'{F}/results/f01_build_checks.csv', index=False)
    print(L.to_string())
