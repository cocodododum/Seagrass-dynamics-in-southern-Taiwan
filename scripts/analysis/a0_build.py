# Seasonal composites from station data (python a0_build.py 4|5)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd

# --- Settings
SITES_N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SITES = ['DH', 'DL', 'NH', 'NL', 'WN'] if SITES_N == 5 else ['DH', 'DL', 'NH', 'NL']
S = str(RP.RAW) + '/'
SEAS = ['Winter', 'Spring', 'Summer', 'Autumn']

ATTR = {
    'cover': '覆蓋度(%)', 'density': '目測株數100cm-2', 'canopy': '庇護高度(cm)',
    'leafprod': '葉生產力(mg shoot-1 day-1)', 'relleafprod': '相對葉生產力(mg g-1 day-1)',
    'turnover': '地上部周轉(days)', 'AB': '地上乾(g100cm-2)', 'BB': '地下乾(g100cm-2)',
    'shootAB': '地上每株(g)', 'shootBB': '地下每株(g)', 'RS': '根莖比', 'periphyton': '附生藻(mg shoot-1)',
    'DIN': 'DIN (μM)', 'DIP': 'DIP (μM)', 'SalT': 'Salinity'}

# --- Read raw station sheets
X = pd.read_excel(S + 'KT_seagrass_lin.xlsx', sheet_name=None)
st = X['T_NO_W'].rename(columns={'測站': 'station'})
env = X['環境因子Mean'].rename(columns={'測站': 'station', 'seasonⅠ': 'season'})
ty = X['NO_W_typhoon'].rename(columns={'測站': 'station'})
bad = ~ty.season.isin(SEAS)
assert bad.sum() == 1 and str(ty.loc[bad, 'Time'].iloc[0])[:10] == '2006-10-06'
ty.loc[bad, 'season'] = 'Autumn'; ty.loc[bad, 'month'] = 10
big = pd.read_excel(S + 'T_NO_W_season.xlsx', sheet_name='原始大表')


# --- Month -> season aggregation
def seasonal(df, col, how='month'):
    d = df[df.station.isin(SITES)]
    if how == 'month':
        return d.groupby(['year', 'season', 'month'])[col].mean().groupby(['year', 'season']).mean()
    return d.groupby(['year', 'season'])[col].mean()


# --- Season grid
grid = big[['year', 'seasonⅠ']].rename(columns={'seasonⅠ': 'season'}).copy()
grid['year'] = grid.year.astype(int)
grid['sidx'] = grid.season.map({s: i + 1 for i, s in enumerate(SEAS)})
grid['t'] = np.arange(len(grid))
key = pd.MultiIndex.from_frame(grid[['year', 'season']])
win = grid.year.between(2001, 2021).values
out = grid.copy()


# --- Seasonal values and anomalies
def add(name, ser):
    v = ser.reindex(key).values.astype(float)
    out[name] = v
    clim = pd.Series(np.where(win, v, np.nan)).groupby(out.season.values).transform('mean').values
    out[name + '_anom'] = np.where(win, v - clim, np.nan)


for k, c in ATTR.items():
    add(k, seasonal(st, c))
add('Sal', seasonal(env, 'Salinity'))


# --- Salinity interpolation (reference only)
def interp_same_season(a):
    a = pd.Series(a.copy())
    res = a.copy()
    for s in SEAS:
        m = (out.season == s).values & win
        idx = np.where(m)[0]
        res.iloc[idx] = a.iloc[idx].interpolate(limit_area='inside').values
    return res.values


out['Sal_anom_interp'] = interp_same_season(out['Sal_anom'])

# --- Typhoon-excluded series
add('AB_ty', seasonal(ty, 'aboveground.biomass', how='pooled'))
add('cover_ty', seasonal(ty, '覆蓋度(%)', how='pooled'))
add('Sal_ty', seasonal(ty, 'Salinity', how='pooled'))

# --- Climate indices
for k, c in {'PMM': 'PMM0', 'ONI': 'ONI0', 'CPENSO': 'CPENSO0', 'NINO4': 'NINO40',
             'TX_anom': 'TX距平0', 'PP_anom': 'PP距平0'}.items():
    out[k] = big[c].values
out['DIN_anom_shift16'] = pd.Series(out['DIN_anom']).shift(-16).values
out['DIP_anom_shift16'] = pd.Series(out['DIP_anom']).shift(-16).values
out['Sal_anom_bigtable'] = big['Salt距平0'].values

# --- Save seasonal table
out.to_csv(RP.DERIVED / f'season_{SITES_N}site_1997_2024.csv', index=False)

# --- Annual table
ann = out[win].groupby('year')[[k for k in ATTR] + ['AB_anom']].mean()
yr = pd.read_excel(S + 'T_NO_W_year.xlsx')
yr = yr[yr.year.notna()].assign(year=lambda d: d.year.astype(int)).set_index('year')
ann['PMMANN0'] = yr['PMMANN0'].reindex(ann.index)
ann.to_csv(RP.DERIVED / f'annual_{SITES_N}site_2001_2021.csv')

# --- Station rows for Fig. 4
ta = X['T_all']
rows = ta[ta.station.isin(SITES)][['Time', 'year', 'season', 'station', '地上乾(g100cm-2)', '覆蓋度(%)']]
rows.rename(columns={'地上乾(g100cm-2)': 'AB', '覆蓋度(%)': 'cover'}).to_csv(RP.DERIVED / f'station_rows_AB_{SITES_N}site.csv', index=False)


# --- Validation against the authors' sheets
def validate():
    rep = []
    o = pd.read_excel(S + 'T_NO_W_season.xlsx', sheet_name='original')
    oo = out[win].reset_index(drop=True)
    pairs = {'AB': '地上乾(g100cm-2)', 'AB_anom': '地上乾距平', 'BB': '地下乾', 'BB_anom': '地下乾距平',
             'cover': '覆蓋度(%)', 'cover_anom': '覆蓋度距平', 'density': '目測株數100cm-2',
             'canopy': '庇護高度(cm)', 'leafprod': '葉生產力(mg.shoot-1.day-1)',
             'relleafprod': '相對葉生產力(mg.g-1.day-1)', 'turnover': '地上部周轉(days)',
             'shootAB': '地上每株(g)', 'shootBB': '地下每株(g)', 'RS': '根莖比', 'periphyton': '附生藻(mg.shoot-2)',
             'DIN': 'DIN.(μM)', 'DIP': 'DIP.(μM)', 'SalT': 'Salinity'}
    for a, b in pairs.items():
        d = oo[a] - o[b]
        rep.append(('T_NO_W_season/original', a, b, float(d.abs().max()), int(d.notna().sum()),
                    int((oo[a].isna() != o[b].isna()).sum())))
    for a, b in {'AB': '地上乾(g100cm-2)', 'AB_anom': '地上乾距平', 'BB': '地下乾', 'BB_anom': '地下乾diff',
                 'cover': 'cover', 'cover_anom': 'coverdiff', 'Sal_anom_interp': 'Salt距平0',
                 'DIN_anom_shift16': 'DIN距平', 'DIP_anom_shift16': 'DIP距平'}.items():
        d = out[a] - big[b]
        rep.append(('T_NO_W_season/原始大表', a, b, float(d[win].abs().max()), int(d[win].notna().sum()),
                    int((out[a][win].isna() != big[b][win].isna()).sum())))
    gh = pd.read_excel(RP.RAW / 'seagrass_all_data_github.xlsx', sheet_name='climate_raw_master')
    d = out['Sal_anom'] - gh['sal_anom0']
    rep.append(('GitHub climate_raw_master', 'Sal_anom', 'sal_anom0', float(d[win].abs().max()), int(d[win].notna().sum()),
                int((out['Sal_anom'][win].isna() != gh['sal_anom0'][win].isna()).sum())))
    tyb = pd.read_excel(S + 'T_NO_W_season.xlsx', sheet_name='颱風大表')
    for a, b in {'AB_ty': '地上乾(g100cm-2)', 'AB_ty_anom': '地上乾距平', 'cover_ty_anom': '覆蓋度距平', 'Sal_ty': 'Salinity'}.items():
        d = out[a] - tyb[b]
        rep.append(('T_NO_W_season/颱風大表', a, b, float(d[win].abs().max()), int(d[win].notna().sum()),
                    int((out[a][win].isna() != tyb[b][win].isna()).sum())))
    ph = pd.read_excel(S + 'PMM相位.xlsx', sheet_name='season')
    ph = ph[ph.year.notna()].reset_index(drop=True)
    for a, b in {'AB_ty_anom': '地上乾距平', 'DIN_anom_shift16': 'DIN距平', 'DIP_anom_shift16': 'DIP距平'}.items():
        m = ph.merge(out[['year', 'season', a]], on=['year', 'season'], how='left')
        mm = m[m.year.between(2001, 2021)]
        d = mm[a] - mm[b]
        rep.append(('PMM相位/season', a, b, float(d.abs().max()), int(d.notna().sum()), int((mm[a].isna() != mm[b].isna()).sum())))
    yrt = yr.rename(columns={'cover': 'cover', 'density': 'density', 'canopy height': 'canopy',
                             'leaf productivity': 'relleafprod', 'relative leaf productivity': 'leafprod',
                             'aboveground cycle': 'turnover', 'aboveground biomass': 'AB',
                             'underground biomass': 'BB', 'aboveground weight per grass': 'shootAB',
                             'underground weight per grass': 'shootBB', 'root-stem ratio': 'RS',
                             'epiphytic algae': 'periphyton'})
    for a in ['cover', 'density', 'canopy', 'leafprod', 'relleafprod', 'turnover', 'AB', 'BB', 'shootAB', 'shootBB', 'RS', 'periphyton']:
        d = ann[a] - yrt[a].reindex(ann.index)
        rep.append(('T_NO_W_year (annual)', a, a, float(d.abs().max()), int(d.notna().sum()),
                    int((ann[a].isna() != yrt[a].reindex(ann.index).isna()).sum())))
    r = pd.DataFrame(rep, columns=['reference', 'rebuilt_col', 'reference_col', 'max_abs_diff', 'n_compared', 'n_nan_mismatch'])
    (RP.RESULTS / 'composites').mkdir(exist_ok=True); r.to_csv(RP.RESULTS / 'composites' / 'A0_validation_5site.csv', index=False)
    print(r.to_string())


# --- Run
if SITES_N == 5:
    validate()
print('saved', SITES_N, 'site; sites =', SITES)
