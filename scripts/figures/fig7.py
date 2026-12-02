# Fig. 7: regression maps of SSR, temperature and rainfall on the PMM (python fig7.py 0.05)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, cartopy.crs as ccrs
from scipy import stats

# --- Settings
PTH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
DOT = float(sys.argv[2]) if len(sys.argv) > 2 else 9.0

# --- Load data
pmm = pd.read_csv(RP.RESULTS / 'composites' / 'Fig5e_data_4site.csv').set_index('year').PMMANN0.reindex(range(2001, 2022)).values
assert np.isfinite(pmm).all(); pmm = (pmm - pmm.mean()) / pmm.std(ddof=1)
Z = np.load(RP.GRID / 'tccip_annual_2001_2021.npz')
S = np.load(RP.GRID / 'era5land_ssr_annual_2001_2021.npz')

# --- Grid-point regression
def reg(F):
    n = len(pmm); x = pmm - pmm.mean(); Fa = F - F.mean(0)
    b = np.einsum('t,tij->ij', x, Fa) / (x ** 2).sum()
    res = Fa - b[None] * x[:, None, None]; se = np.sqrt((res ** 2).sum(0) / (n - 2) / (x ** 2).sum())
    return -b, 2 * stats.t.sf(np.abs(b / se), n - 2)
P = [('(a) SSR', S['ssr'], S['lat'], S['lon'], np.linspace(-3, 3, 13), 'W m$^{-2}$', 'RdBu_r', 1),
     ('(b) Temperature', Z['temp'], Z['lat'], Z['lon'], np.linspace(-0.75, 0.75, 13), '°C', 'RdBu_r', 10),
     ('(c) Rainfall', Z['rain'], Z['lat'], Z['lon'], np.linspace(-1.5, 1.5, 13), 'mm day$^{-1}$', 'BrBG', 10)]

# --- Figure
fig = plt.figure(figsize=(12, 5.6))
for i, (tt, F, lat, lon, lev, unit, cm, st) in enumerate(P):
    b, p = reg(F)
    ax = fig.add_axes([0.03 + 0.33 * i, 0.17, 0.29, 0.75], projection=ccrs.PlateCarree())
    ax.set_extent([119.8, 122.2, 21.8, 25.4], crs=ccrs.PlateCarree())
    cs = ax.contourf(lon, lat, b, lev, cmap=cm, extend='both', transform=ccrs.PlateCarree())
    LO, LA = np.meshgrid(lon, lat); m = (p < PTH) & np.isfinite(b)
    ax.scatter(LO[::st, ::st][m[::st, ::st]], LA[::st, ::st][m[::st, ::st]], s=DOT, c='k', linewidths=0, transform=ccrs.PlateCarree())
    ax.coastlines('10m', lw=0.6)
    gl = ax.gridlines(draw_labels=True, lw=0.3, color='grey', xlocs=[120, 121, 122], ylocs=[22, 23, 24, 25]); gl.top_labels = gl.right_labels = False
    gl.xlabel_style = gl.ylabel_style = {'size': 8}
    ax.set_title(tt, loc='left', fontsize=12, fontweight='bold')
    cax = fig.add_axes([0.055 + 0.33 * i, 0.08, 0.24, 0.022]); cb = fig.colorbar(cs, cax=cax, orientation='horizontal')
    cb.set_label(unit, fontsize=9); cb.ax.tick_params(labelsize=7)
    sw = (LO > 120.6) & (LO < 121.0) & (LA > 21.9) & (LA < 22.3)
    print(tt, 'island mean', np.nanmean(b).round(3), 'south tip', np.nanmean(b[sw]).round(3), 'N/S halves', np.nanmean(b[LA > 23.5]).round(2), np.nanmean(b[LA <= 23.5]).round(2), 'stippled', round(np.nanmean(m[np.isfinite(b)]), 2))
fig.savefig(RP.FIGURES / f'Fig7_p{PTH:.2f}.png', dpi=300, bbox_inches='tight')
