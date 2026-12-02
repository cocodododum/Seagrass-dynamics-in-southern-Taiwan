# Fig. 5a-d: correlation maps of SST and OLR with AB and PMM (python fig5ad.py 0.05)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import numpy as np, pandas as pd, xarray as xr, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, cartopy.crs as ccrs, cartopy.feature as cf, cartopy.mpl.ticker as ct
from scipy import stats
import sys

# --- Settings
PTH = float(sys.argv[1]) if len(sys.argv) > 1 else 0.10
DOT = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
Y0, Y1 = 2001, 2019

# --- Load annual series and gridded data
d = pd.read_csv(RP.RESULTS / 'composites' / 'Fig5e_data_4site.csv').set_index('year').reindex(range(Y0, Y1 + 1))
ab, pmm = d.AB_annual_z.values, d.PMMANN0.values
S = np.load(RP.GRID / 'oisst_annual_1deg_2001_2020.npz')
sst = S['sst'][:Y1 - Y0 + 1]; slat, slon = S['lat'], S['lon']
o = xr.open_dataset(RP.GRID / 'NOAA-OLR-mon-197406-202012.nc')
oy = o.olr.sel(time=slice(str(Y0), str(Y1))).groupby('time.year').mean('time')
olr = oy.values; olat, olon = o.lat.values, o.lon.values

# --- Grid-point correlations
def corr(x, F):
    ok = np.isfinite(x); x = x[ok]; F = F[ok]; n = len(x)
    xa = (x - x.mean()) / x.std(); Fa = F - F.mean(0); sd = F.std(0)
    r = np.einsum('t,tij->ij', xa, Fa) / n / np.where(sd > 0, sd, np.nan)
    t = r * np.sqrt((n - 2) / (1 - r ** 2)); p = 2 * stats.t.sf(np.abs(t), n - 2)
    return r, p, n
P = {'a': corr(ab, sst), 'c': corr(pmm, sst), 'b': corr(ab, olr), 'd': corr(pmm, olr)}
print({k: v[2] for k, v in P.items()})

# --- Figure
fig = plt.figure(figsize=(13, 6.4))
lev = np.linspace(-1, 1, 21); cmap = plt.get_cmap('RdBu_r')
pos = {'a': (0, 0), 'b': (0, 1), 'c': (1, 0), 'd': (1, 1)}
ttl = {'a': ('(a) Aboveground biomass', 'SST'), 'b': ('(b) Aboveground biomass', 'OLR'), 'c': ('(c) PMM', 'SST'), 'd': ('(d) PMM', 'OLR')}
for k in 'abcd':
    r, p, n = P[k]; lat, lon = (slat, slon) if k in 'ac' else (olat, olon)
    i, j = pos[k]
    ax = fig.add_axes([0.04 + 0.48 * j, 0.55 - 0.42 * i, 0.44, 0.38], projection=ccrs.PlateCarree(central_longitude=180))
    ax.set_extent([60, 330, -50, 50], crs=ccrs.PlateCarree())
    cs = ax.contourf(lon, lat, r, lev, cmap=cmap, extend='both', transform=ccrs.PlateCarree())
    LO, LA = np.meshgrid(lon, lat); st = 3 if k in 'ac' else 1
    m = (p < PTH)[::st, ::st]
    ax.scatter(LO[::st, ::st][m], LA[::st, ::st][m], s=DOT, c='k', transform=ccrs.PlateCarree(), linewidths=0)
    ax.add_feature(cf.LAND, facecolor='white', zorder=2) if k in 'ac' else None
    ax.coastlines(lw=0.5, zorder=3)
    ax.set_xticks(np.arange(60, 331, 60), crs=ccrs.PlateCarree()); ax.set_yticks([-30, 0, 30], crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(ct.LongitudeFormatter()); ax.yaxis.set_major_formatter(ct.LatitudeFormatter()); ax.tick_params(labelsize=8)
    ax.set_title(ttl[k][0] + f'  (n = {n})', loc='left', fontsize=11, fontweight='bold'); ax.set_title(ttl[k][1], loc='right', fontsize=11, fontweight='bold')
cax = fig.add_axes([0.3, 0.06, 0.4, 0.025]); cb = fig.colorbar(cs, cax=cax, orientation='horizontal', ticks=np.arange(-1, 1.01, 0.2))
cb.set_label('Correlation coefficient', fontsize=10); cb.ax.tick_params(labelsize=8)
fig.savefig(RP.FIGURES / f'fig5ad_p{PTH:.2f}.png', dpi=300, bbox_inches='tight')

# --- Regional means for the text
def regmean(r, lat, lon, la, lo):
    LA_, LO_ = np.meshgrid(lat, lon, indexing='ij'); m = (LA_ >= la[0]) & (LA_ <= la[1]) & (LO_ >= lo[0]) & (LO_ <= lo[1]); return np.nanmean(r[m]).round(2)
for k, (la, lo, nm) in {'a': ((0, 30), (110, 160), 'W Pacific 0-30N 110-160E'), 'c': ((10, 30), (200, 240), 'NE Pacific 10-30N 160-120W'),
                        'a2': ((10, 30), (200, 240), 'NE Pacific')}.items():
    kk = k[0]; r = P[kk][0]; print(kk, nm, regmean(r, slat, slon, la, lo))
