# Shared statistics helpers
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import numpy as np, pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

# --- Settings
SEED = 20261109
F = str(RP.ROOT)
NSURR = 10000


# --- Data loading
def load(n):
    return pd.read_csv(RP.DERIVED / f'final_{n}site.csv').sort_values('t').reset_index(drop=True)


# --- Effective sample size
def ac(v, lag):
    s = pd.Series(np.asarray(v, float))
    return s.corr(s.shift(lag))


def _cap(ne, n, q):
    return float(min(max(ne, q + 4.0), n))


def neff_a(x, y, q=0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = int(np.sum(~np.isnan(x) & ~np.isnan(y)))
    f = ac(x, 1) * ac(y, 1)
    return _cap(n * (1 - f) / (1 + f), n, q)


def neff_b(x, y, q=0, J=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    n = int(ok.sum())
    xs, ys = np.where(ok, x, np.nan), np.where(ok, y, np.nan)
    J = J or n // 5
    s = 0.0
    for j in range(1, J + 1):
        a, b = ac(xs, j), ac(ys, j)
        if np.isfinite(a) and np.isfinite(b):
            s += (n - j) / n * a * b
    return _cap(1 / (1 / n + 2 / n * s), n, q)


# --- Correlation inference
def r_inf(r, ne, q=0):
    df = ne - 2 - q
    t = r * np.sqrt(df / (1 - r * r))
    p = 2 * stats.t.sf(abs(t), df)
    z, se = np.arctanh(r), 1 / np.sqrt(ne - 3 - q)
    return p, np.tanh(z - 1.96 * se), np.tanh(z + 1.96 * se)


# --- Phase-randomisation surrogates
def ebisuzaki(x, ns, rng):
    x = np.asarray(x, float); n = len(x)
    X = np.fft.rfft(x - x.mean()); amp = np.abs(X)
    ph = rng.uniform(0, 2 * np.pi, (ns, len(X)))
    S = amp * np.exp(1j * ph); S[:, 0] = 0
    if n % 2 == 0:
        S[:, -1] = amp[-1] * np.sqrt(2) * np.cos(ph[:, -1])
    return np.fft.irfft(S, n=n, axis=1) + x.mean()


def gapfree_segment(x):
    ok = ~np.isnan(x)
    i0 = int(np.argmax(ok)); i1 = len(x) - int(np.argmax(ok[::-1]))
    seg = pd.Series(x[i0:i1]).interpolate(limit_direction='both').values
    return i0, i1, seg


def resid_mat(Z, n):
    Z1 = np.column_stack([np.ones(n)] + ([Z] if Z is not None and np.size(Z) else []))
    return np.eye(n) - Z1 @ np.linalg.pinv(Z1)


def phase_p(xgrid, ygrid, Zgrid, r_obs, rng, ns=NSURR, resid=True):
    xgrid = np.asarray(xgrid, float); ygrid = np.asarray(ygrid, float)
    xsrc = xgrid
    if Zgrid is not None and resid:
        Zg0 = np.asarray(Zgrid, float).reshape(len(xgrid), -1)
        okxz = ~np.isnan(xgrid) & ~np.isnan(Zg0).any(axis=1)
        xsrc = np.full(len(xgrid), np.nan)
        xsrc[okxz] = resid_mat(Zg0[okxz], int(okxz.sum())) @ xgrid[okxz]
    i0, i1, seg = gapfree_segment(xsrc)
    sur = np.full((ns, len(xgrid)), np.nan)
    sur[:, i0:i1] = ebisuzaki(seg, ns, rng)
    ok = ~np.isnan(xgrid) & ~np.isnan(ygrid)
    if Zgrid is not None:
        Zg = np.asarray(Zgrid, float).reshape(len(xgrid), -1)
        ok &= ~np.isnan(Zg).any(axis=1)
        Z = Zg[ok]
    else:
        Z = None
    M = resid_mat(Z, int(ok.sum()))
    ry = M @ ygrid[ok]
    xs = sur[:, ok] @ M.T
    rs = xs @ ry / np.sqrt((xs ** 2).sum(1) * (ry ** 2).sum())
    return (1 + np.sum(np.abs(rs) >= abs(r_obs) - 1e-12)) / (1 + ns), (1 + np.sum(rs <= r_obs + 1e-12)) / (1 + ns)


# --- Partial correlation
def pcorr(y, x, Z=None):
    y, x = np.asarray(y, float), np.asarray(x, float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    if Z is not None:
        Z = np.asarray(Z, float).reshape(len(x), -1); ok &= ~np.isnan(Z).any(axis=1)
    M = resid_mat(Z[ok] if Z is not None else None, int(ok.sum()))
    ry, rx = M @ y[ok], M @ x[ok]
    r = float(ry @ rx / np.sqrt((ry @ ry) * (rx @ rx)))
    gy = np.full(len(y), np.nan); gy[ok] = ry
    gx = np.full(len(x), np.nan); gx[ok] = rx
    return r, int(ok.sum()), gx, gy


# --- Three inference variants (a), (b), (c)
def three_way(r, xg, yg, q, rng, Zg=None, xraw=None, yraw=None, ns=NSURR):
    na, nb = neff_a(xg, yg, q), neff_b(xg, yg, q)
    pa, loa, hia = r_inf(r, na, q)
    pb, lob, hib = r_inf(r, nb, q)
    pc2, pc1 = phase_p(xraw if xraw is not None else xg, yraw if yraw is not None else yg, Zg, r, rng, ns)
    return dict(neff_a=na, p_a=pa, lo_a=loa, hi_a=hia, neff_b=nb, p_b=pb, lo_b=lob, hi_b=hib,
                p_c=pc2, p_c_onesided_neg=pc1)


# --- Multiple-testing corrections
def bh(p):
    return multipletests(np.asarray(p, float), method='fdr_bh')[1]


def holm(p):
    return multipletests(np.asarray(p, float), method='holm')[1]


# --- Block bootstrap indices
def mbb_idx(n, L, rng):
    s = rng.integers(0, n - L + 1, int(np.ceil(n / L)))
    return (s[:, None] + np.arange(L)[None, :]).ravel()[:n]


def cbb_idx(n, L, rng):
    s = rng.integers(0, n, int(np.ceil(n / L)))
    return ((s[:, None] + np.arange(L)[None, :]) % n).ravel()[:n]


# --- Formatting
def f3(x):
    if pd.isna(x):
        return 'NA'
    return '<.001' if x < .001 else f'{x:.3f}'.replace('0.', '.', 1)
