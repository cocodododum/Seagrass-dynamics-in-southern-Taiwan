# Imputation helpers: data loading, state-space models, correlation statistics
import numpy as np, pandas as pd
from scipy import stats, optimize

import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from cfg import DATA, RES, RP

# --- Settings
SEED = 20261109
SEASONS = ['Winter', 'Spring', 'Summer', 'Autumn']
RAW = RP.RAW / 'KT_seagrass_lin.xlsx'
TNOW = RP.RAW / 'T_NO_W_season.xlsx'


# --- Data loading
def load_full():
    d = pd.read_csv(DATA)
    d['lab'] = d.year.astype(str) + ' ' + d.season
    return d


def window(d, lo=2001, hi=2021):
    return (d.year >= lo) & (d.year <= hi)


# --- State-space model (StructTS-style)
def make_model(kind, x):
    xm = x[0] if not np.isnan(x[0]) else np.nanmean(x)
    if kind == 'level':
        T = np.array([[1.]]); Z = np.array([1.]); a = np.array([xm]); nq = 1
    elif kind == 'trend':
        T = np.array([[1., 1.], [0., 1.]]); Z = np.array([1., 0.]); a = np.array([xm, 0.]); nq = 2
    elif kind == 'BSM':
        T = np.zeros((5, 5)); T[0, :2] = [1, 1]; T[1, 1] = 1; T[2, 2:5] = -1; T[3, 2] = 1; T[4, 3] = 1
        Z = np.array([1., 0., 1., 0., 0.]); a = np.array([xm, 0, 0, 0, 0.]); nq = 3
    else:
        raise ValueError(kind)
    return dict(T=T, Z=Z, a0=a, nq=nq, p=len(a))


def system(m, par, vx):
    p = m['p']; V = np.zeros((p, p))
    for i in range(m['nq']):
        idx = i if i < 2 else 2
        V[idx, idx] = par[i] * vx
    h = par[m['nq']] * vx
    P0 = np.full((p, p), 1e6 * vx)
    return V, h, P0


# --- Kalman filter and smoother
def kfilter(y, T, Z, V, h, a0, P0):
    n, p = len(y), len(a0)
    a = a0.copy(); P = P0.copy()
    ap = np.zeros((n, p)); Pp = np.zeros((n, p, p)); v = np.full(n, np.nan); F = np.full(n, np.nan)
    K = np.zeros((n, p)); ssq = 0.; slog = 0.; nu = 0
    for t in range(n):
        a = T @ a; P = T @ P @ T.T + V
        ap[t] = a; Pp[t] = P
        if not np.isnan(y[t]):
            M = P @ Z; g = h + Z @ M; r = y[t] - Z @ a
            v[t] = r; F[t] = g; K[t] = M / g
            ssq += r * r / g; slog += np.log(g); nu += 1
            a = a + M * r / g; P = P - np.outer(M, M) / g
    return dict(ap=ap, Pp=Pp, v=v, F=F, K=K, nll=0.5 * (ssq + slog) / nu, nu=nu)


def ksmooth(y, T, Z, V, h, a0, P0, f=None):
    if f is None:
        f = kfilter(y, T, Z, V, h, a0, P0)
    n, p = f['ap'].shape
    r = np.zeros(p); N = np.zeros((p, p)); alpha = np.zeros((n, p)); Valpha = np.zeros((n, p, p))
    for t in range(n - 1, -1, -1):
        if not np.isnan(y[t]):
            Lp = np.eye(p) - np.outer(f['K'][t], Z)
            r = Z * f['v'][t] / f['F'][t] + Lp.T @ r
            N = np.outer(Z, Z) / f['F'][t] + Lp.T @ N @ Lp
        alpha[t] = f['ap'][t] + f['Pp'][t] @ r
        Valpha[t] = f['Pp'][t] - f['Pp'][t] @ N @ f['Pp'][t]
        r = T.T @ r; N = T.T @ N @ T
    return alpha, Valpha


# --- Model fitting and simulation
def fit_structts(y, kind, starts=None):
    m = make_model(kind, y); vx = np.nanvar(y, ddof=1) / 100
    k = m['nq'] + 1

    def nll(par):
        if np.all(par == 0):
            return 1000.
        V, h, P0 = system(m, par, vx)
        return kfilter(y, m['T'], m['Z'], V, h, m['a0'], P0)['nll']

    if starts is None:
        rng = np.random.default_rng(SEED)
        starts = [np.ones(k) * s for s in (0.1, 1, 10, 100)] + [rng.exponential(10, k) for _ in range(12)]
    best = None
    for s0 in starts:
        res = optimize.minimize(nll, s0, method='L-BFGS-B', bounds=[(0, None)] * k)
        if best is None or res.fun < best.fun:
            best = res
    par = best.x
    V, h, P0 = system(m, par, vx)
    return dict(kind=kind, m=m, par=par, vx=vx, V=V, h=h, P0=P0, nll=best.fun,
                coef=par * vx)


def smooth_signal(y, fit):
    m = fit['m']
    alpha, Va = ksmooth(y, m['T'], m['Z'], fit['V'], fit['h'], m['a0'], fit['P0'])
    sig = alpha @ m['Z']
    sig_var = np.einsum('i,tij,j->t', m['Z'], Va, m['Z'])
    return sig, sig_var


def sim_smoother_draw(y, fit, rng):
    m = fit['m']; T, Z, V, h, P0 = m['T'], m['Z'], fit['V'], fit['h'], fit['P0']
    n, p = len(y), m['p']
    a = rng.multivariate_normal(m['a0'], P0 + 1e-12 * np.eye(p), method='svd')
    ysim = np.zeros(n); asim = np.zeros((n, p))
    for t in range(n):
        a = T @ a + rng.multivariate_normal(np.zeros(p), V + 1e-14 * np.eye(p), method='svd')
        asim[t] = a; ysim[t] = Z @ a + rng.normal(0, np.sqrt(h))
    miss = np.isnan(y)
    ysim_obs = ysim.copy(); ysim_obs[miss] = np.nan
    al_hat, _ = ksmooth(y, T, Z, V, h, m['a0'], P0)
    al_sim, _ = ksmooth(ysim_obs, T, Z, V, h, m['a0'], P0)
    out = y.copy()
    out[miss] = (al_hat[miss] @ Z) + (ysim[miss] - al_sim[miss] @ Z)
    return out


def simulate_series(fit, n, rng, a0=None):
    m = fit['m']; T, Z, V, h = m['T'], m['Z'], fit['V'], fit['h']; p = m['p']
    a = m['a0'].copy() if a0 is None else a0.copy()
    out = np.zeros(n)
    for t in range(n):
        a = T @ a + rng.multivariate_normal(np.zeros(p), V + 1e-14 * np.eye(p), method='svd')
        out[t] = Z @ a + rng.normal(0, np.sqrt(h))
    return out


# --- Correlation statistics
def acf(x, nlag):
    x = pd.Series(x)
    return np.array([x.autocorr(j) if j > 0 else 1.0 for j in range(nlag + 1)])


def neff_pyper(x, y):
    x = pd.Series(np.asarray(x, float)); y = pd.Series(np.asarray(y, float))
    ok = x.notna() & y.notna(); N = ok.sum()
    xs = x.where(ok); ys = y.where(ok)
    J = max(1, int(N // 5)); s = 0.
    for j in range(1, J + 1):
        rx = xs.autocorr(j); ry = ys.autocorr(j)
        if np.isfinite(rx) and np.isfinite(ry):
            s += (N - j) / N * rx * ry
    inv = 1 / N + 2 / N * s
    return float(min(N, max(4, 1 / inv))) if inv > 0 else float(N)


def corr_stats(x, y, extra_k=0):
    x = np.asarray(x, float); y = np.asarray(y, float); ok = ~np.isnan(x) & ~np.isnan(y)
    r = np.corrcoef(x[ok], y[ok])[0, 1]; n = ok.sum(); ne = neff_pyper(x, y)
    se = 1 / np.sqrt(ne - 3 - extra_k); z = np.arctanh(r)
    dfree = ne - 2 - extra_k; tt = r * np.sqrt(dfree / (1 - r * r))
    return dict(r=r, n=int(n), neff=ne, lo=np.tanh(z - 1.96 * se), hi=np.tanh(z + 1.96 * se),
                p=2 * stats.t.sf(abs(tt), dfree), p_naive=stats.pearsonr(x[ok], y[ok])[1])


def resid_on(y, Xs):
    X = np.column_stack([np.ones(len(y))] + list(Xs))
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return y - X @ b


# --- Rubin's rules
def rubin_scalar(q, u):
    q = np.asarray(q); u = np.asarray(u); M = len(q)
    qbar = q.mean(); ubar = u.mean(); B = q.var(ddof=1); Tv = ubar + (1 + 1 / M) * B
    lam = (1 + 1 / M) * B / Tv if Tv > 0 else 0.
    df_old = (M - 1) / lam ** 2 if lam > 0 else np.inf
    return dict(qbar=qbar, ubar=ubar, B=B, T=Tv, fmi=lam, df=df_old)
