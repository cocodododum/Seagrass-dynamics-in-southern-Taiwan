# Pathway (indirect-effect) analyses and stationarity tests (Tables 6, S15, S19, S20)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, warnings, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss
from f_lib import *

# --- Settings
warnings.filterwarnings('ignore')
NB = 5000
MEDS = {'Temp': 'TX_anom', 'Sal': 'Sal_anom', 'Rain': 'PP_anom'}
CC = {'ONI': ['ONIc14'], 'CP': ['CPc14'], 'ONI+CP': ['ONIc14', 'CPc14']}
CR = {'ONI': ['ONI'], 'CP': ['CPENSO'], 'ONI+CP': ['ONI', 'CPENSO']}


# --- Regression and bootstrap helpers
def batch_coef(y, X, idx):
    G = X[idx]; gy = y[idx]
    ok = ~(np.isnan(G).any(2) | np.isnan(gy))
    G = np.where(ok[..., None], G, 0.0); gy = np.where(ok, gy, 0.0)
    XtX = np.einsum('bri,brj->bij', G, G); Xty = np.einsum('bri,br->bi', G, gy)
    det_ok = (ok.sum(1) >= X.shape[1] + 5) & (np.abs(np.linalg.det(XtX)) > 1e-10)
    out = np.full((len(idx), X.shape[1]), np.nan)
    if det_ok.any():
        out[det_ok] = np.linalg.solve(XtX[det_ok], Xty[det_ok][..., None])[..., 0]
    return out


def ab_boot(D, ca, cb, idx):
    need = ['Y', 'X', 'M'] + sorted(set(ca + cb))
    A = D[need].values.astype(float)
    full_ok = ~np.isnan(A).any(1)
    Ag = np.where(full_ok[:, None], A, np.nan)
    G = pd.DataFrame(Ag, columns=need)
    one = np.ones(len(G))
    Xa = np.column_stack([one, G.X] + [G[c] for c in ca]); Xb = np.column_stack([one, G.M, G.X] + [G[c] for c in cb])
    a = batch_coef(G.M.values, Xa, idx)[:, 1]; b = batch_coef(G.Y.values, Xb, idx)[:, 1]
    v = a * b
    return v[~np.isnan(v)]


def boot_summ(bs, pre=''):
    lo, hi = np.percentile(bs, [2.5, 97.5]); lo9, hi9 = np.percentile(bs, [5, 95])
    return {f'{pre}lo95': lo, f'{pre}hi95': hi, f'{pre}lo90': lo9, f'{pre}hi90': hi9,
            f'{pre}p': min(1.0, 2 * min(np.mean(bs <= 0), np.mean(bs >= 0))), f'{pre}nboot': len(bs)}


def point(D, ca, cb, hac=3):
    need = ['Y', 'X', 'M'] + sorted(set(ca + cb))
    G = D[need].dropna()
    ma = sm.OLS(G.M, sm.add_constant(G[['X'] + ca])).fit()
    mb = sm.OLS(G.Y, sm.add_constant(G[['M', 'X'] + cb])).fit()
    out = dict(n=len(G), a=ma.params['X'], b=mb.params['M'], c_prime=mb.params['X'])
    out['ab'] = out['a'] * out['b']
    se_n = np.sqrt(out['a'] ** 2 * mb.bse['M'] ** 2 + out['b'] ** 2 * ma.bse['X'] ** 2)
    out.update(sobel_se=se_n, sobel_p=2 * stats.norm.sf(abs(out['ab'] / se_n)))
    if hac:
        mah = sm.OLS(G.M, sm.add_constant(G[['X'] + ca])).fit(cov_type='HAC', cov_kwds={'maxlags': hac})
        mbh = sm.OLS(G.Y, sm.add_constant(G[['M', 'X'] + cb])).fit(cov_type='HAC', cov_kwds={'maxlags': hac})
        se = np.sqrt(out['a'] ** 2 * mbh.bse['M'] ** 2 + out['b'] ** 2 * mah.bse['X'] ** 2)
        out.update(a_p_hac=mah.pvalues['X'], b_p_hac=mbh.pvalues['M'], hac_sobel_se=se,
                   hac_sobel_p=2 * stats.norm.sf(abs(out['ab'] / se)),
                   hac_sobel_lo95=out['ab'] - 1.96 * se, hac_sobel_hi95=out['ab'] + 1.96 * se,
                   hac_sobel_lo90=out['ab'] - 1.645 * se, hac_sobel_hi90=out['ab'] + 1.645 * se)
    return out


# --- Model specifications
def specs():
    yield 'none', 'none', False, []
    yield 'AR', 'none', True, []
    for c in CC:
        yield 'control', c, False, c
        yield 'AR+control', c, True, c


# --- Data frame for one path
def frame9(d, W, med, j, ar, ctrl, ordered=False, diff=False):
    comp = lambda v, lo, hi: pd.concat([d[v].shift(k) for k in range(lo, hi + 1)], axis=1).pipe(
        lambda M: M.mean(axis=1).where(M.notna().all(axis=1)))
    lo, hi = (j + 1, j + 4) if ordered else (1, 4)
    D = pd.DataFrame({'Y': d.AB_anom, 'X': comp('PMM', lo, hi), 'M': d[MEDS[med]].shift(j)})
    cols = []
    if ctrl:
        for raw, nm in zip(CR[ctrl], CC[ctrl]):
            D[nm] = comp(raw, lo, hi); cols.append(nm)
    if ar:
        D['M1'] = d[MEDS[med]].shift(j + 1); D['Y1'] = d.AB_anom.shift(1)
    if diff:
        D = D.diff()
    ca = (['M1'] if ar else []) + cols; cb = (['Y1'] if ar else []) + cols
    return D[W].reset_index(drop=True), ca, cb


# --- Part A: nine paths
def part_a(n, d, W, rng):
    IDX = {L: np.stack([mbb_idx(84, L, rng) for _ in range(NB)]) for L in (4, 8, 12)}
    rows = []
    for variant, ordered, diff, Ls in [('main', False, False, (4, 8, 12)), ('exposure precedes mediator (SENS)', True, False, (8,)),
                                       ('first differences (SENS)', False, True, (8,))]:
        for spec, ctrl, ar, cset in specs():
            if diff and ar:
                continue
            for med in MEDS:
                for j in (0, 1, 2):
                    D, ca, cb = frame9(d, W, med, j, ar, cset if cset else None, ordered, diff)
                    r = dict(sites=n, variant=variant, spec=spec, control=ctrl, mediator=med, j=j, **point(D, ca, cb))
                    for L in Ls:
                        r.update(boot_summ(ab_boot(D, ca, cb, IDX[L]), f'mbb{L}_'))
                    rows.append(r)
    P = pd.DataFrame(rows)
    for key, g in P.groupby(['variant', 'spec', 'control']):
        for L in (4, 8, 12):
            if f'mbb{L}_p' in g and g[f'mbb{L}_p'].notna().all():
                P.loc[g.index, f'q_BH9_mbb{L}'] = bh(g[f'mbb{L}_p'].clip(lower=1 / (NB + 1)))
        P.loc[g.index, 'q_BH9_hac_sobel'] = bh(g.hac_sobel_p)
    for L in (4, 8, 12):
        P[f'excl0_95_mbb{L}'] = (P[f'mbb{L}_lo95'] > 0) | (P[f'mbb{L}_hi95'] < 0)
        P[f'excl0_90_mbb{L}_EXPLORATORY'] = (P[f'mbb{L}_lo90'] > 0) | (P[f'mbb{L}_hi90'] < 0)
    P['excl0_95_hac_sobel'] = (P.hac_sobel_lo95 > 0) | (P.hac_sobel_hi95 < 0)
    P['excl0_90_hac_sobel_EXPLORATORY'] = (P.hac_sobel_lo90 > 0) | (P.hac_sobel_hi90 < 0)
    return P


# --- Part B: 30-path grid
def part_b(n, d, W, rng):
    IDX = np.stack([mbb_idx(84, 8, rng) for _ in range(NB)])
    rows = []
    for med in ['Temp', 'Sal']:
        for i in range(1, 6):
            for j in range(1, i + 1):
                for spec, ctrl, ar, cset in specs():
                    D = pd.DataFrame({'Y': d.AB_anom, 'X': d.PMM.shift(i), 'M': d[MEDS[med]].shift(j), 'Y1': d.AB_anom.shift(1)})
                    cols = []
                    if cset:
                        for c in CR[cset]:
                            D[c] = d[c].shift(i); cols.append(c)
                    D = D[W].reset_index(drop=True)
                    cv = (['Y1'] if ar else []) + cols
                    pt = point(D, cv, cv, hac=0)
                    r = dict(sites=n, spec=spec, control=ctrl, mediator=med, i=i, j=j, **pt)
                    se = pt['sobel_se']
                    r.update(lo95=pt['ab'] - 1.96 * se, hi95=pt['ab'] + 1.96 * se, lo90=pt['ab'] - 1.645 * se, hi90=pt['ab'] + 1.645 * se)
                    r.update(boot_summ(ab_boot(D, cv, cv, IDX), 'mbb8_'))
                    rows.append(r)
    T = pd.DataFrame(rows)
    T['excl0_95_sobel'] = (T.lo95 > 0) | (T.hi95 < 0); T['excl0_90_sobel_EXPLORATORY'] = (T.lo90 > 0) | (T.hi90 < 0)
    T['excl0_95_mbb8'] = (T.mbb8_lo95 > 0) | (T.mbb8_hi95 < 0); T['excl0_90_mbb8_EXPLORATORY'] = (T.mbb8_lo90 > 0) | (T.mbb8_hi90 < 0)
    return T


# --- Part C: stationarity tests
def part_c(n, d, W):
    w = d[W].reset_index(drop=True)
    ser = {c: w[c] for c in ['AB_anom', 'AB_anom_imp', 'AB_ty_anom', 'BB_anom', 'cover_anom', 'PMM', 'ONI', 'CPENSO',
                             'PMMc14', 'ONIc14', 'CPc14', 'TX_anom', 'PP_anom', 'Sal_anom']}
    rows = []
    for nm, s in ser.items():
        for tag, v in (('level', s), ('first difference', s.diff())):
            lag1_grid = ac(v.values, 1)
            vv = v.dropna(); idx = vv.index.values
            segs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1); seg = max(segs, key=len)
            x = vv.loc[seg].values
            adf = adfuller(x, regression='c', autolag='AIC')
            try:
                kp = kpss(x, regression='c', nlags='auto')
            except Exception:
                kp = (np.nan, np.nan)
            rows.append(dict(sites=n, series=nm, transform=tag, n_window=int(v.notna().sum()), n_segment=len(x),
                             segment=f"{w.year[seg[0]]} {w.season[seg[0]]} - {w.year[seg[-1]]} {w.season[seg[-1]]}",
                             lag1_ac_grid=lag1_grid, lag4_ac_grid=ac(v.values, 4), lag8_ac_grid=ac(v.values, 8),
                             ADF_stat=adf[0], ADF_p=adf[1], KPSS_stat=kp[0], KPSS_p_bounded=kp[1],
                             verdict=('stationary (ADF rejects, KPSS does not)' if adf[1] < .05 and kp[1] > .05 else
                                      'non-stationary (ADF does not reject, KPSS rejects)' if adf[1] >= .05 and kp[1] <= .05 else 'ambiguous')))
    return pd.DataFrame(rows)


# --- Run and save
if __name__ == '__main__':
    pd.set_option('display.width', 250)
    A, B, C = [], [], []
    for n in (4, 5):
        d = load(n); W = d.year.between(2001, 2021).values
        rng = np.random.default_rng(SEED + 50 + n)
        A.append(part_a(n, d, W, rng)); B.append(part_b(n, d, W, rng)); C.append(part_c(n, d, W))
    A = pd.concat(A, ignore_index=True); B = pd.concat(B, ignore_index=True); C = pd.concat(C, ignore_index=True)
    A.to_csv(f'{F}/results/step5_pathways9.csv', index=False)
    B.to_csv(f'{F}/results/step5_table5_grid30.csv', index=False)
    C.to_csv(f'{F}/results/step5_stationarity.csv', index=False)
    cnt = A.groupby(['sites', 'variant', 'spec', 'control']).agg(
        n_paths=('ab', 'size'), excl0_95_L8=('excl0_95_mbb8', 'sum'), excl0_95_L4=('excl0_95_mbb4', 'sum'), excl0_95_L12=('excl0_95_mbb12', 'sum'),
        excl0_90_L8_EXPL=('excl0_90_mbb8_EXPLORATORY', 'sum'), BH9_q_lt05_L8=('q_BH9_mbb8', lambda q: int((q < .05).sum())),
        min_q_L8=('q_BH9_mbb8', 'min'), hac_sobel_95=('excl0_95_hac_sobel', 'sum'), hac_sobel_90_EXPL=('excl0_90_hac_sobel_EXPLORATORY', 'sum')).reset_index()
    cnt.to_csv(f'{F}/results/step5_pathways9_counts.csv', index=False)
    tc = B.groupby(['sites', 'spec', 'control']).agg(n=('ab', 'size'), sobel95=('excl0_95_sobel', 'sum'), sobel90_EXPL=('excl0_90_sobel_EXPLORATORY', 'sum'),
                                                     mbb95=('excl0_95_mbb8', 'sum'), mbb90_EXPL=('excl0_90_mbb8_EXPLORATORY', 'sum')).reset_index()
    tc.to_csv(f'{F}/results/step5_table5_grid30_counts.csv', index=False)
    print(cnt.to_string()); print(tc.to_string())
    print(A[(A.mediator == 'Sal') & (A.j == 2) & (A.spec == 'AR+control') & (A.control == 'ONI')][
        ['sites', 'variant', 'n', 'ab', 'mbb8_lo95', 'mbb8_hi95', 'mbb8_p', 'mbb4_lo95', 'mbb4_hi95', 'mbb12_lo95', 'mbb12_hi95', 'hac_sobel_p']].round(4).to_string())
    print(A[(A.mediator == 'Temp') & (A.j == 1) & (A.spec == 'AR+control') & (A.control == 'ONI') & (A.variant == 'main')][
        ['sites', 'n', 'ab', 'a', 'a_p_hac', 'b_p_hac', 'mbb8_lo95', 'mbb8_hi95']].round(4).to_string())
    print(C[C.sites == 4].round(3).to_string())
