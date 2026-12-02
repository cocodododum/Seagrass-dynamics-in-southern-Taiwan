# Out-of-sample validation (Tables S7, S16, S17)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd
from scipy import stats
from f_lib import *

# --- Settings
CTRLS = {'ONI': ['ONI'], 'CP': ['CPENSO'], 'ONI+CP': ['ONI', 'CPENSO']}


# --- Prepare targets and predictors
def prep(n):
    d = load(n)
    T0 = int(d.t[(d.year == 2001) & (d.sidx == 1)].iloc[0]); TE = int(d.t[(d.year == 2021) & (d.sidx == 4)].iloc[0])
    TS = int(d.t[(d.year == 2011) & (d.sidx == 1)].iloc[0])
    win = (d.t >= T0) & (d.t <= TE)
    clim = d[win].groupby('sidx').AB.mean()
    d['AB_imp_raw'] = d.AB_anom_imp + d.sidx.map(clim)
    for v, nm in [('PMM', 'PMMo'), ('ONI', 'ONIo'), ('CPENSO', 'CPENSOo')]:
        M = pd.concat([d[v].shift(k) for k in range(4)], axis=1)
        d[nm] = M.mean(axis=1).where(M.notna().all(axis=1))
    return d, T0, TE, TS, win


# --- Model set
MODELS = {'AR': []}
for c, cv in CTRLS.items():
    MODELS[f'AR+{c}'] = cv
    MODELS[f'AR+{c}+PMM'] = cv + ['PMM']
    MODELS[f'AR+{c}o'] = [x + 'o' for x in cv]
    MODELS[f'AR+{c}o+PMMo'] = [x + 'o' for x in cv] + ['PMMo']
MODELS['AR+PMM'] = ['PMM']; MODELS['AR+PMMo'] = ['PMMo']


# --- Expanding-window forecasts
def ols(X, y):
    A = np.column_stack([np.ones(len(X)), X]); return np.linalg.lstsq(A, y, rcond=None)[0]


def run(d, T0, TE, TS, win, target, h, recursive):
    t_idx = d.t.values
    rows = []
    for t in range(TS, TE + 1):
        o = t - h
        if recursive:
            lev = d.AB_imp_raw if target == 'imputed' else d.AB
            cl = d[(d.t >= T0) & (d.t <= o)].groupby('sidx').AB.mean()
            y = (lev - d.sidx.map(cl)).where(win)
        else:
            y = (d.AB_anom_imp if target == 'imputed' else d.AB_anom).where(win)
        Ylag = {j: y.shift(j).values for j in range(h, h + 4)}
        tr = np.array([i for i in y.dropna().index if T0 <= i <= o])
        best, ba = 1, np.inf
        for p in range(1, 5):
            Xm = np.column_stack([Ylag[h + j] for j in range(p)])[tr]; yy = y.values[tr]
            k = ~np.isnan(Xm).any(1)
            pmax_rows = ~np.isnan(np.column_stack([Ylag[h + j] for j in range(4)])[tr]).any(1)
            k = pmax_rows
            b = ols(Xm[k], yy[k]); e = yy[k] - np.column_stack([np.ones(k.sum()), Xm[k]]) @ b
            aic = k.sum() * np.log(e @ e / k.sum()) + 2 * (p + 1)
            if aic < ba:
                best, ba = p, aic
        p = best
        same = tr[(d.sidx.values[tr] == d.sidx.values[t])]
        clim_fc = np.nanmean(y.values[same])
        for m, xs in MODELS.items():
            cols = [Ylag[h + j] for j in range(p)] + [d[v].shift(h).values for v in xs]
            Xall = np.column_stack(cols)
            Xtr, ytr = Xall[tr], y.values[tr]
            k = ~np.isnan(Xtr).any(1)
            f = np.nan
            if not np.isnan(Xall[t]).any():
                b = ols(Xtr[k], ytr[k]); f = b[0] + Xall[t] @ b[1:]
            rows.append(dict(t=t, model=m, yhat=f, y=y.values[t], p=p, clim=clim_fc))
    return pd.DataFrame(rows)


# --- Diebold-Mariano and Clark-West tests
def lrv(dd, L, kern):
    dd = dd - dd.mean(); n = len(dd); v = dd @ dd / n
    for k in range(1, L + 1):
        w = 1.0 if kern == 'rect' else 1 - k / (L + 1)
        v += 2 * w * (dd[k:] @ dd[:-k]) / n
    return v


def dm(ea, eb, h, kern):
    dd = ea ** 2 - eb ** 2; n = len(dd); v = lrv(dd, h - 1, kern)
    if v <= 0:
        v = lrv(dd, h - 1, 'bart')
    s = dd.mean() / np.sqrt(v / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return 2 * stats.t.sf(abs(s), n - 1)


def cw(ea, eb, fa, fb, h):
    f = ea ** 2 - (eb ** 2 - (fa - fb) ** 2); n = len(f)
    return stats.t.sf(f.mean() / np.sqrt(lrv(f, h - 1, 'bart') / n), n - 1)


# --- Model comparisons
COMPS = [('AR', 'AR+PMM', 'none', 'single-lead', True), ('AR', 'AR+PMMo', 'none', 'origin-available PMM mean', True)]
for c in CTRLS:
    COMPS += [(f'AR+{c}', f'AR+{c}+PMM', c, 'single-lead', True), (f'AR+{c}o', f'AR+{c}o+PMMo', c, 'origin-available PMM mean', True),
              (f'AR+{c}', 'AR+PMM', c, 'single-lead, non-nested (control vs PMM)', False),
              (f'AR+{c}o', 'AR+PMMo', c, 'origin mean, non-nested (control vs PMM)', False)]

# --- Run and save
if __name__ == '__main__':
    out, fc, r2 = [], [], []
    for n in (4, 5):
        d, T0, TE, TS, win = prep(n)
        rng = np.random.default_rng(SEED + 40 + n)
        for target in ('imputed', 'non-imputed'):
            for recursive in (True, False):
                for h in (1, 4):
                    R = run(d, T0, TE, TS, win, target, h, recursive)
                    tag = dict(sites=n, target=target, climatology='recursive (MAIN)' if recursive else 'fixed 2001-2021 (SENS)', h=h)
                    fc.append(R.assign(**tag))
                    Wf = R.pivot(index='t', columns='model', values='yhat'); y = R.drop_duplicates('t').set_index('t').y
                    cl = R.drop_duplicates('t').set_index('t').clim
                    for m in MODELS:
                        k = Wf[m].notna() & y.notna()
                        r2.append(dict(**tag, model=m, n=int(k.sum()), MSE=np.mean((y[k] - Wf[m][k]) ** 2),
                                       OOS_R2_vs_clim=1 - np.sum((y[k] - Wf[m][k]) ** 2) / np.sum((y[k] - cl[k]) ** 2)))
                    for a, b, ctrl, kind, nested in COMPS:
                        k = Wf[a].notna() & Wf[b].notna() & y.notna()
                        ea, eb = (y[k] - Wf.loc[k, a]).values, (y[k] - Wf.loc[k, b]).values
                        nn = len(ea)
                        bs = [np.sum(eb[i] ** 2) / np.sum(ea[i] ** 2) for i in (mbb_idx(nn, 4, rng) for _ in range(2000))]
                        out.append(dict(**tag, control=ctrl, predictor=kind, benchmark=a, model=b, nested=nested, n=nn,
                                        MSE_ratio=np.mean(eb ** 2) / np.mean(ea ** 2), ratio_lo=np.percentile(bs, 2.5), ratio_hi=np.percentile(bs, 97.5),
                                        p_CW_onesided=cw(ea, eb, Wf.loc[k, a].values, Wf.loc[k, b].values, h) if nested else np.nan,
                                        p_DM_HLN_bartlett=dm(ea, eb, h, 'bart'), p_DM_HLN_rect=dm(ea, eb, h, 'rect'),
                                        OOS_R2_bench=1 - np.sum(ea ** 2) / np.sum((y[k] - cl[k]) ** 2),
                                        OOS_R2_model=1 - np.sum(eb ** 2) / np.sum((y[k] - cl[k]) ** 2)))
    O = pd.DataFrame(out)
    O.insert(1, 'role', np.where((O.target == 'imputed') & O.climatology.str.startswith('recursive'), 'MAIN',
                                 'SENSITIVITY'))
    O.to_csv(f'{F}/results/step4_oos_tests.csv', index=False)
    pd.concat(fc).to_csv(f'{F}/results/step4_oos_forecasts.csv', index=False)
    pd.DataFrame(r2).to_csv(f'{F}/results/step4_oos_model_metrics.csv', index=False)
    pd.set_option('display.width', 250)
    show = O[O.nested & O.control.isin(['none', 'ONI'])]
    print(show[['sites', 'target', 'climatology', 'h', 'benchmark', 'model', 'n', 'MSE_ratio', 'ratio_lo', 'ratio_hi', 'p_CW_onesided',
                'p_DM_HLN_bartlett', 'p_DM_HLN_rect', 'OOS_R2_model']].round(3).to_string())
