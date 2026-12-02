# PMM beyond ENSO: partial correlations, Steiger tests, collinearity, dR2 and composite PMM (Tables S14, 5)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd, statsmodels.api as sm
from scipy import stats
from f_lib import *

# --- Settings
CTRL = {'ONI': ['ONI'], 'CP': ['CPENSO'], 'ONI+CP': ['ONI', 'CPENSO']}
CCOMP = {'ONI': ['ONIc14'], 'CP': ['CPc14'], 'ONI+CP': ['ONIc14', 'CPc14']}
NB = 5000


# --- Williams/Steiger test
def steiger(r12, r13, r23, n):
    z12, z13 = np.arctanh(r12), np.arctanh(r13); rm = (r12 + r13) / 2
    psi = r23 * (1 - 2 * rm ** 2) - 0.5 * rm ** 2 * (1 - 2 * rm ** 2 - r23 ** 2)
    c = psi / (1 - rm ** 2) ** 2
    Z = (z12 - z13) * np.sqrt(n - 3) / np.sqrt(2 - 2 * c)
    return 2 * stats.norm.sf(abs(Z))


# --- Variance inflation factor
def vif(D, col):
    others = [c for c in D.columns if c != col]
    if not others:
        return 1.0
    r2 = sm.OLS(D[col], sm.add_constant(D[others])).fit().rsquared
    return 1 / (1 - r2)


# --- Bootstrap partial correlation
def boot_pr(Y, X, Z, L, rng, nb=NB):
    n = len(Y); A = np.column_stack([Y, X] + ([Z] if Z is not None else []))
    out = []
    for _ in range(nb):
        g = A[mbb_idx(n, L, rng)]; g = g[~np.isnan(g).any(axis=1)]
        if len(g) < 10:
            continue
        Zb = g[:, 2:] if g.shape[1] > 2 else None
        M = resid_mat(Zb, len(g)); a, b = M @ g[:, 0], M @ g[:, 1]
        den = np.sqrt((a @ a) * (b @ b))
        if den > 0:
            out.append(a @ b / den)
    return np.percentile(out, [2.5, 97.5])


# --- Run for one site set
def run(n):
    rng = np.random.default_rng(SEED + 30 + n)
    d = load(n); W = d.year.between(2001, 2021).values
    y = d.AB_anom.values[W]
    part, rev, stg, col, dr = [], [], [], [], []
    # --- Partial and reverse partial correlations
    for cname, cv in CTRL.items():
        for k in range(5):
            x = d.PMM.shift(k).values[W]
            Z = np.column_stack([d[c].shift(k).values[W] for c in cv])
            r, nn, gx, gy = pcorr(y, x, Z)
            res = three_way(r, gx, gy, len(cv), rng, Zg=Z, xraw=x, yraw=y)
            r0 = np.corrcoef(*[v[~np.isnan(gx)] for v in (x, y)])[0, 1]
            p_raw = phase_p(x, y, Z, r, rng, resid=False)[0]
            part.append(dict(sites=n, control=cname, lead=k, n=nn, r_partial=r, r_zero_order_same_sample=r0, **res,
                             p_c_rawPMM_SENS=p_raw))
            for j, c in enumerate(cv):
                other = [cc for cc in cv if cc != c]
                Zr = np.column_stack([x] + [d[o].shift(k).values[W] for o in other])
                xc = d[c].shift(k).values[W]
                rr, nr, gxr, gyr = pcorr(y, xc, Zr)
                resr = three_way(rr, gxr, gyr, Zr.shape[1], rng, Zg=Zr, xraw=xc, yraw=y)
                rev.append(dict(sites=n, control_set=cname, lead=k, variable=c, given='PMM' + ''.join('+' + o for o in other),
                                n=nr, r_partial=rr, **resr))
            D = pd.DataFrame({'y': y, 'y1': d.AB_anom.shift(1).values[W], 'P': x, **{c: d[c].shift(k).values[W] for c in cv}})
            for ar in (False, True):
                cc = cv + (['y1'] if ar else [])
                DD = D.dropna(subset=['y', 'P'] + cc)
                m0 = sm.OLS(DD.y, sm.add_constant(DD[cc])).fit(); m1 = sm.OLS(DD.y, sm.add_constant(DD[cc + ['P']])).fit()
                mh = sm.OLS(DD.y, sm.add_constant(DD[cc + ['P']])).fit(cov_type='HAC', cov_kwds={'maxlags': 3})
                dr.append(dict(sites=n, control=cname, lead=k, AB_lag1=ar, n=len(DD), R2_control=m0.rsquared, R2_full=m1.rsquared,
                               dR2=m1.rsquared - m0.rsquared, beta_PMM=m1.params['P'], p_F=m1.compare_f_test(m0)[1],
                               p_HAC=mh.pvalues['P'], HAC_lo=mh.conf_int().loc['P', 0], HAC_hi=mh.conf_int().loc['P', 1]))
            DD = D.dropna(subset=['y', 'P'] + cv)
            V = DD[['P'] + cv]
            col.append(dict(sites=n, control=cname, lead=k, n=len(DD), r_PMM_ONI=DD.P.corr(DD.ONI) if 'ONI' in cv else np.nan,
                            r_PMM_CP=DD.P.corr(DD.CPENSO) if 'CPENSO' in cv else np.nan,
                            r_ONI_CP=DD.ONI.corr(DD.CPENSO) if len(cv) == 2 else np.nan,
                            VIF_PMM=vif(V, 'P'), **{f'VIF_{c}': vif(V, c) for c in cv}))
    # --- Single-lead dR2
    for k in range(5):
        x = d.PMM.shift(k).values[W]
        na, nb_ = neff_a(x, y), neff_b(x, y)
        for other in ['ONI', 'CPENSO']:
            o = d[other].shift(k).values[W]
            ok = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(o)
            R3 = np.corrcoef(np.vstack([y[ok], x[ok], o[ok]]))
            stg.append(dict(sites=n, lead=k, other=other, n=int(ok.sum()), r_PMM=R3[0, 1], r_other=R3[0, 2], r_PMM_other=R3[1, 2],
                            diff_abs=abs(R3[0, 1]) - abs(R3[0, 2]), neff_a=na, neff_b=nb_,
                            p_naive=steiger(R3[0, 1], R3[0, 2], R3[1, 2], ok.sum()), p_a=steiger(R3[0, 1], R3[0, 2], R3[1, 2], na),
                            p_b=steiger(R3[0, 1], R3[0, 2], R3[1, 2], nb_)))
    # --- Corrections
    P = pd.DataFrame(part)
    for c, g in P.groupby('control'):
        for v in ['a', 'b', 'c', 'c_rawPMM_SENS']:
            P.loc[g.index, f'holm5_{v}'] = holm(g[f'p_{v}']); P.loc[g.index, f'bh5_{v}'] = bh(g[f'p_{v}'])
    # --- Composite PMM (post hoc)
    comp = []
    x = d.PMMc14.values[W]
    for cname in ['none'] + list(CCOMP):
        cv = CCOMP.get(cname, [])
        Z = np.column_stack([d[c].values[W] for c in cv]) if cv else None
        r, nn, gx, gy = pcorr(y, x, Z)
        res = three_way(r, gx, gy, len(cv), rng, Zg=Z, xraw=x, yraw=y)
        row = dict(sites=n, control=cname, n=nn, r=r, **res)
        if Z is not None:
            row['p_c_rawPMM_SENS'] = phase_p(x, y, Z, r, rng, resid=False)[0]
        for L in (4, 8, 12):
            lo, hi = boot_pr(y, x, Z, L, rng)
            row[f'mbb{L}_lo'], row[f'mbb{L}_hi'] = lo, hi
        if cv:
            D = pd.DataFrame({'y': y, 'y1': d.AB_anom.shift(1).values[W], 'P': x, **{c: d[c].values[W] for c in cv}})
            for ar in (False, True):
                cc = cv + (['y1'] if ar else [])
                DD = D.dropna(subset=['y', 'P'] + cc)
                m0 = sm.OLS(DD.y, sm.add_constant(DD[cc])).fit(); m1 = sm.OLS(DD.y, sm.add_constant(DD[cc + ['P']])).fit()
                mh = sm.OLS(DD.y, sm.add_constant(DD[cc + ['P']])).fit(cov_type='HAC', cov_kwds={'maxlags': 3})
                tag = '_AR' if ar else ''
                row.update({f'dR2{tag}': m1.rsquared - m0.rsquared, f'dR2{tag}_pF': m1.compare_f_test(m0)[1],
                            f'dR2{tag}_pHAC': mh.pvalues['P'], f'dR2{tag}_n': len(DD)})
            for c in cv:
                o = d[c].values[W]; ok = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(o)
                R3 = np.corrcoef(np.vstack([y[ok], x[ok], o[ok]]))
                row.update({f'steiger_vs_{c}_r_other': R3[0, 2], f'steiger_vs_{c}_p_naive': steiger(R3[0, 1], R3[0, 2], R3[1, 2], ok.sum()),
                            f'steiger_vs_{c}_p_a': steiger(R3[0, 1], R3[0, 2], R3[1, 2], neff_a(x, y)),
                            f'steiger_vs_{c}_p_b': steiger(R3[0, 1], R3[0, 2], R3[1, 2], neff_b(x, y))})
        comp.append(row)
    return P, pd.DataFrame(rev), pd.DataFrame(stg), pd.DataFrame(col), pd.DataFrame(dr), pd.DataFrame(comp)


# --- Run and save
if __name__ == '__main__':
    pd.set_option('display.width', 250)
    out = [run(n) for n in (4, 5)]
    names = ['partial', 'reverse_partial', 'steiger', 'collinearity', 'dR2_single_lead', 'composite']
    for i, nm in enumerate(names):
        T = pd.concat([o[i] for o in out], ignore_index=True)
        T.to_csv(f'{F}/results/step3_{nm}.csv', index=False)
        print('==', nm)
        show = {'partial': ['sites', 'control', 'lead', 'n', 'r_partial', 'neff_a', 'neff_b', 'p_a', 'p_b', 'p_c', 'lo_a', 'hi_a', 'lo_b', 'hi_b', 'holm5_a', 'holm5_b', 'holm5_c'],
                'dR2_single_lead': ['sites', 'control', 'lead', 'AB_lag1', 'n', 'dR2', 'p_F', 'p_HAC'],
                'composite': ['sites', 'control', 'n', 'r', 'p_a', 'p_b', 'p_c', 'lo_a', 'hi_a', 'lo_b', 'hi_b', 'mbb8_lo', 'mbb8_hi']}.get(nm)
        print(T[show].round(4).to_string() if show else T.round(3).to_string())
