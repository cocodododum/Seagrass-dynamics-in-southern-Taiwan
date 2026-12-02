# Kalman and multiple imputation of the AB anomaly (Tables S5b, S6)
import sys, warnings
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy import stats
from wp8_common import *

# --- Settings and data
warnings.filterwarnings('ignore')
M = 50
rng = np.random.default_rng(SEED)

d = load_full(); win = window(d).values
w = d[win].reset_index(drop=True)
miss = w.AB_anom.isna().values; labs = w.lab[miss].tolist()
y = w.AB_anom.values.astype(float)
fit = fit_structts(y, 'trend')
sig, sig_var = smooth_signal(y, fit)
print('fitted variances (level, slope, eps):', fit['coef'])

# --- Multiple-imputation draws
imps_A, imps_B = [], []
for m in range(M):
    imps_A.append(sim_smoother_draw(y, fit, rng))
for m in range(M):
    ys = simulate_series(fit, len(y), rng); ys[miss] = np.nan
    fb = fit_structts(ys, 'trend', starts=[fit['par'], np.ones(3), np.array([1, .01, 3.])])
    imps_B.append(sim_smoother_draw(y, fb, rng))
draws = pd.DataFrame([dict(scheme=s, m=i + 1, **{l: v for l, v in zip(labs, arr[miss])})
                      for s, L in [('MI-A', imps_A), ('MI-B', imps_B)] for i, arr in enumerate(L)])
draws.to_csv(f'{RES}/wp8_mi_draws.csv', index=False)
pt = pd.DataFrame({'season': labs, 'kalman_point_this_fit': sig[miss], 'kalman_sd_signal': np.sqrt(sig_var[miss]),
                   'pred_sd_incl_noise': np.sqrt(sig_var[miss] + fit['h']),
                   'paper_AB_anom_imp': w.AB_anom_imp.values[miss],
                   'MI-A_mean': draws[draws.scheme == 'MI-A'][labs].mean().values,
                   'MI-A_sd': draws[draws.scheme == 'MI-A'][labs].std().values,
                   'MI-B_mean': draws[draws.scheme == 'MI-B'][labs].mean().values,
                   'MI-B_sd': draws[draws.scheme == 'MI-B'][labs].std().values})
pt.to_csv(f'{RES}/wp8_imputed_values.csv', index=False)
print(pt.round(3).to_string())


# --- Analyses on each completed series
def embed(series_w):
    s = pd.Series(np.nan, index=d.index); s[win] = series_w; return s


def analyses(series_w, start_lab=None):
    s = embed(series_w)
    keep = pd.Series(win, index=d.index)
    if start_lab is not None:
        keep &= d.index >= d.index[d.lab == start_lab][0]
        s = s.where(keep)
    out = {}
    for k in range(5):
        x = d.PMM.shift(k)
        c = corr_stats(x[keep].values, s[keep].values)
        out[f'r_PMM_lead{k}'] = dict(est=c['r'], z=np.arctanh(c['r']), u=1 / (c['neff'] - 3),
                                    u_naive=1 / (c['n'] - 3), n=c['n'], neff=c['neff'], p=c['p'])
    X = pd.DataFrame({'y': s, 'p': d.PMM.shift(4), 'o': d.ONI.shift(4), 'c': d.CPENSO.shift(4)})[keep].dropna()
    ry = resid_on(X.y.values, [X.o.values, X.c.values]); rx = resid_on(X.p.values, [X.o.values, X.c.values])
    c = corr_stats(rx, ry, extra_k=2)
    out['partial_r_PMM_lead4|ONI,CPENSO'] = dict(est=c['r'], z=np.arctanh(c['r']), u=1 / (c['neff'] - 5),
                                                u_naive=1 / (c['n'] - 5), n=c['n'], neff=c['neff'], p=c['p'])
    yy = s.diff()
    G = pd.DataFrame({'y': yy, 'y1': yy.shift(1), 'y2': yy.shift(2), 'y3': yy.shift(3), 'x1': d.PMM.shift(1)})[keep].dropna()
    Xg = sm.add_constant(G[['y1', 'y2', 'y3', 'x1']])
    o = sm.OLS(G.y, Xg).fit(); h = sm.OLS(G.y, Xg).fit(cov_type='HAC', cov_kwds={'maxlags': 4})
    out['granger_beta_x1'] = dict(est=o.params.x1, z=o.params.x1, u=o.bse.x1 ** 2, u_hac=h.bse.x1 ** 2,
                                  n=int(o.nobs), F=o.tvalues.x1 ** 2, p=o.pvalues.x1, dfres=o.df_resid)
    return out


def single(series_w, label, start_lab=None):
    rows = []
    for k, v in analyses(series_w, start_lab).items():
        if k.startswith('granger'):
            se = np.sqrt(v['u'])
            rows.append(dict(method=label, statistic='Granger F (PMM_t-1 | AR3, diff AB anom)', estimate=v['F'],
                             beta=v['est'], lo=v['est'] - stats.t.ppf(.975, v['dfres']) * se,
                             hi=v['est'] + stats.t.ppf(.975, v['dfres']) * se, p=v['p'], n=v['n'],
                             p_HAC=2 * stats.norm.sf(abs(v['est']) / np.sqrt(v['u_hac']))))
        else:
            se = np.sqrt(v['u'])
            rows.append(dict(method=label, statistic=k, estimate=v['est'], lo=np.tanh(v['z'] - 1.96 * se),
                             hi=np.tanh(v['z'] + 1.96 * se), p=v['p'], n=v['n'], neff=v['neff']))
    return rows


def pooled(imps, label, ukey='u', res=None):
    res = res or [analyses(s) for s in imps]
    rows = []
    for k in res[0]:
        if ukey != 'u' and k.startswith('granger'):
            continue
        q = np.array([r[k]['z'] for r in res]); u = np.array([r[k][ukey] for r in res])
        R = rubin_scalar(q, u)
        if k.startswith('granger'):
            dfcom = res[0][k]['dfres']
            lam = R['fmi']; nu_obs = (dfcom + 1) / (dfcom + 3) * dfcom * (1 - lam)
            df = 1 / (1 / R['df'] + 1 / nu_obs) if np.isfinite(R['df']) else nu_obs
            t = R['qbar'] / np.sqrt(R['T']); F = t ** 2
            uh = np.array([r[k]['u_hac'] for r in res]); Rh = rubin_scalar(q, uh)
            Fs = np.array([r[k]['F'] for r in res]); ps = np.array([r[k]['p'] for r in res])
            rows.append(dict(method=label, statistic='Granger F (PMM_t-1 | AR3, diff AB anom)', estimate=F,
                             beta=R['qbar'], lo=R['qbar'] - stats.t.ppf(.975, df) * np.sqrt(R['T']),
                             hi=R['qbar'] + stats.t.ppf(.975, df) * np.sqrt(R['T']),
                             p=2 * stats.t.sf(abs(t), df), n=res[0][k]['n'], fmi=R['fmi'], df=df,
                             p_HAC=2 * stats.norm.sf(abs(Rh['qbar']) / np.sqrt(Rh['T'])),
                             F_min=Fs.min(), F_median=np.median(Fs), F_max=Fs.max(),
                             share_p_lt_05=np.mean(ps < .05)))
        else:
            dfcom = np.mean([1 / r[k][ukey] for r in res])
            lam = R['fmi']; nu_obs = (dfcom + 1) / (dfcom + 3) * dfcom * (1 - lam)
            df = 1 / (1 / R['df'] + 1 / nu_obs) if np.isfinite(R['df']) and R['df'] > 0 else nu_obs
            tq = stats.t.ppf(.975, df)
            rs = np.tanh(q)
            rows.append(dict(method=label, statistic=k, estimate=np.tanh(R['qbar']),
                             lo=np.tanh(R['qbar'] - tq * np.sqrt(R['T'])), hi=np.tanh(R['qbar'] + tq * np.sqrt(R['T'])),
                             p=2 * stats.t.sf(abs(R['qbar']) / np.sqrt(R['T']), df), n=res[0][k]['n'],
                             neff=np.mean([r[k]['neff'] for r in res]), fmi=R['fmi'], df=df,
                             r_min=rs.min(), r_max=rs.max()))
    return rows


# --- Compare single, complete-case and multiple imputation
paper = w.AB_anom_imp.values.astype(float)
i06 = np.where(w.lab.values == '2006 Spring')[0][0]
fixed = paper.copy(); fixed[i06] = pd.read_excel(TNOW, sheet_name='插補')['地上乾距平'].values[i06]
rows = []
rows += single(paper, f'Single Kalman imputation, series used in the analyses (2006 Spring = {paper[i06]:.3f})')
rows += single(fixed, f'Single Kalman imputation, 2006 Spring replaced by the workbook Kalman value ({fixed[i06]:.3f})')
rows += single(y, 'Complete case (AB_anom)')
rows += single(y, 'Post-2006 only (2006 Summer-2021 Autumn, no gaps)', start_lab='2006 Summer')
rows += pooled(imps_A, f'MI-A (M={M}; theta fixed at MLE)')
resB = [analyses(s) for s in imps_B]
rows += pooled(imps_B, f'MI-B (M={M}; theta via parametric bootstrap)', res=resB)
rows += pooled(imps_B, f'MI-B, iid within-variance 1/(n-3) (ignores autocorrelation; for FMI comparison)', ukey='u_naive', res=resB)
out = pd.DataFrame(rows)
out.to_csv(f'{RES}/wp8_mi_pooled.csv', index=False)
pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 50)
for st, g in out.groupby('statistic', sort=False):
    print('\n==', st)
    cols = ['method', 'estimate', 'lo', 'hi', 'p', 'n', 'neff'] + [c for c in ['beta', 'p_HAC', 'fmi', 'F_median', 'share_p_lt_05'] if c in g and g[c].notna().any()]
    print(g[cols].round(4).to_string(index=False))

# --- Figure
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 3.6))
tt = np.arange(len(w)); yrs = w.year + (w.sidx - 1) / 4
for arr in imps_B:
    ax.plot(yrs[miss], arr[miss], 'o', ms=2.2, color='#9aa7c7', alpha=.35, zorder=1)
ax.plot(yrs, y, '-o', ms=2.5, lw=1, color='#3b3b3b', label='Observed AB anomaly (n = 75)', zorder=3)
ax.fill_between(yrs[miss], sig[miss] - 1.96 * np.sqrt(sig_var[miss] + fit['h']),
                sig[miss] + 1.96 * np.sqrt(sig_var[miss] + fit['h']), color='#5470c6', alpha=.15, label='95% predictive band (LLT model)')
ax.plot(yrs[miss], sig[miss], 's', ms=4, color='#5470c6', label='Kalman smoothed imputation', zorder=4)
ax.plot(yrs[i06], paper[i06], 'x', ms=8, mew=2, color='#c23531', label=f'Value used in the analyses for 2006 Spring ({paper[i06]:.3f})', zorder=5)
ax.axhline(0, color='grey', lw=.5)
ax.set_xlim(2001, 2010.5); ax.set_ylabel('AB anomaly (g DW 100 cm$^{-2}$)')
ax.set_title('Imputed seasons: point imputation vs. multiple-imputation draws (MI-B, M = 50)', fontsize=10)
ax.legend(fontsize=7, loc='upper left', frameon=False)
fig.tight_layout(); fig.savefig(f'{RES}/wp8_imputation_draws.png', dpi=200)
