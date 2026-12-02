# PMM-phase composites and Fig. 6 / Fig. S6 (Table S13)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, math, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats
from f_lib import *

# --- Settings
SEAS = ['Winter', 'Spring', 'Summer', 'Autumn']
NP, NB = 20000, 5000


# --- Effect size
def hedges(a, b):
    n1, n2 = len(a), len(b)
    sp = math.sqrt(((n1 - 1) * np.var(a, ddof=1) + (n2 - 1) * np.var(b, ddof=1)) / (n1 + n2 - 2))
    J = 1 - 3 / (4 * (n1 + n2) - 9); g = J * (np.mean(a) - np.mean(b)) / sp
    se = math.sqrt((n1 + n2) / (n1 * n2) + g ** 2 / (2 * (n1 + n2)))
    return g, g - 1.96 * se, g + 1.96 * se


def diff(y, ph, mask):
    k = mask & ~np.isnan(y)
    return np.mean(y[k & (ph == 'N')]) - np.mean(y[k & (ph == 'P')])


# --- Phase comparison for one series
def run(n, col, rng):
    d = load(n); d = d[d.year.between(2001, 2021)].reset_index(drop=True)
    assert len(d) == 84 and d.season.iloc[0] == 'Winter'
    y = d[col].values.astype(float)
    ph = np.where(d.PMM_STD <= -0.5, 'N', np.where(d.PMM_STD >= 0.5, 'P', 'O'))
    seas = d.season.values
    masks = {'pooled': np.ones(84, bool), **{s: seas == s for s in SEAS}}
    perms = {}
    # --- Block permutations and bootstrap
    for Ly in (2, 3, 4):
        L = 4 * Ly
        blocks = [np.arange(i, min(i + L, 84)) for i in range(0, 84, L)]
        perms[Ly] = np.stack([np.concatenate([blocks[j] for j in rng.permutation(len(blocks))]) for _ in range(NP)])
    cbb = np.stack([cbb_idx(84, 8, rng) for _ in range(NB)])
    rows = []
    # --- Season-by-season and pooled tests
    for nm, m in masks.items():
        k = m & ~np.isnan(y)
        a, b = y[k & (ph == 'N')], y[k & (ph == 'P')]
        g, glo, ghi = hedges(a, b); d0 = diff(y, ph, m)
        r = dict(sites=n, series=col, season=nm, n_neg=len(a), n_pos=len(b), mean_neg=a.mean(), mean_pos=b.mean(),
                 diff_neg_minus_pos=d0, hedges_g=g, g_lo95_iid_REFERENCE=glo, g_hi95_iid_REFERENCE=ghi)
        gs = []
        for ix in cbb:
            yy, pp, mm = y[ix], ph[ix], m[ix]
            kk = mm & ~np.isnan(yy)
            aa, bb = yy[kk & (pp == 'N')], yy[kk & (pp == 'P')]
            if len(aa) >= 2 and len(bb) >= 2 and np.var(np.r_[aa, bb]) > 0:
                with np.errstate(all='ignore'):
                    gb = hedges(aa, bb)[0]
                if np.isfinite(gb):
                    gs.append(gb)
        r['g_lo95_cbb8'], r['g_hi95_cbb8'] = np.percentile(gs, [2.5, 97.5]); r['cbb_nvalid'] = len(gs)
        for Ly, P in perms.items():
            null = np.array([diff(y, ph[p], m) for p in P])
            r[f'p_blockperm_{Ly}yr'] = (1 + np.sum(np.abs(null) >= abs(d0) - 1e-12)) / (1 + NP)
        if nm == 'pooled':
            rot = np.array([diff(y, np.roll(ph, 4 * s), m) for s in range(1, 21)])
            r['p_rotation'] = (1 + np.sum(np.abs(rot) >= abs(d0) - 1e-12)) / 21
        else:
            F_, p_ = stats.f_oneway(a, b)
            r['anova_F_REFERENCE'], r['anova_p_REFERENCE'] = F_, p_
        rows.append(r)
    # --- Corrections and ANOVA residual check
    R = pd.DataFrame(rows)
    s = R.season != 'pooled'
    for Ly in (2, 3, 4):
        R.loc[s, f'holm4_blockperm_{Ly}yr'] = holm(R.loc[s, f'p_blockperm_{Ly}yr'])
    R.loc[s, 'holm4_anova_REFERENCE'] = holm(R.loc[s, 'anova_p_REFERENCE'])
    res = np.full(84, np.nan)
    for sn in SEAS:
        for p in 'NP':
            k = (seas == sn) & (ph == p) & ~np.isnan(y)
            res[k] = y[k] - y[k].mean()
    R.loc[R.season == 'pooled', 'anova_resid_lag1_seasonal_grid'] = ac(res, 1)
    R.loc[R.season == 'pooled', 'anova_resid_lag1yr_same_season'] = ac(res, 4)
    R.loc[R.season == 'pooled', 'anova_resid_npairs_lag1'] = int((~np.isnan(res[1:]) & ~np.isnan(res[:-1])).sum())
    return R, d, ph


# --- Boxplot figure
def figure(n, d, ph, col, fname, tag):
    order = ['Spring', 'Summer', 'Autumn', 'Winter']
    cols = {'Negative': '#66C2A5', 'Positive': '#FC8D62'}
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, s in enumerate(order):
        for j, (lab, code) in enumerate([('Negative', 'N'), ('Positive', 'P')]):
            v = d[col].values[(d.season.values == s) & (ph == code)]
            v = v[~np.isnan(v)]
            if len(v):
                bp = ax.boxplot(v, positions=[i + (j - 0.5) * 0.4], widths=0.36, patch_artist=True,
                                flierprops=dict(marker='d', markerfacecolor='0.3', markersize=5),
                                medianprops=dict(color='0.3'), whiskerprops=dict(color='0.3'), capprops=dict(color='0.3'))
                bp['boxes'][0].set(facecolor=cols[lab], edgecolor='0.3')
    ax.set_xticks(range(4)); ax.set_xticklabels(order, fontsize=11)
    ax.set_ylabel('Aboveground Biomass Anomaly', fontweight='bold'); ax.set_xlabel('Season', fontweight='bold')
    ax.grid(axis='y', color='0.88'); ax.set_axisbelow(True)
    for sp in ['top', 'right']:
        ax.spines[sp].set_visible(False)
    ax.legend(handles=[Patch(facecolor=cols[k], edgecolor='0.3', label=k) for k in cols], title='PMM Phase',
              loc='upper right', frameon=True)
    ax.set_title(f'{n} meadows{tag}', loc='left', fontsize=10)
    fig.savefig(f'{F}/figures/{fname}', dpi=300, bbox_inches='tight'); plt.close(fig)


# --- Run and save
if __name__ == '__main__':
    pd.set_option('display.width', 250)
    out = []
    for n in (4, 5):
        rng = np.random.default_rng(SEED + 60 + n)
        for col in ('AB_anom', 'AB_ty_anom'):
            R, d, ph = run(n, col, rng)
            out.append(R)
            if col == 'AB_ty_anom':
                figure(n, d, ph, col, f'Fig6_{n}site.png', '')
            else:
                figure(n, d, ph, col, f'Fig6_{n}site_mainAB.png', ' - main AB anomaly series (alternative)')
    R = pd.concat(out, ignore_index=True)
    R.to_csv(f'{F}/results/step6_phase_composites.csv', index=False)
    A = R.copy()
    A['caption_text'] = A.apply(lambda s: f"{s.season}: Neg-Pos = {s.diff_neg_minus_pos:.2f}, g = {s.hedges_g:.2f} "
                                          f"[{s.g_lo95_cbb8:.2f}, {s.g_hi95_cbb8:.2f}] (CBB), block-perm p = "
                                          f"{f3(s.p_blockperm_2yr)}/{f3(s.p_blockperm_3yr)}/{f3(s.p_blockperm_4yr)} (2/3/4-yr blocks)"
                                          + ('' if s.season == 'pooled' else f", Holm(4) = {f3(s.holm4_blockperm_2yr)}/{f3(s.holm4_blockperm_3yr)}/{f3(s.holm4_blockperm_4yr)}"), axis=1)
    A[['sites', 'series', 'season', 'n_neg', 'n_pos', 'caption_text']].to_csv(f'{F}/results/Fig6_annotations.csv', index=False)
    print(R[['sites', 'series', 'season', 'n_neg', 'n_pos', 'diff_neg_minus_pos', 'hedges_g', 'g_lo95_cbb8', 'g_hi95_cbb8',
             'p_blockperm_2yr', 'p_blockperm_3yr', 'p_blockperm_4yr', 'holm4_blockperm_2yr', 'anova_p_REFERENCE', 'p_rotation',
             'anova_resid_lag1_seasonal_grid', 'anova_resid_lag1yr_same_season']].round(3).to_string())
