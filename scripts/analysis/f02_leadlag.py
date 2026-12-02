# Lead-lag correlations and multiple-testing families (Tables 2-4, S2-S4, S8-S12)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd
from f_lib import *

# --- Test inventory
LAB = {'AB_anom': 'AB', 'BB_anom': 'BB', 'cover_anom': 'cover', 'PMM': 'PMM', 'ONI': 'EP-ENSO', 'CPENSO': 'CP-ENSO',
       'TX_anom': 'Temp', 'PP_anom': 'Rain', 'Sal_anom': 'Sal'}
TESTS = [('Table2', y, x, 'w2001') for y in ['AB_anom', 'BB_anom', 'cover_anom'] for x in ['PMM', 'ONI', 'CPENSO']] + \
        [('Table3', 'TX_anom', 'PMM', 'all'), ('Table3', 'PP_anom', 'PMM', 'all'), ('Table3', 'Sal_anom', 'PMM', 'w2001')] + \
        [('Table4', y, x, 'w2001') for y in ['AB_anom', 'BB_anom', 'cover_anom'] for x in ['TX_anom', 'PP_anom', 'Sal_anom']]


# --- Significance markers
def mark(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else '＋' if p < .10 else ''


# --- Run all tests for one site set
def run(n):
    rng = np.random.default_rng(SEED + n)
    d = load(n)
    rows = []
    for tab, y, x, wn in TESTS:
        W = d.year.between(2001, 2021).values if wn == 'w2001' else d.year.between(1999, 2022).values
        for k in range(5):
            xg = d[x].shift(k).values[W]; yg = d[y].values[W]
            ok = ~np.isnan(xg) & ~np.isnan(yg)
            r = float(np.corrcoef(xg[ok], yg[ok])[0, 1]); nn = int(ok.sum())
            p_naive = r_inf(r, nn)[0]
            res = three_way(r, xg, yg, 0, rng)
            yrs = d.year.values[W][ok]
            rows.append(dict(table=tab, response=LAB[y], predictor=LAB[x], lead=k, label=f'{LAB[x]}-{k}',
                             period=f'{yrs.min()}-{yrs.max()}', n=nn, r=r, p_naive=p_naive,
                             marker_naive=mark(p_naive), r1_response=ac(yg, 1), r1_predictor=ac(xg, 1), **res))
    # --- Test families and corrections
    R = pd.DataFrame(rows)
    fam = {'H1': (R.response == 'AB') & (R.predictor == 'PMM') & (R.table == 'Table2'),
           'main10': (R.response == 'AB') & R.predictor.isin(['PMM', 'EP-ENSO']) & (R.table == 'Table2'),
           'main10_CP': (R.response == 'AB') & R.predictor.isin(['PMM', 'CP-ENSO']) & (R.table == 'Table2'),
           'main15': (R.response == 'AB') & R.predictor.isin(['PMM', 'EP-ENSO', 'CP-ENSO']) & (R.table == 'Table2'),
           'full105': pd.Series(True, index=R.index),
           'full90': R.predictor != 'CP-ENSO'}
    for f, m in fam.items():
        for v in ['a', 'b', 'c']:
            R.loc[m, f'q_{f}_{v}'] = bh(R.loc[m, f'p_{v}'])
            R.loc[m, f'holm_{f}_{v}'] = holm(R.loc[m, f'p_{v}'])
    m = fam['H1']
    R.loc[m, 'q_H1_c_onesided_SENS'] = bh(R.loc[m, 'p_c_onesided_neg'])
    R.loc[m, 'holm_H1_c_onesided_SENS'] = holm(R.loc[m, 'p_c_onesided_neg'])
    # --- Save results
    R.insert(0, 'sites', n)
    R.to_csv(f'{F}/results/leadlag_all_{n}site.csv', index=False)
    # --- Family summary
    S = []
    for f, mm in fam.items():
        for v, nm in [('a', 'N_eff AR(1) (Bretherton)'), ('b', 'N_eff multi-lag (Pyper-Peterman)'), ('c', 'phase randomisation')]:
            g = R[mm]
            S.append(dict(sites=n, family=f, n_tests=int(mm.sum()), method=v, method_label=nm,
                          uncorrected_p_lt_05=int((g[f'p_{v}'] < .05).sum()),
                          BH_pass=int((g[f'q_{f}_{v}'] < .05).sum()), Holm_pass=int((g[f'holm_{f}_{v}'] < .05).sum()),
                          min_q=g[f'q_{f}_{v}'].min(), min_holm=g[f'holm_{f}_{v}'].min(),
                          BH_passing_tests='; '.join(f'{a} {b}' for a, b in zip(g[g[f'q_{f}_{v}'] < .05].response, g[g[f'q_{f}_{v}'] < .05].label)),
                          q_range_AB_PMM=f"{R.loc[mm & fam['H1'], f'q_{f}_{v}'].min():.3f}-{R.loc[mm & fam['H1'], f'q_{f}_{v}'].max():.3f}"))
    g = R[fam['H1']]
    S.append(dict(sites=n, family='H1', n_tests=5, method='c_onesided_SENS', method_label='phase randomisation, one-sided (sensitivity only)',
                  uncorrected_p_lt_05=int((g.p_c_onesided_neg < .05).sum()), BH_pass=int((g.q_H1_c_onesided_SENS < .05).sum()),
                  Holm_pass=int((g.holm_H1_c_onesided_SENS < .05).sum()), min_q=g.q_H1_c_onesided_SENS.min(),
                  min_holm=g.holm_H1_c_onesided_SENS.min(), BH_passing_tests='', q_range_AB_PMM=f'{g.q_H1_c_onesided_SENS.min():.3f}-{g.q_H1_c_onesided_SENS.max():.3f}'))
    # --- Per-table families
    def famrows(resp, pred, tab):
        out = []
        if tab == 'Table2' and resp == 'AB':
            if pred == 'PMM':
                out.append(('H1', 'H1 family (AB x PMM, 5 tests)'))
            if pred in ('PMM', 'EP-ENSO'):
                out.append(('main10', 'main-text family (AB x PMM + AB x EP-ENSO, 10 tests)'))
            out.append(('main15', '15-test family (AB x PMM/EP-ENSO/CP-ENSO)'))
        out.append(('full105', 'full family (all Table 2-4 tests, 105)'))
        return out
    for tab in ['Table2', 'Table3', 'Table4']:
        out, sens = [], []
        for (resp, pred), g in R[R.table == tab].groupby(['response', 'predictor'], sort=False):
            g = g.set_index('lead').sort_index(ascending=False)
            base = dict(response=resp, predictor=pred, period=g.period.iloc[0])
            L = lambda f: {f'lead{k}': f(g.loc[k]) for k in g.index}
            out.append({**base, 'statistic': 'r [95% CI, N_eff AR(1) (a)]', **L(lambda s: f'{s.r:.2f} [{s.lo_a:.2f}, {s.hi_a:.2f}]')})
            out.append({**base, 'statistic': 'n / N_eff (a)', **L(lambda s: f'{s.n} / {s.neff_a:.1f}')})
            out.append({**base, 'statistic': 'p (a), uncorrected', **L(lambda s: f3(s.p_a))})
            for fk, fl in famrows(resp, pred, tab):
                out.append({**base, 'statistic': f'BH q (a), {fl}', **L(lambda s: f3(s[f'q_{fk}_a']))})
            out.append({**base, 'statistic': 'REFERENCE ONLY: naive Pearson p and original-style marker', **L(lambda s: f'{f3(s.p_naive)} {s.marker_naive}'.strip())})
            sens.append({**base, 'statistic': 'r [95% CI, N_eff multi-lag (b)]', **L(lambda s: f'{s.r:.2f} [{s.lo_b:.2f}, {s.hi_b:.2f}]')})
            sens.append({**base, 'statistic': 'n / N_eff (b)', **L(lambda s: f'{s.n} / {s.neff_b:.1f}')})
            sens.append({**base, 'statistic': 'p (b), uncorrected', **L(lambda s: f3(s.p_b))})
            sens.append({**base, 'statistic': 'p (c) phase randomisation, two-sided, uncorrected', **L(lambda s: f3(s.p_c))})
            for fk, fl in famrows(resp, pred, tab):
                sens.append({**base, 'statistic': f'BH q (b) / (c), {fl}', **L(lambda s: f"{f3(s[f'q_{fk}_b'])} / {f3(s[f'q_{fk}_c'])}")})
            if tab == 'Table2' and resp == 'AB' and pred == 'PMM':
                sens.append({**base, 'statistic': 'SENSITIVITY ONLY: p (c) one-sided (negative) / BH q within H1',
                             **L(lambda s: f'{f3(s.p_c_onesided_neg)} / {f3(s.q_H1_c_onesided_SENS)}')})
        cols = ['response', 'predictor', 'period', 'statistic', 'lead4', 'lead3', 'lead2', 'lead1', 'lead0']
        pd.DataFrame(out)[cols].to_csv(f'{F}/results/{tab}_new_{n}site.csv', index=False)
        pd.DataFrame(sens)[cols].to_csv(f'{F}/results/{tab}_sens_{n}site.csv', index=False)
    return R, pd.DataFrame(S)


# --- Run
if __name__ == '__main__':
    pd.set_option('display.width', 250)
    SS = []
    for n in (4, 5):
        R, S = run(n)
        SS.append(S)
        h = R[(R.response == 'AB') & (R.table == 'Table2')]
        print(n, 'site'); print(h[['predictor', 'lead', 'n', 'r', 'neff_a', 'neff_b', 'p_a', 'p_b', 'p_c', 'p_c_onesided_neg',
                                    'q_H1_a', 'q_H1_b', 'q_H1_c', 'holm_H1_a', 'holm_H1_b', 'holm_H1_c']].round(4).to_string())
        print(R[R.table != 'Table2'].groupby(['table', 'response', 'predictor']).r.apply(lambda v: list(np.round(v, 3))).to_string())
        print(R[(R.table == 'Table2') & (R.lead == 0)][['response', 'predictor', 'r']].round(3).to_string())
    S = pd.concat(SS)
    S.to_csv(f'{F}/results/families_summary.csv', index=False)
    print(S.drop(columns=['method_label']).round(4).to_string())
