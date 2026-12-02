# Summary table of headline numbers (Table S1)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, numpy as np, pandas as pd
from f_lib import F, f3

# --- Load results
RS = f'{F}/results'
CFG = {'M': (4, 'ONI'), 'C4': (4, 'CP'), 'S4': (4, 'ONI+CP'), 'M5': (5, 'ONI'), 'C5': (5, 'CP'), 'S5': (5, 'ONI+CP')}
MAINFAM = {'ONI': 'main10', 'CP': 'main10_CP', 'ONI+CP': 'main15'}
LL = {n: pd.read_csv(f'{RS}/leadlag_all_{n}site.csv') for n in (4, 5)}
FS = pd.read_csv(f'{RS}/families_summary.csv')
P3 = pd.read_csv(f'{RS}/step3_partial.csv'); RV = pd.read_csv(f'{RS}/step3_reverse_partial.csv')
ST = pd.read_csv(f'{RS}/step3_steiger.csv'); CO = pd.read_csv(f'{RS}/step3_collinearity.csv')
DR = pd.read_csv(f'{RS}/step3_dR2_single_lead.csv'); CM = pd.read_csv(f'{RS}/step3_composite.csv')
OO = pd.read_csv(f'{RS}/step4_oos_tests.csv')
P9 = pd.read_csv(f'{RS}/step5_pathways9.csv'); G30 = pd.read_csv(f'{RS}/step5_table5_grid30.csv')
PH = pd.read_csv(f'{RS}/step6_phase_composites.csv'); F5 = pd.read_csv(f'{RS}/step7_fig5e_annual.csv')
BM = None
H1P = pd.read_csv(f'{RS}/H1_phase_precision_100k.csv')

# --- Table builder
rows = []


def add(group, metric, role, fn, b_idx=None, changed='', zero_order=False):
    r = dict(group=group, metric=metric, role=role)
    for c, (n, ctrl) in CFG.items():
        try:
            r[c] = fn(n, ctrl)
        except Exception as e:
            r[c] = f'ERR {e}'
    r['previous_B_M'] = ''
    r['previous_B_M5'] = ''
    r['changed_vs_previous'] = changed
    rows.append(r)


# --- Section 1: lead-lag and multiplicity
rng_ = lambda v: f'{np.min(v):.2f} to {np.max(v):.2f}'
ci = lambda r, lo, hi: f'{r:.2f} [{lo:.2f}, {hi:.2f}]'

def h1(n):
    R = LL[n]; return R[(R.table == 'Table2') & (R.response == 'AB') & (R.predictor == 'PMM')].set_index('lead')


for k in range(5):
    add('1 lead-lag H1', f'r(AB, PMM-{k}) [95% CI (a)]; n; N_eff (a)', 'primary',
        lambda n, c, k=k: f'{ci(h1(n).r[k], h1(n).lo_a[k], h1(n).hi_a[k])}; n={h1(n).n[k]}; N_eff={h1(n).neff_a[k]:.1f}',
        b_idx=4 * k, changed='no (zero-order AB-PMM unchanged; audit-confirmed)')
    add('1 lead-lag H1', f'PMM-{k}: p (a) / p (b) [N_eff b; 95% CI b] / p (c) two-sided', 'primary (a); sensitivity (b),(c)',
        lambda n, c, k=k: f'{f3(h1(n).p_a[k])} / {f3(h1(n).p_b[k])} [N_eff={h1(n).neff_b[k]:.1f}; {h1(n).lo_b[k]:.2f}, {h1(n).hi_b[k]:.2f}] / {f3(h1(n).p_c[k])}',
        b_idx=4 * k + 2, changed='new: variant (b) multi-lag N_eff added; (c) re-drawn (Monte Carlo, 10,000 surrogates)')


def fam(n, f, v, what):
    g = FS[(FS.sites == n) & (FS.family == f) & (FS.method == v)].iloc[0]
    if what == 'pass':
        return f'BH {g.BH_pass}/{g.n_tests}; Holm {g.Holm_pass}/{g.n_tests}; min q {f3(g.min_q)}; min Holm p {f3(g.min_holm)}'
    return g


for v, role in [('a', 'primary'), ('b', 'sensitivity'), ('c', 'sensitivity')]:
    add('1 lead-lag H1', f'H1 family (5 tests), variant ({v}): passes; AB-PMM q range', role,
        lambda n, c, v=v: fam(n, 'H1', v, 'pass') + f"; q {fam(n, 'H1', v, 'g').q_range_AB_PMM}",
        b_idx=21 if v == 'a' else (23 if v == 'c' else None),
        changed='no (a); new (b); (c) Monte Carlo only' if v != 'b' else 'new variant')
add('1 lead-lag H1', 'H1 one-sided phase-randomisation (100,000 surrogates): BH passes; q range; Holm passes', 'sensitivity only',
    lambda n, c: (lambda g: f"BH {(g.q_BH_one_SENS < .05).sum()}/5; q {g.q_BH_one_SENS.min():.3f}-{g.q_BH_one_SENS.max():.3f}; Holm {(g.holm_one_SENS < .05).sum()}/5")(H1P[H1P.sites == n]),
    changed='new')
for v, role in [('a', 'primary'), ('b', 'sensitivity'), ('c', 'sensitivity')]:
    add('1 lead-lag multiplicity', f'main-text family of the configuration (M: PMM+ONI 10; C: PMM+CP 10; S: PMM+ONI+CP 15), variant ({v})', role,
        lambda n, c, v=v: fam(n, MAINFAM[c], v, 'pass') + f"; AB-PMM q {fam(n, MAINFAM[c], v, 'g').q_range_AB_PMM}",
        b_idx=26 if v == 'a' else (28 if v == 'c' else None), changed='no for (a) M/C4/M5/C5; new (b)')
    add('1 lead-lag multiplicity', f'15-test family (AB x PMM/ONI/CP), variant ({v})', role,
        lambda n, c, v=v: fam(n, 'main15', v, 'pass'), changed='new for M/C (was only S in B)')
    add('1 lead-lag multiplicity', f'full family, all Table 2-4 tests (105), variant ({v})', role,
        lambda n, c, v=v: fam(n, 'full105', v, 'pass'), b_idx=29 if v == 'a' else None,
        changed='yes: 1/105 -> 0/105 under (a) (BB/cover site-specific fix + salinity winter fix); Table 3 Temp/Rain now 1999-2022 as R1')
add('1 lead-lag multiplicity', 'previous 90-test family (105 minus CP rows), variant (a)', 'reference',
    lambda n, c: fam(n, 'full90', 'a', 'pass'), b_idx=29, changed='yes: 1/90 -> 0/90 (Sal x PMM-0 q .036 -> .056; salinity winter fix, audit item 7)')


def cell(n, tab, resp, pred, k):
    R = LL[n]; return R[(R.table == tab) & (R.response == resp) & (R.predictor == pred) & (R.lead == k)].iloc[0]


add('1 lead-lag context', 'r(AB, EP-ENSO-k), k=0..4 [p (a)]', 'primary',
    lambda n, c: '; '.join(f"{cell(n, 'Table2', 'AB', 'EP-ENSO', k).r:.2f} ({f3(cell(n, 'Table2', 'AB', 'EP-ENSO', k).p_a)})" for k in range(5)), b_idx=31, changed='no')
add('1 lead-lag context', 'r(AB, CP-ENSO-k), k=0..4 [p (a)]', 'primary',
    lambda n, c: '; '.join(f"{cell(n, 'Table2', 'AB', 'CP-ENSO', k).r:.2f} ({f3(cell(n, 'Table2', 'AB', 'CP-ENSO', k).p_a)})" for k in range(5)), b_idx=32, changed='no')
add('1 lead-lag context', 'r(BB, PMM-k), k=0..4 [p (a)]', 'primary (exploratory table)',
    lambda n, c: '; '.join(f"{cell(n, 'Table2', 'BB', 'PMM', k).r:.2f} ({f3(cell(n, 'Table2', 'BB', 'PMM', k).p_a)})" for k in range(5)),
    changed='yes for 4 sites (B used 5-site BB in sites4; audit blocker 1): BB x PMM-0 0.237 -> 0.300')
add('1 lead-lag context', 'r(cover, PMM-k), k=0..4 [p (a)]', 'primary (exploratory table)',
    lambda n, c: '; '.join(f"{cell(n, 'Table2', 'cover', 'PMM', k).r:.2f} ({f3(cell(n, 'Table2', 'cover', 'PMM', k).p_a)})" for k in range(5)),
    changed='yes for 4 sites (audit blocker 1): cover x PMM-0 0.214 -> 0.062')
add('1 lead-lag context', 'r(Sal, PMM-k), k=0..4 [p naive / p (a) / q full-105 (a)]', 'primary (exploratory table)',
    lambda n, c: '; '.join(f"{cell(n, 'Table3', 'Sal', 'PMM', k).r:.2f} ({f3(cell(n, 'Table3', 'Sal', 'PMM', k).p_naive)}/{f3(cell(n, 'Table3', 'Sal', 'PMM', k).p_a)}/{f3(cell(n, 'Table3', 'Sal', 'PMM', k).q_full105_a)})" for k in range(5)),
    changed='yes: 2007-12-27 survey moved to 2008 Winter (audit item 7)')
add('1 lead-lag context', 'r(Temp, PMM-k) and r(Rain, PMM-k), k=0 and 4 (1999-2022, n)', 'primary (exploratory table)',
    lambda n, c: f"Temp {cell(n, 'Table3', 'Temp', 'PMM', 0).r:.2f}/{cell(n, 'Table3', 'Temp', 'PMM', 4).r:.2f}; Rain {cell(n, 'Table3', 'Rain', 'PMM', 0).r:.2f}/{cell(n, 'Table3', 'Rain', 'PMM', 4).r:.2f}; n {cell(n, 'Table3', 'Temp', 'PMM', 0).n}-{cell(n, 'Table3', 'Temp', 'PMM', 4).n}",
    changed='yes vs B (B used 2001-2021, n=84); same as A/R1 (audit item 8)')

# --- Section 2: PMM beyond ENSO
def p3(n, c):
    return P3[(P3.sites == n) & (P3.control == c)].set_index('lead')


for k in range(5):
    add('2 H2 partial r', f'partial r(AB, PMM-{k} | CTRL) [95% CI (a)]; n; p (a) / (b) / (c) / (c, raw-PMM design of B)', 'primary (a); sensitivity (b),(c)',
        lambda n, c, k=k: (lambda g: f'{ci(g.r_partial[k], g.lo_a[k], g.hi_a[k])}; n={g.n[k]}; p {f3(g.p_a[k])} / {f3(g.p_b[k])} / {f3(g.p_c[k])} / {f3(g.p_c_rawPMM_SENS[k])}')(p3(n, c)),
        b_idx=33 + 2 * k, changed='yes for ONI-only (M, M5): own sample n=75 instead of the CP sample (audit item 4); (c) now randomises the PMM residual on the control')
add('2 H2 partial r', 'partial r | CTRL range over leads 0-4', 'primary', lambda n, c: rng_(p3(n, c).r_partial), b_idx=43,
    changed='yes for ONI-only: -0.55..-0.46 (n 72-75) -> -0.55..-0.46 on n=75 (lead 0 -0.54 -> -0.49)')
for v, role in [('a', 'primary'), ('b', 'sensitivity'), ('c', 'sensitivity'), ('c_rawPMM_SENS', 'sensitivity')]:
    add('2 H2 partial r', f'partial r | CTRL: Holm passes / BH passes over 5 leads, variant ({v}); max Holm p', role,
        lambda n, c, v=v: (lambda g: f"Holm {(g[f'holm5_{v}'] < .05).sum()}/5; BH {(g[f'bh5_{v}'] < .05).sum()}/5; max Holm p {g[f'holm5_{v}'].max():.4f}")(p3(n, c)),
        b_idx=44 if v == 'a' else None,
        changed=('M5 changed 5/5 -> 1/5 (ONI-only partial now on n=75, audit item 4); M, C4, S4 unchanged' if v == 'a' else 'new'))
add('2 H2 reverse partial', 'reverse partial r(AB, CTRL-k | PMM-k [, other control]) range; leads with p (a) < .05', 'primary',
    lambda n, c: (lambda g: f"{rng_(g.r_partial)}; p(a)<.05: {(g.p_a < .05).sum()}/{len(g)}; p(b)<.05: {(g.p_b < .05).sum()}/{len(g)}")(RV[(RV.sites == n) & (RV.control_set == c)]),
    changed='new')


def stg(n, c):
    other = {'ONI': ['ONI'], 'CP': ['CPENSO'], 'ONI+CP': ['ONI', 'CPENSO']}[c]
    out = []
    for o in other:
        g = ST[(ST.sites == n) & (ST.other == o)]
        out.append(f"PMM vs {o}: |r| diff {g.diff_abs.min():.2f}..{g.diff_abs.max():.2f}; p naive<.05 {(g.p_naive < .05).sum()}/5; p (a)<.05 {(g.p_a < .05).sum()}/5 (min {g.p_a.min():.3f}); p (b)<.05 {(g.p_b < .05).sum()}/5")
    return ' | '.join(out)


add('2 H2 Steiger', 'Williams/Steiger PMM vs control (N_eff-adjusted)', 'primary (a); sensitivity (b)', stg, b_idx=52, changed='no (N_eff (b) added)')
add('2 H2 collinearity', 'pairwise r (PMM-ONI; PMM-CP; ONI-CP) and max VIF on the partial-correlation sample', 'reference',
    lambda n, c: (lambda g: f"r PMM-ONI {g.r_PMM_ONI.mean():.2f}; r PMM-CP {g.r_PMM_CP.mean():.2f}; r ONI-CP {g.r_ONI_CP.mean():.2f}; max VIF {g.filter(like='VIF').max().max():.2f}")(CO[(CO.sites == n) & (CO.control == c)]),
    changed='new')
for ar in (False, True):
    add('2 H2 nested dR2', f"single-lead dR2 of PMM over CTRL{' + AB lag-1' if ar else ''}: range; leads with HAC p<.05", 'primary',
        lambda n, c, ar=ar: (lambda g: f"{g.dR2.min():.3f}-{g.dR2.max():.3f}; HAC p<.05 {(g.p_HAC < .05).sum()}/5 (HAC p {g.p_HAC.min():.3f}-{g.p_HAC.max():.3f}); n {g.n.min()}-{g.n.max()}")(DR[(DR.sites == n) & (DR.control == c) & (DR.AB_lag1 == ar)]),
        b_idx=64 if ar else 59, changed='no (ONI); values identical to B wp12')

def cm(n, c):
    return CM[(CM.sites == n) & (CM.control == c)].iloc[0]


add('2b composite PMM (post hoc)', 'composite PMM(1-4): r [95% CI (a)]; n; p (a) / (b) / (c); CI (b); time-grid MBB CI (L=8)', 'primary (a); sensitivity (b),(c)',
    lambda n, c: (lambda g: f'{ci(g.r, g.lo_a, g.hi_a)}; n={g.n}; p {f3(g.p_a)} / {f3(g.p_b)} / {f3(g.p_c)}; CI(b) [{g.lo_b:.2f}, {g.hi_b:.2f}]; MBB [{g.mbb8_lo:.2f}, {g.mbb8_hi:.2f}]')(cm(n, 'none')),
    b_idx=96, changed='CI (a) now uses the AR(1) N_eff of the composite pair (13.9), B reported 14.3; (b) new')
add('2b composite PMM (post hoc)', 'composite partial r | CTRL composite [95% CI (a)]; n; p (a) / (b) / (c) / (c, raw-PMM design of B); CI (b); MBB CI (L=8)', 'primary (a); sensitivity (b),(c)',
    lambda n, c: (lambda g: f'{ci(g.r, g.lo_a, g.hi_a)}; n={g.n}; p {f3(g.p_a)} / {f3(g.p_b)} / {f3(g.p_c)} / {f3(g.p_c_rawPMM_SENS)}; CI(b) [{g.lo_b:.2f}, {g.hi_b:.2f}]; MBB [{g.mbb8_lo:.2f}, {g.mbb8_hi:.2f}]')(cm(n, c)),
    b_idx=98, changed='(c) now randomises the PMM residual; (b) new')
add('2b composite PMM (post hoc)', 'composite dR2 over CTRL composite: without / with AB lag-1 (HAC p)', 'primary',
    lambda n, c: (lambda g: f'{g.dR2:.3f} (HAC p {f3(g.dR2_pHAC)}) / {g.dR2_AR:.3f} (HAC p {f3(g.dR2_AR_pHAC)})')(cm(n, c)), b_idx=102, changed='no')

# --- Section 3: out-of-sample validation
def oos(n, c, h, target, clim, kind):
    ctrl = 'none' if kind.startswith('AR->') else c
    pred = 'origin-available PMM mean' if 'mean' in kind else 'single-lead'
    g = OO[(OO.sites == n) & (OO.h == h) & (OO.target == target) & OO.climatology.str.startswith(clim) & (OO.control == ctrl) &
           (OO.predictor == pred) & OO.nested].iloc[0]
    return (f'{g.MSE_ratio:.2f} [{g.ratio_lo:.2f}, {g.ratio_hi:.2f}]; CW p {f3(g.p_CW_onesided)}; DM-HLN p {f3(g.p_DM_HLN_bartlett)} '
            f'(rect {f3(g.p_DM_HLN_rect)}); OOS R2 {g.OOS_R2_bench:.2f}->{g.OOS_R2_model:.2f}')


BIDX = {(4, 'imputed', 'CTRL->+PMM'): 84, (4, 'imputed', 'CTRL->+PMM mean'): 85, (4, 'imputed', 'AR->AR+PMM'): 86, (4, 'imputed', 'AR->AR+PMM mean'): 87,
        (4, 'non-imputed', 'CTRL->+PMM'): 90, (4, 'non-imputed', 'CTRL->+PMM mean'): 91, (4, 'non-imputed', 'AR->AR+PMM'): 92, (4, 'non-imputed', 'AR->AR+PMM mean'): 93,
        (1, 'imputed', 'CTRL->+PMM'): 72, (1, 'imputed', 'CTRL->+PMM mean'): 73, (1, 'imputed', 'AR->AR+PMM'): 74, (1, 'imputed', 'AR->AR+PMM mean'): 75}
for h in (4, 1):
    for target, clim, role in [('imputed', 'recursive', 'primary (imputed target, recursive climatology)'),
                               ('imputed', 'fixed', 'sensitivity (imputed, fixed 2001-2021 climatology)'),
                               ('non-imputed', 'recursive', 'sensitivity (non-imputed, recursive)'),
                               ('non-imputed', 'fixed', 'sensitivity (non-imputed, fixed)')]:
        for kind in ['CTRL->+PMM', 'CTRL->+PMM mean', 'AR->AR+PMM', 'AR->AR+PMM mean']:
            lab = {'CTRL->+PMM': 'AR+CTRL -> AR+CTRL+PMM (single lead)', 'CTRL->+PMM mean': 'AR+CTRLmean -> +origin-available PMM mean',
                   'AR->AR+PMM': 'AR -> AR+PMM (single lead)', 'AR->AR+PMM mean': 'AR -> AR+origin-available PMM mean'}[kind]
            b = BIDX.get((h, target, kind)) if clim == 'fixed' else None
            ch = ('no (fixed climatology = B main scheme)' if clim == 'fixed' else
                  'new main scheme: recursive (origin-only) climatology (audit item 3)')
            add(f'3 OOS h={h}', f'[{target} target, {clim} climatology] {lab}: MSE ratio [MBB CI]; CW; DM-HLN Bartlett bw h-1 (rect); OOS R2 vs clim', role,
                lambda n, c, h=h, t=target, cl=clim, kd=kind: oos(n, c, h, t, cl, kd), b_idx=b, changed=ch)

# --- Section 4: pathways
def p9(n, c, spec, variant='main', L=8, lvl=95):
    ctrl = c if 'control' in spec else 'none'
    g = P9[(P9.sites == n) & (P9.variant == variant) & (P9.spec == spec) & (P9.control == ctrl)]
    col = f'excl0_{lvl}_mbb{L}' + ('_EXPLORATORY' if lvl == 90 else '')
    return f"{int(g[col].sum())}/9 (min BH q {g[f'q_BH9_mbb{L}'].min():.3f})"


for spec in ['AR+control', 'none', 'AR', 'control']:
    add('4 pathways (9 paths, exploratory)', f'[{spec}] paths whose time-grid MBB 95% CI excludes 0: L=8 / L=4 / L=12', 'exploratory',
        lambda n, c, s=spec: f'{p9(n, c, s, L=8)} / {p9(n, c, s, L=4)} / {p9(n, c, s, L=12)}',
        b_idx=104 if spec == 'AR+control' else (107 if spec == 'none' else None),
        changed='yes for M: 1/9 -> 0/9 (blocks on the 84-season grid, audit item 5; salinity winter fix)' if spec == 'AR+control' else 'new/updated')
    add('4 pathways (9 paths, exploratory)', f'[{spec}] 90% MBB (L=8) CI excludes 0 (EXPLORATORY ONLY)', 'exploratory (90%)',
        lambda n, c, s=spec: p9(n, c, s, lvl=90), b_idx=105 if spec == 'AR+control' else None, changed='')
add('4 pathways (9 paths, exploratory)', '[AR+control] HAC-Sobel 95% CI excludes 0', 'exploratory',
    lambda n, c: f"{int(P9[(P9.sites == n) & (P9.variant == 'main') & (P9.spec == 'AR+control') & (P9.control == c)].excl0_95_hac_sobel.sum())}/9",
    b_idx=106, changed='no')


def sal2(n, c, variant):
    g = P9[(P9.sites == n) & (P9.variant == variant) & (P9.spec == 'AR+control') & (P9.control == c) & (P9.mediator == 'Sal') & (P9.j == 2)].iloc[0]
    return f'ab={g.ab:.4f}; MBB L=8 [{g.mbb8_lo95:.4f}, {g.mbb8_hi95:.4f}], p={g.mbb8_p:.3f}; HAC-Sobel p={g.hac_sobel_p:.3f}; n={g.n}'


add('4 pathways (9 paths, exploratory)', 'Sal lead-2 path (AR+control): ab; time-grid MBB 95% CI', 'exploratory', lambda n, c: sal2(n, c, 'main'),
    b_idx=110, changed='yes: CI now includes 0 (time-grid blocks; salinity winter fix moves ab -0.0074 -> -0.0070)')
add('4 pathways (9 paths, exploratory)', 'Sal lead-2 path, exposure strictly precedes mediator (SENS)', 'sensitivity', lambda n, c: sal2(n, c, 'exposure precedes mediator (SENS)'), changed='new')
add('4 pathways (9 paths, exploratory)', 'first differences (control spec): paths excluding 0 at 95% (L=8)', 'sensitivity',
    lambda n, c: p9(n, c, 'control', variant='first differences (SENS)'), changed='new')
add('4 pathways (9 paths, exploratory)', 'exposure precedes mediator (AR+control): paths excluding 0 at 95% (L=8)', 'sensitivity',
    lambda n, c: p9(n, c, 'AR+control', variant='exposure precedes mediator (SENS)'), changed='new')


def g30(n, c, spec):
    ctrl = c if 'control' in spec else 'none'
    g = G30[(G30.sites == n) & (G30.spec == spec) & (G30.control == ctrl)]
    return (f"Sobel 95% {int(g.excl0_95_sobel.sum())}/30, MBB 95% {int(g.excl0_95_mbb8.sum())}/30; "
            f"90% (exploratory): Sobel {int(g.excl0_90_sobel_EXPLORATORY.sum())}/30, MBB {int(g.excl0_90_mbb8_EXPLORATORY.sum())}/30")


for spec, bi in [('none', 113), ('AR', 117), ('control', 121), ('AR+control', 125)]:
    add('4b Table-5 grid (30 paths, exploratory)', f'[{spec}] paths excluding 0', 'exploratory', lambda n, c, s=spec: g30(n, c, s), b_idx=bi,
        changed='Sal cells: salinity winter fix; MBB on the 84-season grid')

# --- Section 5-6: phase composites and Fig. 5e
def ph(n, series, what):
    g = PH[(PH.sites == n) & (PH.series == series)]
    p = g[g.season == 'pooled'].iloc[0]
    if what == 'pooled':
        return (f'diff {p.diff_neg_minus_pos:.2f}; g={p.hedges_g:.2f} CBB [{p.g_lo95_cbb8:.2f}, {p.g_hi95_cbb8:.2f}] (iid ref [{p.g_lo95_iid_REFERENCE:.2f}, {p.g_hi95_iid_REFERENCE:.2f}]); '
                f'block-perm p {f3(p.p_blockperm_2yr)}/{f3(p.p_blockperm_3yr)}/{f3(p.p_blockperm_4yr)} (2/3/4-yr); rotation p {f3(p.p_rotation)}; n {p.n_neg}/{p.n_pos}')
    s = g[g.season != 'pooled']
    return (f"uncorrected block-perm p<.05 (2/3/4-yr): {(s.p_blockperm_2yr < .05).sum()}/{(s.p_blockperm_3yr < .05).sum()}/{(s.p_blockperm_4yr < .05).sum()} of 4; "
            f"Holm(4) passes: {(s.holm4_blockperm_2yr < .05).sum()}/{(s.holm4_blockperm_3yr < .05).sum()}/{(s.holm4_blockperm_4yr < .05).sum()}; "
            f"Summer p {f3(s[s.season == 'Summer'].p_blockperm_2yr.iloc[0])} Holm {f3(s[s.season == 'Summer'].holm4_blockperm_2yr.iloc[0])}; "
            f"ANOVA (ref) p<.05 {(s.anova_p_REFERENCE < .05).sum()}/4; ANOVA residual lag-1 AC {p.anova_resid_lag1_seasonal_grid:.2f}")


for series, lab in [('AB_anom', 'main AB anomaly'), ('AB_ty_anom', 'typhoon-excluded AB (R1 Fig. 6 input)')]:
    add('5 PMM phase (Fig. 6)', f'{lab}: pooled Neg-Pos', 'primary: CBB CI and block-perm (2-yr main; 3/4-yr sensitivity)',
        lambda n, c, s=series: ph(n, s, 'pooled'), b_idx=133 if series == 'AB_anom' else None,
        changed='yes: g CI now circular block bootstrap (audit item 6); 3- and 4-yr blocks added; both series reported for both site sets')
    add('5 PMM phase (Fig. 6)', f'{lab}: per season', 'primary', lambda n, c, s=series: ph(n, s, 'season'), b_idx=134 if series == 'AB_anom' else None, changed='Holm and 3/4-yr blocks added')

add('6 Fig. 5e annual', 'annual r(AB, PMMANN0); n; p naive / p (a) [N_eff] / p (b) [N_eff] / p (c)', 'primary (a); reference naive; sensitivity (b),(c)',
    lambda n, c: (lambda g: f'{g.r:.3f}; n={g.n}; {f3(g.p_naive)} / {f3(g.p_a)} [{g.neff_a:.1f}] / {f3(g.p_b)} [{g.neff_b:.1f}] / {f3(g.p_c)}')(F5[(F5.sites == n) & F5.annual_PMM.str.startswith('PMMANN0')].iloc[0]),
    changed='new (audit note: p = .007 without autocorrelation adjustment)')
add('7 reused', 'spectral analysis (wp1) and Kalman / multiple imputation (wp8)', 'reused',
    lambda n, c: 'copied from B_reviewer/results/M' + ('5' if n == 5 else '') + ' -> results/reused/; not re-run; not independently audited (control-independent: same files for M/C/S)',
    changed='not re-run')

# --- Save
M = pd.DataFrame(rows)
M.to_csv(f'{RS}/master_final.csv', index=False, encoding='utf-8-sig')
pd.set_option('display.width', 300); pd.set_option('display.max_colwidth', 120)
print(len(M), 'rows'); print((M[['M', 'C4', 'S4', 'M5', 'C5', 'S5']].astype(str).apply(lambda s: s.str.startswith('ERR'))).sum())
