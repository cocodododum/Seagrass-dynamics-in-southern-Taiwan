# Selection-aware family: AB, BB, cover x PMM leads 0-4 (15 tests)
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1])); import paths as RP
import sys, pandas as pd
from f_lib import bh, holm, F

# --- BH and Holm within the 15-test family
out = []
for n in (4, 5):
    R = pd.read_csv(f'{F}/results/leadlag_all_{n}site.csv')
    m = (R.table == 'Table2') & (R.predictor == 'PMM') & R.response.isin(['AB', 'BB', 'cover'])
    assert m.sum() == 15
    S = R[m].copy()
    for v in 'abc':
        S[f'q_sel15_{v}'] = bh(S[f'p_{v}']).values if hasattr(bh(S[f'p_{v}']), 'values') else bh(S[f'p_{v}'])
        S[f'holm_sel15_{v}'] = holm(S[f'p_{v}']).values if hasattr(holm(S[f'p_{v}']), 'values') else holm(S[f'p_{v}'])
    out.append(S[['sites', 'response', 'lead', 'r', 'p_a', 'p_b', 'p_c'] + [c for c in S.columns if 'sel15' in c]])

# --- Save and summarise
O = pd.concat(out)
O.to_csv(f'{F}/results/selection_family_sel15.csv', index=False)
pd.set_option('display.width', 220)
print(O.round(4).to_string())
for n in (4, 5):
    g = O[(O.sites == n) & (O.response == 'AB')]
    for v in 'abc':
        print(n, v, 'AB q range %.3f-%.3f' % (g[f'q_sel15_{v}'].min(), g[f'q_sel15_{v}'].max()),
              'holm range %.3f-%.3f' % (g[f'holm_sel15_{v}'].min(), g[f'holm_sel15_{v}'].max()),
              'BH pass', int((O[(O.sites == n)][f'q_sel15_{v}'] < .05).sum()), 'Holm pass', int((O[(O.sites == n)][f'holm_sel15_{v}'] < .05).sum()))
