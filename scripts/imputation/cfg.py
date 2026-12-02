# Imputation run configuration (SITES=4 or 5)
import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import paths as RP

# --- Settings and paths
SITES = int(os.environ.get('SITES', '4'))
assert SITES in (4, 5), SITES
SEED = 20261109
DATA = RP.FROZEN / f'season_full_{SITES}site_1997_2024.csv'
RES = RP.RESULTS / 'imputation' / f'sites{SITES}'
RES.mkdir(parents=True, exist_ok=True)
