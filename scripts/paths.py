# Project paths
import sys
from pathlib import Path

# --- Folders
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
FROZEN = ROOT / 'data' / 'frozen'
GRID = ROOT / 'data' / 'gridded'
DERIVED = ROOT / 'data' / 'derived'
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'

# --- Create output folders and register script folders
for _p in (DERIVED, RESULTS, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
for _sub in ('analysis', 'imputation', 'typhoon', 'granger', 'nutrients', 'figures'):
    _d = str(ROOT / 'scripts' / _sub)
    if _d not in sys.path:
        sys.path.insert(0, _d)
