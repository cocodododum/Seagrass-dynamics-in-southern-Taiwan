#!/bin/bash
# Run the full pipeline from the repository root:  bash run_all.sh
set -e
cd "$(dirname "$0")"
PY=${PY:-python3}
mkdir -p results/imputation results/typhoon
A=scripts/analysis

# 1. seasonal composites (4 and 5 meadows)
$PY $A/a0_build.py 5
$PY $A/a0_build.py 4
$PY $A/a2_figures.py

# 2. final analysis dataset
$PY $A/f01_build.py

# 3. statistics (Tables 2-6, S1-S20)
for f in f02_leadlag f02b_h1_precision f02c_selection_family f03_pmm_beyond_enso f04_oos f05_pathways f05b_table5_layout f06_phase f07_fig5e_stats f08_master; do
  echo "== $f"; $PY $A/$f.py > results/$f.log 2>&1
done

# 4. imputation (Tables S5, S6)
for n in 4 5; do
  for f in wp8_missing_pattern wp8_kalman_identify wp8_multiple_imputation wp8_site_composition; do
    echo "== $f ($n meadows)"; SITES=$n $PY scripts/imputation/$f.py > results/imputation/${f}_sites$n.log 2>&1
  done
done

# 5. Granger analyses (Table 7, Tables S15b, S21, S22)
$PY scripts/granger/granger_single_equation.py
$PY scripts/granger/granger_var_stationarity.py

# 6. nutrients (Fig. 8, Fig. S1, Table S23)
$PY scripts/nutrients/nutrients_r1_timing.py > results/nutrients.log 2>&1

# 7. typhoon-excluded sensitivity (Tables S10, S11, S11b)
$PY scripts/typhoon/s78.py > results/typhoon/s78.log 2>&1
$PY scripts/typhoon/rebuild.py > results/typhoon/rebuild.log 2>&1

# 8. figures
F=scripts/figures
$PY $F/fig5ad.py 0.05
$PY $F/fig5e.py
$PY $F/fig5_compose.py
$PY $F/fig7.py 0.05
$PY $F/figS2_imputation.py
$PY $F/fig6_fig8_box_scatter.py
echo done
