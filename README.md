# Hengchun seagrass – PMM: code for the R2 revision

Statistics and figures for the second revision of *"Seagrass dynamics in southern Taiwan are linked to large-scale climatic fluctuations across the Pacific basin"* (Ecological Informatics, ECOINF-D-26-01737).

Not included: Table 1 and Figs. 1 and 9.

## Data, citation and licence

- Data availability statement: [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md)
- Citation: [`CITATION.cff`](CITATION.cff); Zenodo concept DOI [10.5281/zenodo.18353346](https://doi.org/10.5281/zenodo.18353346) (always resolves to the latest version)
- Licence: code MIT, authors' data CC BY 4.0 (see [`LICENSE`](LICENSE)). Third-party gridded products in `data/gridded/` keep the terms of their original providers
- Chinese version of this README: [`README.zh-TW.md`](README.zh-TW.md)

## Run

```bash
pip install -r requirements.txt
bash run_all.sh          # about 8 minutes; seed 20261109
```

All paths are relative to this folder (`scripts/paths.py`). Running the scripts creates `data/derived/`, `results/` and `figures/`.

## Folders

| Folder | Content |
|---|---|
| `data/raw/` | Authors' station and composite workbooks (`KT_seagrass_lin.xlsx`, `T_NO_W_season.xlsx`, `T_NO_W_year.xlsx`, `PMM相位.xlsx`, `seagrass_all_data_github.xlsx`) |
| `data/frozen/` | Fixed inputs: R2 seasonal tables with the Kalman-imputed AB anomaly (`season_full_{4,5}site_1997_2024.csv`); the Granger input series (`granger/`); station nutrient and salinity records and R1 reference tables for the nutrient analysis (`nutrients/`) |
| `data/gridded/` | Annual fields for Figs. 5 and 7: NOAA OISST v2.1 SST (1°), NOAA interpolated OLR, TCCIP 0.01° temperature and rainfall, ERA5-Land surface net solar radiation. The npz files were preprocessed from the original datasets; the preprocessing scripts are not included |
| `scripts/analysis/` | Data building and statistics |
| `scripts/imputation/` | Missing data and imputation (run with `SITES=4` or `SITES=5`) |
| `scripts/granger/` | Granger analyses |
| `scripts/nutrients/` | Nutrient analysis |
| `scripts/typhoon/` | Typhoon-excluded sensitivity analyses |
| `scripts/figures/` | Figure scripts; `Fig2_flowchart.html` is the source of Fig. 2 |

## Manuscript items

4 = four-meadow composite (main text); 5 = five-meadow composite (supplement).

| Item | Script | Output (created on run) |
|---|---|---|
| Seasonal composites and final analysis datasets | `analysis/a0_build.py`, `analysis/f01_build.py` | `data/derived/` |
| Table 2, S8; Table S3a | `analysis/f02_leadlag.py` | `results/Table2_new_{4,5}site.csv`, `leadlag_all_*.csv` |
| Table 3, S9; Table S3b | `analysis/f02_leadlag.py` | `results/Table3_new_*.csv` |
| Table 4, S12; Table S3c | `analysis/f02_leadlag.py` | `results/Table4_new_*.csv` |
| Table 5, S18; Table S14 | `analysis/f03_pmm_beyond_enso.py` | `results/step3_*.csv` |
| Table 6, S20 | `analysis/f05_pathways.py`, `analysis/f05b_table5_layout.py` | `results/step5_table5_grid30*.csv`, `Table5_layout_*.csv` |
| Table 7, S21, S22 | `granger/granger_single_equation.py`, `granger/granger_var_stationarity.py` | `results/granger/` |
| Table S1 | `analysis/f08_master.py` | `results/master_final.csv` |
| Table S2 | `analysis/f02_leadlag.py`, `analysis/f02c_selection_family.py` | `results/families_summary.csv`, `selection_family_sel15.csv` |
| Table S4 | `analysis/f02_leadlag.py`, `analysis/f02b_h1_precision.py`, `analysis/f03_pmm_beyond_enso.py` | `results/leadlag_all_*.csv`, `H1_phase_precision_100k.csv`, `step3_partial.csv` |
| Table S5 | `imputation/wp8_missing_pattern.py`, `imputation/wp8_kalman_identify.py`, `imputation/wp8_multiple_imputation.py` | `results/imputation/sites{4,5}/` |
| Table S6 | `imputation/wp8_multiple_imputation.py` | `results/imputation/sites{4,5}/wp8_mi_pooled.csv` |
| Tables S7, S16, S17 | `analysis/f04_oos.py` | `results/step4_oos_*.csv` |
| Tables S10, S11 | `typhoon/s78.py` | `results/typhoon/S7_S8_all.csv` (tables "S7"/"S8" in the file = S10/S11) |
| Table S11b | `typhoon/rebuild.py` | `results/typhoon/S7_S8_versions.csv`, `phase_versions.csv` |
| Table S13 | `analysis/f06_phase.py` | `results/step6_phase_composites.csv` |
| Table S15a | `analysis/f05_pathways.py` | `results/step5_stationarity.csv` |
| Table S15b | `granger/granger_var_stationarity.py` | `results/granger/stationarity_S15b.csv` |
| Table S19 | `analysis/f05_pathways.py` | `results/step5_pathways9*.csv` |
| Table S23 | `nutrients/nutrients_r1_timing.py` | `results/nutrients/TableS23_{4,5}site_R1_layout.csv` |
| Fig. 2 | `figures/Fig2_flowchart.html` (open in a browser) | — |
| Fig. 3, S3 | `analysis/a2_figures.py` | `figures/Fig3_{4,5}site.png` |
| Fig. 4, S4 | `analysis/a2_figures.py` | `figures/Fig4_{4,5}site.png` |
| Fig. 5 | `figures/fig5ad.py`, `figures/fig5e.py`, `figures/fig5_compose.py`; p values: `analysis/f07_fig5e_stats.py` | `figures/Fig5.png`, `results/step7_fig5e_annual.csv` |
| Fig. 6 | `figures/fig6_fig8_box_scatter.py` | `figures/Fig6_4meadows_scatter_stations.png` |
| Fig. 7 | `figures/fig7.py` | `figures/Fig7_p0.05.png` |
| Fig. 8 | `nutrients/nutrients_r1_timing.py` (data, ANOVA), `figures/fig6_fig8_box_scatter.py` (figure) | `figures/Fig8_4meadows_scatter_stations.png`, `results/nutrients/Fig8_ANOVA_R1_vs_4site.csv` |
| Fig. S1 | `nutrients/nutrients_r1_timing.py` | `figures/FigS1_4site_R1_timing.png` |
| Fig. S2 | `figures/figS2_imputation.py` | `figures/FigS2_imputation.png` |
| Fig. S5 | `figures/fig5e.py` | `figures/FigS5_5site.png` |
| Fig. S6 | `analysis/f06_phase.py` | `figures/Fig6_5site.png` |

## Notes

- `fig6_fig8_box_scatter.py` uses the Fig. 8 plot data written by `nutrients_r1_timing.py`, so the nutrient step runs before the figures.
- Phase statistics for Fig. 6 (Hedges' g, block permutation) are in `analysis/f06_phase.py` (Table S13).
- `figures/Fig5e_{4,5}site.png` from `a2_figures.py` are reproductions of the R1 panel; the R2 panel is `Fig5e_panel_4site.png`.
- Map coastlines in Figs. 5 and 7 can differ slightly between cartopy versions; the plotted values do not.
- Inference conventions (effective sample size, phase randomisation, multiple-testing families) are in `scripts/analysis/f_lib.py`.
