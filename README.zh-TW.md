# 恆春海草–PMM：第二次修訂（R2）分析程式

本 repository 為論文 *"Seagrass dynamics in southern Taiwan are linked to large-scale climatic fluctuations across the Pacific basin"*（Ecological Informatics, ECOINF-D-26-01737）第二次修訂版的統計與作圖程式與資料。

未包含：Table 1、Fig. 1、Fig. 9。

## 資料、引用與授權

- Data availability 聲明：[`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md)
- 引用：[`CITATION.cff`](CITATION.cff)；Zenodo concept DOI [10.5281/zenodo.18353346](https://doi.org/10.5281/zenodo.18353346)（永遠指向最新版本）
- 授權：程式 MIT、作者資料 CC BY 4.0（見 [`LICENSE`](LICENSE)）；`data/gridded/` 內的第三方格點資料沿用原提供者的使用條款
- English：[`README.md`](README.md)

## 執行

```bash
pip install -r requirements.txt
bash run_all.sh          # 約 8 分鐘；random seed 20261109
```

所有路徑皆相對於此資料夾（`scripts/paths.py`）。執行後會建立 `data/derived/`、`results/`、`figures/`。

## 資料夾

| 資料夾 | 內容 |
|---|---|
| `data/raw/` | 作者的測站與合成資料 workbook（`KT_seagrass_lin.xlsx`、`T_NO_W_season.xlsx`、`T_NO_W_year.xlsx`、`PMM相位.xlsx`、`seagrass_all_data_github.xlsx`） |
| `data/frozen/` | 固定輸入：含 Kalman 插補 AB 異常值的 R2 季節資料表（`season_full_{4,5}site_1997_2024.csv`）；Granger 輸入序列（`granger/`）；營養鹽分析用的測站營養鹽與鹽度紀錄及 R1 對照表（`nutrients/`） |
| `data/gridded/` | 圖 5、7 的年度場資料：NOAA OISST v2.1 SST（1°）、NOAA 內插 OLR、TCCIP 0.01° 溫度與降雨、ERA5-Land 地表淨太陽輻射。npz 檔由原始資料前處理而來，前處理腳本未附 |
| `scripts/analysis/` | 資料建置與統計 |
| `scripts/imputation/` | 缺值與插補（以 `SITES=4` 或 `SITES=5` 執行） |
| `scripts/granger/` | Granger 分析 |
| `scripts/nutrients/` | 營養鹽分析 |
| `scripts/typhoon/` | 排除颱風的敏感度分析 |
| `scripts/figures/` | 作圖程式；`Fig2_flowchart.html` 為 Fig. 2 的原始檔 |

## 論文項目對照

4 = 四草場合成（主文）；5 = 五草場合成（補充材料）。

| 項目 | 程式 | 輸出（執行後產生） |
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

## 備註

- `fig6_fig8_box_scatter.py` 讀取 `nutrients_r1_timing.py` 產生的 Fig. 8 繪圖資料，因此營養鹽步驟須在作圖之前執行。
- Fig. 6 的相位統計（Hedges' g、block permutation）在 `analysis/f06_phase.py`（Table S13）。
- `a2_figures.py` 產生的 `figures/Fig5e_{4,5}site.png` 是 R1 版面板的重現；R2 面板為 `Fig5e_panel_4site.png`。
- 圖 5、7 的海岸線在不同 cartopy 版本間可能略有差異，繪製的數值不受影響。
- 推論慣例（有效樣本數、相位隨機化、多重檢定家族）見 `scripts/analysis/f_lib.py`。
