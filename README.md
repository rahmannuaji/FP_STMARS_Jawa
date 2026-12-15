# Conformalized ST-MARS for monthly rainfall in Java

Code, data and outputs for the paper "Conformalized Spatio-Temporal MARS for One-Month-Ahead Rainfall Forecasting in Java". The study forecasts monthly MERRA-2 rainfall for 44 grid cells over Java one month ahead with a spatio-temporal MARS model (ST-MARS) and wraps the forecasts in adaptive conformal prediction intervals, including a grid-normalized variant (ACP-n).

Every number, figure and table in the paper is produced by the notebooks and scripts in this repository. Figure 1 is the only drawing; it is made in draw.io and its source file is included.

## Layout

```
FP_STMARS_Jawa/
├── data_mentah/      raw inputs: MERRA-2 rainfall, surface meteorology, Niño 3.4 and DMI for 44 cells (2000-2025),
│                     CHIRPS v2.0 cell means (used only for the homogeneity check)
├── data_peta/        Natural Earth 1:10m land polygons for the maps
├── data_fitur/       features and spatial weight matrices written by data_preparation.ipynb
├── notebooks/        the analysis, in run order below; metrik.py holds the shared metrics
├── scripts/          paper_runtime_sensitivity.R, paper_figures_tables.py, download_chirps.py
├── results/
│   ├── predictions/  test-period forecasts per model and the conformal intervals
│   ├── tables/       metrics, tuning grids, knots and diagnostics written by the notebooks
│   ├── figures/      working figures from the notebooks (not used in the paper)
│   └── paper/        figures (PNG 600 dpi + PDF) and tables used in the paper
└── manuscript/       the manuscript in the IEEE Access Word template
```

## Design rules

- Chronological split: training 2001-2019, validation 2020-2022, test 2023-2025 (1,584 test points).
- Predictors for month t use information up to month t-1 only. Climatology, the cell-wise SD and the P15/P85 thresholds come from 2000-2019.
- Hyperparameters are chosen on validation. The test period is used once.
- Seed 42. Forecasts are truncated at zero and scored in mm/month.

## Notebooks

| Notebook | Language | What it does |
|---|---|---|
| `data_preparation.ipynb` | Python | Lags, rolling statistics, climate indices, spatial lags under three weight matrices, leakage test, Moran's I, MERRA-2 vs CHIRPS check |
| `baselines.ipynb` | Python | Climatology, seasonal naive and ST-Ridge |
| `st_mars.ipynb` | R | Teräsvirta and BDS tests, the MARS-T, MARS-TM, MARS-TMC and ST-MARS ablation, knots, 2015 sensitivity |
| `lightgbm.ipynb` | Python | LightGBM with TreeSHAP |
| `conformal_evaluation.ipynb` | Python | Gaussian, split conformal, ACP and ACP-n intervals; Kupiec and Christoffersen tests; DM tests; conditional coverage |

`notebooks/metrik.py` computes RMSE, MAE, R², skill score, dry/wet recall and F1, and residual Moran's I. The R notebook calls it from the command line, so all models are scored by the same code.

## Running

Python 3.12 and R 4.5. From this folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name fp-adl --display-name "Python (fp-adl)"
```

In R, once:

```r
install.packages(c("earth", "tseries", "IRkernel"))
IRkernel::installspec()
```

The R notebook calls `.venv/Scripts/python.exe` for the metrics. On macOS or Linux change `PY` in its setup cell to `.venv/bin/python`.

Run order:

```powershell
jupyter nbconvert --to notebook --execute --inplace notebooks/data_preparation.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/baselines.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/st_mars.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/lightgbm.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/conformal_evaluation.ipynb
Rscript scripts/paper_runtime_sensitivity.R
python scripts/paper_figures_tables.py
```

The three model notebooks can run in any order after `data_preparation`. `conformal_evaluation` needs all their predictions. `paper_runtime_sensitivity.R` refits the selected MARS models to time them and refits ST-MARS with anomaly spatial lags. `paper_figures_tables.py` writes everything in `results/paper/` and stops on an `assert` if a recomputed number differs from the notebook output.

`scripts/download_chirps.py` rebuilds the CHIRPS CSV from the source rasters. It needs internet access and `rasterio`; the notebooks only read the CSV.

## Where each paper item comes from

All figures except Figure 1 and all tables are written by `scripts/paper_figures_tables.py` from the notebook outputs in `results/tables` and `results/predictions`.

| Paper item | File in `results/paper/` |
|---|---|
| Fig. 1 workflow | `figures/methodology_flowchart.drawio` (draw.io source), exported to PNG and PDF |
| Fig. 2 study area | `figures/study_area_grid` |
| Fig. 3 Moran's I and MERRA-2 homogeneity | `figures/spatial_dependence_homogeneity` |
| Fig. 4 test series with ACP-n bands | `figures/test_series_acpn` |
| Fig. 5 Niño 3.4 response and MSE decomposition | `figures/nino34_effect_mse_decomposition` |
| Fig. 6 coverage by level, season, ENSO phase, cell group | `figures/conformal_reliability_conditional` |
| Fig. 7 maps of RMSE, coverage and width change | `figures/spatial_coverage_maps` |
| Fig. 8 monthly coverage | `figures/monthly_coverage` |
| Table I descriptive statistics | `tables/descriptive_statistics.csv` |
| Table III Moran's I and nonlinearity tests | `tables/morans_i_summary.csv`, `tables/linearity_tests.csv` |
| Table IV ablation | `tables/ablation.csv` |
| Table V ST-MARS hinge terms | `tables/st_mars_terms.csv` |
| Table VI point accuracy and DM tests | `tables/benchmark_test.csv` |
| Table VII residual diagnostics | `tables/residual_diagnostics.csv` |
| Table VIII interval calibration | `tables/interval_calibration.csv` |
| Table IX conditional coverage | `tables/conditional_coverage.csv` |
| Table X ACP-n sensitivity | `tables/acp_gamma_sensitivity.csv`, `tables/acp_scale_sensitivity.csv` |

Table II lists the predictors and has no data file. The remaining CSVs in `results/paper/tables/` hold numbers quoted in the text (VIF, key correlations, homogeneity check, 2015 sensitivity, MSE decomposition, runtime, monthly coverage).

To re-export Figure 1 after editing the diagram with the draw.io desktop command line:

```powershell
draw.io --export --format png --scale 3 --border 8 -o results/paper/figures/methodology_flowchart.png results/paper/figures/methodology_flowchart.drawio
draw.io --export --format pdf --crop -o results/paper/figures/methodology_flowchart.pdf results/paper/figures/methodology_flowchart.drawio
```

## Data sources

- MERRA-2 monthly rainfall and surface meteorology via NASA POWER.
- Niño 3.4 from NOAA ERSSTv5 and the Dipole Mode Index from HadISST1.1 (NOAA PSL).
- CHIRPS v2.0 from the Climate Hazards Center, UC Santa Barbara.
- Natural Earth land polygons (public domain).
