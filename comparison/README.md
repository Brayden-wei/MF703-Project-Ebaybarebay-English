# Comparing 15-minute Bitcoin return forecasts

We scored AR, Ridge and LightGBM at the same 59,633 quarter hours. LightGBM had the lowest RMSE, just 0.00039 basis points below Ridge. Ridge had the lowest MAE. The paired comparison gives little evidence that the two differ in mean squared error.

## Run from the project root

```bash
python -m pip install numpy pandas matplotlib
python comparison/compare.py
python comparison/figures.py
```

The first command can be skipped if the project dependencies are installed. No model training or network access is needed to score the forecasts. We tested the scripts with Python 3.12.

Each comparison creates a dated folder under `comparison/runs/` using UTC. The plotting script reads the newest run, or use `--run PATH` to select a particular folder. Running it again replaces the charts in that folder. Keep generated files out of the source submission.

## Test results

The processed-v1 test period runs from 2024-01-01 00:00 through 2025-09-14 23:30 UTC. Each timestamp marks the start of a forecast. The March 2025 outage and the time needed to rebuild rolling features leave 174 quarter hours unavailable. The scripts check the remaining schedule, reject duplicate or unordered timestamps and require realized returns to agree within 1e-12. No rows are dropped to match forecasts.

| Forecast | RMSE (bp) | MAE (bp) | RMSE reduction vs. zero |
|---|---:|---:|---:|
| LightGBM | 26.48809 | 17.25370 | 0.03537% |
| Weighted Ridge | 26.48848 | 17.23589 | 0.03389% |
| Zero return | 26.49746 | 17.26360 | 0.00000% |
| Weighted AR(4) | 26.50958 | 17.24341 | −0.04573% |

The test inputs are `results/ar_predictions.csv`, `results/ridge_predictions.csv` and `results/lightgbm_predictions.csv`. Only rows marked `test` enter the ranking. The zero forecast holds the latest price fixed. A positive gain means lower error. One basis point equals 0.0001 in decimal returns.

## Finding a result in the report

| Report | File or calculation |
|---|---|
| Figure 2 and Table 3 | `notebooks/ar/analysis/ar_experiments.csv` supplies the lag curves and `ar_order4.csv`. The reported AR is the row marked `presented_model`. |
| Tables 6–7 | `tree_features.csv` and `tree_volatility.csv` summarize the saved `notebooks/lightgbm/analysis/lightgbm_experiments.json` log. |
| Table 8 | `validation.csv` combines annual scores from those logs with Ridge validation predictions. The equal-year row averages percentage reductions. The pooled row combines squared errors before taking the square root. |
| Table 9 | `test_summary.csv` includes basis-point errors, gains and correlations. Correlation is undefined for the constant zero forecast. `metrics.csv` keeps the project’s four-column format in decimal units. |
| Figure 3 | `daily_sse_reduction.csv` gives daily squared-error savings against zero. The plot accumulates them in squared basis points. `yearly_gain_pct.csv` compares each year separately. |
| Figure 4 | `loss_attribution.csv` splits observations at the 95th percentile of absolute realized returns. Each group uses the full sample denominator, so the two contributions add to the total improvement. This split is only available after the outcome. |
| Section 4.2 | `top_dates.csv` ranks days by LightGBM's savings against zero. The five largest account for 59.2% of net savings, including losing days in the denominator. |

In `tests.csv`, the loss difference is reference squared error minus model squared error. The two-sided test uses a normal approximation with Newey–West standard errors and 16 lags. The 95% intervals for relative RMSE reductions use 2,000 paired draws of whole UTC days with seed 42. They condition on the selected forecasts. They do not account for model selection.

The graphs are saved as PNG and PDF. The extra `metrics.png` compares RMSE and MAE side by side.

## Two optional inputs

**Figure 1.** The three prediction files do not cover the training years. For the full volatility history, place the team's existing `features_15min.parquet` under `data/processed/processed-v1/` and install `pyarrow`. The script also accepts the original AR input CSV or its gzip copy. To use a file outside the repository, run

```bash
python comparison/figures.py --history path/to/features_15min.parquet
```

This reads only `timestamp` and `y_true` and calculates the monthly sample standard deviation across the available quarter hours. Without a history file, Figures 2–4 and the error chart still run.

**Table 5.** The final Ridge forecasts contain only the selected model. To summarize the full search, use the existing `validation_candidates.csv` from the Ridge training run. Replace the example path with its location.

```bash
python comparison/compare.py --ridge-candidates outputs/ridge/my_run/validation_candidates.csv
python comparison/figures.py
```

The additional `ridge_search.csv` reports the lowest pooled validation RMSE within each feature set and half-life. Tables 1, 2 and 4 describe the data preparation, calendar and candidate design in the original model scripts.
