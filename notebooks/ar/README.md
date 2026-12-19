# Predicting the next 15 minutes with an autoregression

Haowen Wang · MF703 · Team Ebaybarebay

Would recent Bitcoin returns help predict the next quarter hour? Giving more weight to recent observations helped in validation. The improvement disappeared in the 2024–25 test period.

## Run the analysis

For a GitHub checkout, first place the shared processed-v1 input in the data directory described below.

From the directory containing `notebooks`, `data` and `results`, run

```bash
python -m pip install numpy pandas matplotlib
python notebooks/ar/ar.py
```

Tested with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3 and Matplotlib 3.10.8. The script uses no random draws. To keep the supplied results intact, add `--out rerun`.

The separate full replication archive (MF703_AR_Haowen_Wang.zip) includes `data/processed/processed-v1/ar_input.csv.gz`, a lossless gzip copy of the team's AR input. Leave it compressed. The script reads the target, split and 13 return columns. No network access is needed once the dependencies are installed.

The team repository excludes processed data from Git. Without the gzip file, the script looks for `features_15min.parquet` in the same directory (requires pyarrow). Alternatively, pass `--input path/to/ar_input.csv`. The packaged run uses the CSV snapshot. Its uncompressed SHA-256 is `8052aab729e39c7d58593c3a9c5d27760614478c984b185b205d9400ad469311`.

## What the model knows at noon

At 12:00 UTC the four inputs are the returns ending at 12:00, 11:45, 11:30 and 11:15, in that order. The forecast covers 12:00 to 12:15. All returns are natural log differences. The script checks lags against earlier targets by timestamp wherever a match exists. This avoids treating adjacent rows across the March 2025 data gap as consecutive observations.

We fit an intercept and four slopes by weighted least squares. An observation from 90 days before the fit date gets half the weight of one at the cutoff. At 180 days it gets a quarter. The four lags describe the past hour, while the half-life controls the contribution of older training examples.

## Why keep four lags?

We first fit on 2017–20 and predicted 2021. We then expanded the training period by a year for each of the 2022 and 2023 folds. Coefficients stayed fixed within each fold. We pooled 105,120 errors before taking the square root of their mean square.

| Specification | Order | Validation RMSE reduction vs. zero |
|---|---:|---:|
| Full-history OLS | 4 | 0.0169% |
| Last 12 months | 2 | 0.0621% |
| Last 6 months | 4 | 0.0710% |
| 105-day weighting | 2 | 0.0787% |
| 90-day weighting | 4 | 0.0786% |

Four lags minimized full-history OLS validation RMSE among orders 1–13. Shorter windows raised the question of whether recent data deserved more weight. Exponential weighting let us test that idea while retaining older observations.

The best weighted model in this grid used two lags and a 105-day half-life. Its RMSE was 0.003726533, compared with 0.003726538 for the 90-day AR(4). Keeping four lags made the comparison with OLS easier to interpret because only the training weights changed. The script reproduces the specification presented in class. The grid covers the window and weighting experiments behind slides 3–5. Other exploratory models, including volatility-dependent specifications, are outside this comparison.

## Test results

We estimated the five coefficients on 245,376 observations from 2017–23 and kept them fixed for 59,633 forecasts from 1 January 2024 through 14 September 2025. New realized returns entered the lag vector as they became available.

| Forecast | RMSE | MAE |
|---|---:|---:|
| Zero | 0.002649746 | 0.001726360 |
| OLS AR(4) | 0.002650484 | 0.001723756 |
| Weighted AR(4) | 0.002650958 | 0.001724341 |

The weighted forecast reduced MAE by 0.117% relative to zero, but increased RMSE by 0.046%. Squaring the errors gives larger misses more influence. By the team's primary measure, RMSE, neither AR model beat zero. OLS also edged out the weighted model on both measures. These differences measure forecast accuracy, not trading returns.

## Files written by ar.py

| Path relative to the project root | Contents |
|---|---|
| `results/ar_predictions.csv` | One row per test forecast. Timestamps are UTC forecast starts. |
| `results/ar_metrics.csv` | The team's AR entry, using the 90-day weighted model. |
| `notebooks/ar/analysis/ar_experiments.csv` | Annual and pooled validation scores for 169 fits per fold plus zero. Positive gain means lower RMSE. A zero half-life field denotes no weighting. |
| `notebooks/ar/analysis/ar_test_checks.csv` | Test errors, sample counts and fitted coefficients for the main comparison and cutoff check. The zero forecast has no estimated coefficients. |
| `notebooks/ar/analysis/ar_diagnostics.png` | Initial training autocorrelations, fixed-lag ADF statistic and validation gains by order. |
| `notebooks/ar/analysis/ar_forecast.png` | Realized and predicted returns on 2 January 2025, the illustrative day selected for slide 5. The panels use different scales. |
