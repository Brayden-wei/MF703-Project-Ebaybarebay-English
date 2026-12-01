# LightGBM for 15-minute Bitcoin returns

Model owner: Leping Tang. The GitHub username is pending confirmation.

## Research questions

1. Does LightGBM forecast BTC returns more accurately than a zero-return prediction on the team's test schedule?
2. Do 300- and 900-minute price features or RSI and MACD improve validation performance beyond the 39 shared BTC features?

## Data and execution

Use the team's `raw-v1` data as processed in the official `processed-v1` release. The inputs are `features_15min.parquet`, `evaluation_index.csv`, and `btc_1min_clean.parquet`. The default data location is `data/processed/processed-v1` relative to the repository. From the repository root, run:

```powershell
python -m pip install -r requirements.txt
python notebooks/lightgbm/train_lightgbm.py --jobs 6
```

For files downloaded to a different folder, pass `--data-dir "<path to processed-v1>"`. For the local Drive layout, use `--data-dir data/processed/drive/processed-v1`. The code records a run ID, run date, Git commit when available, Python and LightGBM versions, and the script's SHA-256 in `analysis/lightgbm_experiments.json`.

The reported environment uses Python 3.12.14, pandas 3.1.0, NumPy 2.5.4, SciPy 1.18.1, LightGBM 4.7.0, PyArrow 26.0.1 and Matplotlib 3.11.2. The reported run uses six LightGBM threads. Different library or thread settings can give small numerical differences.

## Features and data handling

The target is BTC's decimal log return over the next 15 minutes. The shared table supplies 39 complete predictors. Additional candidates are the 300- and 900-minute log returns and moving-average gaps, plus 14-period RSI and normalized 12/26 MACD calculated from completed 15-minute closes. The 60-minute counterparts are already shared. Gaps are kept as missing in the minute grid. RSI and MACD reset after missing quarter-hour closes. Rolling indicators that lack history can be missing during warm-up, though the common evaluation schedule may already exclude affected rows. LightGBM handles any remaining missing feature values natively and every required evaluation row is retained. Zero-volume bars follow the data lead's convention, and the features and predictions stay in their original units.

The [Kaggle baseline](https://www.kaggle.com/code/cookingfunda/crypto-return-prediction-ridge-lightgbm) informs the short-horizon return and candle features. The [third-place training notebook](https://www.kaggle.com/code/sugghi/training-3rd-place-solution) applies 60-, 300-, and 900-minute features to 14 assets and adds market averages and asset-minus-market features. This implementation uses its single-asset price transformations on BTC. Kaggle evaluated market-adjusted returns using weighted correlation. MF703 uses raw BTC log returns and RMSE.

## Time boundaries and model selection

- Feature timestamps are availability times, one minute after the source bar opens. Rolling windows use completed closes through the prediction time. Targets and price metadata are excluded from model inputs.
- The scoring folds are calendar years 2021, 2022 and 2023. A training label must end at or before the start of its scoring fold. Inside each training period, the final six months determine the tree count using RMSE, a 600-tree cap and 35-round patience. Labels for the inner fit must also end at or before the inner stopping period starts. The model is then refitted on the entire outer training period with that tree count before predicting the scoring year.
- The selection score is the mean of the three annual ratios `RMSE(model) / RMSE(zero return)`. Each year has equal weight. Pooled RMSE and MAE are also reported. A feature addition is eligible when its ratio is at or below 0.9995, a minimum 0.05% improvement relative to the zero-return benchmark. Incremental change against the matched feature reference is recorded separately.
- The final tree count comes from early stopping on July–December 2023. The selected model is then fitted on all 2017–2023 development samples and scored on the common test schedule. Volatility-group cutoffs come from development data.

## Fixed search grid

The initial model uses depth 4, 12 leaves, minimum leaf size 1,024, learning rate 0.03 and L2 of 5. After selecting features, cross the eight tree structures below with five parameter profiles. The initial model remains eligible. Use seed 42 for the fits and bootstrap.

| Tree depth | Leaves | Minimum leaf size before profile override |
| ---: | ---: | ---: |
| 3 | 7 | 2,048 |
| 4 | 12 | 512 |
| 5 | 16 | 1,024 |
| 5 | 20 | 512 |
| 6 | 24 | 1,024 |
| 6 | 32 | 256 |
| 7 | 48 | 128 |
| 8 | 64 | 256 |

| Profile | Overrides |
| --- | --- |
| `base` | Initial learning rate and regularization |
| `colsample` | Feature sampling 0.75 |
| `regularized` | L1 0.5, L2 2, feature sampling 0.85 |
| `slow` | Learning rate 0.015, L2 12, feature sampling 0.85 |
| `kaggle3rd_leaf50` | Minimum leaf size 50, row sampling 0.7 every round, L1 0.5, L2 2, and Extra Trees |

## Test reuse and diagnostics

The team test interval had already been used to score earlier work. The revised protocol addresses the reuse of scoring years for early stopping, unequal influence of validation years, and a search-grid boundary. Those issues were identified before this run. The revised feature and parameter choices use development data only, and the revised configuration is scored once on the team test interval. The result is a comparison on that same interval.

The error test uses a two-sided Diebold–Mariano statistic with Newey–West variance on paired squared errors. A 2,000-draw bootstrap resamples UTC days, keeping all observations within a sampled day together. Reporting also includes Pearson correlation, sign accuracy on nonzero realized returns, and out-of-sample R² versus zero.

## Results

Run `lgbm-20261127-01` was executed on November 27, 2026. The pre-run code and selection protocol were committed locally as `ff061d9`.

| Validation configuration | Mean annual RMSE ratio | Pooled RMSE |
| --- | ---: | ---: |
| Zero-return benchmark | 1.00000000 | 0.00372947 |
| 39 shared features | 0.99915824 | 0.00372491 |
| Shared plus long returns | 0.99911165 | 0.00372460 |
| Shared plus long moving-average gaps | 0.99906263 | 0.00372456 |
| Shared plus both long groups | 0.99907200 | 0.00372462 |
| Shared plus RSI and MACD | 0.99898900 | 0.00372410 |
| Shared plus RSI, MACD and long moving-average gaps | 0.99898908 | 0.00372408 |
| Tuned model with RSI and MACD | 0.99804694 | 0.00371690 |

The best stand-alone long addition lowered the mean annual ratio by about 0.010% relative to the shared LightGBM. It cleared the eligibility cutoff against zero, and its incremental improvement over the shared model was below 0.05%. Adding it to RSI and MACD left the selection score effectively unchanged. One possible explanation is overlapping information with the existing 240- and 1,440-minute features. This experiment does not identify the cause. Validation differences are small and the exact ordering may be sensitive to the sample.

| Parameter | Final value | Values evaluated |
| --- | ---: | --- |
| Maximum depth | 7 | 3, 4, 5, 6, 7, 8 |
| Leaves | 48 | 7, 12, 16, 20, 24, 32, 48, 64 |
| Minimum leaf size | 128 | 50, 128, 256, 512, 1,024, 2,048 |
| Learning rate | 0.03 | 0.015, 0.03 |
| L1 / L2 | 0 / 5 | L1: 0, 0.5. L2: 2, 5, 12 |
| Feature sampling | 0.75 | 0.75, 0.85, 1.0 |
| Row sampling / frequency | 1.0 / 0 | 1.0 / 0 and 0.7 / 1 |
| Extra Trees | Off | On, off |
| Boosting rounds | 7 | Inner early stopping with a cap of 600 |

The depth-7 configuration had the lowest mean validation ratio. The depth-8 configurations did not improve it. Validation fits used 107, 19, and 1 tree for 2021, 2022, and 2023. The July–December 2023 stopping window selected 7 trees for the final fit.

| Model | Test RMSE | Test MAE |
| --- | ---: | ---: |
| LightGBM | 0.00264881 | 0.00172537 |
| Zero return | 0.00264975 | 0.00172636 |

The test RMSE fell by 0.0354%, and MAE fell by 0.0573%. The paired Diebold–Mariano statistic is -2.887 (p = 0.00390). The daily bootstrap 95% interval for the relative RMSE change is [-0.0601%, -0.0128%]. These results support a small error advantage on this test interval. Pearson correlation is 0.0353, directional accuracy on nonzero returns is 51.84%, and out-of-sample R² versus zero is 0.000707.

| Test volatility group | Rows | Model RMSE | Zero RMSE | RMSE ratio |
| --- | ---: | ---: | ---: | ---: |
| Low | 39,496 | 0.00173087 | 0.00173127 | 0.99977 |
| Middle | 14,215 | 0.00310289 | 0.00310322 | 0.99989 |
| High | 5,922 | 0.00524974 | 0.00525315 | 0.99935 |

## Limitations

The absolute improvement is small and is conditional on the team's previously viewed test period. The analysis does not use trading costs or estimate trading performance. The day bootstrap captures dependence within UTC days. Longer-range dependence or a new market regime may change the result.

## Outputs

- `results/lightgbm_predictions.csv` contains `timestamp,y_true,y_pred,split` for the 59,633 prescribed test rows.
- `results/lightgbm_metrics.csv` contains the LightGBM test RMSE and MAE.
- `notebooks/lightgbm/analysis/` contains the experiment record and diagnostics.
