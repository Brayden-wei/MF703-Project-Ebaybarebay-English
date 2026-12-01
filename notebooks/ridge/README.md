# Ridge Regression · Bitcoin Returns

**Author:** Brayden-wei · **Data:** raw-v1 / processed-v1 · **Seed:** 42

## Quick start

Run from the project root with Python 3.10 or 3.11:

```bash
python -m pip install -r notebooks/ridge/requirements.txt
python notebooks/ridge/ridge.py --output outputs/ridge/my_run
```

This reads the shared data and root config.json, trains the model, and updates
both result CSVs. Run records are saved in outputs/ridge/my_run/.

Validation scores and selected parameters are saved with each run.
Use a new run directory each time. The recorded environment was Python 3.10.7 on
Windows; dependency versions are pinned in requirements.txt.

## Model

Predict the next 15-minute log return at UTC minutes 00, 15, 30, and 45:

$$
y_t = \ln\left(\frac{P_{t+15}}{P_t}\right).
$$

Here, $P_t$ is the Close of a completed minute bar available at prediction time.
Returns remain in decimal units.

| Component | Final setting |
|:---|:---|
| Inputs | 41 features: shared market features plus calendar sine/cosine encoding |
| Preprocessing | Weighted StandardScaler, fitted on training rows only |
| Estimator | Ridge with intercept; SVD solver |
| Sample weights | Exponential decay with a 365-day half-life |
| Regularization | $\lambda=1$, $\alpha=245375$ |

For sample age $a_i$ in days, weights are normalized to mean one:

$$
\widetilde w_i = 2^{-a_i/365},
\qquad
w_i = \frac{\widetilde w_i}{\frac{1}{N}\sum_{j=1}^{N}\widetilde w_j},
\qquad
\alpha = \lambda N.
$$

Ridge then fits the standardized inputs $\mathbf z_i$:

$$
(\widehat b,\widehat{\boldsymbol\beta})
= \underset{b,\boldsymbol\beta}{\operatorname{arg\,min}}
\left[
\sum_{i=1}^{N} w_i\left(y_i-b-\mathbf z_i^{\top}\boldsymbol\beta\right)^2
+ \alpha\lVert\boldsymbol\beta\rVert_2^2
\right].
$$

The feature list and search settings are in FEATURES, ALPHAS, and tune() in ridge.py.

## Validation

| Evaluation | Training years |
|:---|:---|
| 2021 | 2017–2020 |
| 2022 | 2017–2021 |
| 2023 | 2017–2022 |
| Test: 2024 onward | 2017–2023 |

52 candidates compare full/return-only features, fixed/sample-scaled regularization,
and 365/730-day training weights. Selection uses pooled validation RMSE.
Extensions must improve at least two years and lower pooled RMSE by at least
0.01% versus the best baseline. The 365-day weighting scheme was selected.

Training labels must end strictly before the next evaluation period. The final
model uses 245,375 eligible rows and remains frozen throughout testing. Shared
samples and zero-volume rows are retained; missing or nonfinite inputs stop the
run. Targets are not clipped or scaled. Shared rolling-feature formulas were not
supplied, limiting their full causal audit.

## Results

**Test period:** 2024-01-01 00:00 – 2025-09-14 23:30 UTC · **Samples:** 59,633

| Model | RMSE ↓ | MAE |
|:---|---:|---:|
| Zero-return baseline | 0.0026497462 | 0.0017263597 |
| Previous Ridge | 0.0026492551 | **0.0017226110** |
| Final weighted Ridge | **0.0026488482** | 0.0017235890 |

**RMSE over the entire test period is the primary metric; MAE is supplementary.**
RMSE improved slightly while MAE increased. The gain is small. Parameters were
selected on validation data; test results have been viewed in earlier iterations.

Five focused checks passed. The shortened script reproduces the previous final
model's predictions. Current run: core_final, 2026-12-01 UTC; base commit 3dc6e7e
with uncommitted changes. Each run saves its selected parameters and source hash.

## Submission

```text
notebooks/ridge/
├── ridge.py
├── README.md
└── requirements.txt
results/
├── ridge_metrics.csv
└── ridge_predictions.csv
```

| File | Columns | Coverage |
|:---|:---|:---|
| ridge_metrics.csv | model, rmse, mae | One row for the entire test period |
| ridge_predictions.csv | timestamp, y_true, y_pred, split | All 164,753 validation/test rows |

The integration lead uses compare.py for official cross-model ranking.

**References:** [G-Research discussion](https://www.kaggle.com/competitions/g-research-crypto-forecasting/discussion/286999),
[DRW writeup](https://www.kaggle.com/competitions/drw-crypto-market-prediction/writeups/a-short-crypto-alpha-chasing-race),
[DRW overview](https://www.kaggle.com/competitions/drw-crypto-market-prediction/overview).
