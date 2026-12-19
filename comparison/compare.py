"""Score the frozen MF703 forecasts and reproduce the comparisons in Section 4."""

import argparse
import json
from datetime import datetime, timezone
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "comparison" / "runs"
MODELS = ["AR", "Ridge", "LightGBM"]
BP = 10_000
TEST = pd.date_range("2024-01-01", "2025-09-14 23:30", freq="15min", tz="UTC")
# The outage and rolling-window warm-up remove 174 origins (Section 2.1).
TEST = TEST.difference(pd.date_range("2025-03-15", "2025-03-16 19:15", freq="15min", tz="UTC"))
SEED, DRAWS, LAGS = 42, 2000, 16


def read_predictions(model):
    path = ROOT / "results" / f"{model.lower()}_predictions.csv"
    data = pd.read_csv(path, usecols=["timestamp", "split", "y_true", "y_pred"])
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True)
    data = data.set_index("timestamp")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise ValueError(f"{path.name}: duplicate or unordered timestamps")
    if not np.isfinite(data[["y_true", "y_pred"]].to_numpy()).all():
        raise ValueError(f"{path.name}: non-finite return or forecast")
    return data


def match_test(files):
    """Check the full schedule before subtraction. An inner join could hide gaps."""
    actual = None
    forecasts = pd.DataFrame({"Zero": 0.0}, index=TEST)
    for model, frame in files.items():
        sample = frame.loc[frame.split == "test"]
        if not sample.index.equals(TEST):
            raise ValueError(f"{model}: expected all {len(TEST):,} UTC test times")
        if actual is None:
            actual = sample.y_true
        elif not np.allclose(sample.y_true, actual, atol=1e-12, rtol=0):
            raise ValueError(f"{model}: realized returns disagree with AR")
        forecasts[model] = sample.y_pred
    return actual, forecasts


def scores(actual, forecasts):
    errors = forecasts.sub(actual, axis=0)
    loss = errors ** 2
    rmse = np.sqrt(loss.mean())
    table = pd.DataFrame({"rmse": rmse, "mae": errors.abs().mean(),
                          "rank": rmse.rank(method="min").astype(int),
                          "gain_pct": 100 * (1 - rmse / rmse.Zero)})
    table["corr"] = forecasts[MODELS].corrwith(actual)
    table.index.name = "model"
    return table.sort_values("rank"), loss


def paired_test(diff):
    """Two-sided normal approximation for the mean loss difference, Bartlett HAC."""
    x = diff - diff.mean()
    # Estimate the variance of the sum, so the numerator below is also a sum.
    variance = np.sum(x * x)
    for lag in range(1, LAGS + 1):
        weight = 1 - lag / (LAGS + 1)
        variance += 2 * weight * np.sum(x[lag:] * x[:-lag])
    if variance <= 0:
        return np.nan, np.nan
    statistic = diff.sum() / sqrt(variance)
    return statistic, erfc(abs(statistic) / sqrt(2))


def inference(loss, daily):
    rng = np.random.default_rng(SEED)
    # Every model gets the same draws. Counts cancel in each paired RMSE ratio,
    # even if a draw includes the shorter last day more than once.
    picks = rng.integers(0, len(daily), size=(DRAWS, len(daily)))
    boot = {m: np.sqrt(daily[m].to_numpy()[picks].sum(axis=1)) for m in daily}
    pairs = [(m, "Zero") for m in MODELS] + [("LightGBM", "Ridge")]
    rows = []
    for model, ref in pairs:
        stat, p = paired_test((loss[ref] - loss[model]).to_numpy())
        gain = 100 * (1 - sqrt(loss[model].sum() / loss[ref].sum()))
        bounds = np.percentile(100 * (1 - boot[model] / boot[ref]), [2.5, 97.5])
        rows.append([model, ref, gain, stat, p, *bounds])
    return pd.DataFrame(rows, columns=["model", "reference", "gain_pct", "stat",
                                       "p_value", "low95_pct", "high95_pct"])


def attribution(actual, loss):
    """Split realized moves after forecasting. Both groups use the full denominator."""
    cutoff = actual.abs().quantile(0.95)
    large = actual.abs() >= cutoff
    absolute = np.sqrt(loss)
    rows = []
    for label, mask in [("Lower 95%", ~large), ("Upper 5%", large)]:
        share = loss.Zero[mask].sum() / loss.Zero.sum()
        for model in MODELS:
            mse = (loss.Zero - loss[model])[mask].sum() / len(loss)
            mae = (absolute.Zero - absolute[model])[mask].sum() / len(loss)
            rows.append([label, model, mask.sum(), cutoff * BP, share, mse * BP**2, mae * BP])
    return pd.DataFrame(rows, columns=["sample", "model", "n", "cutoff_bp", "zero_sse_share",
                                       "mse_contribution_bp2", "mae_contribution_bp"])


def validation(ridge, grid, log):
    """Combine the recorded AR and tree fold scores with Ridge's validation rows."""
    selected = grid.loc[grid.presented_model]
    if len(selected) != 1:
        raise ValueError("Expected one presented AR specification")
    ar = selected.iloc[0]
    tree = log["validation"][log["tuning_winner"]]["folds"]
    folds = {}
    for year in (2021, 2022, 2023):
        name = f"val{year}"
        fold = ridge.loc[ridge.split == name]
        expected = pd.date_range(str(year), periods=35040, freq="15min", tz="UTC")
        if not fold.index.equals(expected) or tree[name]["n"] != len(fold):
            raise ValueError(f"Unexpected validation schedule in {year}")
        base = np.sqrt((fold.y_true ** 2).mean())
        if not np.isclose(base, log["validation"]["zero_return"]["folds"][name]["rmse"],
                          rtol=0, atol=1e-12):
            raise ValueError(f"Benchmark mismatch in {year}")
        folds[year] = [base, ar[f"rmse_{year}"],
                       np.sqrt(((fold.y_true - fold.y_pred) ** 2).mean()), tree[name]["rmse"]]
    rms = pd.DataFrame.from_dict(folds, orient="index", columns=["Zero", *MODELS])
    gains = 100 * (1 - rms[MODELS].div(rms.Zero, axis=0))
    gains.loc["Equal years"] = gains.mean()
    # Each of these three years contains the same number of forecast origins.
    pooled = np.sqrt((rms ** 2).mean())
    rms.loc["Pooled"] = pooled
    gains.loc["Pooled"] = 100 * (1 - pooled[MODELS] / pooled.Zero)
    table = pd.concat([(rms * BP).add_suffix("_bp"), gains.add_suffix("_gain_pct")], axis=1)
    return table.reindex([2021, 2022, 2023, "Equal years", "Pooled"]).rename_axis("period")


def model_records(grid, log, candidates):
    """Read the team’s saved searches without refitting any model."""
    ar = grid.loc[(grid.order == 4) & (grid.method.isin(["EW", "OLS"]))]
    keys = ["shared_all", "with_long_returns", "with_long_ma", "with_both_long",
            "with_technical", "with_technical_and_long"]
    features = []
    for key in keys:
        trial = log["validation"][key]
        features.append([key, len(trial["features"]), trial["rel_rmse"]])
    groups = pd.DataFrame.from_dict(log["test_by_volatility"], orient="index")
    groups.index.name = "volatility"
    groups["share_pct"] = 100 * groups.n / groups.n.sum()
    groups["gain_pct"] = 100 * (1 - groups.rmse / groups.zero_rmse)
    tables = {"ar_order4": ar.set_index(["method", "half_life_days"])[["rmse_gain_pct"]],
              "tree_features": pd.DataFrame(features, columns=["features", "n", "ratio"]).set_index("features"),
              "tree_volatility": groups}
    if candidates:
        trials = pd.read_csv(candidates)
        if len(trials) != 52:
            raise ValueError("Table 5 requires the 52-candidate Ridge search")
        best = trials.sort_values("rmse").drop_duplicates(["feature_set", "half_life"])
        tables["ridge_search"] = best.assign(rmse_bp=best.rmse * BP).set_index("candidate_id")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ridge-candidates", type=Path, help="Optional validation_candidates.csv for Table 5")
    args = parser.parse_args()
    files = {m: read_predictions(m) for m in MODELS}
    actual, forecasts = match_test(files)
    summary, loss = scores(actual, forecasts)
    notes = ROOT / "notebooks"
    grid = pd.read_csv(notes / "ar/analysis/ar_experiments.csv")
    log = json.loads((notes / "lightgbm/analysis/lightgbm_experiments.json").read_text(encoding="utf-8"))
    if log["test_n"] != len(loss) or not np.isclose(
            log["test"]["rmse"], summary.at["LightGBM", "rmse"], atol=1e-12, rtol=0):
        raise ValueError("LightGBM log and prediction file do not match")

    daily = loss.groupby(TEST.normalize()).sum()
    savings = daily.rsub(daily.Zero, axis=0)[MODELS]
    savings.index.name = "date_utc"
    top = savings.LightGBM.nlargest(5).to_frame("sse_saved")
    top["share_of_net_pct"] = 100 * top.sse_saved / savings.LightGBM.sum()
    annual = np.sqrt(loss.groupby(TEST.year.rename("year")).mean())
    tables = model_records(grid, log, args.ridge_candidates)
    tables.update(metrics=summary[["rmse", "mae", "rank"]],
                  test_summary=summary.assign(rmse_bp=summary.rmse * BP, mae_bp=summary.mae * BP),
                  validation=validation(files["Ridge"], grid, log),
                  yearly_gain_pct=100 * (1 - annual[MODELS].div(annual.Zero, axis=0)),
                  daily_sse_reduction=savings, top_dates=top)
    tests = inference(loss, daily)
    moves = attribution(actual, loss)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out = RUNS / stamp
    out.mkdir(parents=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv")
    moves.to_csv(out / "loss_attribution.csv", index=False)
    tests.to_csv(out / "tests.csv", index=False)
    print(f"{len(loss):,} matched test forecasts | {len(daily)} UTC dates")
    print(summary.to_string(float_format=lambda x: f"{x:.9f}"))
    print(tests.to_string(index=False))
    print(f"Top five dates: {top.share_of_net_pct.sum():.1f}% of LightGBM's net savings")
    if not args.ridge_candidates:
        print("Table 5 uses a separate Ridge search log. See README.md for the optional flag.")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
