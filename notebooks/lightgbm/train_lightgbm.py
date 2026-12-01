"""Train and evaluate the MF703 LightGBM model on the shared BTC forecast grid."""

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import norm

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
META = ["timestamp", "price_t", "price_t_plus_15", "y_true", "split"]
BASE = dict(max_depth=4, num_leaves=12, min_child_samples=1024,
            learning_rate=0.03, reg_lambda=5.0)
ES_MONTHS = 6
MIN_FEATURE_GAIN = 0.0005
STRUCTURES = [(3, 7, 2048), (4, 12, 512), (5, 16, 1024), (5, 20, 512),
              (6, 24, 1024), (6, 32, 256), (7, 48, 128), (8, 64, 256)]
PROFILES = {
    "base": {},
    "colsample": dict(colsample_bytree=0.75),
    "regularized": dict(reg_alpha=0.5, reg_lambda=2.0, colsample_bytree=0.85),
    "slow": dict(learning_rate=0.015, reg_lambda=12.0, colsample_bytree=0.85),
    "kaggle3rd_leaf50": dict(subsample=0.7, subsample_freq=1, reg_alpha=0.5,
                             reg_lambda=2.0, extra_trees=True, min_child_samples=50),
}


def scores(actual, prediction):
    error = np.asarray(actual) - np.asarray(prediction)
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error)))}


def load_inputs(data_dir, config):
    data = pd.read_parquet(data_dir / "features_15min.parquet")
    index = pd.read_csv(data_dir / "evaluation_index.csv")
    for frame in (data, index):
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        ts = frame["timestamp"]
        if (ts.isna().any() or not ts.is_unique or not ts.is_monotonic_increasing
                or (ts.dt.minute % config["task"]["sample_interval_minutes"] != 0).any()
                or (ts != ts.dt.floor("min")).any()):
            raise ValueError("Expected unique, sorted UTC quarter-hour timestamps.")
    features = [col for col in data if col not in META]
    if len(features) != 39 or not np.isfinite(data[features + ["y_true"]]).all().all():
        raise ValueError("Expected 39 finite shared features and finite targets for processed-v1.")
    splits = config["split"]
    expected = np.full(len(data), "train", dtype=object)
    for year in splits["validation_years"]:
        expected[data.timestamp.dt.year == year] = f"val{year}"
    expected[data.timestamp >= pd.Timestamp(splits["test_start"], tz="UTC")] = "test"
    if not np.array_equal(expected, data["split"]):
        raise ValueError("Shared split labels do not match config.json.")
    evaluation = data.loc[data["split"] != "train", ["timestamp", "y_true", "split"]]
    pd.testing.assert_frame_equal(
        evaluation.reset_index(drop=True), index[evaluation.columns].reset_index(drop=True),
        check_dtype=False, check_exact=False, atol=5e-14, rtol=1e-11,
    )
    if int(index["split"].eq("test").sum()) != 59_633:
        raise ValueError("Unexpected processed-v1 test count.")
    return data, index, features


def add_features(data, minute_path):
    minute = pd.read_parquet(minute_path, columns=["available_time", "Close"])
    minute["available_time"] = pd.to_datetime(minute["available_time"], utc=True)
    minute_close = minute.set_index("available_time")["Close"].asfreq("min")
    for window in (300, 900):
        mean_close = minute_close.rolling(window, min_periods=window).mean()
        past_close = minute_close.shift(window)
        data[f"ret_{window}"] = np.log(minute_close / past_close).reindex(data.timestamp).to_numpy()
        data[f"ma_gap_{window}"] = np.log(minute_close / mean_close).reindex(data.timestamp).to_numpy()
    close = minute_close.resample("15min").asfreq()
    # Price at a quarter hour is the close available at that exact time.
    # Reset moving averages after gaps and retain missing warm-up values.
    valid = close.notna()
    segment = (~valid).cumsum()
    close = close[valid]
    segment = segment[valid]
    change = close.groupby(segment).diff()
    gain = change.clip(lower=0).groupby(segment).transform(lambda s: s.rolling(14).mean())
    loss = (-change.clip(upper=0)).groupby(segment).transform(lambda s: s.rolling(14).mean())
    fast = close.groupby(segment).transform(lambda s: s.ewm(span=12, adjust=False, min_periods=26).mean())
    slow = close.groupby(segment).transform(lambda s: s.ewm(span=26, adjust=False, min_periods=26).mean())
    technical = pd.DataFrame({
        "rsi_14x15min": 100 * (gain / (gain + loss)).mask((gain + loss).eq(0), 0.5),
        "macd_12_26_pct": (fast - slow) / close,
    })
    for col in technical:
        data[col] = technical[col].reindex(data.timestamp).to_numpy()
    return data


def make_folds(data, config):
    horizon = pd.Timedelta(minutes=config["task"]["horizon_minutes"])
    dev_start = pd.Timestamp(config["split"]["development_start"], tz="UTC")
    folds = {}
    for year in config["split"]["validation_years"]:
        cutoff = pd.Timestamp(f"{year}-01-01", tz="UTC")
        train = (data.timestamp >= dev_start) & (data.timestamp + horizon <= cutoff)
        valid = data["split"].eq(f"val{year}")
        folds[f"val{year}"] = (train, valid)
    return folds


def build_model(params, seed, jobs, rounds):
    return lgb.LGBMRegressor(objective="regression", random_state=seed, n_jobs=jobs,
                            n_estimators=rounds, verbosity=-1, **params)


def pick_rounds(data, train, columns, params, seed, jobs, cutoff, horizon):
    stop_start = cutoff - pd.DateOffset(months=ES_MONTHS)
    inner_train = train & (data.timestamp + horizon <= stop_start)
    inner_stop = train & (data.timestamp >= stop_start)
    if not inner_train.any() or not inner_stop.any() or (inner_train & inner_stop).any():
        raise ValueError(f"Invalid early-stopping partition for {cutoff}.")
    probe = build_model(params, seed, jobs, rounds=600)
    probe.fit(
        data.loc[inner_train, columns], data.loc[inner_train, "y_true"],
        eval_set=[(data.loc[inner_stop, columns], data.loc[inner_stop, "y_true"])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(35, first_metric_only=True, verbose=False)],
    )
    return max(1, probe.best_iteration_), {
        "stop_start_utc": str(stop_start),
        "stop_end_exclusive_utc": str(cutoff),
        "inner_train_n": int(inner_train.sum()), "inner_stop_n": int(inner_stop.sum()),
    }


def evaluate(data, folds, columns, params, seed, jobs, horizon):
    records, actuals, predictions = {}, [], []
    for name, (train, valid) in folds.items():
        actual = data.loc[valid, "y_true"]
        if params is None:
            prediction = np.zeros(len(actual))
            rounds, train_rmse = None, None
            stopping = None
        else:
            cutoff = pd.Timestamp(f"{name[-4:]}-01-01", tz="UTC")
            rounds, stopping = pick_rounds(data, train, columns, params, seed, jobs,
                                            cutoff, horizon)
            model = build_model(params, seed, jobs, rounds)
            x_train, y_train = data.loc[train, columns], data.loc[train, "y_true"]
            x_valid = data.loc[valid, columns]
            model.fit(x_train, y_train)
            prediction = model.predict(x_valid)
            train_rmse = scores(y_train, model.predict(x_train))["rmse"]
        records[name] = {**scores(actual, prediction), "train_rmse": train_rmse,
                         "best_iteration": rounds, "n": len(actual), "early_stopping": stopping}
        actuals.append(actual.to_numpy())
        predictions.append(prediction)
    return {"folds": records, **scores(np.concatenate(actuals), np.concatenate(predictions))}


def plot_diagnostics(test, prediction, model, columns, development, output):
    scored = test[["timestamp", "y_true", "vol_60"]].assign(prediction=prediction)
    scored["month"] = scored.timestamp.dt.strftime("%Y-%m")
    monthly = {month: [scores(rows.y_true, rows.prediction)["rmse"],
                       scores(rows.y_true, np.zeros(len(rows)))["rmse"]]
               for month, rows in scored.groupby("month")}
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), layout="constrained")
    gain = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=columns)
    gain.nlargest(10).sort_values().plot.barh(ax=axes[0], color="#176B87")
    axes[0].set(title="Top 10 features by LightGBM gain", xlabel="Total split gain")
    pd.Series({month: model_rmse / zero_rmse for month, (model_rmse, zero_rmse) in monthly.items()}).plot(
        marker=".", ax=axes[1], color="#176B87")
    axes[1].axhline(1.0, color="#A16139", linestyle="--", linewidth=1)
    axes[1].set(title="Test RMSE relative to zero return, by UTC month",
                ylabel="RMSE ratio (below 1 = better)", xlabel="")
    axes[1].tick_params(axis="x", rotation=45)
    fig.savefig(output / "lightgbm_diagnostics.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.5), layout="constrained")
    week = scored[scored.timestamp < scored.timestamp.iloc[0] + pd.Timedelta(days=7)]
    ax.plot(week.timestamp, week.y_true, label="Actual", color="#7A8992", alpha=0.7, linewidth=0.8)
    ax.plot(week.timestamp, week.prediction, label="LightGBM", color="#176B87", linewidth=1)
    ax.set(title="First seven days of the held-out period", ylabel="15-minute log return")
    ax.legend()
    fig.savefig(output / "lightgbm_first_test_week.png", dpi=170)
    plt.close(fig)

    low, high = development.vol_60.quantile([1 / 3, 2 / 3])
    groups = {
        "low": scored.vol_60 <= low,
        "mid": (scored.vol_60 > low) & (scored.vol_60 <= high),
        "high": scored.vol_60 > high,
    }
    regime = {}
    for label, mask in groups.items():
        rows = scored[mask]
        if len(rows):
            regime[label] = {"n": len(rows), **scores(rows.y_true, rows.prediction),
                             "zero_rmse": scores(rows.y_true, np.zeros(len(rows)))["rmse"]}
    return {"gain_top10": {key: float(value) for key, value in gain.nlargest(10).items()},
            "volatility_thresholds_from_training": [float(low), float(high)],
            "test_by_volatility": regime, "test_monthly_rmse": monthly}


def significance(y, pred, timestamps, seed):
    y, pred = np.asarray(y), np.asarray(pred)
    loss, zero = (y - pred) ** 2, y ** 2
    diff = loss - zero
    n = len(diff)
    lag = int(4 * (n / 100) ** (2 / 9))
    centered = diff - diff.mean()
    variance = np.dot(centered, centered) / n
    for k in range(1, lag + 1):
        variance += 2 * (1 - k / (lag + 1)) * np.dot(centered[k:], centered[:-k]) / n
    dm = float(diff.mean() / np.sqrt(variance / n)) if variance > 0 else None
    days = pd.to_datetime(timestamps, utc=True).dt.floor("D")
    daily = pd.DataFrame({"loss": loss, "zero": zero, "day": days.to_numpy()}).groupby("day").sum()
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(daily), size=(2000, len(daily)))
    draws = np.sqrt(daily.loss.to_numpy()[picks].sum(axis=1)
                    / daily.zero.to_numpy()[picks].sum(axis=1)) - 1
    nonzero = y != 0
    return {
        "dm_stat": dm, "dm_p_value": float(2 * norm.sf(abs(dm))) if dm is not None else None,
        "nw_lag": lag, "rmse_rel_change_ci95": np.percentile(draws, [2.5, 97.5]).tolist(),
        "bootstrap_days": len(daily), "bootstrap_draws": len(draws),
        "corr": float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 0 else None,
        "oos_r2_vs_zero": float(1 - loss.sum() / zero.sum()),
        "hit_rate": float((np.sign(pred[nonzero]) == np.sign(y[nonzero])).mean()),
    }


def source_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/processed-v1")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--diagnostics-dir", type=Path, default=ROOT / "notebooks/lightgbm/analysis")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--run-id", help="An optional identifier stored in the experiment record.")
    parser.add_argument("--shared-only", action="store_true", help="Skip extra indicators.")
    args = parser.parse_args()
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    seed = config["random_seed"]
    horizon = pd.Timedelta(minutes=config["task"]["horizon_minutes"])
    run_date = pd.Timestamp.now(tz="America/New_York").date()
    data, index, shared = load_inputs(args.data_dir, config)
    if not args.shared_only:
        data = add_features(data, args.data_dir / "btc_1min_clean.parquet")
    folds = make_folds(data, config)

    trials = {}

    def record(name, columns, params, stage, reference=None):
        trial = evaluate(data, folds, columns, params, seed, args.jobs, horizon)
        if params is None:
            trial["rel_rmse"] = 1.0
        else:
            zero = trials["zero_return"]["folds"]
            ratios = []
            for fold, value in trial["folds"].items():
                value["rel_rmse"] = value["rmse"] / zero[fold]["rmse"]
                ratios.append(value["rel_rmse"])
            trial["rel_rmse"] = float(np.mean(ratios))
        if reference:
            ref_score = trials[reference]["rel_rmse"]
            trial["feature_reference"] = reference
            trial["relative_feature_gain"] = 1 - trial["rel_rmse"] / ref_score
            trial["feature_eligible"] = trial["rel_rmse"] <= 1 - MIN_FEATURE_GAIN
        trials[name] = {**trial, "stage": stage, "features": columns, "parameters": params}
        print(f"{name:<30} ratio {trial['rel_rmse']:.8f} | pooled RMSE {trial['rmse']:.8f}", flush=True)

    record("zero_return", [], None, "baseline")
    record("shared_all", shared, BASE, "features")
    long_winner = None
    if not args.shared_only:
        long_returns = ["ret_300", "ret_900"]
        long_ma = ["ma_gap_300", "ma_gap_900"]
        technical = ["rsi_14x15min", "macd_12_26_pct"]
        long_groups = {"with_long_returns": long_returns, "with_long_ma": long_ma,
                       "with_both_long": long_returns + long_ma}
        for name, added in long_groups.items():
            record(name, shared + added, BASE, "features", "shared_all")
        long_winner = min(long_groups, key=lambda n: trials[n]["rel_rmse"])
        record("with_technical", shared + technical, BASE, "features", "shared_all")
        record("with_technical_and_long", shared + technical + long_groups[long_winner],
               BASE, "features", "with_technical")
    feature_winner = min((n for n, t in trials.items()
                          if t["stage"] == "features" and t.get("feature_eligible", True)),
                         key=lambda n: trials[n]["rel_rmse"])
    columns = trials[feature_winner]["features"]

    tune_candidates = [feature_winner]
    for depth, leaves, min_samples in STRUCTURES:
        structure = dict(max_depth=depth, num_leaves=leaves, min_child_samples=min_samples)
        for profile, changes in PROFILES.items():
            name = f"d{depth}_l{leaves}_n{min_samples}_{profile}"
            record(name, columns, {**BASE, **structure, **changes}, "tuning")
            tune_candidates.append(name)
    best_name = min(tune_candidates, key=lambda n: trials[n]["rel_rmse"])
    best = trials[best_name]
    cutoff = pd.Timestamp(config["split"]["test_start"], tz="UTC")
    dev_start = pd.Timestamp(config["split"]["development_start"], tz="UTC")
    development_mask = (data.timestamp >= dev_start) & (data.timestamp + horizon <= cutoff)
    rounds, final_stopping = pick_rounds(data, development_mask, columns, best["parameters"],
                                         seed, args.jobs, cutoff, horizon)
    print(f"Selected {feature_winner} / {best_name} with {rounds} trees", flush=True)
    development = data[development_mask]
    test = data[data["split"].eq("test")]
    model = build_model(best["parameters"], seed, args.jobs, rounds)
    model.fit(development[columns], development["y_true"])
    holdout = model.predict(test[columns])
    if not np.isfinite(holdout).all():
        raise ValueError("The model produced a non-finite test prediction.")
    output = index[index["split"].eq("test")].copy().assign(y_pred=holdout)
    result = scores(output.y_true, output.y_pred)
    zero = scores(output.y_true, np.zeros(len(output)))
    diagnostics = args.diagnostics_dir
    diagnostics.mkdir(parents=True, exist_ok=True)
    analysis = plot_diagnostics(test, holdout, model, columns, development, diagnostics)
    metadata = {"data_version": "processed-v1", "lightgbm_version": lgb.__version__,
                "run_id": args.run_id or f"lgbm-{run_date:%Y%m%d}-01",
                "run_date": str(run_date), "code_commit": source_commit(),
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "python_version": platform.python_version(),
                "feature_min_relative_gain": MIN_FEATURE_GAIN,
                "seed": seed, "feature_winner": feature_winner, "tuning_winner": best_name,
                "best_long_feature_group": long_winner,
                "final_early_stopping": final_stopping,
                "final_rounds": rounds, "validation": trials, "test_n": len(output),
                "test": result, "test_zero_return": zero,
                "significance": significance(output.y_true, output.y_pred, output.timestamp, seed),
                **analysis}
    (diagnostics / "lightgbm_experiments.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    output["timestamp"] = output.timestamp.dt.strftime("%Y-%m-%d %H:%M")
    output[["timestamp", "y_true", "y_pred", "split"]].to_csv(
        args.results_dir / "lightgbm_predictions.csv", index=False, float_format="%.12g")
    pd.DataFrame([{"model": "LightGBM", **result}]).to_csv(
        args.results_dir / "lightgbm_metrics.csv", index=False, float_format="%.12g")
    print(f"Test rows {len(output):,} | LightGBM {result} | Zero return {zero}", flush=True)


if __name__ == "__main__":
    main()
