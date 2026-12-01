"""BTC 15-minute return prediction with Ridge regression."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
RETURNS = [f"ret_{h}" for h in (1, 5, 15, 30, 60, 240, 1440)] + [f"ret_15_lag{k}" for k in range(1, 13)]
FEATURES = RETURNS + [f"{p}_{h}" for h in (15, 60, 240, 1440) for p in ("ma_gap", "vol")] + [
    "range_15", "body_15", "upper_shadow_15", "lower_shadow_15", "range_60",
    "log_volume_15", "volume_chg_15", "volume_rel_240", "volume_rel_1440",
    "zero_volume_frac_15", "hour", "day_of_week"]
ALPHAS = [1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100, 1000, 10000, 100000, 300000, 1e6, 3e6, 1e7, 1e8]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def indexed(frame):
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).astype("datetime64[ns, UTC]")
    check(frame["timestamp"].notna().all() and frame["timestamp"].is_unique, "Invalid timestamps.")
    return frame.set_index("timestamp").sort_index()


def load_data(root):
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    check(config["task"] == {"horizon_minutes": 15, "sample_interval_minutes": 15, "target": "log_return"}
          and config["data"]["timezone"] == "UTC" and config["metrics"] == ["rmse", "mae"]
          and config["split"]["validation_years"] == [2021, 2022, 2023]
          and config["split"]["development_start"] == "2017-01-01"
          and config["split"]["test_start"] == config["split"]["development_end_exclusive"] == "2024-01-01"
          and config["random_seed"] == 42, "Unexpected shared task settings.")
    directory = root / config["data"]["processed_dir"]
    data = indexed(pd.read_parquet(directory / "features_15min.parquet"))
    schedule = pd.read_csv(root / config["data"]["evaluation_index_path"], float_precision="round_trip")
    check(list(schedule.columns) == ["timestamp", "y_true", "split"], "Invalid evaluation schema.")
    evaluation = indexed(schedule)
    check(set(evaluation["split"]) == {"val2021", "val2022", "val2023", "test"}, "Invalid splits.")
    check(set(FEATURES + ["y_true", "split"]).issubset(data.columns), "Missing model columns.")
    check(np.isfinite(data[FEATURES + ["y_true"]].to_numpy(dtype=float)).all(), "Nonfinite model inputs.")
    check((data.index == data.index.floor("15min")).all(), "Off-grid timestamps.")
    expected = data.index[data["split"].ne("train")]
    check(expected.equals(evaluation.index), "Feature and evaluation schedules differ.")
    common = data.loc[evaluation.index]
    check(common["split"].equals(evaluation["split"])
          and np.allclose(common["y_true"], evaluation["y_true"], rtol=0, atol=1e-12), "Target/split mismatch.")
    qc = json.loads((directory / "qc_summary.json").read_text(encoding="utf-8"))
    check(len(data) == qc["kept_rows"] and all(len(g) == qc["splits"][s]["rows"]
          for s, g in data.groupby("split")), "QC row counts differ.")
    x = data[FEATURES].astype(float).copy()
    for column, period in [("hour", 24), ("day_of_week", 7)]:
        angle = 2 * np.pi * x.pop(column) / period
        x[f"{column}_sin"], x[f"{column}_cos"] = np.sin(angle), np.cos(angle)
    return data, evaluation, {"all": x, "returns": data[RETURNS].astype(float)}, config, qc


def training_mask(index, cutoff):
    # Exclude labels that reach the next evaluation period.
    return (index >= pd.Timestamp("2017-01-01", tz="UTC")) & (index + pd.Timedelta(minutes=15) < cutoff)


def fit_model(x, y, mode, penalty, half_life):
    alpha = penalty * len(x) if mode == "per_sample" else penalty
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, fit_intercept=True, solver="svd"))
    kwargs = {}
    if half_life is not None:
        age = np.asarray((x.index.max() - x.index) / pd.Timedelta(days=1), dtype=float)
        weights = np.exp2(-age / half_life)
        weights /= weights.mean()
        # Scaling and regression use the same mean-one weights.
        kwargs = {"standardscaler__sample_weight": weights, "ridge__sample_weight": weights}
    return model.fit(x, y, **kwargs)


def errors(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    check(actual.shape == predicted.shape, "Target/prediction shapes differ.")
    residual = predicted - actual
    check(residual.ndim == 1 and residual.size > 0 and np.isfinite(residual).all(), "Invalid predictions.")
    return float(np.sqrt(np.mean(residual ** 2))), float(np.mean(np.abs(residual)))


def tune(data, evaluation, matrices):
    cases = [(f, None, mode, p) for f in matrices for mode, grid in
             [("fixed", ALPHAS), ("per_sample", [0.3, 1, 3, 10, 30])] for p in grid]
    cases += [("all", h, "per_sample", p) for h in (365, 730) for p in (0.1, 0.3, 1, 3, 10, 30)]
    candidates, folds = [], []
    for candidate_id, (feature_set, half_life, mode, penalty) in enumerate(cases):
        actual, predicted, annual = [], [], []
        for year in (2021, 2022, 2023):
            cutoff = pd.Timestamp(f"{year}-01-01", tz="UTC")
            train = training_mask(data.index, cutoff)
            dates = evaluation.index[evaluation["split"].eq(f"val{year}")]
            model = fit_model(matrices[feature_set].loc[train], data.loc[train, "y_true"], mode, penalty, half_life)
            pred = model.predict(matrices[feature_set].loc[dates])
            truth = evaluation.loc[dates, "y_true"].to_numpy()
            rmse, mae = errors(truth, pred)
            actual.extend(truth)
            predicted.extend(pred)
            annual.append(rmse)
            folds.append({"candidate_id": candidate_id, "split": f"val{year}", "rmse": rmse, "mae": mae})
        rmse, mae = errors(actual, predicted)
        candidates.append({"candidate_id": candidate_id, "feature_set": feature_set, "half_life": half_life,
                           "mode": mode, "penalty": penalty, "n_features": matrices[feature_set].shape[1],
                           "rmse": rmse, "mae": mae, "annual_rmse": annual})
        if (candidate_id + 1) % 10 == 0:
            print(f"Validated {candidate_id + 1}/{len(cases)} candidates", flush=True)
    table = pd.DataFrame(candidates)
    table = table.sort_values(["rmse", "n_features", "mode", "penalty"], ascending=[True, True, True, False])
    baseline = table.loc[table["half_life"].isna()].iloc[0]
    table["validation_gain"] = 1 - table["rmse"] / baseline["rmse"]
    table["improved_years"] = [int((np.asarray(v) < baseline["annual_rmse"]).sum()) for v in table["annual_rmse"]]
    # Retain weighting only when gains hold across multiple years.
    table["eligible"] = table["half_life"].isna() | (table["validation_gain"].ge(0.0001) & table["improved_years"].ge(2))
    table = table.sort_values(["eligible", "rmse", "n_features", "mode", "penalty"],
                              ascending=[False, True, True, True, False], kind="stable")
    return table, pd.DataFrame(folds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, help="New directory for validation records.")
    args = parser.parse_args()
    root = args.project_root.resolve()
    out = args.output or root / "outputs/ridge" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    check(not out.exists(), "Output directory already exists.")
    np.random.seed(42)
    with threadpool_limits(limits=1):
        data, evaluation, matrices, config, qc = load_data(root)
        candidates, folds = tune(data, evaluation, matrices)
        best = candidates.iloc[0]
        feature_set, mode, penalty = best["feature_set"], best["mode"], float(best["penalty"])
        half_life = None if pd.isna(best["half_life"]) else int(best["half_life"])
        predictions = evaluation.copy()
        for split, group in evaluation.groupby("split", sort=False):
            year = 2024 if split == "test" else int(split[3:])
            cutoff = pd.Timestamp(f"{year}-01-01", tz="UTC")
            train = training_mask(data.index, cutoff)
            # Each evaluation period uses a model fitted only on earlier history.
            model = fit_model(matrices[feature_set].loc[train], data.loc[train, "y_true"], mode, penalty, half_life)
            predictions.loc[group.index, "y_pred"] = model.predict(matrices[feature_set].loc[group.index])
        test = predictions.loc[predictions["split"].eq("test")]
        rmse, mae = errors(test["y_true"], test["y_pred"])
    out.mkdir(parents=True)
    results = root / config["predictions_dir"]
    results.mkdir(exist_ok=True)
    predictions.reset_index()[["timestamp", "y_true", "y_pred", "split"]].to_csv(
        results / "ridge_predictions.csv", index=False, float_format="%.17g", date_format="%Y-%m-%d %H:%M:%S")
    pd.DataFrame([{"model": "Ridge", "rmse": rmse, "mae": mae}]).to_csv(
        results / "ridge_metrics.csv", index=False, float_format="%.17g")
    candidates.drop(columns="annual_rmse").to_csv(out / "validation_candidates.csv", index=False)
    folds.to_csv(out / "validation_folds.csv", index=False)
    n_train = int(training_mask(data.index, pd.Timestamp("2024-01-01", tz="UTC")).sum())
    info = {"feature_set": feature_set, "half_life_days": half_life, "mode": mode, "penalty": penalty,
            "final_alpha": penalty * n_train if mode == "per_sample" else penalty, "training_rows": n_train,
            "validation_rmse": float(best["rmse"]), "test_rmse": rmse, "test_mae": mae, "seed": 42,
            "data_version": qc["processed_version"], "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "selected_model.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
