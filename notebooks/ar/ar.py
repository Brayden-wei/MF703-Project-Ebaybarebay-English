"""BTC/USD 15-minute returns. Reproduce the AR analysis from slides 3–5."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/processed/processed-v1"
LAGS = ["ret_15"] + [f"ret_15_lag{k}" for k in range(1, 13)]
STEP = pd.Timedelta(minutes=15)
HALF_LIVES = (30, 45, 60, 75, 90, 105, 120, 150, 180, 240)
YEARS = (2021, 2022, 2023)
FINAL = ("EW", 4, 90)
CONTROL = ("OLS", 4, 0)
ZERO = ("Zero", 0, 0)
BLUE, TEAL, INK = "#315987", "#007A73", "#19344A"


def read_data(path):
    """Check the common sample and the alignment of each observed return."""
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
        if "timestamp" not in frame:
            frame = frame.reset_index()
    else:
        frame = pd.read_csv(path)
    frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
    d = frame.set_index("timestamp")[["split", "y_true", *LAGS]]
    t = d.index
    if not t.is_unique or not t.is_monotonic_increasing or not t.equals(t.floor("15min")):
        raise ValueError("Expected distinct, increasing UTC quarter hours.")
    if not np.isfinite(d[["y_true", *LAGS]].to_numpy()).all():
        raise ValueError("Missing or nonfinite model data.")
    labels = np.select([t.year < 2021, t.year >= 2024], ["train", "test"],
                       default=t.strftime("val%Y").to_numpy())
    counts = dict(train=140256, val2021=35040, val2022=35040, val2023=35040, test=59633)
    if not np.array_equal(labels, d.split) or d.split.value_counts().to_dict() != counts:
        raise ValueError("Unexpected dates or split counts for processed-v1.")
    # A row shift would silently bridge the March 2025 gap.
    for j, name in enumerate(LAGS, 1):
        known = d.y_true.reindex(t - j * STEP).to_numpy()
        ok = np.isfinite(known)
        if not np.allclose(known[ok], d[name].to_numpy()[ok], atol=1e-11, rtol=0):
            raise ValueError(f"Misaligned input: {name}")
    return d


def fit(train, cutoff, order, half_life=0):
    """Estimate an intercept and p slopes. The age unit is calendar days."""
    X = np.column_stack((np.ones(len(train)), train[LAGS[:order]]))
    y = train.y_true.to_numpy()
    if half_life:
        days = (cutoff - train.index).total_seconds().to_numpy() / 86400
        # Scale both sides by sqrt(w) so each squared error gets weight w.
        root_w = np.exp2(-days / (2 * half_life))
        X, y = X * root_w[:, None], y * root_w
    return np.linalg.lstsq(X, y, rcond=None)[0]


def predict(frame, beta):
    x = frame[LAGS[:len(beta) - 1]].to_numpy()
    return beta[0] + x @ beta[1:]


def scores(y, pred):
    e = np.asarray(y) - pred
    return np.sqrt(np.mean(e**2)), np.mean(np.abs(e))


def validate(dev):
    """For each window, reuse a QR decomposition across nested lag orders."""
    records = []
    windows = [("OLS", 0), ("Last 12 months", 12), ("Last 6 months", 6)]
    windows += [("EW", h) for h in HALF_LIVES]
    for year in YEARS:
        T = pd.Timestamp(f"{year}-01-01", tz="UTC")
        val = dev[dev.index.year == year]
        V = np.column_stack((np.ones(len(val)), val[LAGS]))
        y = val.y_true.to_numpy()
        records.append((*ZERO, year, len(val), *scores(y, 0)))
        for method, param in windows:
            train = dev[dev.index < T]
            half = param if method == "EW" else 0
            if method.startswith("Last"):
                train = train[train.index >= T - pd.DateOffset(months=param)]
            A = np.column_stack((np.ones(len(train)), train[LAGS], train.y_true))
            if half:
                age = (T - train.index).total_seconds().to_numpy() / 86400
                A *= np.exp2(-age / (2 * half))[:, None]
            R = np.linalg.qr(A, mode="r")
            for p in range(1, 14):
                k = p + 1
                beta = np.linalg.solve(R[:k, :k], R[:k, -1])
                records.append((method, p, half, year, len(y), *scores(y, V[:, :k] @ beta)))
    keys = ["method", "order", "half_life_days"]
    folds = pd.DataFrame(records, columns=keys + ["year", "n", "rmse", "mae"])
    rows = []
    for key, g in folds.groupby(keys):
        rmse = np.sqrt(np.average(g.rmse**2, weights=g.n))
        mae = np.average(g.mae, weights=g.n)
        rows.append((*key, g.n.sum(), rmse, mae, *g.rmse, *g.mae))
    cols = [f"{metric}_{year}" for metric in ("rmse", "mae") for year in YEARS]
    table = pd.DataFrame(rows, columns=keys + ["n_valid", "rmse", "mae", *cols])
    base = table.loc[table.method == "Zero", "rmse"].item()
    table["rmse_gain_pct"] = 100 * (1 - table.rmse / base)
    table["presented_model"] = [tuple(r) == FINAL for r in table[keys].values]
    return table.sort_values("rmse")


def adf_stat(r, p=13):
    """Fixed-lag ADF t statistic with a constant and no time trend."""
    dr = np.diff(r)
    lagged = np.lib.stride_tricks.sliding_window_view(dr, p + 1)
    X = np.column_stack((np.ones(len(lagged)), r[p:-1], lagged[:, :-1]))
    y = dr[p:]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    s2 = np.sum((y - X @ b)**2) / (len(y) - len(b))
    return b[1] / np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])


def plot_results(dev, table, forecasts, folder):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9AABB4", "axes.titleweight": "bold",
                         "axes.titlelocation": "left", "axes.titlepad": 12})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=.08, right=.97, bottom=.23, top=.76, wspace=.32)
    fig.suptitle("Bitcoin returns and lag selection", x=.08, ha="left", weight="bold", fontsize=16)
    a, b = axes
    r = dev.loc[dev.split == "train", "y_true"].to_numpy()
    z = r - r.mean()
    lags = np.arange(1, 25)
    acf = [z[k:] @ z[:-k] / (z @ z) for k in lags]
    a.bar(lags, acf, color=BLUE, width=.68)
    a.set(title="2017–2020  |  Return autocorrelation", xlabel="Lag (15-minute intervals)", ylabel="ACF")
    a.axhline(0, color=INK, lw=.8)
    for method, h, color, label in [("OLS", 0, BLUE, "OLS"), ("EW", 90, TEAL, "90-day weighting")]:
        g = table[(table.method == method) & (table.half_life_days == h)].sort_values("order")
        b.plot(g.order, g.rmse_gain_pct, ".-", color=color, label=label)
    b.axhline(0, color=INK, lw=.8, ls=":")
    b.axvline(4, color="#ABB8C2", ls="--", lw=1)
    b.set(title="2021–2023  |  Pooled validation", xlabel="AR order", ylabel="RMSE reduction vs. zero (%)",
          xticks=range(1, 14))
    b.legend(frameon=False, fontsize=9)
    fig.text(.08, .035, f"ADF statistic = {adf_stat(r):.2f} (13 lags, intercept).    Positive values in the right panel indicate lower RMSE than zero forecasts.")
    fig.savefig(folder / "ar_diagnostics.png", dpi=200)
    plt.close(fig)

    day = forecasts.loc["2025-01-02"]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 5.4))
    fig.subplots_adjust(left=.10, right=.96, bottom=.20, top=.81, hspace=.45)
    fig.suptitle("BTC/USD  |  15-minute returns on 2 January 2025", x=.10, ha="left",
                 fontsize=16, weight="bold")
    for ax, col, label, color in zip(axes, ["y_true", "y_pred"], ["Realized", "EW AR(4) forecast"], [BLUE, TEAL]):
        ax.axhline(0, color="#8496A4", lw=.8)
        ax.plot(day.index.hour + day.index.minute / 60, day[col] * 1e4, color=color, lw=1.6)
        ax.set(title=label, ylabel="Basis points", xlim=(0, 24), xticks=range(0, 25, 3))
    axes[1].set_xlabel("Forecast start time (UTC hour)")
    fig.text(.10, .035, "Vertical scales differ. This day was chosen after evaluation to illustrate the difference in amplitude.")
    fig.savefig(folder / "ar_forecast.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_input = DATA / "ar_input.csv.gz"
    if not default_input.exists():
        default_input = DATA / "features_15min.parquet"
    parser.add_argument("--input", type=Path, default=default_input)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    results = args.out / "results"
    analysis = args.out / "notebooks/ar/analysis"
    for directory in (results, analysis):
        directory.mkdir(parents=True, exist_ok=True)
    d = read_data(args.input)
    T = pd.Timestamp("2024-01-01", tz="UTC")
    dev, test = d[d.index < T], d[d.index >= T]
    experiments = validate(dev)
    experiments.to_csv(analysis / "ar_experiments.csv", index=False)

    # Keep the presentation specification fixed, including its historical cutoff.
    # The stricter cutoff is a sensitivity check only.
    rows = []
    for label, spec, strict in [("Zero", ZERO, False), ("OLS AR(4)", CONTROL, False),
                                ("EW AR(4)", FINAL, False), ("EW AR(4) strict", FINAL, True)]:
        train = dev[dev.index + STEP < T] if strict else dev
        if spec == ZERO:
            beta = np.full(5, np.nan)
            pred = np.zeros(len(test))
        else:
            beta = fit(train, T, *spec[1:])
            pred = predict(test, beta)
        rmse, mae = scores(test.y_true, pred)
        rows.append([label, 0 if spec == ZERO else len(train), len(test), rmse, mae, *beta])
        if spec == FINAL and not strict:
            forecasts = test[["y_true"]].assign(y_pred=pred, split="test")
            forecasts.to_csv(results / "ar_predictions.csv", date_format="%Y-%m-%d %H:%M")
            pd.DataFrame([dict(model="AR", rmse=rmse, mae=mae)]).to_csv(
                results / "ar_metrics.csv", index=False)
    checks = pd.DataFrame(rows, columns=["model", "n_train", "n_test", "rmse", "mae",
                                        "intercept", "phi1", "phi2", "phi3", "phi4"])
    checks.to_csv(analysis / "ar_test_checks.csv", index=False)
    print(checks.to_string(index=False, float_format=lambda v: f"{v:.10f}"))
    plot_results(dev, experiments, forecasts, analysis)


if __name__ == "__main__":
    main()
