"""Draw MF703 Figures 1–4 and the repository's two-panel error comparison."""

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.dates import DateFormatter, MonthLocator

from compare import BP, MODELS, ROOT, RUNS, TEST

RUST, BLUE, GREEN = "#B34822", "#234F8A", "#00816F"
LABELS = ["Weighted AR(4)", "Weighted Ridge", "LightGBM"]


def panel(height):
    fig, ax = plt.subplots(figsize=(7.4, height), layout="constrained")
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.45, color="#cccccc")
    ax.margins(x=0.015)
    return fig, ax


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=260)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def legend(ax):
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0)


def monthly_volatility(out, path):
    columns = ["timestamp", "y_true"]
    if path.suffix == ".parquet":
        data = pd.read_parquet(path, columns=columns)
    else:
        data = pd.read_csv(path, usecols=columns)
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True)
    returns = data.set_index("timestamp").y_true
    training = pd.date_range("2017-01-01", "2023-12-31 23:45", freq="15min", tz="UTC")
    if not returns.index.equals(training.append(TEST)) or not np.isfinite(returns).all():
        raise ValueError("Figure 1 requires all 305,009 ordered processed-v1 returns.")
    monthly = returns.resample("MS").std(ddof=1) * BP
    monthly.to_csv(out / "monthly_sd_bp.csv", header=["sd_bp"])
    fig, ax = panel(2.8)
    for start, end, color, label in [(2017, 2020, BLUE, "Initial training"),
                                     (2021, 2023, GREEN, "Validation"),
                                     (2024, 2025, RUST, "Test")]:
        part = monthly.loc[str(start):str(end)]
        ax.bar(part.index, part, width=25, color=color, label=label, align="edge")
    ax.set_ylabel("Standard deviation (bp)")
    legend(ax)
    save(fig, out / "figure1")


def lag_search(out):
    grid = pd.read_csv(ROOT / "notebooks/ar/analysis/ar_experiments.csv")
    fig, ax = panel(2.6)
    for method, days, color, label in [("OLS", 0, BLUE, "Full history, OLS"),
                                       ("Last 6 months", 0, RUST, "Six months, OLS"),
                                       ("EW", 90, GREEN, "90-day half-life")]:
        rows = grid[(grid.method == method) & (grid.half_life_days == days)].sort_values("order")
        if rows.order.tolist() != list(range(1, 14)):
            raise ValueError(f"Incomplete AR grid for {label}")
        ax.plot(rows.order, rows.rmse_gain_pct, "o-", ms=4, color=color, label=label)
    ax.set_xticks(range(1, 14))
    ax.axhline(0, color="black", lw=0.7)
    ax.set(xlabel="Number of lagged returns", ylabel="RMSE reduction (%)")
    legend(ax)
    save(fig, out / "figure2")


def cumulative_loss(out):
    daily = pd.read_csv(out / "daily_sse_reduction.csv", index_col=0, parse_dates=True)
    cumulative = daily.cumsum() * BP**2
    fig, ax = panel(2.95)
    for model, color, label in zip(MODELS, [RUST, BLUE, GREEN], LABELS):
        ax.plot(cumulative.index, cumulative[model], color=color, lw=1.55, label=label)
    ax.xaxis.set_major_locator(MonthLocator(bymonth=[1, 4, 7, 10]))
    ax.xaxis.set_major_formatter(DateFormatter("%b %y"))
    ax.axhline(0, color="black", lw=0.65)
    ax.set_ylabel("Cumulative gain (bp²)")
    legend(ax)
    save(fig, out / "figure3")


def move_contributions(out):
    data = pd.read_csv(out / "loss_attribution.csv")
    values = data.pivot(index="model", columns="sample", values="mse_contribution_bp2").loc[MODELS]
    fig, ax = panel(2.75)
    x = np.arange(len(MODELS))
    ax.bar(x - 0.145, values["Lower 95%"], width=0.28, color=BLUE, label="Smaller 95% of moves")
    ax.bar(x + 0.145, values["Upper 5%"], width=0.28, color=RUST, label="Largest 5% of moves")
    ax.set_xticks(x, LABELS)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("MSE reduction (bp²)")
    legend(ax)
    save(fig, out / "figure4")


def error_chart(out):
    # Start the bars at zero. The labels show differences too small to see at this scale.
    data = pd.read_csv(out / "metrics.csv", index_col="model")
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.7), layout="constrained")
    colors = {"Zero": "#888888", "AR": RUST, "Ridge": BLUE, "LightGBM": GREEN}
    for ax, metric in zip(axes, ["rmse", "mae"]):
        values = data[metric] * BP
        bars = ax.barh(values.index, values, color=[colors[m] for m in values.index])
        ax.bar_label(bars, fmt="%.5f", padding=4, fontsize=10)
        ax.set_xlim(0, values.max() * 1.36)
        ax.invert_yaxis()
        ax.set_title(f"{metric.upper()} (bp)")
    save(fig, out / "metrics")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Use an earlier comparison run")
    parser.add_argument("--history", type=Path, help="Shared features parquet or AR input CSV")
    args = parser.parse_args()
    out = args.run or max((p.parent for p in RUNS.glob("*/tests.csv")), default=None)
    if out is None or not (out / "tests.csv").is_file():
        parser.error("Run python comparison/compare.py first.")
    mpl.rcParams.update({"font.family": "serif", "font.size": 12,
                         "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#888888",
                         "xtick.major.size": 0, "ytick.major.size": 0})
    lag_search(out)
    cumulative_loss(out)
    move_contributions(out)
    error_chart(out)
    print(f"Figures 2–4 and metrics saved in {out}")
    folder = ROOT / "data/processed"
    sources = [d / name for d in (folder / "processed-v1", folder)
               for name in ("features_15min.parquet", "ar_input.csv.gz", "ar_input.csv")]
    history = args.history or next((p for p in sources if p.is_file()), None)
    if history is None:
        print("Skipped Figure 1. Supply the team's full 2017–2025 data with --history.")
    else:
        monthly_volatility(out, history)
        print(f"Figure 1 calculated from {history}")


if __name__ == "__main__":
    main()
