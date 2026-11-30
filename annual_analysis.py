import calendar
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images"
YEARS = (2023, 2024)


def load_pm10_year(year):
    """Load valid station-hour PM10 observations for one year."""
    data = pd.read_csv(
        DATA_DIR / f"kma_pm10_hourly_{year}.csv",
        encoding="cp949",
        usecols=[0, 1, 2, 3],
        low_memory=False,
    )
    data.columns = ["station_code", "station_name", "datetime", "pm10"]
    data["datetime"] = pd.to_datetime(data["datetime"], errors="coerce")
    data["pm10"] = pd.to_numeric(data["pm10"], errors="coerce")
    data = data.dropna(subset=["station_code", "station_name", "datetime", "pm10"])
    data = data[data["pm10"] >= 0]

    duplicated = data.duplicated(["station_code", "datetime"])
    if duplicated.any():
        raise ValueError(
            f"{year} PM10 data contains {int(duplicated.sum())} duplicate "
            "station-hour rows."
        )
    return data


def summarize_annual_pm10():
    """Calculate annual station means and observation coverage."""
    summaries = []
    for year in YEARS:
        data = load_pm10_year(year)
        expected_hours = 24 * (366 if calendar.isleap(year) else 365)
        annual = (
            data.groupby(["station_code", "station_name"], as_index=False)
            .agg(
                annual_mean_pm10=("pm10", "mean"),
                annual_median_pm10=("pm10", "median"),
                annual_max_pm10=("pm10", "max"),
                valid_observations=("pm10", "count"),
            )
        )
        annual["year"] = year
        annual["expected_hours"] = expected_hours
        annual["coverage_pct"] = (
            annual["valid_observations"] / expected_hours * 100
        )
        summaries.append(annual)

    return pd.concat(summaries, ignore_index=True)


def station_annual_changes(summary):
    """Return paired station annual-mean differences for the available years."""
    means = summary.pivot(
        index=["station_code", "station_name"],
        columns="year",
        values="annual_mean_pm10",
    ).dropna(subset=list(YEARS))
    return means[2024] - means[2023]


def plot_station_changes(summary):
    """Plot observed station-level changes between the two available years."""
    changes = station_annual_changes(summary).sort_values()
    labels = [str(station_code) for station_code, _ in changes.index]
    colors = ["#3977A8" if value < 0 else "#C65B55" for value in changes]

    IMAGE_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(labels, changes.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set(
        title="Observed Change in Station Annual Mean PM10 (2024 - 2023)",
        xlabel="Change in annual mean PM10 (ug/m3)",
        ylabel="Station code",
    )
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "annual_pm10_change_by_station.png", dpi=150)
    plt.close(fig)


def main():
    summary = summarize_annual_pm10()
    output_path = ROOT / "annual_station_summary.csv"
    summary.to_csv(output_path, index=False, encoding="utf-8-sig")
    plot_station_changes(summary)

    print("Annual station PM10 summary:")
    print(
        summary.groupby("year")
        .agg(
            stations=("station_code", "nunique"),
            mean_of_station_means=("annual_mean_pm10", "mean"),
            min_station_mean=("annual_mean_pm10", "min"),
            max_station_mean=("annual_mean_pm10", "max"),
            mean_coverage_pct=("coverage_pct", "mean"),
        )
        .round(2)
        .to_string()
    )
    changes = station_annual_changes(summary)
    print(
        f"Stations compared: {len(changes)}; "
        f"lower annual mean in 2024: {int((changes < 0).sum())}"
    )
    print(f"Saved: {output_path}")
    print("Forecasting is not performed: only two annual observations are available.")


if __name__ == "__main__":
    main()
