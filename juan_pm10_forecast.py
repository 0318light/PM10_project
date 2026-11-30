from __future__ import annotations

import calendar
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images"
TRAIN_START = pd.Timestamp("2026-01-01")
VALIDATION_START = pd.Timestamp("2026-06-01")
VALIDATION_END = pd.Timestamp("2026-06-30")
FEATURE_COLUMNS = ["lag1_pm10", "day_of_year_sin", "day_of_year_cos"]
MONTH_FILES = {
    1: "Air_Korea(January).xls",
    2: "Air_Korea(Febrary).xls",
    3: "Air_Korea(March).xls",
    4: "Air_Korea(April).xls",
    5: "Air_Korea(May).xls",
    6: "Air_Korea_Real(June).xls",
}


def load_daily_pm10(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load and validate daily PM10 values from the six AirKorea workbooks."""
    monthly_frames = []
    for month, filename in MONTH_FILES.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required monthly data file not found: {path}")

        monthly = pd.read_excel(
            path,
            sheet_name=0,
            usecols="A:B",
            skiprows=[1],
            engine="xlrd",
        )
        if monthly.shape[1] != 2:
            raise ValueError(f"{path.name} must contain date and PM10 columns.")

        monthly.columns = ["date", "pm10"]
        monthly["date"] = pd.to_datetime(monthly["date"], errors="coerce")
        monthly["pm10"] = pd.to_numeric(monthly["pm10"], errors="coerce")
        if monthly["date"].isna().any():
            raise ValueError(f"{path.name} contains an invalid date.")
        if monthly["date"].duplicated().any():
            raise ValueError(f"{path.name} contains duplicate dates.")
        if monthly["pm10"].dropna().lt(0).any():
            raise ValueError(f"{path.name} contains a negative PM10 value.")

        expected_dates = pd.date_range(
            f"2026-{month:02d}-01",
            periods=calendar.monthrange(2026, month)[1],
            freq="D",
        )
        actual_dates = pd.DatetimeIndex(monthly["date"]).sort_values()
        if not actual_dates.equals(expected_dates):
            raise ValueError(
                f"{path.name} must contain exactly one row for every day "
                f"of 2026-{month:02d}."
            )
        monthly_frames.append(monthly)

    daily = pd.concat(monthly_frames, ignore_index=True).sort_values("date")
    if daily["date"].duplicated().any():
        raise ValueError("The monthly workbooks contain overlapping dates.")
    return daily.reset_index(drop=True)


def make_features(daily: pd.DataFrame) -> pd.DataFrame:
    """Build next-day inputs using the previous day's observed PM10 and date."""
    dates = pd.DatetimeIndex(daily["date"])
    day_angle = 2 * np.pi * (dates.dayofyear - 1) / 365.25
    return pd.DataFrame(
        {
            "lag1_pm10": daily["pm10"].shift(1).to_numpy(),
            "day_of_year_sin": np.sin(day_angle),
            "day_of_year_cos": np.cos(day_angle),
        },
        index=daily.index,
    )


def calculate_metrics(
    actual: pd.Series,
    predicted: pd.Series,
    name: str,
    cv_mae: float | None = None,
    best_params: str = "",
) -> dict[str, float | int | str]:
    """Calculate errors only where both actual and predicted values exist."""
    valid = actual.notna() & predicted.notna()
    if not valid.any():
        raise ValueError(f"No valid observations are available for {name} scoring.")

    y_true = actual.loc[valid]
    y_pred = predicted.loc[valid]
    return {
        "model": name,
        "n_evaluated": int(valid.sum()),
        "first_date": y_true.index.min().strftime("%Y-%m-%d"),
        "last_date": y_true.index.max().strftime("%Y-%m-%d"),
        "evaluated_dates": ",".join(y_true.index.strftime("%Y-%m-%d")),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "cv_mae": cv_mae,
        "best_params": best_params,
    }


def make_model_searches() -> dict[str, GridSearchCV]:
    time_series_cv = TimeSeriesSplit(n_splits=5)
    return {
        "ridge": GridSearchCV(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", Ridge()),
                ]
            ),
            param_grid={"regressor__alpha": [0.1, 1.0, 10.0, 100.0]},
            cv=time_series_cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        ),
        "svr_rbf": GridSearchCV(
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("regressor", SVR(kernel="rbf")),
                ]
            ),
            param_grid={
                "regressor__C": [0.1, 1.0, 10.0, 100.0],
                "regressor__epsilon": [0.1, 2.0, 5.0],
                "regressor__gamma": ["scale", "auto"],
            },
            cv=time_series_cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        ),
        "gradient_boosting": GridSearchCV(
            GradientBoostingRegressor(random_state=42),
            param_grid={
                "n_estimators": [50, 100],
                "learning_rate": [0.03, 0.1],
                "max_depth": [1, 2],
                "min_samples_leaf": [3, 5],
            },
            cv=time_series_cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
        ),
    }


def persistence_cv_mae(features: pd.DataFrame, target: pd.Series) -> float:
    time_series_cv = TimeSeriesSplit(n_splits=5)
    fold_mae = []
    for _, validation_indices in time_series_cv.split(features):
        fold_target = target.iloc[validation_indices]
        fold_prediction = features.iloc[validation_indices]["lag1_pm10"]
        fold_mae.append(mean_absolute_error(fold_target, fold_prediction))
    return float(np.mean(fold_mae))


def save_forecast_plot(
    actual: pd.Series,
    model_predictions: dict[str, pd.Series],
    persistence_prediction: pd.Series,
) -> Path:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMAGE_DIR / "juan_pm10_forecast_june_2026.png"

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(actual.index, actual, marker="o", label="Observed PM10")
    labels = {
        "ridge": "Ridge",
        "svr_rbf": "SVR (RBF)",
        "gradient_boosting": "Gradient boosting",
    }
    for model_name, prediction in model_predictions.items():
        ax.plot(
            prediction.index,
            prediction,
            linestyle="--",
            marker=".",
            label=labels[model_name],
        )
    ax.plot(
        persistence_prediction.index,
        persistence_prediction,
        linestyle=":",
        marker=".",
        label="Persistence (previous day)",
    )
    ax.set_title("Juan Station PM10: June 2026")
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily mean PM10 (μg/m³)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_forecast(data_dir: Path = DATA_DIR, output_dir: Path = ROOT) -> pd.DataFrame:
    daily = load_daily_pm10(data_dir)
    expected_dates = pd.date_range(TRAIN_START, VALIDATION_END, freq="D")
    daily = (
        daily.set_index("date")
        .reindex(expected_dates)
        .rename_axis("date")
        .reset_index()
    )
    features = make_features(daily)
    training_mask = (
        (daily["date"] < VALIDATION_START)
        & daily["pm10"].notna()
        & features[FEATURE_COLUMNS].notna().all(axis=1)
    )
    if int(training_mask.sum()) < 20:
        raise ValueError("At least 20 valid training rows are required.")

    training_features = features.loc[training_mask, FEATURE_COLUMNS]
    training_target = daily.loc[training_mask, "pm10"]

    validation_mask = daily["date"].between(VALIDATION_START, VALIDATION_END)
    validation_dates = pd.DatetimeIndex(daily.loc[validation_mask, "date"])
    validation_features = features.loc[validation_mask, FEATURE_COLUMNS]
    forecast_available = validation_features.notna().all(axis=1)

    prediction_dates = validation_dates[forecast_available.to_numpy()]
    actual = pd.Series(
        daily.loc[validation_mask, "pm10"].to_numpy(),
        index=validation_dates,
        name="actual_pm10",
    )
    persistence_prediction = pd.Series(
        features.loc[validation_mask, "lag1_pm10"].to_numpy(),
        index=validation_dates,
        name="persistence_prediction",
    )
    evaluated = actual.notna() & persistence_prediction.notna()
    if not evaluated.any():
        raise ValueError("No dates have both a valid target and forecast inputs.")

    model_predictions = {}
    metric_rows = []
    for model_name, search in make_model_searches().items():
        search.fit(training_features, training_target)
        prediction = pd.Series(
            np.nan,
            index=validation_dates,
            name=f"{model_name}_prediction",
        )
        prediction.loc[prediction_dates] = search.predict(
            validation_features.loc[forecast_available, FEATURE_COLUMNS]
        )
        model_predictions[model_name] = prediction
        metric_rows.append(
            calculate_metrics(
                actual[evaluated],
                prediction[evaluated],
                model_name,
                cv_mae=-float(search.best_score_),
                best_params=json.dumps(search.best_params_, sort_keys=True),
            ),
        )
    metric_rows.append(
        calculate_metrics(
            actual[evaluated],
            persistence_prediction[evaluated],
            "persistence",
            cv_mae=persistence_cv_mae(training_features, training_target),
        )
    )
    metrics = pd.DataFrame(metric_rows)

    predictions = pd.DataFrame(
        {
            "date": validation_dates,
            "actual_pm10": actual.to_numpy(),
            "previous_day_pm10": persistence_prediction.to_numpy(),
            **{
                f"{model_name}_prediction": prediction.to_numpy()
                for model_name, prediction in model_predictions.items()
            },
            "evaluation_status": [
                "scored"
                if evaluated.loc[date]
                else (
                    "missing_actual_and_previous_day_pm10"
                    if pd.isna(actual.loc[date])
                    and pd.isna(persistence_prediction.loc[date])
                    else (
                        "missing_actual_pm10"
                        if pd.isna(actual.loc[date])
                        else "missing_previous_day_pm10"
                    )
                )
                for date in validation_dates
            ],
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions_june_2026.csv"
    metrics_path = output_dir / "metrics_june_2026.csv"
    predictions.to_csv(predictions_path, index=False, date_format="%Y-%m-%d")
    metrics.to_csv(metrics_path, index=False)
    plot_path = save_forecast_plot(
        actual,
        model_predictions,
        persistence_prediction,
    )

    print(f"Training observations: {int(training_mask.sum())}")
    print(f"Evaluated dates: {int(evaluated.sum())}")
    print(f"Evaluated date list: {','.join(actual.index[evaluated].strftime('%Y-%m-%d'))}")
    print(
        metrics[["model", "cv_mae", "n_evaluated", "mae", "rmse"]].to_string(
            index=False
        )
    )
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Plot: {plot_path}")
    return metrics


if __name__ == "__main__":
    run_forecast()
