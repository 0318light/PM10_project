from __future__ import annotations

import calendar
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# 프로젝트 경로와 분석 기간을 설정한다.
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images"
PREDICT_DATA_DIR = ROOT / "Predict_data"
TRAIN_START = pd.Timestamp("2026-01-01")
VALIDATION_START = pd.Timestamp("2026-06-01")
VALIDATION_END = pd.Timestamp("2026-06-30")
PREDICTOR_COLUMNS = ["pm10", "pm25", "no2"]
FEATURE_COLUMNS = [f"lag1_{column}" for column in PREDICTOR_COLUMNS]
POLLUTANT_COLUMNS = ["pm10", "pm25", "o3", "no2", "co", "so2"]
POLLUTANT_LABELS = ["PM10", "PM2.5", "O3", "NO2", "CO", "SO2"]
MONTH_FILES = {
    1: "Air_Korea(January).xls",
    2: "Air_Korea(Febrary).xls",
    3: "Air_Korea(March).xls",
    4: "Air_Korea(April).xls",
    5: "Air_Korea(May).xls",
    6: "Air_Korea_Real(June).xls",
}


def load_daily_pm10(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load and validate daily PM10 and predictor values from AirKorea workbooks."""
    monthly_frames = []
    # 월별 엑셀 파일을 읽어 날짜와 PM10 값만 하나의 일별 표로 합친다.
    for month, filename in MONTH_FILES.items():
        path = data_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"Required monthly data file not found: {path}")

        monthly = pd.read_excel(
            path,
            sheet_name=0,
            usecols="A:G",
            skiprows=[1],
            engine="xlrd",
        )
        if monthly.shape[1] != 7:
            raise ValueError(
                f"{path.name} must contain date, PM10, PM2.5, O3, NO2, CO, and SO2 columns."
            )

        monthly.columns = ["date", "pm10", "pm25", "o3", "no2", "co", "so2"]
        monthly["date"] = pd.to_datetime(monthly["date"], errors="coerce")
        for column in monthly.columns[1:]:
            monthly[column] = pd.to_numeric(monthly[column], errors="coerce")
        # 결측값을 실제 측정값처럼 보이도록 0으로 채우지 않는다.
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


def make_features(
    daily: pd.DataFrame,
    predictors: list[str] | None = None,
) -> pd.DataFrame:
    """Build next-day inputs from the selected previous-day measurements."""
    # shift(1)은 예측 대상 당일이 아닌 하루 전 측정값만 입력으로 사용한다.
    selected_predictors = (
        predictors if predictors is not None else PREDICTOR_COLUMNS
    )
    return pd.DataFrame(
        {
            f"lag1_{column}": daily[column].shift(1).to_numpy()
            for column in selected_predictors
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
    # 결측일은 성능 지표에서 제외한다.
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
    # 시계열 순서를 유지하는 교차검증으로 미래 데이터 누수를 방지한다.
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


def save_correlation_heatmap(daily: pd.DataFrame) -> Path:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMAGE_DIR / "pollutant_correlation_heatmap_jan_may_2026.png"
    training = daily.loc[daily["date"] < VALIDATION_START, POLLUTANT_COLUMNS]
    correlation = training.corr()

    fig, ax = plt.subplots(figsize=(8, 7))
    heatmap = ax.imshow(correlation.to_numpy(), cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(len(POLLUTANT_LABELS)))
    ax.set_xticklabels(POLLUTANT_LABELS, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(POLLUTANT_LABELS)))
    ax.set_yticklabels(POLLUTANT_LABELS)
    for row in range(len(POLLUTANT_LABELS)):
        for column in range(len(POLLUTANT_LABELS)):
            value = correlation.iat[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if abs(value) >= 0.6 else "#1F2937",
            )
    fig.colorbar(heatmap, ax=ax, label="Pearson correlation", shrink=0.82)
    ax.set_title("Pollutant correlations | Jan-May 2026")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_forecast_plot(
    actual: pd.Series,
    model_predictions: dict[str, pd.Series],
    persistence_prediction: pd.Series,
) -> Path:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    output_path = IMAGE_DIR / "juan_pm10_forecast_june_2026.png"
    ridge_prediction = model_predictions["ridge"]
    # 실제값과 Ridge 예측값이 모두 있는 평가 가능 날짜만 산점도에 표시한다.
    valid = actual.notna() & ridge_prediction.notna()
    previous_day = persistence_prediction.loc[valid]
    next_day_actual = actual.loc[valid]
    next_day_prediction = ridge_prediction.loc[valid]

    mae = mean_absolute_error(next_day_actual, next_day_prediction)
    x_min, x_max = 0, 60

    fig, ax = plt.subplots(figsize=(8, 7))
    # 검정 점은 실제 관측값, 회색 점선은 완벽한 예측 기준선이다.
    ax.scatter(
        previous_day,
        next_day_actual,
        s=45,
        color="#1F2937",
        edgecolor="white",
        linewidth=0.7,
        alpha=0.9,
        label="June observations",
        zorder=3,
    )
    ax.plot(
        [x_min, x_max],
        [x_min, x_max],
        color="#9CA3AF",
        linewidth=1.5,
        linestyle="--",
        label="Perfect prediction",
        zorder=2,
    )
    ax.scatter(
        previous_day,
        next_day_prediction,
        s=42,
        color="#0072B2",
        edgecolor="white",
        linewidth=0.7,
        alpha=0.9,
        label=f"Ridge prediction (MAE {mae:.2f})",
        zorder=4,
    )

    ax.set_title(
        "Previous-day PM10 and next-day PM10 | Juan station",
        loc="left",
        pad=14,
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Previous-day PM10 (μg/m³)", fontsize=11)
    ax.set_ylabel("Next-day PM10 (μg/m³)", fontsize=11)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(x_min, x_max)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(color="#E5E7EB", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.text(
        0.5,
        0.02,
        "June 2026 | 26 evaluable days | Inputs: previous-day PM10, PM2.5, and NO2",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )
    fig.subplots_adjust(left=0.12, bottom=0.14, right=0.96, top=0.88)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_forecast(
    data_dir: Path = DATA_DIR,
    output_dir: Path = PREDICT_DATA_DIR,
) -> pd.DataFrame:
    daily = load_daily_pm10(data_dir)
    # 원본에 누락된 날짜도 반영할 수 있도록 매일 1행이 되도록 인덱스를 만든다.
    expected_dates = pd.date_range(TRAIN_START, VALIDATION_END, freq="D")
    daily = (
        daily.set_index("date")
        .reindex(expected_dates)
        .rename_axis("date")
        .reset_index()
    )
    features = make_features(daily, PREDICTOR_COLUMNS)
    # 1-5월 중 실제값과 세 전날 입력값이 모두 유효한 행만 학습에 사용한다.
    training_mask = (
        (daily["date"] < VALIDATION_START)
        & daily["pm10"].notna()
        & features[FEATURE_COLUMNS].notna().all(axis=1)
    )
    if int(training_mask.sum()) < 20:
        raise ValueError("At least 20 valid training rows are required.")

    training_features = features.loc[training_mask, FEATURE_COLUMNS]
    training_target = daily.loc[training_mask, "pm10"]

    # 6월은 모형 학습에 사용하지 않고 최종 예측 성능을 평가한다.
    validation_mask = daily["date"].between(VALIDATION_START, VALIDATION_END)
    validation_dates = pd.DatetimeIndex(daily.loc[validation_mask, "date"])
    validation_features = features.loc[validation_mask, FEATURE_COLUMNS]
    validation_features.index = validation_dates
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
    evaluated = actual.notna() & forecast_available
    if not evaluated.any():
        raise ValueError("No dates have a valid target and all three forecast inputs.")

    model_predictions = {}
    metric_rows = []
    model_searches = {}
    # 각 모형을 학습하고 6월 다음 날 PM10을 예측한다.
    for model_name, search in make_model_searches().items():
        search.fit(training_features, training_target)
        model_searches[model_name] = search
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
    selected_model = (
        metrics.loc[metrics["model"] != "persistence"]
        .sort_values("cv_mae")
        .iloc[0]["model"]
    )
    metrics["selected_by_cv"] = metrics["model"].eq(selected_model)

    predictions = pd.DataFrame(
        {
            "date": validation_dates,
            "actual_pm10": actual.to_numpy(),
            "previous_day_pm10": persistence_prediction.to_numpy(),
            "previous_day_pm25": features.loc[
                validation_mask, "lag1_pm25"
            ].to_numpy(),
            "previous_day_no2": features.loc[
                validation_mask, "lag1_no2"
            ].to_numpy(),
            **{
                f"{model_name}_prediction": prediction.to_numpy()
                for model_name, prediction in model_predictions.items()
            },
            "evaluation_status": [
                "scored"
                if evaluated.loc[date]
                else (
                    "missing_actual_and_predictor_values"
                    if pd.isna(actual.loc[date])
                    and not forecast_available.loc[date]
                    else (
                        "missing_actual_pm10"
                        if pd.isna(actual.loc[date])
                        else "missing_predictor_values"
                    )
                )
                for date in validation_dates
            ],
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions_june_2026.csv"
    metrics_path = output_dir / "metrics_june_2026.csv"
    importance_path = output_dir / "permutation_importance_june_2026.csv"
    predictions.to_csv(predictions_path, index=False, date_format="%Y-%m-%d")
    metrics.to_csv(metrics_path, index=False)
    importance = permutation_importance(
        model_searches[selected_model].best_estimator_,
        validation_features.loc[evaluated, FEATURE_COLUMNS],
        actual.loc[evaluated],
        scoring="neg_mean_absolute_error",
        n_repeats=50,
        random_state=42,
        n_jobs=1,
    )
    importance_frame = pd.DataFrame(
        {
            "model": selected_model,
            "feature": FEATURE_COLUMNS,
            "n_evaluated": int(evaluated.sum()),
            "n_repeats": 50,
            "random_state": 42,
            "mae_increase_mean": importance.importances_mean,
            "mae_increase_std": importance.importances_std,
        }
    ).sort_values("mae_increase_mean", ascending=False)
    importance_frame.to_csv(importance_path, index=False)
    plot_path = save_forecast_plot(
        actual,
        model_predictions,
        persistence_prediction,
    )
    correlation_heatmap_path = save_correlation_heatmap(daily)

    print(f"Training observations: {int(training_mask.sum())}")
    print(f"Selected model by Jan-May CV MAE: {selected_model}")
    print(f"Evaluated dates: {int(evaluated.sum())}")
    print(f"Evaluated date list: {','.join(actual.index[evaluated].strftime('%Y-%m-%d'))}")
    print(
        metrics[["model", "cv_mae", "n_evaluated", "mae", "rmse"]].to_string(
            index=False
        )
    )
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Permutation importance: {importance_path}")
    print(f"Plot: {plot_path}")
    print(f"Correlation heatmap: {correlation_heatmap_path}")
    return metrics


if __name__ == "__main__":
    run_forecast()
