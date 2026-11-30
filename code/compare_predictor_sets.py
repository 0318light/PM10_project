from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from juan_pm10_forecast import (
    DATA_DIR,
    TRAIN_START,
    VALIDATION_END,
    VALIDATION_START,
    load_daily_pm10,
    make_features,
    make_model_searches,
    persistence_cv_mae,
)


ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "Predict_data" / "predictor_comparison_june_2026.csv"
PREDICTOR_SETS = {
    "PM10 only": ["pm10"],
    "PM10 + PM2.5": ["pm10", "pm25"],
    "PM10 + PM2.5 + O3": ["pm10", "pm25", "o3"],
    "PM10 + PM2.5 + NO2": ["pm10", "pm25", "no2"],
}
ALL_PREDICTORS = ["pm10", "pm25", "o3", "no2"]


def main() -> pd.DataFrame:
    daily = load_daily_pm10(DATA_DIR)
    expected_dates = pd.date_range(TRAIN_START, VALIDATION_END, freq="D")
    daily = (
        daily.set_index("date")
        .reindex(expected_dates)
        .rename_axis("date")
        .reset_index()
    )

    all_features = make_features(daily, ALL_PREDICTORS)
    common_features = [f"lag1_{column}" for column in ALL_PREDICTORS]
    training_mask = (
        (daily["date"] < VALIDATION_START)
        & daily["pm10"].notna()
        & all_features[common_features].notna().all(axis=1)
    )
    validation_mask = daily["date"].between(VALIDATION_START, VALIDATION_END)
    validation_dates = pd.DatetimeIndex(daily.loc[validation_mask, "date"])
    validation_features = all_features.loc[validation_mask, common_features]
    validation_features.index = validation_dates
    actual = pd.Series(
        daily.loc[validation_mask, "pm10"].to_numpy(),
        index=validation_dates,
    )
    validation_eligible = (
        actual.notna() & validation_features.notna().all(axis=1)
    )
    if int(training_mask.sum()) < 20:
        raise ValueError("At least 20 common complete training rows are required.")
    if not validation_eligible.any():
        raise ValueError("No common complete validation rows are available.")

    train_target = daily.loc[training_mask, "pm10"]
    results = []
    for set_name, predictors in PREDICTOR_SETS.items():
        feature_columns = [f"lag1_{column}" for column in predictors]
        train_features = all_features.loc[training_mask, feature_columns]
        test_features = validation_features.loc[
            validation_eligible, feature_columns
        ]
        test_target = actual.loc[validation_eligible]

        for model_name, search in make_model_searches().items():
            search.fit(train_features, train_target)
            predictions = search.predict(test_features)
            results.append(
                {
                    "feature_set": set_name,
                    "predictors": ", ".join(feature_columns),
                    "model": model_name,
                    "n_train": int(training_mask.sum()),
                    "n_evaluated": int(validation_eligible.sum()),
                    "cv_mae": -float(search.best_score_),
                    "mae": float(mean_absolute_error(test_target, predictions)),
                    "rmse": float(mean_squared_error(test_target, predictions) ** 0.5),
                    "best_params": str(search.best_params_),
                }
            )

    baseline_features = all_features.loc[training_mask, ["lag1_pm10"]]
    persistence_prediction = validation_features.loc[
        validation_eligible, "lag1_pm10"
    ]
    persistence_actual = actual.loc[validation_eligible]
    results.append(
        {
            "feature_set": "Persistence baseline",
            "predictors": "lag1_pm10",
            "model": "persistence",
            "n_train": int(training_mask.sum()),
            "n_evaluated": int(validation_eligible.sum()),
            "cv_mae": persistence_cv_mae(baseline_features, train_target),
            "mae": float(mean_absolute_error(persistence_actual, persistence_prediction)),
            "rmse": float(
                mean_squared_error(persistence_actual, persistence_prediction) ** 0.5
            ),
            "best_params": "",
        }
    )

    comparison = pd.DataFrame(results)
    base_mae = comparison.loc[
        comparison["feature_set"] == "PM10 only"
    ].set_index("model")["mae"]
    comparison["mae_change_vs_pm10_only"] = comparison.apply(
        lambda row: (
            float(row["mae"] - base_mae[row["model"]])
            if row["feature_set"] != "PM10 only"
            and row["model"] in base_mae.index
            else 0.0 if row["feature_set"] == "PM10 only" else float("nan")
        ),
        axis=1,
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT_PATH, index=False)
    print(f"Common training rows: {int(training_mask.sum())}")
    print(f"Common June evaluation days: {int(validation_eligible.sum())}")
    print(
        comparison[
            [
                "feature_set",
                "model",
                "cv_mae",
                "mae",
                "rmse",
                "mae_change_vs_pm10_only",
            ]
        ].to_string(index=False)
    )
    print(f"Comparison CSV: {OUTPUT_PATH}")
    return comparison


if __name__ == "__main__":
    main()
