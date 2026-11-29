#!/usr/bin/env python3
"""Leakage-aware seasonal validation and analysis for daily CAMS PM2.5."""

import argparse
import logging
import random
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LOG = logging.getLogger("modeling")
SEED = 42
START = pd.Timestamp("2022-08-04")
TRAIN_END = pd.Timestamp("2026-07-31")
TEST_START = pd.Timestamp("2026-08-01")
TEST_END = pd.Timestamp("2026-11-27")
TARGETS = ("target_t1", "target_t2", "target_t3")
FEATURES = (
    "pm25_current", "pm25_lag1", "pm25_lag2", "pm25_lag3", "pm25_lag7",
    "pm25_roll3", "pm25_roll7", "pm25_roll14", "pm10_mean", "temp_mean",
    "rh_mean", "pressure_mean", "precip_sum", "wind_speed_mean",
    "wind_u_mean", "wind_v_mean", "month_sin", "month_cos", "neighbor_pm25",
)
FOLDS = (
    (pd.Timestamp("2022-08-04"), pd.Timestamp("2023-07-31"),
     pd.Timestamp("2023-08-01"), pd.Timestamp("2024-07-31")),
    (pd.Timestamp("2022-08-04"), pd.Timestamp("2024-07-31"),
     pd.Timestamp("2024-08-01"), pd.Timestamp("2025-07-31")),
    (pd.Timestamp("2022-08-04"), pd.Timestamp("2025-07-31"),
     pd.Timestamp("2025-08-01"), pd.Timestamp("2026-07-31")),
)
LGB_CANDIDATES = [
    {"max_depth": depth, "n_estimators": trees, "learning_rate": 0.05}
    for depth in (3, 5, 7) for trees in (100, 200)
]


def engineer(path):
    data = pd.read_csv(path, parse_dates=["date"])
    required = {
        "city", "date", "pm2_5_mean", "pm10_mean", "temp_mean", "rh_mean",
        "pressure_mean", "precip_sum", "wind_speed_mean", "wind_u_mean", "wind_v_mean",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Daily data is missing columns: {sorted(missing)}")
    data["date"] = pd.to_datetime(data["date"], errors="coerce").dt.normalize()
    if data["date"].isna().any() or data.duplicated(["city", "date"]).any():
        raise ValueError("Dates must be valid and unique for each city.")
    data = data.sort_values(["city", "date"]).reset_index(drop=True)
    lahore = data.loc[data.city == "Lahore"].set_index("date")["pm2_5_mean"]

    parts = []
    for city, original in data.groupby("city", sort=False):
        group = original.copy()
        pm = group["pm2_5_mean"]
        group["pm25_current"] = pm
        for lag in (1, 2, 3, 7):
            group[f"pm25_lag{lag}"] = pm.shift(lag)
        previous = pm.shift(1)
        for size in (3, 7, 14):
            group[f"pm25_roll{size}"] = previous.rolling(size, min_periods=1).mean()
        month = group["date"].dt.month
        group["month_sin"] = np.sin(2 * np.pi * month / 12)
        group["month_cos"] = np.cos(2 * np.pi * month / 12)
        group["neighbor_pm25"] = (
            group["date"].map(lahore) if city in ("Multan", "Faisalabad") else np.nan
        )
        for horizon, target in enumerate(TARGETS, start=1):
            group[target] = pm.shift(-horizon)
            group[f"{target}_date"] = group["date"].shift(-horizon)
        parts.append(group)
    return pd.concat(parts, ignore_index=True).sort_values(["city", "date"]).reset_index(drop=True)


def select_rows(frame, target, start, end, origin_start=None, origin_end=None):
    target_date = f"{target}_date"
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    mask = frame["date"].between(start if origin_start is None else origin_start, end)
    return frame.loc[mask & frame[target_date].le(end) & frame[target].notna()].copy()


def ridge(alpha):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def lightgbm(params, objective="regression", alpha=None):
    options = dict(
        objective=objective,
        max_depth=params["max_depth"],
        n_estimators=params["n_estimators"],
        learning_rate=params.get("learning_rate", 0.05),
        random_state=SEED,
        verbosity=-1,
        n_jobs=-1,
    )
    if alpha is not None:
        options["alpha"] = alpha
    return lgb.LGBMRegressor(**options)


def tune(train, target, model_name):
    dates = np.sort(train["date"].unique())
    if len(dates) < 10:
        raise ValueError("At least ten unique dates are needed for chronological tuning.")
    boundary = pd.Timestamp(dates[min(int(len(dates) * 0.8), len(dates) - 1)])
    label_date = f"{target}_date"
    fit = train.loc[(train.date < boundary) & (train[label_date] < boundary)]
    valid = train.loc[(train.date >= boundary) & (train[label_date].notna())]
    if fit.empty or valid.empty:
        raise ValueError("Unable to form chronological tuning partitions.")

    candidates = ([{"alpha": a} for a in (0.1, 1, 10, 100)]
                  if model_name == "Ridge" else LGB_CANDIDATES)
    best_params, best_score = None, float("inf")
    for params in candidates:
        model = ridge(params["alpha"]) if model_name == "Ridge" else lightgbm(params)
        model.fit(fit[list(FEATURES)], fit[target])
        score = mean_absolute_error(valid[target], model.predict(valid[list(FEATURES)]))
        if score < best_score:
            best_params, best_score = params, score
    return best_params


def metrics(actual, predicted, threshold):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = actual[valid], predicted[valid]
    if not len(actual):
        raise ValueError("No valid predictions to score.")
    spike = actual >= threshold
    return {
        "Global_MAE": mean_absolute_error(actual, predicted),
        "Global_RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "Spike_MAE": mean_absolute_error(actual[spike], predicted[spike]) if spike.any() else np.nan,
        "Spike_RMSE": np.sqrt(mean_squared_error(actual[spike], predicted[spike])) if spike.any() else np.nan,
        "n": len(actual),
        "spike_n": int(spike.sum()),
    }


def run_validation(frame, output):
    records = []
    for fold, (train_start, train_end, valid_start, valid_end) in enumerate(FOLDS, 1):
        for target in TARGETS:
            train = select_rows(frame, target, train_start, train_end)
            valid = select_rows(frame, target, valid_start, valid_end)
            if train.empty or valid.empty:
                raise ValueError(f"Empty training/validation data in fold {fold}, {target}.")
            threshold = train["pm2_5_mean"].quantile(0.9)
            month_means = train.assign(month=train.date.dt.month).groupby("month")[target].mean()
            predictions = {
                "Persistence": valid["pm25_current"].to_numpy(),
                "SeasonalMean": valid.date.dt.month.map(month_means).fillna(train[target].mean()).to_numpy(),
            }
            for name in ("Ridge", "LightGBM"):
                params = tune(train, target, name)
                model = ridge(params["alpha"]) if name == "Ridge" else lightgbm(params)
                model.fit(train[list(FEATURES)], train[target])
                predictions[name] = model.predict(valid[list(FEATURES)])
            for name, predicted in predictions.items():
                records.append({
                    "Fold": fold, "Target": target, "Model": name,
                    "Spike_Threshold": threshold,
                    **metrics(valid[target], predicted, threshold),
                })
    result = pd.DataFrame(records)
    result.to_csv(output / "validation_fold_results.csv", index=False)
    result.groupby(["Target", "Model"])[
        ["Global_MAE", "Global_RMSE", "Spike_MAE", "Spike_RMSE"]
    ].mean().reset_index().to_csv(output / "validation_summary.csv", index=False)
    return result


def final_evaluation(frame, output):
    results, models = [], {}
    for target in TARGETS:
        train = select_rows(frame, target, START, TRAIN_END)
        test = select_rows(frame, target, TEST_START, TEST_END)
        if train.empty or test.empty:
            raise ValueError(f"Missing final train/test data for {target}.")
        threshold = train["pm2_5_mean"].quantile(0.9)
        month_means = train.assign(month=train.date.dt.month).groupby("month")[target].mean()
        predictions = {
            "Persistence": test["pm25_current"].to_numpy(),
            "SeasonalMean": test.date.dt.month.map(month_means).fillna(train[target].mean()).to_numpy(),
        }
        for name in ("Ridge", "LightGBM"):
            params = tune(train, target, name)
            model = ridge(params["alpha"]) if name == "Ridge" else lightgbm(params)
            model.fit(train[list(FEATURES)], train[target])
            predictions[name] = model.predict(test[list(FEATURES)])
            models[target, name] = (model, params)
        for name, predicted in predictions.items():
            results.append({
                "Target": target, "Model": name, "Spike_Threshold": threshold,
                **metrics(test[target], predicted, threshold),
            })
    result = pd.DataFrame(results)
    result.to_csv(output / "final_test_evaluation.csv", index=False)
    return result, models


def run_ablation(frame, output):
    groups = {
        "Full model": list(FEATURES),
        "No neighbor": [x for x in FEATURES if x != "neighbor_pm25"],
        "No weather": [x for x in FEATURES if x not in {
            "pm10_mean", "temp_mean", "rh_mean", "pressure_mean",
            "precip_sum", "wind_speed_mean", "wind_u_mean", "wind_v_mean",
        }],
        "No PM lags/current": [x for x in FEATURES if not x.startswith("pm25_")],
        "No PM10": [x for x in FEATURES if x != "pm10_mean"],
    }
    records = []
    for target in TARGETS:
        train = select_rows(frame, target, START, TRAIN_END)
        test = select_rows(frame, target, TEST_START, TEST_END)
        threshold = train["pm2_5_mean"].quantile(0.9)
        params = tune(train, target, "LightGBM")
        for label, features in groups.items():
            model = lightgbm(params)
            model.fit(train[features], train[target])
            records.append({
                "Configuration": label, "Target": target,
                **metrics(test[target], model.predict(test[features]), threshold),
            })
    result = pd.DataFrame(records)
    result.to_csv(output / "ablation_results.csv", index=False)
    return result


def run_cqr(frame, output):
    fit = select_rows(frame, "target_t1", START, "2025-07-31")
    calibration = select_rows(frame, "target_t1", "2025-08-01", TRAIN_END)
    test = select_rows(frame, "target_t1", TEST_START, TEST_END)
    if fit.empty or calibration.empty or test.empty:
        raise ValueError("CQR requires non-empty S1-S3, S4, and S5 partitions.")

    params = {"max_depth": 7, "n_estimators": 150, "learning_rate": 0.05}
    low, high = (
        lightgbm(params, "quantile", alpha).fit(fit[list(FEATURES)], fit.target_t1)
        for alpha in (0.1, 0.9)
    )
    low_cal, high_cal = low.predict(calibration[list(FEATURES)]), high.predict(calibration[list(FEATURES)])
    scores = np.maximum(
        low_cal - calibration.target_t1.to_numpy(),
        calibration.target_t1.to_numpy() - high_cal,
    )
    rank = min(int(np.ceil((len(scores) + 1) * 0.8)), len(scores))
    correction = np.partition(scores, rank - 1)[rank - 1]
    low_test, high_test = low.predict(test[list(FEATURES)]), high.predict(test[list(FEATURES)])
    actual = test.target_t1.to_numpy()
    result = pd.DataFrame([{
        "Nominal_Coverage": 0.8,
        "Calibration_Samples": len(scores),
        "Test_Samples": len(actual),
        "Correction": correction,
        "Uncalibrated_Coverage": ((actual >= low_test) & (actual <= high_test)).mean(),
        "CQR_Coverage": ((actual >= low_test - correction) & (actual <= high_test + correction)).mean(),
    }])
    result.to_csv(output / "cqr_coverage.csv", index=False)


def run_shap(frame, models, output):
    import matplotlib.pyplot as plt
    import shap

    model, _ = models["target_t1", "LightGBM"]
    test = select_rows(frame, "target_t1", TEST_START, TEST_END)
    sample = test[list(FEATURES)].sample(min(1000, len(test)), random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(values, list):
        values = values[0]
    pd.DataFrame({
        "feature": FEATURES,
        "mean_absolute_shap": np.abs(values).mean(axis=0),
    }).sort_values("mean_absolute_shap", ascending=False).to_csv(
        output / "shap_feature_importance.csv", index=False
    )
    shap.summary_plot(values, sample, show=False)
    plt.tight_layout()
    plt.savefig(output / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()


def compare_openaq(path, frame, output):
    if path is None:
        LOG.info("No real OpenAQ CSV supplied; skipping sensor comparison.")
        return
    reference = pd.read_csv(path, parse_dates=["date"])
    required = {"city", "date", "openaq_pm25_mean"}
    if not required.issubset(reference.columns):
        raise ValueError(f"OpenAQ CSV must contain {sorted(required)}")
    reference["date"] = pd.to_datetime(reference.date, errors="coerce").dt.normalize()
    joined = reference.merge(
        frame[["city", "date", "pm2_5_mean"]], on=["city", "date"],
        how="inner", validate="many_to_one",
    ).dropna(subset=["openaq_pm25_mean", "pm2_5_mean"])
    joined = joined[joined.pm2_5_mean > 0].copy()
    joined["openaq_to_cams_ratio"] = joined.openaq_pm25_mean / joined.pm2_5_mean
    summary = joined.groupby("city", as_index=False).agg(
        paired_days=("date", "nunique"),
        mean_openaq_pm25=("openaq_pm25_mean", "mean"),
        mean_cams_pm25=("pm2_5_mean", "mean"),
        mean_openaq_to_cams_ratio=("openaq_to_cams_ratio", "mean"),
    )
    summary.to_csv(output / "openaq_comparison.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/all_cities_daily.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    parser.add_argument("--openaq-csv", type=Path)
    parser.add_argument("--skip-lstm", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    args = parser.parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(f"{args.data} not found; run pull_data.py first.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = engineer(args.data)
    frame.to_csv(args.output_dir / "features_and_targets.csv", index=False)
    run_validation(frame, args.output_dir)
    final, models = final_evaluation(frame, args.output_dir)
    LOG.info("Final holdout:\n%s", final.to_string(index=False))
    run_ablation(frame, args.output_dir)
    run_cqr(frame, args.output_dir)
    compare_openaq(args.openaq_csv, frame, args.output_dir)
    if not args.skip_shap:
        run_shap(frame, models, args.output_dir)
    if not args.skip_lstm:
        run_lstm(frame, args.output_dir)


def run_lstm(frame, output):
    """Fit 14-day LSTMs per fold; fit imputation/scaling on each fold's train only."""
    import tensorflow as tf

    from sklearn.preprocessing import StandardScaler

    window_size = 14
    records = []
    windows = [
        (f"fold_{i}", pd.Timestamp(a), pd.Timestamp(b), pd.Timestamp(c), pd.Timestamp(d))
        for i, (a, b, c, d) in enumerate(FOLDS, 1)
    ]
    windows.append(("final", START, TRAIN_END, TEST_START, TEST_END))

    for label, train_start, train_end, valid_start, valid_end in windows:
        train_rows = select_rows(frame, "target_t1", train_start, train_end)
        if train_rows.empty:
            continue
        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        fit_values = imputer.fit_transform(frame.loc[frame.date <= train_end, list(FEATURES)])
        scaler.fit(fit_values)
        values = scaler.transform(imputer.transform(frame[list(FEATURES)]))
        scaled = pd.DataFrame(values, index=frame.index, columns=FEATURES)

        X_train, y_train, X_valid, y_valid, valid_meta = [], [], [], [], []
        for _, group in frame.groupby("city", sort=False):
            group = group.sort_values("date")
            indexes = group.index.to_numpy()
            dates = group.date.to_numpy()
            for pos in range(window_size - 1, len(group)):
                row = group.iloc[pos]
                origin = pd.Timestamp(row.date)
                label_dates = [row[f"{target}_date"] for target in TARGETS]
                if not all(pd.notna(d) for d in label_dates):
                    continue
                labels = row[list(TARGETS)].to_numpy(dtype=float)
                if not np.isfinite(labels).all():
                    continue
                if (pd.Timestamp(dates[pos]) - pd.Timestamp(dates[pos-window_size+1])).days != window_size - 1:
                    continue
                sequence = scaled.loc[indexes[pos-window_size+1:pos+1], list(FEATURES)].to_numpy()
                if train_start <= origin <= train_end and all(pd.Timestamp(d) <= train_end for d in label_dates):
                    X_train.append(sequence)
                    y_train.append(labels)
                elif valid_start <= origin <= valid_end and all(pd.Timestamp(d) <= valid_end for d in label_dates):
                    X_valid.append(sequence)
                    y_valid.append(labels)
                    valid_meta.append(row)

        if not X_train or not X_valid:
            LOG.warning("Skipping LSTM %s: empty sequence partition.", label)
            continue
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED)
        model = tf.keras.Sequential([
            tf.keras.layers.Input((window_size, len(FEATURES))),
            tf.keras.layers.LSTM(64),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(3),
        ])
        model.compile(optimizer="adam", loss="mse")
        model.fit(np.asarray(X_train), np.asarray(y_train), epochs=25,
                  batch_size=32, shuffle=False, verbose=0)
        predictions = model.predict(np.asarray(X_valid), verbose=0)
        threshold = train_rows.pm2_5_mean.quantile(0.9)
        actual = np.asarray(y_valid)
        for index, target in enumerate(TARGETS):
            records.append({
                "Fold": label, "Target": target, "Model": "LSTM",
                **metrics(actual[:, index], predictions[:, index], threshold),
            })
    if records:
        pd.DataFrame(records).to_csv(output / "lstm_results.csv", index=False)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(SEED)
    np.random.seed(SEED)
    main()
