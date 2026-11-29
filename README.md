# Transboundary Smog Analytics and Forecasting

A daily PM₂.₅ forecasting project for **Lahore, Delhi, Faisalabad, and Multan**. It combines air-quality and weather data from Open-Meteo with machine-learning models to explore how well daily pollution levels can be forecast one to three days ahead.

> **Please note:** PM₂.₅ and PM₁₀ in this project are modeled CAMS reanalysis values provided through Open-Meteo, not direct readings from local air-quality sensors. Gridded model data can smooth short-lived local pollution peaks. These results are for research and retrospective analysis, not public-health alerts.

## Project files

```text
.
├── README.md
├── pull_data.py
├── modeling_analysis.py
├── requirements.txt
└── assets/
    └── figures/
        ├── shap_summary.png
        ├── quantile_prediction_intervals.png
        └── worst_days_actual_vs_predicted.png
```

Keep downloaded datasets and generated reports in local `data/` and `reports/` folders. These folders and CSV files should be excluded from Git by `.gitignore`. The notebook is not included in the final project layout.

## Project workflow

The project has two main steps:

1. **Collect and prepare the data.** `pull_data.py` requests hourly air-quality and weather data, then creates a daily table for each city.
2. **Build features and evaluate models.** `modeling_analysis.py` creates prediction targets and features, runs time-ordered validation, and saves evaluation reports and figures.

### Cities and time zones

| City | Latitude | Longitude | Local time zone |
|---|---:|---:|---|
| Lahore | 31.5204 | 74.3587 | Asia/Karachi |
| Delhi | 28.6139 | 77.2090 | Asia/Kolkata |
| Faisalabad | 31.4504 | 73.1350 | Asia/Karachi |
| Multan | 30.1575 | 71.5249 | Asia/Karachi |

### Data collection and daily summaries

The pipeline fetches hourly PM₂.₅ and PM₁₀ from the Open-Meteo Air Quality API and hourly temperature, humidity, pressure, precipitation, wind speed, and wind direction from the Historical Weather API. Hourly timestamps are stored in UTC; daily summaries use each city's local calendar day. Requests are split into date chunks and transient failures are retried.

Wind direction is circular—for example, 359° and 1° are close together—so the script converts wind speed and direction into east/west and north/south components before calculating daily averages. Days with fewer than **18 valid hourly PM₂.₅ readings** have their daily PM summary values marked missing. The pipeline does not fill missing values. This avoids hiding data gaps and leaves imputation to the training process, where it can be fitted without using future data.

In the supplied notebook run, each city had **37,920 hourly records** from 2022-08-01 through 2026-11-27 UTC. After excluding partial local days at the start and end, the daily dataset had **1,577 days per city** (6,308 city-days total), covering 2022-08-04 through 2026-11-27. API archives may be revised, so future runs can produce different values.

## Forecast targets and input features

For each city and date `t`, the models predict daily mean PM₂.₅ at:

- **t+1:** the next day
- **t+2:** two days ahead
- **t+3:** three days ahead

Inputs include current-day and historical PM₂.₅, PM₂.₅ lags (1, 2, 3, and 7 days), trailing averages (3, 7, and 14 days), PM₁₀, weather summaries, and month-of-year sine/cosine values. Lahore's same-day PM₂.₅ is also used as a neighbor feature for Faisalabad and Multan. It is not available as a neighbor feature for Lahore or Delhi, so those values stay missing rather than being replaced with zero.

The models are compared with two simple reference approaches: **persistence**, which carries the current PM₂.₅ value forward, and a **monthly average** calculated from training data. Ridge Regression uses feature scaling; LightGBM handles missing feature values directly. The LSTM uses a 14-day input sequence and predicts all three horizons.

## Time-based model evaluation

Rather than randomly mixing dates, validation moves forward through environmental seasons that run from **August through July**. Each fold trains on earlier seasons and evaluates on the next season:

| Fold | Training period | Validation period |
|---|---|---|
| 1 | S1: 2022-08-04–2023-07-31 | S2: 2023-08-01–2024-07-31 |
| 2 | S1–S2: through 2024-07-31 | S3: 2024-08-01–2025-07-31 |
| 3 | S1–S3: through 2025-07-31 | S4: 2025-08-01–2026-07-31 |

The final evaluation period is **S5: 2026-08-01–2026-11-27**. It is kept separate from tuning and is used for final reporting. Forecast rows are assigned by their date, and a training row is omitted if its future target would cross the training cutoff. This helps keep future pollution values out of the training data.

Model performance is measured with **mean absolute error (MAE)** and **root mean squared error (RMSE)** in µg/m³. The notebook also reports scores for high-pollution target days. A spike threshold is set to the 90th percentile of PM₂.₅ in that fold's training period; the threshold is not calculated from the evaluation data.

## Models and additional analysis

- **Persistence and monthly-average baselines** provide simple points of comparison.
- **Ridge Regression** is a regularized linear model. Its feature scaling and missing-value handling are fitted on training data.
- **LightGBM** is a tree-based model. The notebook compares tree depth and estimator settings.
- **LSTM** is a sequence model that uses the previous 14 days of features. Each city's sequence is handled separately so a sequence cannot cross from one city into another.
- **Feature ablations** compare the full feature set with versions that omit weather, PM₂.₅ history, neighbor PM₂.₅, or PM₁₀.
- **Quantile regression and CQR** estimate prediction ranges and then adjust their width using a calibration period.
- **SHAP** helps show which input features contributed most to the LightGBM forecasts.

## Results from the supplied notebook run

The figures below are copied from the notebook output. They describe that particular run and should not be treated as guaranteed results of future runs. The API data can change, and the original notebook's parameter tuning used training-fit error rather than a separate chronological tuning split. A cleaned, leakage-aware rerun may give different scores.

### Average walk-forward MAE

| Model | t+1 | t+2 | t+3 |
|---|---:|---:|---:|
| LightGBM | 17.31 | 20.03 | 21.80 |
| Persistence | 14.42 | 20.20 | 22.39 |
| Ridge Regression | 19.03 | 20.71 | 21.38 |
| Monthly average | 22.82 | 22.85 | 22.92 |

### Final-period MAE

| Model | t+1 | t+2 | t+3 |
|---|---:|---:|---:|
| LightGBM | 15.67 | 18.53 | 20.45 |
| Persistence | 15.59 | 22.31 | 25.26 |

In this run, LightGBM did better than persistence two and three days ahead. At t+1, persistence had a slightly lower MAE (15.59 versus 15.67). The LSTM's average walk-forward MAEs were 20.33, 23.28, and 24.28 for t+1, t+2, and t+3 respectively.

The notebook reported t+1 spike precision of **53.85%** and recall of **36.84%**. These results show that identifying the most polluted days is harder than forecasting the overall daily level.

### Prediction intervals

The notebook's CQR evaluation printed **67.65% coverage before calibration and 79.78% after calibration**, for a target coverage of 80%. The notebook's explanatory text also mentions a separate 68.86% uncalibrated figure. The reported numbers therefore refer to different notebook calculations. In addition, the notebook used rows from its final test period for calibration, so these results should be treated as exploratory, not as a clean independent test of interval coverage. A stronger setup calibrates on S4 and evaluates once on S5.


### SHAP feature explanations

This graph summarizes which features had the largest influence on the LightGBM t+1 forecast. Use a readable image size and keep the feature labels visible.

![SHAP feature importance for the LightGBM t+1 forecast](assets/figures/shap_summary.png)

### Quantile regression and prediction intervals

This graph can show the forecast, observed PM₂.₅, and the 10th-to-90th percentile range. Please label whether the displayed interval is before or after CQR calibration so readers can interpret it correctly.

![Quantile prediction interval and observed PM2.5](assets/figures/quantile_prediction_intervals.png)

### Actual and predicted pollution on the worst days

This graph compares observed next-day PM₂.₅ with the model's prediction for the highest-pollution days. Include the date range and units on the chart.

![Actual versus predicted PM2.5 on the highest-pollution days](assets/figures/worst_days_actual_vs_predicted.png)

## About the OpenAQ comparison

The notebook's requests to the OpenAQ v2 endpoint returned HTTP 410. The notebook then generated simulated reference values and reported Delhi/Lahore ratios of 1.19 and 1.09. **Those ratios are based on simulated data, not actual sensor observations**, and should not be presented as measured CAMS bias. Any OpenAQ comparison should use real matched observations and check station location, units, averaging period, date coverage, and time zone.

## Should the CSV data be uploaded?

Usually, do not commit the full raw hourly CSVs or generated results to the source repository. They can make the repository large, are reproducible from the data script, and can change when the upstream archive is updated. Keep `data/`, `reports/`, and generated CSV files ignored, and explain how to regenerate them.

If readers need a fixed dataset to reproduce a paper, publish a versioned dataset separately with its source, date range, license, and processing notes. A small, clearly labeled sample CSV can be included for testing or demonstration. Do not include simulated OpenAQ observations as if they were measured data.

## Install and run

Python 3.10 or later is recommended. TensorFlow support depends on the operating system and Python version; use a compatible environment.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Fetch the data and run the analysis:

```bash
python pull_data.py
python modeling_analysis.py
```

To skip the optional TensorFlow or SHAP analyses:

```bash
python modeling_analysis.py --skip-lstm --skip-shap
```

The scripts write downloaded data under `data/` and evaluation outputs under `reports/`. Review the generated results before quoting them in a report, especially if the source archive or analysis code has changed.

## Data sources

- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
