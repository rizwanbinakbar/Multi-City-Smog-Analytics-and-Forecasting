
```markdown
# Transboundary Smog Analytics and Forecasting

**Season-aware daily PM₂.₅ forecasting for Lahore, Delhi, Faisalabad, and Multan**  
A reproducible research pipeline combining Open-Meteo air-quality and historical-weather archives with chronological machine-learning evaluation.

> **Critical data caveat:** the PM₂.₅/PM₁₀ series used here are modeled CAMS reanalysis products returned through Open-Meteo, not direct ground-monitor observations. Reanalysis grid cells smooth local variability and may miss severe near-source peaks. These results are not an operational air-quality warning system or a substitute for calibrated monitors.

## Project contents

```text
.
├── .gitignore
├── README.md
├── modeling_analysis.py
├── pull_data.py
└── requirements.txt
```

Data, reports, notebooks, and local caches are not part of the published source tree. Runtime artifacts are written under ignored `data/` and `reports/` directories.

## Study overview

The study assembles four urban time series and compares persistence and seasonal-mean baselines with Ridge Regression, LightGBM, and an LSTM. It predicts daily mean PM₂.₅ at three lead times: **t+1**, **t+2**, and **t+3**. The principal evaluation design advances chronologically across four August–July environmental seasons and retains a later partial season as a final holdout.

Coordinates and local time zones used in retrieval:

| City | Latitude | Longitude | Local time zone |
|---|---:|---:|---|
| Lahore | 31.5204 | 74.3587 | Asia/Karachi |
| Delhi | 28.6139 | 77.2090 | Asia/Kolkata |
| Faisalabad | 31.4504 | 73.1350 | Asia/Karachi |
| Multan | 30.1575 | 71.5249 | Asia/Karachi |

## Data acquisition and daily processing

`pull_data.py` requests hourly `pm2_5` and `pm10` from the Open-Meteo Air Quality API, and temperature, relative humidity, surface pressure, precipitation, wind speed, and wind direction from the Historical Weather API. Requests are chunked into bounded date ranges, retried on transient HTTP/network failures, and saved as hourly UTC CSVs. The script records the API grid-cell coordinates in its log.

Hourly observations are converted to each city's local calendar before daily aggregation. Wind direction is circular, so the pipeline converts it to eastward/northward vector components before averaging. A day with fewer than 18 valid PM₂.₅ hours has its PM₂.₅ and PM₁₀ daily summary fields masked. The pipeline does not impute missing data; imputation belongs inside training partitions to avoid leakage.

The notebook run returned 37,920 hourly rows per city from 2022-08-01 through 2026-11-27 UTC. After removing the partial local days at the beginning and the local-time spillover at the end, each city had 1,577 daily rows from 2022-08-04 through 2026-11-27, for 6,308 city-days total. The notebook reported approximately 0.2% missing hourly PM values and four thin days per city before edge-date filtering.

### Daily PM₂.₅ descriptive statistics from the notebook run

Values are µg/m³; these summarize modeled CAMS output, not station measurements.

| City | Mean | Std. dev. | Median | 25th–75th percentile | Maximum |
|---|---:|---:|---:|---:|---:|
| Delhi | 74.8 | 37.5 | 66.1 | 46.7–94.3 | 256.7 |
| Faisalabad | 75.5 | 48.7 | 58.2 | 44.3–90.5 | 288.0 |
| Lahore | 70.6 | 42.2 | 57.2 | 41.3–84.1 | 279.7 |
| Multan | 65.2 | 40.1 | 51.6 | 37.5–80.9 | 242.4 |

## Feature and target construction

Forecast origin `t` is a local calendar day. The target columns are `target_t1`, `target_t2`, and `target_t3`, formed by shifting that city's daily PM₂.₅ series by one, two, and three days. Features include:

- Current-day PM₂.₅ and historical PM₂.₅ lags (1, 2, 3, and 7 days).
- Trailing PM₂.₅ rolling means (3, 7, and 14 days), calculated without future observations.
- Same-day PM₁₀ and daily weather aggregates.
- Month-of-year sine and cosine terms.
- Same-day Lahore PM₂.₅ as a neighbor feature for Faisalabad and Multan; it is unavailable for Lahore and Delhi and remains missing rather than being replaced with an artificial zero.

Persistence predicts the target using PM₂.₅ at the forecast origin. The seasonal-mean baseline uses training-only monthly target averages. Ridge fits its imputer and scaler on training data; LightGBM uses its missing-value handling.

## Walk-forward validation protocol

Environmental seasons run from August through July:

| Season | Dates |
|---|---|
| S1 | 2022-08-04–2023-07-31 |
| S2 | 2023-08-01–2024-07-31 |
| S3 | 2024-08-01–2025-07-31 |
| S4 | 2025-08-01–2026-07-31 |
| S5 final holdout | 2026-08-01–2026-11-27 |

The outer walk-forward folds are:

| Fold | Training seasons | Validation season |
|---|---|---|
| 1 | S1 | S2 |
| 2 | S1–S2 | S3 |
| 3 | S1–S3 | S4 |

A forecast-origin row belongs to a split by its date. Its target date must also fall on or before that split's end date; labels that cross a boundary are excluded from training/evaluation for that split. Hyperparameters are selected using a later chronological slice of the training period, not the outer validation season. S5 is held out from parameter tuning.

The reported spike threshold is the 90th percentile of training-period PM₂.₅. For model spike MAE/RMSE, a spike is defined by the **future target** exceeding this threshold. Spike classification similarly compares the t+1 prediction and observed t+1 value to the training threshold. This target-day definition avoids confusing a polluted forecast origin with a correctly forecast polluted target.

## Models and analyses

- **Baselines:** persistence and training-derived monthly seasonal mean.
- **Ridge Regression:** median imputation, standardization, and chronological alpha selection.
- **LightGBM:** chronological search across tree depth, estimator count, and learning rate; reported alongside the baselines for every horizon.
- **LSTM:** a fixed 14-day per-city sequence model with three output horizons. Each fold fits preprocessing on that fold's training period; sequences do not cross city boundaries.
- **CQR:** 10th/90th percentile LightGBM bounds; fit on S1–S3, calibrate on S4, then evaluate on S5. Coverage and interval widths are exported.
- **Ablations:** remove neighbor, weather, PM-lag/current, or PM₁₀ feature groups and compare final-holdout scores.
- **SHAP:** TreeSHAP feature attribution for final t+1 LightGBM; writes a global importance CSV and summary figure.
- **OpenAQ comparison:** optional paired-date comparison with real daily station data. No synthetic observations are created when API data are unavailable.

Metrics are reported as MAE and RMSE in µg/m³. Global metrics pool valid city-day forecast samples. Spike metrics use only observations above the training-derived threshold. Per-city results should be reviewed as well as pooled metrics because one city's errors can be hidden by aggregate performance.

## Notebook-run results

The following values are transcribed from the supplied notebook execution. They are **historical run results**, not guaranteed outputs of a fresh run: the APIs can revise archives, and the notebook's fitting/tuning and calibration procedures have limitations described below. The refactored scripts are intended to correct those procedures, so their rerun metrics can differ.

### Three-fold validation: Global MAE / RMSE

| Horizon | Model | Global MAE | Global RMSE | Spike MAE | Spike RMSE |
|---|---|---:|---:|---:|---:|
| t+1 | LightGBM | 17.31 | 25.15 | 32.17 | 40.78 |
| t+1 | Persistence | 14.42 | 21.00 | 29.01 | 37.49 |
| t+1 | Ridge | 19.03 | 27.19 | 33.30 | 42.39 |
| t+1 | Seasonal mean | 22.82 | 31.99 | 51.58 | 62.19 |
| t+2 | LightGBM | 20.03 | 28.74 | 37.56 | 48.13 |
| t+2 | Persistence | 20.20 | 29.21 | 40.18 | 51.12 |
| t+2 | Ridge | 20.71 | 28.80 | 37.76 | 46.93 |
| t+2 | Seasonal mean | 22.85 | 32.13 | 47.59 | 58.93 |
| t+3 | LightGBM | 21.80 | 31.38 | 41.07 | 52.51 |
| t+3 | Persistence | 22.39 | 32.27 | 43.92 | 55.95 |
| t+3 | Ridge | 21.38 | 29.69 | 39.74 | 49.02 |
| t+3 | Seasonal mean | 22.92 | 32.31 | 46.63 | 58.03 |

### Final S5 holdout: Global MAE / RMSE

| Horizon | Model | Global MAE | Global RMSE | Spike MAE | Spike RMSE |
|---|---|---:|---:|---:|---:|
| t+1 | LightGBM | 15.67 | 21.85 | 29.30 | 38.96 |
| t+1 | Persistence | 15.59 | 22.09 | 31.27 | 42.86 |
| t+1 | Ridge | 16.89 | 23.20 | 37.32 | 43.29 |
| t+1 | Seasonal mean | 21.23 | 27.65 | 45.23 | 52.10 |
| t+2 | LightGBM | 18.53 | 26.22 | 35.90 | 43.38 |
| t+2 | Persistence | 22.31 | 30.76 | 49.47 | 57.50 |
| t+2 | Ridge | 19.47 | 26.71 | 34.47 | 40.29 |
| t+2 | Seasonal mean | 21.70 | 28.04 | 31.59 | 38.59 |
| t+3 | LightGBM | 20.45 | 27.69 | 32.14 | 37.17 |
| t+3 | Persistence | 25.26 | 34.65 | 57.42 | 63.31 |
| t+3 | Ridge | 20.23 | 27.69 | 29.38 | 37.10 |
| t+3 | Seasonal mean | 22.29 | 28.58 | 27.09 | 36.09 |

On this notebook run, LightGBM improves on persistence at t+2 and t+3, while persistence has slightly lower t+1 MAE (15.59 vs. 15.67). This is a small difference and should not be overinterpreted without uncertainty estimates and a leakage-audited rerun.

### LSTM walk-forward Global MAE / RMSE

| Horizon | Global MAE | Global RMSE | Spike MAE | Spike RMSE |
|---|---:|---:|---:|---:|
| t+1 | 20.33 | 30.61 | 41.45 | 55.37 |
| t+2 | 23.28 | 34.00 | 45.46 | 58.02 |
| t+3 | 24.28 | 35.06 | 46.14 | 58.22 |

LightGBM outperformed the notebook's LSTM in pooled walk-forward MAE at all three horizons.

### Final S5 ablation: Global MAE

| Feature set | t+1 | t+2 | t+3 |
|---|---:|---:|---:|
| Full model | 15.67 | 18.53 | 20.45 |
| No lag/current PM features | 16.63 | 20.05 | 21.67 |
| No neighbor feature | 15.74 | 18.65 | 20.43 |
| No weather features | 18.58 | 20.30 | 20.63 |
| No PM₁₀ feature | 16.51 | 18.84 | 20.18 |

The largest reported t+1 degradation is associated with removing weather features. Removing the neighbor feature has little effect in this run. Ablations are associations under this model/data setup, not causal estimates.

### Spike classification and interval coverage

At a reported training threshold of **133.82 µg/m³**, the notebook's t+1 spike classifier had precision **53.85%** and recall **36.84%** (TP=14, FP=12, TN=422, FN=24; 38 observed spikes in 472 scored rows).

For CQR, the notebook printed **67.65% uncalibrated coverage** and **79.78% calibrated coverage** for a nominal 80% interval. However, the notebook split the final test rows themselves into the first 200 calibration rows and the remainder for evaluation. That does not preserve the final test as untouched, and row ordering may make calibration observations non-exchangeable. Treat those coverages as exploratory notebook outputs, not as a valid estimate of out-of-sample conformal coverage. The refactored workflow uses S4 calibration and S5 evaluation instead. Serial dependence in environmental time series also limits textbook exchangeability guarantees.

## Ground-monitor comparison: interpretation warning

The notebook's OpenAQ v2 endpoint returned HTTP 410 for both Delhi and Lahore. Its code then substituted **simulated** values and printed OpenAQ-to-CAMS ratios of 1.19 (Delhi) and 1.09 (Lahore). Those ratios are artifacts of the fallback, not measurements, and must **not** be presented as CAMS ground-truth bias ratios. The refactored analysis accepts an explicitly supplied real daily OpenAQ CSV and produces no simulated fallback. The output is descriptive; station location, coverage, units, averaging window, and timezone alignment must be validated before interpretation.

## Outputs

`pull_data.py` creates:

```text
data/
├── raw/
│   ├── delhi_hourly_raw.csv
│   ├── faisalabad_hourly_raw.csv
│   ├── lahore_hourly_raw.csv
│   └── multan_hourly_raw.csv
└── processed/
    └── all_cities_daily.csv
```

`modeling_analysis.py` writes feature/target data, fold and summary metrics, final holdout scores, ablations, CQR coverage, optional SHAP artifacts, and an optional OpenAQ comparison under `reports/`. Generated files are excluded from Git by `.gitignore`.

## Installation and execution

Python 3.10+ is recommended. TensorFlow compatibility varies by Python version and operating system; install in a supported environment.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Fetch the data and run the complete analysis:

```bash
python pull_data.py
python modeling_analysis.py
```

Customize the date interval and output locations:

```bash
python pull_data.py --start-date 2022-08-01 --end-date 2026-11-27 --output-dir data
python modeling_analysis.py --data data/processed/all_cities_daily.csv --output-dir reports
```

To compare against actual OpenAQ daily data, prepare a CSV with `city`, `date`, and `openaq_pm25_mean` columns, then run:

```bash
python modeling_analysis.py --openaq-csv data/reference/openaq_daily.csv
```

If TensorFlow or SHAP is unavailable, skip those optional analyses:

```bash
python modeling_analysis.py --skip-lstm --skip-shap
```

## Reproducibility, limitations, and responsible use

- Open-Meteo archives can be revised; a rerun need not reproduce the notebook's exact values. Archive the raw downloads and record execution dates for a frozen study.
- Tuning and calibration must use chronological partitions. The notebook's original tuning selected parameters by training-set error, which is optimistic; the supplied refactor uses a temporal inner split.
- The notebook's historical figures above should not be conflated with scores from the refactored scripts. Re-run the workflow and cite the resulting artifacts for updated claims.
- CAMS grid-cell output is not equivalent to a citywide regulatory monitor. Independent sensor validation is necessary before deployment or health-related interpretation.
- The OpenAQ ratios shown by the notebook came from synthetic fallback data and are invalid for empirical claims.
- This project is for research and retrospective forecasting only. It is not medical advice or an operational warning service.

## Data-source documentation

- [Open-Meteo Air Quality API](https://open-meteo.com/en/docs/air-quality-api)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
```
