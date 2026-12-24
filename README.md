# Demand Forecasting Model for a Phone Repair Shop

A Python time-series forecasting pipeline built with [Prophet](https://facebook.github.io/prophet/) to predict daily phone repair demand. It helps small repair shops plan staffing and spare-parts inventory by quantifying long-term growth, weekly traffic swings, and seasonal rushes.

## Overview

- **Reproducible Synthetic Data (`generate_sample_csv.py`)**: Generates 2 years (730 days, `2022-01-01` to `2023-12-31`) of realistic daily repair volume using calendar-aligned seasonality and a fixed RNG seed (`seed=42`).
- **Validated Forecasting Pipeline (`demand_forecaster.py`)**: Validates and cleans input CSVs, evaluates a leak-free chronological holdout split, fits a Prophet model with a **95% uncertainty interval** (`interval_width=0.95`), clips all forecast point and interval bounds at `0.0` (non-negative demand), and exports headless plots, forecast CSV, and holdout metrics JSON.
- **Automated Verification (`tests/`)**: `pytest` suite covering data generation, CSV validation, chronological split integrity, zero-safe error metrics, forecast clipping, and an end-to-end Prophet smoke test.

## Forecast Results

### 6-Month (180-Day) Demand Forecast

![Phone Repair Demand Forecast — 6-Month (180-Day) Horizon (95% Confidence Interval)](outputs/forecast.png)

*Historical daily repair counts (black dots) alongside the Prophet point forecast (`yhat`, blue line) and **95% uncertainty interval** (`yhat_lower` to `yhat_upper`, light-blue shaded band) over a 180-day forecast horizon (`2024-01-01` to `2024-06-28`). Forecast predictions and confidence bounds are clipped at `0.0` so predicted demand never goes negative.*

### Forecast Component Analysis

![Forecast Components (Trend, Weekly & Yearly Seasonality)](outputs/components.png)

*Prophet decomposition of the demand series into its additive components:*

- **Trend**: Captures steady long-term business growth from ~10 repairs/day in early 2022 to ~27.5 repairs/day by mid-2024.
- **Weekly Seasonality**: Shows a clear **weekend and Monday peak** (highest on Saturday, Monday, and Sunday) and a **midweek trough** on Wednesday and Thursday.
- **Yearly Seasonality**: Captures the **post-holiday January/February spike** (peaking around late January / early February) and a **summer dip** in late July / early August.

## Verified Holdout Evaluation

Before fitting the final model on all 730 historical days, `demand_forecaster.py` evaluates out-of-sample accuracy on a strict chronological holdout split (`train_end < test_start`, zero date overlap) with `interval_width=0.95`.

Results recorded in [`outputs/metrics.json`](outputs/metrics.json) on the default dataset (`phone_repair_shop_data.csv`):

| Metric / Split | Value |
| --- | --- |
| Training period | `2022-01-01` to `2023-10-02` (`640` days) |
| Holdout test period | `2023-10-03` to `2023-12-31` (`90` days) |
| Forecast horizon | `180` days (`2024-01-01` to `2024-06-28`) |
| Uncertainty interval | `95%` (`interval_width=0.95`) |
| **MAE** | `1.7339` repairs/day |
| **RMSE** | `2.1434` repairs/day |
| **sMAPE** | `7.10%` |
| **WAPE** | `6.70%` |

## Input CSV Schema & Validation Rules

`demand_forecaster.py` expects a CSV file with two required columns:

| Column | Type / Format | Constraints |
| --- | --- | --- |
| `ds` | Date (`YYYY-MM-DD`) | Valid parseable date strings |
| `y` | Numeric (integer or float) | Finite, non-negative (`y >= 0`) daily repair count |

Example:

```csv
ds,y
2022-01-01,22
2022-01-02,18
2022-01-03,23
```

Validation and cleaning rules enforced by `load_data()` / `validate_and_clean_data()`:

- **Fails loudly**: Missing files, empty CSVs, missing `ds`/`y` columns, malformed dates, non-numeric/boolean values, non-finite values (`inf`), or negative `y` values exit with a clear error message to `stderr` and a non-zero exit code (no silent fallback to fake data).
- **Missing values**: Rows where `ds` or `y` is `NaN` are dropped with a warning to `stderr`; at least 2 valid rows must remain.
- **Duplicate dates**: Rows sharing the same `ds` timestamp are aggregated by summing `y` with a notice to `stderr`; at least 2 distinct dates must remain.
- **Chronological ordering**: Cleaned data is sorted ascending by `ds`.

## Setup & Usage

### Requirements

- **Python `>= 3.12`** (verified with Python `3.12.16`)
- Dependencies pinned in [`requirements.txt`](requirements.txt) (`pandas==3.1.2`, `prophet==1.6.0`, `matplotlib==3.11.2`, `numpy==2.5.5`, `pytest==9.2.0`).

### 1. Clone and Install

```bash
git clone https://github.com/rohitjawahar/Demand-Forecasting-Model.git
cd Demand-Forecasting-Model

python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Generate Sample Data (Optional — CSV Included)

Regenerates `phone_repair_shop_data.csv` deterministically (`seed=42`, `730` days starting `2022-01-01`):

```bash
python generate_sample_csv.py
```

Optional CLI flags for `generate_sample_csv.py`:

- `-o`, `--output PATH`: Output CSV path (default: `phone_repair_shop_data.csv`)
- `--seed INT`: Random seed for Gaussian noise (default: `42`)
- `--periods INT`: Number of daily rows to generate (default: `730`)
- `--start-date YYYY-MM-DD`: Start date (default: `2022-01-01`)

### 3. Run the Forecaster

Runs chronological holdout evaluation, fits Prophet on the full dataset, and writes all artifacts to `outputs/` headlessly (using the `Agg` backend by default):

```bash
python demand_forecaster.py
```

Optional CLI flags for `demand_forecaster.py`:

| Flag | Default | Description |
| --- | --- | --- |
| `-i`, `--input PATH` | `phone_repair_shop_data.csv` | Path to input CSV with `ds` and `y` columns |
| `--horizon INT` | `180` | Number of future days to forecast (must be `> 0`) |
| `--holdout-days INT` | `90` | Trailing days reserved for chronological holdout evaluation (`> 0`) |
| `-o`, `--output-dir PATH` | `outputs/` | Directory where forecast outputs and plots are written |
| `--demo` | `False` | Run on freshly generated synthetic data instead of reading a CSV |
| `--show` | `False` | Display Matplotlib plot windows interactively after saving PNGs |

Examples:

```bash
# Forecast 90 days ahead using a custom CSV and 60-day holdout
python demand_forecaster.py --input path/to/my_data.csv --horizon 90 --holdout-days 60 --output-dir custom_outputs

# Run directly on in-memory synthetic demo data without an input CSV
python demand_forecaster.py --demo
```

### 4. Run Tests

```bash
pytest -v
```

## Output Artifacts

Running `demand_forecaster.py` writes four artifacts to `outputs/` (or the configured `--output-dir`):

- [`outputs/forecast.png`](outputs/forecast.png) — Historical demand, future forecast (`yhat`), and 95% uncertainty interval.
- [`outputs/components.png`](outputs/components.png) — Trend, weekly seasonality, and yearly seasonality decomposition.
- [`outputs/forecast.csv`](outputs/forecast.csv) — Daily historical + forecast table (`ds`, `yhat`, `yhat_lower`, `yhat_upper`, `trend`, `weekly`, `yearly`; 910 rows for the default 730-day history + 180-day horizon, all forecast bounds `>= 0.0`).
- [`outputs/metrics.json`](outputs/metrics.json) — Chronological holdout evaluation metrics (`mae`, `rmse`, `smape`, `wape`) and split metadata.

## Project Structure

```text
Demand-Forecasting-Model/
├── generate_sample_csv.py      # Reproducible synthetic demand data generator
├── demand_forecaster.py        # Validation, holdout evaluation, Prophet model & CLI
├── phone_repair_shop_data.csv  # Default 2-year daily demand dataset (730 rows)
├── outputs/
│   ├── forecast.png            # 180-day forecast plot (95% uncertainty interval)
│   ├── components.png          # Trend, weekly & yearly seasonality plot
│   ├── forecast.csv            # Forecast values and components
│   └── metrics.json            # Verified chronological holdout metrics
├── tests/
│   ├── conftest.py             # Pytest path configuration
│   └── test_pipeline.py        # Automated pytest suite
├── requirements.txt            # Pinned runtime and test dependencies
├── .gitignore                  # Ignored caches, virtual environments & build files
├── LICENSE                     # MIT License
└── README.md
```

## License

This project is licensed under the MIT License — see [`LICENSE`](LICENSE) for details.
