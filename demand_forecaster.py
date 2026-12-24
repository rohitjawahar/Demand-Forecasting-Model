"""Demand forecasting pipeline for daily phone repair shop volume using Prophet."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import matplotlib

if not os.environ.get("MPLBACKEND") and "--show" not in sys.argv:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet

DEFAULT_DATA_PATH: Path = Path(__file__).resolve().parent / "phone_repair_shop_data.csv"
DEFAULT_OUTPUT_DIR: Path = Path(__file__).resolve().parent / "outputs"
DEFAULT_HORIZON: int = 180
DEFAULT_HOLDOUT_DAYS: int = 90
DEFAULT_INTERVAL_WIDTH: float = 0.95

REQUIRED_COLUMNS: tuple[str, str] = ("ds", "y")
FORECAST_CLIP_COLUMNS: tuple[str, str, str] = ("yhat", "yhat_lower", "yhat_upper")

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)


def validate_and_clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a demand time-series DataFrame with 'ds' and 'y' columns."""
    if not isinstance(df, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")

    if df.empty and len(df.columns) == 0:
        raise ValueError("Input DataFrame is empty.")

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing_cols)}. "
            "Expected columns 'ds' and 'y'."
        )

    if df.empty:
        raise ValueError("Input DataFrame is empty (0 rows).")

    cleaned = df[["ds", "y"]].copy()

    missing_mask = cleaned["ds"].isna() | cleaned["y"].isna()
    n_dropped = int(missing_mask.sum())
    if n_dropped > 0:
        print(
            f"Warning: Dropped {n_dropped} row(s) with missing 'ds' or 'y' values.",
            file=sys.stderr,
        )
        cleaned = cleaned.loc[~missing_mask].copy()

    if len(cleaned) < 2:
        raise ValueError(
            f"At least 2 valid rows are required after dropping NaNs, got {len(cleaned)}."
        )

    try:
        parsed_ds = pd.to_datetime(cleaned["ds"], errors="raise")
    except Exception as exc:
        raise ValueError(f"Malformed date value(s) in 'ds' column: {exc}") from exc

    if parsed_ds.isna().any():
        raise ValueError("Parsed 'ds' column contains invalid (NaT) dates.")
    cleaned["ds"] = parsed_ds

    if pd.api.types.is_bool_dtype(cleaned["y"]):
        raise ValueError("Column 'y' must be numeric, not boolean.")

    try:
        parsed_y = pd.to_numeric(cleaned["y"], errors="raise")
    except Exception as exc:
        raise ValueError(f"Non-numeric value(s) in 'y' column: {exc}") from exc

    y_values = parsed_y.to_numpy(dtype=float)
    if not np.isfinite(y_values).all():
        raise ValueError("Column 'y' contains non-finite (inf or NaN) values.")

    if (y_values < 0).any():
        raise ValueError("Column 'y' contains negative values, which are not allowed.")

    cleaned["y"] = parsed_y

    n_duplicates = int(cleaned["ds"].duplicated().sum())
    if n_duplicates > 0:
        print(
            f"Notice: Aggregated {n_duplicates} duplicate date row(s) by summing 'y'.",
            file=sys.stderr,
        )
        cleaned = cleaned.groupby("ds", as_index=False, sort=True)["y"].sum()

    if len(cleaned) < 2:
        raise ValueError(
            f"At least 2 distinct dates are required after deduplication, got {len(cleaned)}."
        )

    cleaned = cleaned.sort_values("ds", ascending=True).reset_index(drop=True)
    return cleaned[["ds", "y"]].copy()


def load_data(csv_path: Path | str) -> pd.DataFrame:
    """Load a CSV file from disk and validate/clean it for forecasting."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV file not found: {path}")

    try:
        raw_df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Input CSV file is empty: {path}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file '{path}': {exc}") from exc

    return validate_and_clean_data(raw_df)


def split_train_test(
    df: pd.DataFrame, holdout_days: int = DEFAULT_HOLDOUT_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-series DataFrame chronologically into train and holdout test sets."""
    if isinstance(holdout_days, bool) or not isinstance(holdout_days, (int, np.integer)):
        raise ValueError("holdout_days must be a positive integer.")
    if holdout_days <= 0:
        raise ValueError(f"holdout_days must be > 0, got {holdout_days}.")
    if len(df) <= holdout_days:
        raise ValueError(
            f"Dataset has {len(df)} rows, which must be greater than holdout_days ({holdout_days})."
        )

    sorted_df = df.sort_values("ds", ascending=True).reset_index(drop=True)
    train_df = sorted_df.iloc[:-holdout_days].copy().reset_index(drop=True)
    test_df = sorted_df.iloc[-holdout_days:].copy().reset_index(drop=True)

    if not (train_df["ds"].max() < test_df["ds"].min()):
        raise ValueError(
            "Chronological split violated: train max date "
            f"({train_df['ds'].max()}) is not strictly before test min date "
            f"({test_df['ds'].min()})."
        )
    assert train_df["ds"].max() < test_df["ds"].min()

    return train_df, test_df


def compute_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute MAE, RMSE, zero-safe sMAPE (%), and zero-safe WAPE (%)."""
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)

    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got "
            f"{y_true_arr.shape} and {y_pred_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    if not (np.isfinite(y_true_arr).all() and np.isfinite(y_pred_arr).all()):
        raise ValueError("y_true and y_pred must contain only finite values.")

    errors = y_true_arr - y_pred_arr
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors**2)))

    denom = np.abs(y_true_arr) + np.abs(y_pred_arr)
    safe_denom = np.where(denom == 0.0, 1.0, denom)
    smape_terms = np.where(denom == 0.0, 0.0, 2.0 * abs_errors / safe_denom)
    smape = float(np.mean(smape_terms) * 100.0)

    total_actual = float(np.sum(np.abs(y_true_arr)))
    wape = 0.0 if total_actual == 0.0 else float((np.sum(abs_errors) / total_actual) * 100.0)

    return {
        "mae": mae,
        "rmse": rmse,
        "smape": smape,
        "wape": wape,
    }


def clip_forecast(forecast: pd.DataFrame) -> pd.DataFrame:
    """Clip yhat, yhat_lower, and yhat_upper at 0.0, returning a copy."""
    clipped = forecast.copy()
    for col in FORECAST_CLIP_COLUMNS:
        if col in clipped.columns:
            clipped[col] = clipped[col].clip(lower=0.0)
    return clipped


def _build_prophet_model(interval_width: float = DEFAULT_INTERVAL_WIDTH) -> Prophet:
    """Create a Prophet model configured for daily demand forecasting."""
    return Prophet(
        interval_width=interval_width,
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
    )


def _assert_valid_forecast(forecast: pd.DataFrame) -> None:
    """Verify forecast point and interval columns have no NaN, inf, or negative values."""
    for col in FORECAST_CLIP_COLUMNS:
        if col not in forecast.columns:
            raise ValueError(f"Forecast DataFrame is missing expected column '{col}'.")
        values = forecast[col].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Forecast column '{col}' contains NaN or infinite values.")
        if (values < 0.0).any():
            raise ValueError(f"Forecast column '{col}' contains negative values.")


def evaluate_holdout(
    df: pd.DataFrame,
    holdout_days: int = DEFAULT_HOLDOUT_DAYS,
    interval_width: float = DEFAULT_INTERVAL_WIDTH,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Evaluate Prophet on a chronological holdout split and return metrics and predictions."""
    cleaned = validate_and_clean_data(df)
    train_df, test_df = split_train_test(cleaned, holdout_days=holdout_days)

    if len(train_df) < 2:
        raise ValueError(
            f"Training split has {len(train_df)} row(s); at least 2 rows are required."
        )

    model = _build_prophet_model(interval_width=interval_width)
    model.fit(train_df)

    raw_pred = model.predict(test_df[["ds"]])
    clipped_pred = clip_forecast(raw_pred)
    _assert_valid_forecast(clipped_pred)

    eval_df = test_df[["ds", "y"]].merge(
        clipped_pred[["ds", "yhat", "yhat_lower", "yhat_upper"]],
        on="ds",
        how="inner",
        validate="one_to_one",
    )
    if len(eval_df) != len(test_df):
        raise RuntimeError("Holdout predictions did not align 1:1 with test dates.")

    metrics = compute_metrics(eval_df["y"], eval_df["yhat"])
    return metrics, eval_df


def _save_forecast_plot(
    model: Prophet,
    forecast: pd.DataFrame,
    horizon: int,
    output_path: Path,
    show_plots: bool,
) -> None:
    """Generate and save the main forecast plot with clear titles, labels, and legend."""
    fig = model.plot(forecast, figsize=(12, 6))
    ax = fig.axes[0]

    horizon_label = "6-Month (180-Day)" if horizon == 180 else f"{horizon}-Day"
    ax.set_title(
        f"Phone Repair Demand Forecast — {horizon_label} Horizon (95% Confidence Interval)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Daily Repairs", fontsize=11)
    ax.set_ylim(bottom=-0.5)
    ax.grid(True, linestyle="--", alpha=0.4)

    handles, _ = ax.get_legend_handles_labels()
    if len(handles) >= 3:
        ax.legend(
            handles[:3],
            ["Observed Daily Repairs", "Forecast (yhat)", "95% Uncertainty Interval"],
            loc="upper left",
            frameon=True,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if not show_plots:
        plt.close(fig)


def _save_components_plot(
    model: Prophet,
    forecast: pd.DataFrame,
    output_path: Path,
    show_plots: bool,
) -> None:
    """Generate and save the Prophet trend and seasonality components plot."""
    fig = model.plot_components(forecast, figsize=(10, 9))
    fig.suptitle(
        "Forecast Components (Trend, Weekly & Yearly Seasonality)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    fig.subplots_adjust(hspace=0.38)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if not show_plots:
        plt.close(fig)


def run_forecaster(
    data: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
    holdout_days: int = DEFAULT_HOLDOUT_DAYS,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    show_plots: bool = False,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run holdout evaluation, fit full Prophet model, and save forecast CSV, metrics, and plots."""
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon}.")

    if not show_plots and matplotlib.get_backend().lower() != "agg":
        plt.switch_backend("Agg")

    cleaned = validate_and_clean_data(data)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, test_df = split_train_test(cleaned, holdout_days=holdout_days)

    print(
        f"Evaluating chronological holdout ({holdout_days} days: "
        f"{test_df['ds'].min().strftime('%Y-%m-%d')} to "
        f"{test_df['ds'].max().strftime('%Y-%m-%d')})..."
    )
    metrics, _ = evaluate_holdout(
        cleaned,
        holdout_days=holdout_days,
        interval_width=DEFAULT_INTERVAL_WIDTH,
    )

    print("Holdout Metrics:")
    print(f"  MAE   : {metrics['mae']:.4f}")
    print(f"  RMSE  : {metrics['rmse']:.4f}")
    print(f"  sMAPE : {metrics['smape']:.2f}%")
    print(f"  WAPE  : {metrics['wape']:.2f}%")

    metrics_payload = {
        **metrics,
        "holdout_days": int(holdout_days),
        "horizon": int(horizon),
        "interval_width": DEFAULT_INTERVAL_WIDTH,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_start": train_df["ds"].min().strftime("%Y-%m-%d"),
        "train_end": train_df["ds"].max().strftime("%Y-%m-%d"),
        "test_start": test_df["ds"].min().strftime("%Y-%m-%d"),
        "test_end": test_df["ds"].max().strftime("%Y-%m-%d"),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    print(f"Fitting final Prophet model on all {len(cleaned)} historical days...")
    model = _build_prophet_model(interval_width=DEFAULT_INTERVAL_WIDTH)
    model.fit(cleaned)

    print(f"Generating {horizon}-day forecast...")
    future_dataframe = model.make_future_dataframe(periods=int(horizon), freq="D")
    forecast = clip_forecast(model.predict(future_dataframe))
    _assert_valid_forecast(forecast)

    export_cols = [
        col
        for col in ("ds", "yhat", "yhat_lower", "yhat_upper", "trend", "weekly", "yearly")
        if col in forecast.columns
    ]
    forecast_export = forecast[export_cols].copy()
    forecast_export["ds"] = forecast_export["ds"].dt.strftime("%Y-%m-%d")
    forecast_csv_path = out_dir / "forecast.csv"
    forecast_export.to_csv(forecast_csv_path, index=False)

    forecast_plot_path = out_dir / "forecast.png"
    components_plot_path = out_dir / "components.png"
    _save_forecast_plot(model, forecast, int(horizon), forecast_plot_path, show_plots)
    _save_components_plot(model, forecast, components_plot_path, show_plots)

    print(f"Saved forecast CSV to {forecast_csv_path}")
    print(f"Saved metrics JSON to {metrics_path}")
    print(f"Saved forecast plot to {forecast_plot_path}")
    print(f"Saved components plot to {components_plot_path}")

    if show_plots:
        print("Displaying interactive plots. Close the plot windows to exit.")
        plt.show()

    return forecast, metrics


def _positive_int(value: str) -> int:
    """Argparse type validator for strictly positive integers."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected an integer, got '{value}'.") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError(f"Value must be > 0, got {parsed}.")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for demand_forecaster."""
    parser = argparse.ArgumentParser(
        description="Forecast daily phone repair shop demand using Prophet."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Path to input CSV with 'ds' and 'y' columns (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--horizon",
        type=_positive_int,
        default=DEFAULT_HORIZON,
        help=f"Number of future days to forecast (default: {DEFAULT_HORIZON}).",
    )
    parser.add_argument(
        "--holdout-days",
        type=_positive_int,
        default=DEFAULT_HOLDOUT_DAYS,
        help=f"Number of trailing days reserved for holdout evaluation (default: {DEFAULT_HOLDOUT_DAYS}).",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for forecast outputs and plots (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic demo data via generate_sample_csv instead of reading a CSV file.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display plots interactively after saving them to disk.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for the demand forecasting pipeline."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.demo:
            from generate_sample_csv import generate_synthetic_data

            print("Running in --demo mode with synthetic phone repair shop data...")
            data = generate_synthetic_data()
        else:
            print(f"Loading historical data from {args.input}...")
            data = load_data(args.input)

        run_forecaster(
            data=data,
            horizon=args.horizon,
            holdout_days=args.holdout_days,
            output_dir=args.output_dir,
            show_plots=args.show,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())