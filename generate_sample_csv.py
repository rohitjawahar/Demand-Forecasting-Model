"""Synthetic daily demand generator for the phone repair shop dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_OUTPUT_PATH: Path = Path(__file__).resolve().parent / "phone_repair_shop_data.csv"

# Base demand and linear growth parameters (repairs/day)
BASE_REPAIRS: float = 10.0
DAILY_TREND_SLOPE: float = 0.02
NOISE_STD: float = 2.0

# Calendar day-of-week seasonality offsets (Mon=0 .. Sun=6, zero-mean):
# Weekend and Monday peak with a clear midweek (Wed/Thu) trough.
WEEKLY_EFFECT_BY_DOW: dict[int, float] = {
    0: 2.5,   # Monday
    1: -1.0,  # Tuesday
    2: -3.0,  # Wednesday
    3: -2.5,  # Thursday
    4: -0.5,  # Friday
    5: 3.0,   # Saturday
    6: 1.5,   # Sunday
}

# Yearly seasonality parameters: post-holiday peak around Jan 30 (day 30),
# summer trough around late July / early August (day ~212).
YEARLY_AMPLITUDE: float = 10.0
YEARLY_PEAK_DAY: float = 30.0
DAYS_PER_YEAR: float = 365.25


def generate_synthetic_data(
    seed: int = 42,
    periods: int = 730,
    start_date: str = "2022-01-01",
) -> pd.DataFrame:
    """Generate a reproducible synthetic daily phone repair demand dataset.

    Args:
        seed: Random seed for reproducible Gaussian noise.
        periods: Number of consecutive daily observations to generate.
        start_date: Inclusive start date in ISO format (YYYY-MM-DD).

    Returns:
        DataFrame with columns ``['ds', 'y']``, where ``ds`` is a daily
        timestamp and ``y`` is non-negative integer daily repair demand.
    """
    if periods <= 0:
        raise ValueError(f"periods must be a positive integer, got {periods}.")

    dates = pd.date_range(start=start_date, periods=periods, freq="D")
    time = np.arange(periods, dtype=float)

    trend = DAILY_TREND_SLOPE * time

    # Map actual calendar day-of-week (Mon=0 .. Sun=6) to seasonal offsets
    weekly_seasonality = np.array(
        [WEEKLY_EFFECT_BY_DOW[int(dow)] for dow in dates.day_of_week],
        dtype=float,
    )

    # Cosine anchored at day 30 (Jan 30) peaks in Jan/Feb and troughs in Jul/Aug
    day_of_year = dates.day_of_year.to_numpy(dtype=float)
    yearly_seasonality = YEARLY_AMPLITUDE * np.cos(
        2.0 * np.pi * (day_of_year - YEARLY_PEAK_DAY) / DAYS_PER_YEAR
    )

    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, NOISE_STD, size=periods)

    repairs = BASE_REPAIRS + trend + weekly_seasonality + yearly_seasonality + noise
    repairs_int = np.maximum(np.round(repairs), 0).astype(int)

    return pd.DataFrame({"ds": dates, "y": repairs_int})


def create_and_save_fake_data(
    output_path: Path | str | None = None,
    seed: int = 42,
    periods: int = 730,
    start_date: str = "2022-01-01",
) -> pd.DataFrame:
    """Generate synthetic repair demand data and write it to a CSV file.

    Args:
        output_path: Destination CSV path. Defaults to ``DEFAULT_OUTPUT_PATH``.
        seed: Random seed for reproducible noise.
        periods: Number of daily observations to generate.
        start_date: Inclusive start date in ISO format (YYYY-MM-DD).

    Returns:
        The generated DataFrame with columns ``['ds', 'y']``.
    """
    target_path = DEFAULT_OUTPUT_PATH if output_path is None else Path(output_path)
    df = generate_synthetic_data(seed=seed, periods=periods, start_date=start_date)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target_path, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    print(f"Saved {len(df)} rows of synthetic demand data to '{target_path}'.")
    return df


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic daily phone repair shop demand data."
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_PATH.name}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible noise (default: 42).",
    )
    parser.add_argument(
        "--periods",
        type=int,
        default=730,
        help="Number of daily rows to generate (default: 730).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2022-01-01",
        help="Start date in YYYY-MM-DD format (default: 2022-01-01).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    create_and_save_fake_data(
        output_path=args.output,
        seed=args.seed,
        periods=args.periods,
        start_date=args.start_date,
    )


if __name__ == "__main__":
    main()