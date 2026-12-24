"""Lightweight test suite for the phone repair shop demand forecasting pipeline."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from demand_forecaster import (
    clip_forecast,
    compute_metrics,
    load_data,
    run_forecaster,
    split_train_test,
    validate_and_clean_data,
)
from generate_sample_csv import create_and_save_fake_data, generate_synthetic_data

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# 1. Synthetic data generator tests
# ---------------------------------------------------------------------------


class TestSyntheticDataGenerator:
    def test_deterministic_and_schema(self) -> None:
        df1 = generate_synthetic_data(seed=42)
        df2 = generate_synthetic_data(seed=42)

        pd.testing.assert_frame_equal(df1, df2)
        assert list(df1.columns) == ["ds", "y"]
        assert len(df1) == 730
        assert pd.api.types.is_integer_dtype(df1["y"])
        assert (df1["y"] >= 0).all()
        assert df1.isna().sum().sum() == 0
        assert np.isfinite(df1["y"].to_numpy(dtype=float)).all()

    def test_different_seeds_differ(self) -> None:
        df1 = generate_synthetic_data(seed=42, periods=60)
        df2 = generate_synthetic_data(seed=99, periods=60)
        assert not df1["y"].equals(df2["y"])

    def test_seasonality_phase_matches_domain_story(self) -> None:
        df = generate_synthetic_data(seed=42, periods=730)
        dates = pd.to_datetime(df["ds"])

        jan_feb_mean = df.loc[dates.dt.month.isin([1, 2]), "y"].mean()
        jul_aug_mean = df.loc[dates.dt.month.isin([7, 8]), "y"].mean()
        assert jan_feb_mean > jul_aug_mean, (
            f"Expected post-holiday Jan/Feb spike ({jan_feb_mean:.2f}) "
            f"> Jul/Aug summer dip ({jul_aug_mean:.2f})"
        )

        # Mon=0, Wed=2, Thu=3, Sat=5, Sun=6
        weekend_mon_mean = df.loc[dates.dt.day_of_week.isin([5, 6, 0]), "y"].mean()
        midweek_mean = df.loc[dates.dt.day_of_week.isin([2, 3]), "y"].mean()
        assert weekend_mon_mean > midweek_mean, (
            f"Expected weekend/Monday mean ({weekend_mon_mean:.2f}) "
            f"> midweek Wed/Thu mean ({midweek_mean:.2f})"
        )

    def test_create_and_save_fake_data(self, tmp_path: Path) -> None:
        out_csv = tmp_path / "sample.csv"
        df = create_and_save_fake_data(output_path=out_csv, seed=42, periods=30)

        assert out_csv.exists()
        assert out_csv.stat().st_size > 0
        loaded = pd.read_csv(out_csv)
        assert list(loaded.columns) == ["ds", "y"]
        assert len(loaded) == 30
        assert len(df) == 30
        assert loaded["ds"].str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()


# ---------------------------------------------------------------------------
# 2. CSV validation & cleaning tests
# ---------------------------------------------------------------------------


class TestValidationAndLoading:
    def test_rejects_missing_ds_column(self) -> None:
        df = pd.DataFrame({"date": ["2022-01-01", "2022-01-02"], "y": [10, 12]})
        with pytest.raises(ValueError):
            validate_and_clean_data(df)

    def test_rejects_missing_y_column(self) -> None:
        df = pd.DataFrame({"ds": ["2022-01-01", "2022-01-02"], "demand": [10, 12]})
        with pytest.raises(ValueError):
            validate_and_clean_data(df)

    def test_rejects_empty_dataframe(self) -> None:
        with pytest.raises(ValueError):
            validate_and_clean_data(pd.DataFrame(columns=["ds", "y"]))
        with pytest.raises(ValueError):
            validate_and_clean_data(pd.DataFrame())

    def test_rejects_malformed_date_strings(self) -> None:
        df = pd.DataFrame(
            {"ds": ["2022-01-01", "not-a-valid-date", "2022-01-03"], "y": [10, 12, 14]}
        )
        with pytest.raises(ValueError):
            validate_and_clean_data(df)

    def test_rejects_non_numeric_y(self) -> None:
        df = pd.DataFrame(
            {"ds": ["2022-01-01", "2022-01-02", "2022-01-03"], "y": ["10", "oops", "14"]}
        )
        with pytest.raises(ValueError):
            validate_and_clean_data(df)

    def test_rejects_negative_y(self) -> None:
        df = pd.DataFrame(
            {"ds": ["2022-01-01", "2022-01-02", "2022-01-03"], "y": [10, -5, 14]}
        )
        with pytest.raises(ValueError):
            validate_and_clean_data(df)

    def test_drops_nan_rows_cleanly(self) -> None:
        df = pd.DataFrame(
            {
                "ds": ["2022-01-01", None, "2022-01-03", "2022-01-04"],
                "y": [10.0, 12.0, np.nan, 16.0],
            }
        )
        cleaned = validate_and_clean_data(df)
        assert list(cleaned.columns) == ["ds", "y"]
        assert len(cleaned) == 2
        assert cleaned.isna().sum().sum() == 0
        assert cleaned["y"].tolist() == [10.0, 16.0]

    def test_rejects_too_few_valid_rows_after_dropping_nans(self) -> None:
        df = pd.DataFrame(
            {"ds": ["2022-01-01", None, "2022-01-03"], "y": [10.0, 12.0, np.nan]}
        )
        with pytest.raises(ValueError):
            validate_and_clean_data(df)

    def test_aggregates_duplicate_dates_and_sorts_chronologically(self) -> None:
        df = pd.DataFrame(
            {
                "ds": ["2022-01-03", "2022-01-01", "2022-01-02", "2022-01-01"],
                "y": [30, 10, 20, 5],
            }
        )
        cleaned = validate_and_clean_data(df)
        assert list(cleaned.columns) == ["ds", "y"]
        assert len(cleaned) == 3
        assert cleaned["ds"].is_monotonic_increasing
        assert cleaned["ds"].tolist() == list(
            pd.to_datetime(["2022-01-01", "2022-01-02", "2022-01-03"])
        )
        assert cleaned["y"].tolist() == [15, 20, 30]

    def test_load_data_raises_file_not_found(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.csv"
        with pytest.raises(FileNotFoundError):
            load_data(missing)

    def test_cli_exits_nonzero_on_missing_input_without_fallback(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nonexistent.csv"
        out_dir = tmp_path / "out"
        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "demand_forecaster.py"),
                "--input",
                str(missing),
                "--output-dir",
                str(out_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0
        combined_err = (result.stderr + result.stdout).lower()
        assert result.stderr.strip(), "Expected error message on stderr"
        assert any(
            token in combined_err for token in ("not found", "missing", "error", "no such")
        )
        assert not (out_dir / "forecast.csv").exists()
        assert not (out_dir / "metrics.json").exists()


# ---------------------------------------------------------------------------
# 3. Chronological train/test split tests
# ---------------------------------------------------------------------------


class TestTrainTestSplit:
    def test_chronological_split_has_no_leakage(self) -> None:
        df = validate_and_clean_data(generate_synthetic_data(seed=42, periods=120))
        train, test = split_train_test(df, holdout_days=30)

        assert len(train) == 90
        assert len(test) == 30
        assert len(train) + len(test) == len(df)
        assert train["ds"].max() < test["ds"].min()
        assert set(train["ds"]).isdisjoint(set(test["ds"]))

    @pytest.mark.parametrize("bad_holdout", [0, -1, -30, 50, 100])
    def test_invalid_holdout_days_raises_value_error(self, bad_holdout: int) -> None:
        df = validate_and_clean_data(generate_synthetic_data(seed=42, periods=50))
        with pytest.raises(ValueError):
            split_train_test(df, holdout_days=bad_holdout)


# ---------------------------------------------------------------------------
# 4. Metrics & forecast clipping tests
# ---------------------------------------------------------------------------


class TestMetricsAndClipping:
    def test_compute_metrics_known_values(self) -> None:
        y_true = np.array([10.0, 20.0, 30.0])
        y_pred = np.array([12.0, 18.0, 33.0])

        metrics = compute_metrics(y_true, y_pred)
        expected_mae = (2.0 + 2.0 + 3.0) / 3.0
        expected_rmse = math.sqrt((4.0 + 4.0 + 9.0) / 3.0)
        expected_smape = (
            100.0 * np.mean([2 * 2 / 22, 2 * 2 / 38, 2 * 3 / 63])
        )
        expected_wape = 100.0 * (7.0 / 60.0)

        assert set(metrics.keys()) >= {"mae", "rmse", "smape", "wape"}
        assert metrics["mae"] == pytest.approx(expected_mae, rel=1e-6)
        assert metrics["rmse"] == pytest.approx(expected_rmse, rel=1e-6)
        assert metrics["smape"] == pytest.approx(expected_smape, rel=1e-6)
        assert metrics["wape"] == pytest.approx(expected_wape, rel=1e-6)

    def test_compute_metrics_zero_safe_with_mixed_zeros(self) -> None:
        y_true = np.array([0.0, 10.0, 0.0, 20.0])
        y_pred = np.array([0.0, 12.0, 2.0, 18.0])

        metrics = compute_metrics(y_true, y_pred)
        for name in ("mae", "rmse", "smape", "wape"):
            val = metrics[name]
            assert math.isfinite(val), f"{name} should be finite, got {val}"
            assert val >= 0.0, f"{name} should be non-negative, got {val}"

    def test_compute_metrics_zero_safe_all_zeros(self) -> None:
        zero_true = np.array([0.0, 0.0, 0.0])
        zero_pred = np.array([0.0, 0.0, 0.0])
        m_exact = compute_metrics(zero_true, zero_pred)
        for name in ("mae", "rmse", "smape", "wape"):
            assert math.isfinite(m_exact[name])
            assert m_exact[name] == pytest.approx(0.0)

        nonzero_pred = np.array([1.0, 2.0, 3.0])
        m_nonzero = compute_metrics(zero_true, nonzero_pred)
        for name in ("mae", "rmse", "smape", "wape"):
            assert math.isfinite(m_nonzero[name])
            assert m_nonzero[name] >= 0.0
        assert m_nonzero["wape"] == pytest.approx(0.0)

    def test_clip_forecast_bounds_and_immutability(self) -> None:
        raw = pd.DataFrame(
            {
                "ds": pd.date_range("2023-01-01", periods=3, freq="D"),
                "yhat": [-5.0, 0.0, 12.5],
                "yhat_lower": [-10.0, -0.1, 8.2],
                "yhat_upper": [-1.0, 3.4, 18.0],
            }
        )
        original = raw.copy()
        clipped = clip_forecast(raw)

        # Original DataFrame must remain unmodified
        pd.testing.assert_frame_equal(raw, original)

        assert clipped["yhat"].tolist() == [0.0, 0.0, 12.5]
        assert clipped["yhat_lower"].tolist() == [0.0, 0.0, 8.2]
        assert clipped["yhat_upper"].tolist() == [0.0, 3.4, 18.0]


# ---------------------------------------------------------------------------
# 5. End-to-end Prophet smoke test
# ---------------------------------------------------------------------------


class TestEndToEndSmoke:
    def test_run_forecaster_end_to_end(self, tmp_path: Path) -> None:
        data = generate_synthetic_data(seed=42, periods=400)
        forecast, metrics = run_forecaster(
            data=data,
            horizon=30,
            holdout_days=30,
            output_dir=tmp_path,
            show_plots=False,
        )

        # Output artifacts exist and are non-empty
        for filename in ("forecast.csv", "forecast.png", "components.png", "metrics.json"):
            path = tmp_path / filename
            assert path.exists(), f"Missing expected artifact: {filename}"
            assert path.stat().st_size > 0, f"Artifact is empty: {filename}"

        # Forecast bounds & finiteness
        for col in ("yhat", "yhat_lower", "yhat_upper"):
            assert col in forecast.columns
            values = forecast[col].to_numpy(dtype=float)
            assert np.isfinite(values).all(), f"Non-finite values in forecast[{col}]"
            assert (values >= 0.0).all(), f"Negative values in forecast[{col}]"

        saved_forecast = pd.read_csv(tmp_path / "forecast.csv")
        for col in ("yhat", "yhat_lower", "yhat_upper"):
            values = saved_forecast[col].to_numpy(dtype=float)
            assert np.isfinite(values).all()
            assert (values >= 0.0).all()

        # Forecast extends 30 days beyond input data
        max_input_date = pd.to_datetime(data["ds"]).max()
        max_forecast_date = pd.to_datetime(forecast["ds"]).max()
        assert max_forecast_date == max_input_date + pd.Timedelta(days=30)

        # Metrics dict and metrics.json are valid, finite, non-negative
        saved_metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
        for name in ("mae", "rmse", "smape", "wape"):
            assert name in metrics, f"Missing metric '{name}' in returned dict"
            assert math.isfinite(metrics[name]) and metrics[name] >= 0.0
            assert name in saved_metrics, f"Missing metric '{name}' in metrics.json"
            assert math.isfinite(saved_metrics[name]) and saved_metrics[name] >= 0.0
