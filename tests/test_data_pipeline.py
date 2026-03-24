"""
Tests for data processing pipeline.

Tests that require downloaded data are skipped if data files don't exist.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from physics_engine.panel_feedback import pm25_to_aqi, aqi_attenuation

DATA_DIR = Path(__file__).parent.parent / "data"


class TestAQIBreakpoints:
    """Test PM2.5 to AQI conversion at boundary values."""

    def test_zero_pm25(self):
        assert pm25_to_aqi(0.0) == 0

    def test_good_upper_boundary(self):
        """9.0 µg/m³ → AQI 50 (top of Good)."""
        assert pm25_to_aqi(9.0) == 50

    def test_moderate_lower_boundary(self):
        """9.1 µg/m³ → AQI 51 (bottom of Moderate)."""
        assert pm25_to_aqi(9.1) == 51

    def test_moderate_upper_boundary(self):
        """35.4 µg/m³ → AQI 100."""
        assert pm25_to_aqi(35.4) == 100

    def test_usg_lower_boundary(self):
        """35.5 µg/m³ → AQI 101."""
        assert pm25_to_aqi(35.5) == 101

    def test_hazardous(self):
        """Very high PM2.5 should give high AQI."""
        aqi = pm25_to_aqi(300.0)
        assert aqi > 400

    def test_extreme_caps_at_500(self):
        """PM2.5 > 325.4 should cap at AQI 500."""
        assert pm25_to_aqi(400.0) == 500

    def test_negative_returns_zero(self):
        assert pm25_to_aqi(-5.0) == 0


class TestAQIAttenuation:
    """Test AQI to DNI attenuation factor."""

    def test_clean_air_no_attenuation(self):
        assert aqi_attenuation(0) == 1.0

    def test_moderate_slight_reduction(self):
        factor = aqi_attenuation(100)
        assert 0.85 < factor < 0.95

    def test_hazardous_heavy_reduction(self):
        factor = aqi_attenuation(500)
        assert factor == 0.5

    def test_never_below_minimum(self):
        factor = aqi_attenuation(1000)
        assert factor >= 0.5

    def test_monotonically_decreasing(self):
        prev = 1.0
        for aqi_val in range(0, 501, 50):
            factor = aqi_attenuation(aqi_val)
            assert factor <= prev
            prev = factor


class TestShadowProfileFormat:
    """Test shadow profile CSV format validity."""

    @pytest.mark.skipif(
        not list((DATA_DIR / "processed" / "shadow_profiles").glob("*_shadows.csv"))
        if (DATA_DIR / "processed" / "shadow_profiles").exists() else True,
        reason="Shadow profiles not generated yet"
    )
    def test_shadow_csv_has_required_columns(self):
        import csv
        shadow_dir = DATA_DIR / "processed" / "shadow_profiles"
        csv_files = list(shadow_dir.glob("*_shadows.csv"))
        assert len(csv_files) > 0, "No shadow CSV files found"

        for csv_path in csv_files:
            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                required = {
                    "obstacle_id", "obstacle_name", "obstacle_type",
                    "az_min_deg", "az_max_deg", "alt_blocking_deg",
                    "efficiency_penalty", "source"
                }
                assert required.issubset(set(reader.fieldnames or []))

    @pytest.mark.skipif(
        not (DATA_DIR / "processed" / "shadow_profiles").exists(),
        reason="Shadow profiles not generated yet"
    )
    def test_shadow_profile_valid_angles(self):
        import csv
        shadow_dir = DATA_DIR / "processed" / "shadow_profiles"
        for csv_path in shadow_dir.glob("*_shadows.csv"):
            with open(csv_path, "r") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    az_min = float(row["az_min_deg"])
                    az_max = float(row["az_max_deg"])
                    alt_block = float(row["alt_blocking_deg"])
                    penalty = float(row["efficiency_penalty"])

                    assert 0 <= az_min < 360, f"az_min out of range: {az_min}"
                    assert 0 <= az_max < 360, f"az_max out of range: {az_max}"
                    assert 0 < alt_block <= 90, f"alt_blocking out of range: {alt_block}"
                    assert 0 < penalty <= 1, f"penalty out of range: {penalty}"


class TestProcessedIrradiance:
    """Tests for processed irradiance files (require data download)."""

    @pytest.mark.skipif(
        not (DATA_DIR / "processed" / "irradiance").exists(),
        reason="Irradiance data not processed yet"
    )
    def test_no_negative_dni(self):
        import pandas as pd
        irr_dir = DATA_DIR / "processed" / "irradiance"
        for pq_path in irr_dir.glob("*_hourly.parquet"):
            df = pd.read_parquet(pq_path)
            assert (df["dni"] >= 0).all(), f"Negative DNI in {pq_path.name}"

    @pytest.mark.skipif(
        not (DATA_DIR / "processed" / "irradiance").exists(),
        reason="Irradiance data not processed yet"
    )
    def test_daylight_only(self):
        import pandas as pd
        irr_dir = DATA_DIR / "processed" / "irradiance"
        for pq_path in irr_dir.glob("*_hourly.parquet"):
            df = pd.read_parquet(pq_path)
            if "sun_altitude" in df.columns:
                assert (df["sun_altitude"] > 0).all(), f"Night hours in {pq_path.name}"
