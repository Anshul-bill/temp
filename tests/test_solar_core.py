"""
Tests for physics_engine/solar_core.py

Tests sun position calculations, clear-sky DNI, and optimal tilt/azimuth.
"""

import math
from datetime import datetime, timezone

import pytest

from physics_engine.solar_core import (
    sun_position,
    clear_sky_dni,
    optimal_tilt,
    optimal_azimuth,
    compute_incidence_angle,
)


class TestSunPosition:
    """Tests for sun_position function."""

    def test_noon_equator_equinox_high_altitude(self):
        """At equator on equinox at solar noon, sun should be near 90° altitude."""
        # March equinox 2024, ~12:00 local (0° longitude = UTC)
        dt = datetime(2024, 3, 20, 12, 0, tzinfo=timezone.utc)
        alt, az = sun_position(0.0, 0.0, dt)
        # Sun should be very high (near 90°, but not exact due to equation of time)
        assert alt > 80.0, f"Expected altitude > 80° at equator noon equinox, got {alt}"

    def test_night_negative_altitude(self):
        """Sun should have negative altitude at night."""
        # Midnight UTC at Greenwich
        dt = datetime(2024, 6, 15, 0, 0, tzinfo=timezone.utc)
        alt, _ = sun_position(51.5, 0.0, dt)
        assert alt < 0, f"Expected negative altitude at midnight, got {alt}"

    def test_azimuth_range(self):
        """Azimuth should be in [0, 360)."""
        dt = datetime(2024, 6, 15, 12, 0, tzinfo=timezone.utc)
        _, az = sun_position(28.61, 77.21, dt)
        assert 0 <= az < 360, f"Azimuth {az} out of range [0, 360)"

    def test_delhi_summer_noon_high(self):
        """Delhi summer noon should have high sun altitude."""
        # June 15, 12:30 IST = 07:00 UTC
        dt = datetime(2024, 6, 15, 7, 0, tzinfo=timezone.utc)
        alt, _ = sun_position(28.61, 77.21, dt)
        assert alt > 70.0, f"Expected Delhi summer noon altitude > 70°, got {alt}"

    def test_london_winter_low_altitude(self):
        """London winter noon should have low sun altitude."""
        # December 21, 12:00 UTC
        dt = datetime(2024, 12, 21, 12, 0, tzinfo=timezone.utc)
        alt, _ = sun_position(51.51, -0.13, dt)
        assert alt < 20.0, f"Expected London winter noon altitude < 20°, got {alt}"
        assert alt > 0.0, "Sun should be above horizon at London winter noon"

    def test_southern_hemisphere_seasons_flipped(self):
        """Sydney should have higher sun in December than June."""
        # December noon (summer in south)
        dt_dec = datetime(2024, 12, 21, 2, 0, tzinfo=timezone.utc)  # ~12:00 AEST
        alt_dec, _ = sun_position(-33.87, 151.21, dt_dec)

        # June noon (winter in south)
        dt_jun = datetime(2024, 6, 21, 2, 0, tzinfo=timezone.utc)
        alt_jun, _ = sun_position(-33.87, 151.21, dt_jun)

        assert alt_dec > alt_jun, "Sydney Dec altitude should exceed June altitude"

    def test_returns_float_tuple(self):
        """Should return (float, float)."""
        dt = datetime(2024, 6, 15, 12, 0, tzinfo=timezone.utc)
        alt, az = sun_position(28.61, 77.21, dt)
        assert isinstance(alt, float)
        assert isinstance(az, float)

    def test_naive_datetime_treated_as_utc(self):
        """Naive datetime should be treated as UTC without error."""
        dt = datetime(2024, 6, 15, 12, 0)
        alt, az = sun_position(0.0, 0.0, dt)
        assert isinstance(alt, float)

    def test_multiple_cities_consistency(self):
        """Sun position should vary correctly across different longitudes."""
        dt = datetime(2024, 6, 15, 12, 0, tzinfo=timezone.utc)
        # At UTC noon, sun is highest near 0° longitude
        alt_london, _ = sun_position(51.51, -0.13, dt)
        alt_delhi, _ = sun_position(28.61, 77.21, dt)
        # London should be closer to local noon at UTC 12:00
        # Delhi is at UTC+5.5, so local time is 17:30 — sun lower
        assert alt_london > alt_delhi


class TestClearSkyDNI:
    """Tests for clear_sky_dni function."""

    def test_zero_when_below_horizon(self):
        """DNI should be 0 when sun is below horizon."""
        assert clear_sky_dni(-5.0) == 0.0
        assert clear_sky_dni(0.0) == 0.0

    def test_positive_when_above_horizon(self):
        """DNI should be positive when sun is up."""
        dni = clear_sky_dni(45.0)
        assert dni > 0, f"Expected positive DNI at 45° altitude, got {dni}"

    def test_increases_with_altitude(self):
        """DNI should increase as sun gets higher (less atmosphere)."""
        dni_low = clear_sky_dni(10.0)
        dni_mid = clear_sky_dni(45.0)
        dni_high = clear_sky_dni(80.0)
        assert dni_low < dni_mid < dni_high

    def test_reasonable_range(self):
        """Clear-sky DNI should be in a physically reasonable range."""
        # At 90° altitude, DNI should be ~900-1100 W/m²
        dni = clear_sky_dni(89.0)
        assert 700 < dni < 1200, f"DNI at 89° = {dni}, expected 700-1200"

    def test_altitude_correction(self):
        """Higher altitude sites should have slightly higher DNI."""
        dni_sea = clear_sky_dni(45.0, site_altitude_m=0)
        dni_high = clear_sky_dni(45.0, site_altitude_m=2000)
        # Higher altitude = less atmosphere = more DNI
        assert dni_high >= dni_sea

    def test_never_exceeds_solar_constant(self):
        """DNI should never exceed the solar constant."""
        for alt in range(1, 91):
            dni = clear_sky_dni(float(alt), site_altitude_m=5000)
            assert dni <= 1400, f"DNI {dni} exceeds reasonable limit at {alt}°"


class TestOptimalTilt:
    """Tests for optimal_tilt function."""

    def test_high_sun_low_tilt(self):
        """When sun is high, panel should be nearly flat."""
        tilt = optimal_tilt(80.0)
        assert tilt == pytest.approx(10.0, abs=0.1)

    def test_low_sun_high_tilt(self):
        """When sun is low, panel should be nearly vertical."""
        tilt = optimal_tilt(10.0)
        assert tilt == pytest.approx(80.0, abs=0.1)

    def test_sun_at_zenith(self):
        """When sun is at zenith, tilt should be 0."""
        tilt = optimal_tilt(90.0)
        assert tilt == pytest.approx(0.0, abs=0.1)

    def test_sun_below_horizon(self):
        """Returns 0 when sun is below horizon."""
        assert optimal_tilt(-5.0) == 0.0


class TestOptimalAzimuth:
    """Tests for optimal_azimuth function."""

    def test_tracks_sun(self):
        """Panel azimuth should match sun azimuth."""
        assert optimal_azimuth(180.0) == pytest.approx(180.0)
        assert optimal_azimuth(90.0) == pytest.approx(90.0)

    def test_wraps_around(self):
        """Should normalize to [0, 360)."""
        assert optimal_azimuth(370.0) == pytest.approx(10.0)
        assert optimal_azimuth(-10.0) == pytest.approx(350.0)


class TestIncidenceAngle:
    """Tests for compute_incidence_angle function."""

    def test_perfect_tracking(self):
        """Incidence angle should be ~0 when panel perfectly tracks sun."""
        # Sun at 45° altitude, 180° azimuth
        # Panel tilt = 45° (from horizontal), facing south (180°)
        angle = compute_incidence_angle(45.0, 180.0, 45.0, 180.0)
        assert angle < 1.0, f"Expected near-zero incidence, got {angle}°"

    def test_sun_below_horizon(self):
        """Should return 90° when sun is below horizon."""
        angle = compute_incidence_angle(-5.0, 180.0, 45.0, 180.0)
        assert angle == 90.0
