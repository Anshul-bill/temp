"""
Tests for physics_engine/obstacle_engine.py

Tests shadow profile loading and shadow factor computation.
"""

import pytest

from physics_engine.obstacle_engine import (
    Obstacle,
    load_shadow_profile,
    compute_shadow_factor,
    compute_blocking_angle,
    compute_azimuth_span,
    _azimuth_in_range,
)


class TestLoadShadowProfile:
    """Tests for CSV loading."""

    def test_loads_correct_count(self, sample_shadow_csv):
        """Should load all obstacles from CSV."""
        obstacles = load_shadow_profile(sample_shadow_csv)
        assert len(obstacles) == 2

    def test_loads_correct_values(self, sample_shadow_csv):
        """Should parse CSV values correctly."""
        obstacles = load_shadow_profile(sample_shadow_csv)
        obs = obstacles[0]
        assert obs.obstacle_id == "bld_001"
        assert obs.obstacle_name == "Water Tank"
        assert obs.az_min_deg == 150.0
        assert obs.az_max_deg == 170.0
        assert obs.alt_blocking_deg == 25.0
        assert obs.efficiency_penalty == 0.8

    def test_obstacle_type(self, sample_shadow_csv):
        """Should preserve obstacle type."""
        obstacles = load_shadow_profile(sample_shadow_csv)
        assert obstacles[0].obstacle_type == "water_tank"
        assert obstacles[1].obstacle_type == "building"


class TestComputeShadowFactor:
    """Tests for shadow factor computation."""

    def test_no_obstacles_full_light(self):
        """With no obstacles, shadow factor should be 1.0."""
        factor = compute_shadow_factor(45.0, 180.0, [])
        assert factor == 1.0

    def test_sun_below_horizon_zero(self):
        """Shadow factor should be 0 when sun is below horizon."""
        obstacles = [Obstacle("t", "t", "t", 0, 360, 90, 1.0)]
        factor = compute_shadow_factor(-5.0, 180.0, obstacles)
        assert factor == 0.0

    def test_sun_behind_obstacle(self, sample_obstacles):
        """Shadow factor should decrease when sun is behind an obstacle."""
        # Sun at azimuth 160° (within water tank range 150-170°)
        # and altitude 20° (below blocking angle 25°)
        factor = compute_shadow_factor(20.0, 160.0, sample_obstacles)
        assert factor < 1.0
        # Water tank has penalty 0.8, so factor = 1 - 0.8 = 0.2
        assert factor == pytest.approx(0.2, abs=0.01)

    def test_sun_above_obstacle(self, sample_obstacles):
        """Shadow factor should be 1.0 when sun is above obstacle."""
        # Sun at azimuth 160° but altitude 30° (above blocking angle 25°)
        factor = compute_shadow_factor(30.0, 160.0, sample_obstacles)
        assert factor == 1.0

    def test_sun_outside_azimuth_range(self, sample_obstacles):
        """Shadow factor should be 1.0 when sun is outside obstacle azimuth."""
        # Sun at azimuth 200° (outside both obstacles)
        factor = compute_shadow_factor(10.0, 200.0, sample_obstacles)
        assert factor == 1.0

    def test_multiple_obstacles_compound(self):
        """Multiple overlapping obstacles should compound multiplicatively."""
        obstacles = [
            Obstacle("a", "A", "t", 100, 200, 30, 0.5),
            Obstacle("b", "B", "t", 150, 250, 40, 0.5),
        ]
        # Sun at az=160 (in both ranges), alt=20 (below both blocking angles)
        factor = compute_shadow_factor(20.0, 160.0, obstacles)
        # (1 - 0.5) * (1 - 0.5) = 0.25
        assert factor == pytest.approx(0.25, abs=0.01)

    def test_shadow_factor_bounded(self, sample_obstacles):
        """Shadow factor should always be in [0, 1]."""
        for az in range(0, 360, 10):
            for alt in range(-10, 91, 10):
                factor = compute_shadow_factor(float(alt), float(az), sample_obstacles)
                assert 0.0 <= factor <= 1.0


class TestAzimuthInRange:
    """Tests for azimuth range checking with wrap-around."""

    def test_normal_range(self):
        """Test standard non-wrapping range."""
        assert _azimuth_in_range(100, 80, 120) is True
        assert _azimuth_in_range(50, 80, 120) is False

    def test_wrap_around(self):
        """Test range that wraps around 0/360."""
        assert _azimuth_in_range(350, 340, 10) is True
        assert _azimuth_in_range(5, 340, 10) is True
        assert _azimuth_in_range(180, 340, 10) is False

    def test_boundary_values(self):
        """Test exact boundary values."""
        assert _azimuth_in_range(80, 80, 120) is True
        assert _azimuth_in_range(120, 80, 120) is True


class TestBlockingAngle:
    """Tests for blocking angle computation."""

    def test_basic_calculation(self):
        """arctan(10/10) = 45°."""
        angle = compute_blocking_angle(10.0, 10.0)
        assert angle == pytest.approx(45.0, abs=0.1)

    def test_tall_close_building(self):
        """Tall close building should have high blocking angle."""
        angle = compute_blocking_angle(30.0, 10.0)
        assert angle > 70.0

    def test_short_far_building(self):
        """Short distant building should have low blocking angle."""
        angle = compute_blocking_angle(5.0, 100.0)
        assert angle < 5.0

    def test_zero_distance(self):
        """Zero distance should return 90°."""
        angle = compute_blocking_angle(10.0, 0.0)
        assert angle == 90.0


class TestAzimuthSpan:
    """Tests for azimuth span computation."""

    def test_basic_span(self):
        """Building should subtend some angle from panel."""
        az_min, az_max = compute_azimuth_span(20.0, 50.0, 180.0)
        assert az_min < 180.0
        assert az_max > 180.0

    def test_wider_building_larger_span(self):
        """Wider building should have larger azimuth span."""
        az_min1, az_max1 = compute_azimuth_span(10.0, 50.0, 180.0)
        az_min2, az_max2 = compute_azimuth_span(30.0, 50.0, 180.0)
        span1 = (az_max1 - az_min1) % 360
        span2 = (az_max2 - az_min2) % 360
        assert span2 > span1

    def test_closer_building_larger_span(self):
        """Closer building should have larger azimuth span."""
        az_min1, az_max1 = compute_azimuth_span(20.0, 100.0, 180.0)
        az_min2, az_max2 = compute_azimuth_span(20.0, 30.0, 180.0)
        span1 = (az_max1 - az_min1) % 360
        span2 = (az_max2 - az_min2) % 360
        assert span2 > span1
