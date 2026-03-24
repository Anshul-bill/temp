"""
Tests for the solar tracking environment.

Uses synthetic mode (no data files needed).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from environment.solar_env import SolarTrackingEnv
from environment.state_builder import build_state


@pytest.fixture
def env(sample_config, delhi_city):
    """Create a synthetic environment for testing."""
    config = sample_config.copy()
    config["cities"] = {"delhi": delhi_city}
    config["paths"] = {"processed_dir": str(Path(__file__).parent / "fake_data")}
    return SolarTrackingEnv(config, "delhi", city_config=delhi_city, synthetic=True)


class TestStateBuilder:
    """Tests for state vector construction."""

    def test_output_shape(self):
        state = build_state(
            sun_altitude_deg=45.0, sun_azimuth_deg=180.0,
            hour=12.0, day_of_year=172,
            cloud_fraction=0.3, aqi=100.0, shadow_factor=0.8,
            latitude=28.61, longitude=77.21,
            site_altitude_m=216.0, current_dni=800.0,
        )
        assert state.shape == (14,)

    def test_values_in_range(self):
        state = build_state(
            sun_altitude_deg=45.0, sun_azimuth_deg=180.0,
            hour=12.0, day_of_year=172,
            cloud_fraction=0.3, aqi=100.0, shadow_factor=0.8,
            latitude=28.61, longitude=77.21,
            site_altitude_m=216.0, current_dni=800.0,
        )
        assert np.all(state >= -1.0), f"State has values below -1: {state}"
        assert np.all(state <= 1.0), f"State has values above 1: {state}"

    def test_dtype_float32(self):
        state = build_state(45, 180, 12, 172, 0.3, 100, 0.8, 28.61, 77.21, 216, 800)
        assert state.dtype == np.float32

    def test_cyclical_encoding_continuity(self):
        """Azimuth 359° and 1° should produce similar sin/cos values."""
        state_359 = build_state(45, 359, 12, 172, 0.3, 100, 0.8, 28.61, 77.21, 216, 800)
        state_001 = build_state(45, 1, 12, 172, 0.3, 100, 0.8, 28.61, 77.21, 216, 800)
        # sin/cos of 359° and 1° should be close
        assert abs(state_359[1] - state_001[1]) < 0.1  # sin
        assert abs(state_359[2] - state_001[2]) < 0.1  # cos


class TestSolarTrackingEnv:
    """Tests for the Gymnasium environment."""

    def test_reset_returns_valid_observation(self, env):
        obs, info = env.reset(seed=42)
        assert obs.shape == (14,)
        assert np.all(obs >= -1.0)
        assert np.all(obs <= 1.0)

    def test_reset_returns_info(self, env):
        obs, info = env.reset(seed=42)
        assert "date" in info
        assert "city" in info

    def test_step_returns_correct_format(self, env):
        env.reset(seed=42)
        obs, reward, terminated, truncated, info = env.step(3)  # Pure physics tracking
        assert obs.shape == (14,)
        assert isinstance(reward, float)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert isinstance(info, dict)

    def test_episode_length_reasonable(self, env):
        """Episode should be 8-36 steps (4-18 hours of daylight)."""
        env.reset(seed=42)
        steps = 0
        done = False
        while not done:
            _, _, terminated, truncated, _ = env.step(3)
            done = terminated or truncated
            steps += 1
            if steps > 50:
                break
        assert 4 <= steps <= 40, f"Episode length {steps} seems unreasonable"

    def test_stow_mode_penalty_in_clear_sky(self, env):
        """Stow mode on a clear day should give negative reward."""
        env.reset(seed=42)
        _, reward_stow, _, _, info = env.step(11)  # Stow action
        assert info.get("stow_incorrect", False) or reward_stow < 0

    def test_no_bias_reasonable_in_clear(self, env):
        """Action 3 (no bias) should give non-negative reward in clear conditions."""
        env.reset(seed=42)
        _, reward, _, _, _ = env.step(3)  # No bias
        assert reward >= 0

    def test_reproducible_with_seed(self, env):
        """Same seed should produce identical episodes."""
        obs1, _ = env.reset(seed=123)
        _, r1, _, _, _ = env.step(3)

        obs2, _ = env.reset(seed=123)
        _, r2, _, _, _ = env.step(3)

        np.testing.assert_array_equal(obs1, obs2)
        assert r1 == r2

    def test_all_actions_valid(self, env):
        """All 13 actions should be executable without error."""
        for action_id in range(13):
            env.reset(seed=42)
            obs, reward, terminated, truncated, info = env.step(action_id)
            assert obs.shape == (14,)
