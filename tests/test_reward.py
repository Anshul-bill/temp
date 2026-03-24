"""
Tests for the CORRECTED reward function.

Critical tests:
1. Physical energy is always separated from shaping bonus
2. Physical energy is NEVER negative
3. Physical energy cannot exceed available irradiance
4. Stow mode physical energy is always ZERO
5. Diffuse mode physical energy is bounded by DHI * timestep
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from environment.reward import compute_reward


@pytest.fixture
def action_table():
    return [
        {"tilt_bias": -15, "az_bias": 0, "mode": "track"},
        {"tilt_bias": -10, "az_bias": 0, "mode": "track"},
        {"tilt_bias": -5,  "az_bias": 0, "mode": "track"},
        {"tilt_bias": 0,   "az_bias": 0, "mode": "track"},
        {"tilt_bias": 5,   "az_bias": 0, "mode": "track"},
        {"tilt_bias": 10,  "az_bias": 0, "mode": "track"},
        {"tilt_bias": 15,  "az_bias": 0, "mode": "track"},
        {"tilt_bias": 0,   "az_bias": -15, "mode": "track"},
        {"tilt_bias": 0,   "az_bias": 15,  "mode": "track"},
        {"tilt_bias": 10,  "az_bias": 10,  "mode": "track"},
        {"tilt_bias": 10,  "az_bias": -10, "mode": "track"},
        {"tilt_bias": 0,   "az_bias": 0, "mode": "stow"},
        {"tilt_bias": 0,   "az_bias": 0, "mode": "diffuse"},
    ]


@pytest.fixture
def reward_config():
    return {
        "shadow_escape_bonus": 10.0,
        "partial_improvement_bonus": 5.0,
        "unnecessary_bias_penalty": -3.0,
        "stow_correct_bonus": 5.0,
        "stow_incorrect_penalty": -20.0,
        "diffuse_correct_bonus": 3.0,
        "diffuse_incorrect_penalty": -10.0,
    }


class TestRewardSeparation:
    """Physical energy and shaping must be completely separate."""

    def test_info_has_both_fields(self, action_table, reward_config):
        """Info dict must contain both physical_energy and shaping_bonus."""
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert "physical_energy" in info
        assert "shaping_bonus" in info
        assert "energy" in info  # backward compat

    def test_reward_equals_energy_plus_shaping(self, action_table, reward_config):
        """total reward = physical_energy + shaping_bonus."""
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=0.2, shadow_factor_after=0.9,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        expected = info["physical_energy"] + info["shaping_bonus"]
        assert abs(reward - expected) < 0.01

    def test_energy_field_equals_physical_energy(self, action_table, reward_config):
        """info['energy'] must equal info['physical_energy'] (no shaping mixed in)."""
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=0.2, shadow_factor_after=0.9,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert info["energy"] == info["physical_energy"]


class TestPhysicalEnergyBounds:
    """Physical energy must obey physics."""

    def test_physical_energy_never_negative(self, action_table, reward_config):
        """No matter what, physical_energy >= 0."""
        for action_id in range(13):
            for dni in [0, 100, 800]:
                for sf in [0.0, 0.5, 1.0]:
                    reward, info = compute_reward(
                        action_id=action_id, action_table=action_table,
                        dni=dni, dhi=dni * 0.15,
                        shadow_factor_before=sf, shadow_factor_after=sf,
                        cloud_fraction=0.5,
                        is_extreme_weather=False, is_overcast=False,
                        reward_config=reward_config,
                    )
                    assert info["physical_energy"] >= 0, (
                        f"Negative physical energy: {info['physical_energy']} "
                        f"for action={action_id}, dni={dni}, sf={sf}"
                    )

    def test_physical_energy_bounded_by_irradiance(self, action_table, reward_config):
        """Cannot capture more energy than available irradiance * timestep."""
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=800, dhi=150,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        max_possible = (800 + 150) * 0.5  # (DNI + DHI) * timestep
        assert info["physical_energy"] <= max_possible + 0.01

    def test_stow_mode_zero_physical_energy(self, action_table, reward_config):
        """Stow = panel flat. Physical energy is ZERO regardless of conditions."""
        reward, info = compute_reward(
            action_id=11, action_table=action_table,
            dni=1000, dhi=200,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.0, is_extreme_weather=True, is_overcast=False,
            reward_config=reward_config,
        )
        assert info["physical_energy"] == 0.0
        assert info["mode"] == "stow"

    def test_stow_mode_shaping_only(self, action_table, reward_config):
        """Stow reward should be ONLY shaping bonus, no physical energy."""
        # Correct stow (extreme weather)
        reward, info = compute_reward(
            action_id=11, action_table=action_table,
            dni=100, dhi=50,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.9, is_extreme_weather=True, is_overcast=True,
            reward_config=reward_config,
        )
        assert info["physical_energy"] == 0.0
        assert info["shaping_bonus"] == 5.0  # stow_correct_bonus
        assert reward == 5.0  # only shaping

    def test_diffuse_mode_bounded_by_dhi(self, action_table, reward_config):
        """Diffuse mode cannot capture more than DHI * timestep."""
        reward, info = compute_reward(
            action_id=12, action_table=action_table,
            dni=0, dhi=80,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.9, is_extreme_weather=False, is_overcast=True,
            reward_config=reward_config,
        )
        max_diffuse = 80 * 0.5  # DHI * timestep_hours
        assert info["physical_energy"] <= max_diffuse + 0.01

    def test_zero_dni_gives_only_diffuse_energy(self, action_table, reward_config):
        """On fully overcast day (DNI=0), only diffuse component contributes."""
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=0, dhi=50,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=1.0, is_extreme_weather=False, is_overcast=True,
            reward_config=reward_config,
        )
        # Physical energy should be small (diffuse only through panel_feedback)
        assert info["physical_energy"] >= 0
        assert info["physical_energy"] <= 50 * 0.5  # max: DHI * timestep

    def test_regression_negative_energy_new_york(self, action_table, reward_config):
        """Regression: New York day 5 had -157 Wh in broken version."""
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=50, dhi=30,
            shadow_factor_before=0.5, shadow_factor_after=0.5,
            cloud_fraction=0.7, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert info["physical_energy"] >= 0

    def test_regression_delhi_spike(self, action_table, reward_config):
        """Regression: Delhi day 4 showed 3182 Wh vs 209 Wh baseline."""
        # Simulate overcast day where DQN was spamming diffuse
        total_physical = 0.0
        for step in range(20):  # 20 timesteps
            reward, info = compute_reward(
                action_id=12, action_table=action_table,  # diffuse mode
                dni=30, dhi=60,
                shadow_factor_before=1.0, shadow_factor_after=1.0,
                cloud_fraction=0.85, is_extreme_weather=False, is_overcast=True,
                reward_config=reward_config,
            )
            total_physical += info["physical_energy"]

        # 20 steps * max(DHI * 0.85 * 0.5h * 1m2 * 0.20) = 20 * 5.1 = 102 Wh max
        # Should NOT be anywhere near 3000+ Wh
        assert total_physical < 200, f"Total physical energy too high: {total_physical}"


class TestTrackMode:
    def test_no_bias_clear_sky(self, action_table, reward_config):
        """Action 3 (no bias) with clear sky should give reasonable energy."""
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        # Physical energy should be positive and reasonable
        assert info["physical_energy"] > 0
        assert info["physical_energy"] < (800 + 100) * 0.5  # bounded by irradiance
        # No shaping bonus (no shadow escape, no unnecessary bias with action 3)
        assert info["shaping_bonus"] == 0.0

    def test_bias_reduces_energy(self, action_table, reward_config):
        """Bias away from sun should reduce physical energy capture."""
        _, info_no_bias = compute_reward(
            action_id=3, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        _, info_bias = compute_reward(
            action_id=6, action_table=action_table,  # +15 degree tilt bias
            dni=800, dhi=100,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert info_no_bias["physical_energy"] > info_bias["physical_energy"]

    def test_shadow_escape_bonus(self, action_table, reward_config):
        """Escaping shadow should give shaping bonus (separate from energy)."""
        reward, info = compute_reward(
            action_id=1, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=0.2, shadow_factor_after=0.8,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert info.get("shadow_escape", False)
        assert info["shaping_bonus"] > 0
        assert info["physical_energy"] > 0  # energy is separate

    def test_unnecessary_bias_penalty(self, action_table, reward_config):
        """Unnecessary bias in clear conditions should be penalized in shaping."""
        _, info = compute_reward(
            action_id=6, action_table=action_table,  # +15 degree bias
            dni=800, dhi=100,
            shadow_factor_before=0.95, shadow_factor_after=0.95,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert info.get("unnecessary_bias", False)
        assert info["shaping_bonus"] < 0  # penalty
        assert info["physical_energy"] > 0  # but physical energy is still positive


class TestStowMode:
    def test_stow_correct_in_extreme(self, action_table, reward_config):
        """Stow during extreme weather should give positive shaping reward."""
        reward, info = compute_reward(
            action_id=11, action_table=action_table,
            dni=100, dhi=50,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.9, is_extreme_weather=True, is_overcast=True,
            reward_config=reward_config,
        )
        assert reward > 0  # positive due to shaping bonus
        assert info.get("stow_correct", False)
        assert info["physical_energy"] == 0.0  # but NO physical energy

    def test_stow_incorrect_in_clear(self, action_table, reward_config):
        """Stow during clear weather should give negative reward."""
        reward, info = compute_reward(
            action_id=11, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert reward < 0
        assert info.get("stow_incorrect", False)
        assert info["physical_energy"] == 0.0  # still no physical energy


class TestDiffuseMode:
    def test_diffuse_correct_in_overcast(self, action_table, reward_config):
        """Diffuse mode in overcast should capture DHI and get shaping bonus."""
        reward, info = compute_reward(
            action_id=12, action_table=action_table,
            dni=50, dhi=200,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.9, is_extreme_weather=False, is_overcast=True,
            reward_config=reward_config,
        )
        assert info["physical_energy"] > 0  # captures diffuse energy
        assert info["shaping_bonus"] > 0  # diffuse correct bonus
        assert info["physical_energy"] <= 200 * 0.5  # bounded by DHI * timestep

    def test_diffuse_incorrect_in_clear(self, action_table, reward_config):
        """Diffuse mode in clear weather should give shaping penalty."""
        reward, info = compute_reward(
            action_id=12, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=1.0, shadow_factor_after=1.0,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=reward_config,
        )
        assert info["physical_energy"] > 0  # still captures some DHI
        assert info["shaping_bonus"] < 0  # penalty for wrong mode
        # But total reward could be negative due to large penalty
        # That's OK — penalty is shaping, not physical energy


class TestZeroShaping:
    def test_zero_shaping_config(self, action_table):
        """With all shaping = 0, reward should be pure physical energy."""
        zero_config = {
            "shadow_escape_bonus": 0.0,
            "partial_improvement_bonus": 0.0,
            "unnecessary_bias_penalty": 0.0,
            "stow_correct_bonus": 0.0,
            "stow_incorrect_penalty": 0.0,
            "diffuse_correct_bonus": 0.0,
            "diffuse_incorrect_penalty": 0.0,
        }
        reward, info = compute_reward(
            action_id=3, action_table=action_table,
            dni=800, dhi=100,
            shadow_factor_before=0.2, shadow_factor_after=0.8,
            cloud_fraction=0.1, is_extreme_weather=False, is_overcast=False,
            reward_config=zero_config,
        )
        assert info["shaping_bonus"] == 0.0
        assert reward == info["physical_energy"]
