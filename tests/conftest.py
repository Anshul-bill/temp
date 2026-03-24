"""
Shared pytest fixtures for Helios-X v2 tests.
"""

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_config():
    """Minimal config dict for testing."""
    return {
        "experiment": {"seed": 42, "device": "cpu"},
        "state": {"dim": 14},
        "actions": {
            "dim": 13,
            "action_table": [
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
            ],
        },
        "network": {"hidden_layers": [128, 128, 64], "activation": "relu"},
        "training": {
            "learning_rate": 0.0003,
            "gamma": 0.95,
            "tau": 0.005,
            "batch_size": 64,
            "replay_buffer_size": 50000,
            "min_replay_size": 1000,
            "max_grad_norm": 1.0,
            "loss": "smooth_l1",
        },
        "exploration": {
            "epsilon_start": 1.0,
            "epsilon_end": 0.01,
            "epsilon_decay_steps": 20000,
        },
        "reward": {
            "shadow_escape_bonus": 10.0,
            "partial_improvement_bonus": 5.0,
            "unnecessary_bias_penalty": -3.0,
            "stow_correct_bonus": 5.0,
            "stow_incorrect_penalty": -20.0,
            "diffuse_correct_bonus": 3.0,
            "diffuse_incorrect_penalty": -10.0,
        },
        "warmstart": {"enabled": True, "pretrain_epochs": 80, "pretrain_lr": 0.001},
        "environment": {
            "timestep_hours": 0.5,
            "panel_efficiency": 0.20,
            "panel_area_m2": 1.0,
        },
    }


@pytest.fixture
def delhi_city():
    """Delhi city configuration."""
    return {
        "name": "New Delhi",
        "lat": 28.61,
        "lon": 77.21,
        "alt_m": 216,
        "utc_offset": 5.5,
        "panel_lat": 28.6139,
        "panel_lon": 77.2090,
    }


@pytest.fixture
def sample_obstacles():
    """Sample obstacle list for testing."""
    from physics_engine.obstacle_engine import Obstacle
    return [
        Obstacle(
            obstacle_id="bld_001",
            obstacle_name="Water Tank",
            obstacle_type="water_tank",
            az_min_deg=150.0,
            az_max_deg=170.0,
            alt_blocking_deg=25.0,
            efficiency_penalty=0.8,
        ),
        Obstacle(
            obstacle_id="bld_002",
            obstacle_name="Adjacent Building",
            obstacle_type="building",
            az_min_deg=80.0,
            az_max_deg=120.0,
            alt_blocking_deg=35.0,
            efficiency_penalty=0.9,
        ),
    ]


@pytest.fixture
def sample_shadow_csv(tmp_path):
    """Create a temporary shadow profile CSV for testing."""
    csv_path = tmp_path / "test_shadows.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "obstacle_id", "obstacle_name", "obstacle_type",
            "az_min_deg", "az_max_deg", "alt_blocking_deg",
            "efficiency_penalty", "source"
        ])
        writer.writerow([
            "bld_001", "Water Tank", "water_tank",
            "150.0", "170.0", "25.0", "0.8", "osm"
        ])
        writer.writerow([
            "bld_002", "Adjacent Building", "building",
            "80.0", "120.0", "35.0", "0.9", "osm"
        ])
    return csv_path


@pytest.fixture
def summer_noon_delhi_utc():
    """Delhi summer noon in UTC (12:30 IST = 07:00 UTC)."""
    return datetime(2024, 6, 15, 7, 0, tzinfo=timezone.utc)


@pytest.fixture
def winter_noon_delhi_utc():
    """Delhi winter noon in UTC (12:30 IST = 07:00 UTC)."""
    return datetime(2024, 12, 15, 7, 0, tzinfo=timezone.utc)
