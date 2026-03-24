"""
Integration tests for the complete training pipeline.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.dqn_agent import DQNAgent
from environment.solar_env import SolarTrackingEnv


@pytest.fixture
def synthetic_config(sample_config, delhi_city):
    """Config for synthetic-mode integration testing."""
    config = sample_config.copy()
    config["cities"] = {"delhi": delhi_city}
    config["paths"] = {
        "processed_dir": str(Path(__file__).parent / "fake_data"),
        "checkpoints_dir": str(Path(__file__).parent / "fake_checkpoints"),
        "project_root": str(Path(__file__).parent.parent),
        "raw_dir": str(Path(__file__).parent / "fake_raw"),
        "validation_dir": str(Path(__file__).parent / "fake_validation"),
        "results_dir": str(Path(__file__).parent / "fake_results"),
        "config_dir": str(Path(__file__).parent.parent / "config"),
        "data_dir": str(Path(__file__).parent / "fake_data"),
    }
    config["budget"] = {
        "total_episodes": 10,
        "checkpoint_every": 5,
        "eval_every": 5,
        "episodes_per_city": 10,
    }
    config["training"]["min_replay_size"] = 50
    return config


class TestFullEpisode:
    def test_episode_runs_to_completion(self, synthetic_config, delhi_city):
        """A full episode should run from reset to done."""
        env = SolarTrackingEnv(
            synthetic_config, "delhi",
            city_config=delhi_city, synthetic=True,
        )
        obs, info = env.reset(seed=42)
        assert obs.shape == (14,)

        total_reward = 0
        steps = 0
        done = False

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        assert steps > 0
        assert "episode_energy" in info

    def test_agent_interacts_with_env(self, synthetic_config, delhi_city):
        """Agent should be able to interact with environment."""
        agent = DQNAgent(synthetic_config)
        env = SolarTrackingEnv(
            synthetic_config, "delhi",
            city_config=delhi_city, synthetic=True,
        )

        obs, _ = env.reset(seed=42)

        for _ in range(5):
            action = agent.select_action(obs, epsilon=0.5)
            next_obs, reward, terminated, truncated, info = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, terminated)
            obs = next_obs
            if terminated or truncated:
                break


class TestCheckpoint:
    def test_save_and_load(self, synthetic_config, tmp_path):
        """Checkpoint save/load should preserve agent state."""
        agent1 = DQNAgent(synthetic_config)

        # Do some random training
        for _ in range(200):
            s = np.random.randn(14).astype(np.float32)
            agent1.store_transition(s, 3, 10.0, s, False)

        path = tmp_path / "test.pt"
        agent1.save(path)

        agent2 = DQNAgent(synthetic_config)
        agent2.load(path)

        # Both should select same action
        state = np.random.randn(14).astype(np.float32)
        a1 = agent1.select_action(state, epsilon=0.0)
        a2 = agent2.select_action(state, epsilon=0.0)
        assert a1 == a2
