"""
Tests for physics warm-start pre-trainer.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from warmstart.physics_pretrainer import generate_pretrain_dataset, pretrain
from agent.dqn_agent import DQNAgent


class TestPretrainDataset:
    def test_dataset_shape(self, sample_config):
        """Dataset should have correct shapes."""
        # Use fewer cities for speed
        config = sample_config.copy()
        config["cities"] = {
            "delhi": {
                "lat": 28.61, "lon": 77.21, "alt_m": 216, "utc_offset": 5.5,
                "panel_lat": 28.61, "panel_lon": 77.21,
            }
        }
        config["environment"] = {"timestep_hours": 0.5, "panel_efficiency": 0.2, "panel_area_m2": 1.0}

        states, q_targets = generate_pretrain_dataset(config)
        assert states.ndim == 2
        assert states.shape[1] == 14
        assert q_targets.ndim == 2
        assert q_targets.shape[1] == 13
        assert len(states) == len(q_targets)
        assert len(states) > 100  # Should have many samples

    def test_states_normalized(self, sample_config):
        """State values should be approximately in [-1, 1]."""
        config = sample_config.copy()
        config["cities"] = {
            "delhi": {
                "lat": 28.61, "lon": 77.21, "alt_m": 216, "utc_offset": 5.5,
                "panel_lat": 28.61, "panel_lon": 77.21,
            }
        }
        config["environment"] = {"timestep_hours": 0.5, "panel_efficiency": 0.2, "panel_area_m2": 1.0}

        states, _ = generate_pretrain_dataset(config)
        assert np.all(states >= -1.1), f"Min state value: {states.min()}"
        assert np.all(states <= 1.1), f"Max state value: {states.max()}"


class TestPretrain:
    def test_loss_decreases(self, sample_config):
        """Pre-training loss should decrease over epochs."""
        config = sample_config.copy()
        config["cities"] = {
            "delhi": {
                "lat": 28.61, "lon": 77.21, "alt_m": 216, "utc_offset": 5.5,
                "panel_lat": 28.61, "panel_lon": 77.21,
            }
        }
        config["warmstart"] = {"enabled": True, "pretrain_epochs": 20, "pretrain_lr": 0.001}
        config["environment"] = {"timestep_hours": 0.5, "panel_efficiency": 0.2, "panel_area_m2": 1.0}

        agent = DQNAgent(config)
        states, q_targets = generate_pretrain_dataset(config)
        losses = pretrain(agent, states, q_targets, config)

        assert len(losses) == 20
        assert losses[-1] < losses[0], "Loss should decrease over training"

    def test_warmstart_beats_random(self, sample_config):
        """Warm-started agent should make better decisions than random init."""
        config = sample_config.copy()
        config["cities"] = {
            "delhi": {
                "lat": 28.61, "lon": 77.21, "alt_m": 216, "utc_offset": 5.5,
                "panel_lat": 28.61, "panel_lon": 77.21,
            }
        }
        config["warmstart"] = {"enabled": True, "pretrain_epochs": 20, "pretrain_lr": 0.001}
        config["environment"] = {"timestep_hours": 0.5, "panel_efficiency": 0.2, "panel_area_m2": 1.0}

        # Create two agents
        random_agent = DQNAgent(config)
        warm_agent = DQNAgent(config)

        states, q_targets = generate_pretrain_dataset(config)
        pretrain(warm_agent, states, q_targets, config)

        # Test on a sample state: warm agent should predict Q closer to physics
        test_state = states[0]
        test_target = q_targets[0]

        import torch
        with torch.no_grad():
            warm_q = warm_agent.policy_net(
                torch.FloatTensor(test_state).unsqueeze(0)
            ).squeeze().numpy()
            random_q = random_agent.policy_net(
                torch.FloatTensor(test_state).unsqueeze(0)
            ).squeeze().numpy()

        warm_error = np.mean((warm_q - test_target) ** 2)
        random_error = np.mean((random_q - test_target) ** 2)

        assert warm_error < random_error, "Warm-start should have lower Q-value error"
