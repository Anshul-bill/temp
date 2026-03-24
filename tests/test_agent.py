"""
Tests for DQN agent and replay buffer.

Does not require environment or data — uses random tensors.
"""

import sys
from pathlib import Path

import numpy as np
import torch
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.dqn_network import DQNNetwork
from agent.replay_buffer import ReplayBuffer
from agent.dqn_agent import DQNAgent


class TestDQNNetwork:
    def test_output_shape(self):
        net = DQNNetwork(state_dim=14, action_dim=13)
        x = torch.randn(1, 14)
        out = net(x)
        assert out.shape == (1, 13)

    def test_batch_output_shape(self):
        net = DQNNetwork(state_dim=14, action_dim=13)
        x = torch.randn(32, 14)
        out = net(x)
        assert out.shape == (32, 13)

    def test_parameter_count(self):
        net = DQNNetwork(state_dim=14, action_dim=13, hidden_layers=[128, 128, 64])
        count = net.count_parameters()
        assert 20000 < count < 30000, f"Expected ~25K params, got {count}"

    def test_custom_hidden_layers(self):
        net = DQNNetwork(state_dim=14, action_dim=7, hidden_layers=[64, 32])
        x = torch.randn(1, 14)
        out = net(x)
        assert out.shape == (1, 7)


class TestReplayBuffer:
    def test_push_and_len(self):
        buf = ReplayBuffer(capacity=100)
        state = np.random.randn(14).astype(np.float32)
        next_state = np.random.randn(14).astype(np.float32)
        buf.push(state, 3, 10.0, next_state, False)
        assert len(buf) == 1

    def test_sample_shapes(self):
        buf = ReplayBuffer(capacity=100)
        for _ in range(50):
            s = np.random.randn(14).astype(np.float32)
            ns = np.random.randn(14).astype(np.float32)
            buf.push(s, np.random.randint(13), float(np.random.randn()), ns, False)

        states, actions, rewards, next_states, dones = buf.sample(16)
        assert states.shape == (16, 14)
        assert actions.shape == (16,)
        assert rewards.shape == (16,)
        assert next_states.shape == (16, 14)
        assert dones.shape == (16,)

    def test_capacity_limit(self):
        buf = ReplayBuffer(capacity=10)
        for _ in range(20):
            s = np.random.randn(14).astype(np.float32)
            buf.push(s, 0, 0.0, s, False)
        assert len(buf) == 10


class TestDQNAgent:
    @pytest.fixture
    def agent(self, sample_config):
        return DQNAgent(sample_config)

    def test_select_action_greedy(self, agent):
        """With epsilon=0, should always pick argmax."""
        state = np.random.randn(14).astype(np.float32)
        action = agent.select_action(state, epsilon=0.0)
        assert 0 <= action < 13

    def test_select_action_random(self, agent):
        """With epsilon=1, should explore (not always same action)."""
        state = np.random.randn(14).astype(np.float32)
        actions = [agent.select_action(state, epsilon=1.0) for _ in range(50)]
        assert len(set(actions)) > 1, "Epsilon=1 should produce diverse actions"

    def test_epsilon_linear_decay(self, agent):
        assert agent.get_epsilon(0) == pytest.approx(1.0)
        assert agent.get_epsilon(agent.epsilon_decay_steps) == pytest.approx(0.01)
        mid = agent.epsilon_decay_steps // 2
        mid_eps = agent.get_epsilon(mid)
        assert 0.4 < mid_eps < 0.6

    def test_double_dqn_loss_decreases(self, agent):
        """Loss should decrease over repeated updates on consistent data."""
        # Fill buffer past min_replay_size
        for _ in range(1500):
            s = np.ones(14, dtype=np.float32) * 0.5
            ns = np.ones(14, dtype=np.float32) * 0.6
            agent.store_transition(s, 3, 100.0, ns, False)

        losses = []
        for _ in range(100):
            loss = agent.update()
            if loss is not None:
                losses.append(loss)
            agent.soft_update_target()

        assert len(losses) > 50
        # Average loss in last 20 should be less than first 20
        assert np.mean(losses[-20:]) < np.mean(losses[:20])

    def test_target_network_soft_update(self, agent):
        """Target params should move toward policy params after soft update."""
        # Make policy and target different
        with torch.no_grad():
            for p in agent.policy_net.parameters():
                p.fill_(1.0)
            for p in agent.target_net.parameters():
                p.fill_(0.0)

        agent.soft_update_target()

        # Target should now be τ * 1.0 + (1-τ) * 0.0 = τ
        for p in agent.target_net.parameters():
            assert p.mean().item() == pytest.approx(agent.tau, abs=0.001)

    def test_save_load(self, agent, tmp_path):
        """Checkpoint save/load should preserve network state."""
        state = np.random.randn(14).astype(np.float32)
        action_before = agent.select_action(state, epsilon=0.0)

        path = tmp_path / "test_checkpoint.pt"
        agent.save(path)

        # Create new agent and load
        agent2 = DQNAgent(agent.config)
        agent2.load(path)

        action_after = agent2.select_action(state, epsilon=0.0)
        assert action_before == action_after

    def test_update_returns_none_when_buffer_small(self, agent):
        """Update should return None when buffer below minimum."""
        loss = agent.update()
        assert loss is None
