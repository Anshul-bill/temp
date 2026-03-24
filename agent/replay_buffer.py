"""
Experience replay buffer for DQN training.

Stores (state, action, reward, next_state, done) transitions
and provides random batch sampling for decorrelated training.
"""

import random
from collections import deque

import numpy as np
import torch


class ReplayBuffer:
    """
    Fixed-capacity circular buffer for experience replay.

    Stores transitions and returns random batches as PyTorch tensors.
    """

    def __init__(self, capacity: int = 50000):
        """
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store a single transition."""
        self.buffer.append((
            state.copy(),
            action,
            reward,
            next_state.copy(),
            done,
        ))

    def sample(
        self,
        batch_size: int,
        device: str = "cpu",
    ) -> tuple[torch.Tensor, ...]:
        """
        Sample a random batch of transitions.

        Args:
            batch_size: Number of transitions to sample
            device: PyTorch device for tensors

        Returns:
            (states, actions, rewards, next_states, dones) as tensors
        """
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.FloatTensor(np.array(states)).to(device),
            torch.LongTensor(actions).to(device),
            torch.FloatTensor(rewards).to(device),
            torch.FloatTensor(np.array(next_states)).to(device),
            torch.FloatTensor(dones).to(device),
        )

    def __len__(self) -> int:
        return len(self.buffer)
