"""
Physics warm-start pre-trainer for the DQN agent.

Generates state-Q pairs from physics calculations and trains the
policy network via supervised regression before RL training begins.
This gives the agent a head start with reasonable Q-value estimates.
"""

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, str(Path(__file__).parent.parent))

from physics_engine.solar_core import sun_position, clear_sky_dni
from physics_engine.panel_feedback import compute_panel_energy, aqi_attenuation
from environment.state_builder import build_state


# Sweep parameters for dataset generation
MONTHS = list(range(1, 13))
HOURS = list(range(6, 20))  # 6 AM to 7 PM
CLOUD_LEVELS = [0.1, 0.5, 0.9]
AQI_LEVELS = [30, 150, 350]
SHADOW_LEVELS = [1.0, 0.5, 0.1]


def generate_pretrain_dataset(config: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate physics-based state-Q pairs for warm-start pre-training.

    Sweeps over all combinations of:
    - 6 cities × 12 months × 14 hours × 3 cloud × 3 AQI × 3 shadow

    For each combination, computes physics energy for all 13 actions.

    Args:
        config: Full configuration dict

    Returns:
        (states, q_targets) where:
        - states: shape (N, 14) normalized state vectors
        - q_targets: shape (N, 13) physics-computed Q-values per action
    """
    cities = config["cities"]
    action_table = config["actions"]["action_table"]
    timestep_hours = config["environment"]["timestep_hours"]

    states = []
    q_targets = []

    for city_key, city_info in cities.items():
        lat = city_info["lat"]
        lon = city_info["lon"]
        alt_m = city_info["alt_m"]
        utc_offset = city_info["utc_offset"]

        for month in MONTHS:
            # Use 15th of each month as representative
            day = 15
            day_of_year = sum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][:month - 1]) + day

            for hour in HOURS:
                from datetime import datetime, timedelta, timezone
                # Local hour → UTC
                utc_hour = hour - utc_offset
                dt_utc = datetime(2023, month, day, int(utc_hour) % 24,
                                  int((utc_hour % 1) * 60),
                                  tzinfo=timezone.utc)

                sun_alt, sun_az = sun_position(lat, lon, dt_utc)
                if sun_alt <= 2.0:
                    continue

                dni_clear = clear_sky_dni(sun_alt, alt_m)

                for cloud in CLOUD_LEVELS:
                    # Apply cloud reduction to DNI
                    dni = dni_clear * (1.0 - 0.75 * cloud)
                    dhi = dni_clear * 0.15 * (1 + cloud)

                    for aqi in AQI_LEVELS:
                        aqi_factor = aqi_attenuation(aqi)
                        dni_effective = dni * aqi_factor

                        for shadow in SHADOW_LEVELS:
                            # Build state vector
                            state = build_state(
                                sun_altitude_deg=sun_alt,
                                sun_azimuth_deg=sun_az,
                                hour=hour,
                                day_of_year=day_of_year,
                                cloud_fraction=cloud,
                                aqi=aqi,
                                shadow_factor=shadow,
                                latitude=lat,
                                longitude=lon,
                                site_altitude_m=alt_m,
                                current_dni=dni_effective,
                            )

                            # Compute Q-value for each action
                            q_values = np.zeros(len(action_table), dtype=np.float32)

                            for a_idx, action in enumerate(action_table):
                                mode = action["mode"]
                                tilt_bias = action["tilt_bias"]
                                az_bias = action["az_bias"]

                                if mode == "track":
                                    energy = compute_panel_energy(
                                        dni=dni_effective,
                                        tilt_bias_deg=tilt_bias,
                                        az_bias_deg=az_bias,
                                        shadow_factor=shadow,
                                        timestep_hours=timestep_hours,
                                    )
                                    q_values[a_idx] = energy
                                elif mode == "stow":
                                    # Stow is good only in extreme weather
                                    q_values[a_idx] = -10.0
                                elif mode == "diffuse":
                                    if cloud > 0.7:
                                        q_values[a_idx] = dhi * 0.85 * timestep_hours * 0.2
                                    else:
                                        q_values[a_idx] = -5.0

                            states.append(state)
                            q_targets.append(q_values)

    states = np.array(states, dtype=np.float32)
    q_targets = np.array(q_targets, dtype=np.float32)

    print(f"  Generated {len(states)} pre-training samples")
    return states, q_targets


def pretrain(
    agent,
    states: np.ndarray,
    q_targets: np.ndarray,
    config: dict,
) -> list[float]:
    """
    Pre-train agent's policy network on physics Q-values.

    Uses MSE loss to train the network to predict physics-computed
    Q-values, then copies weights to target network.

    Args:
        agent: DQNAgent instance
        states: Shape (N, 14) state vectors
        q_targets: Shape (N, 13) target Q-values
        config: Configuration dict

    Returns:
        List of epoch losses
    """
    warmstart_config = config["warmstart"]
    epochs = warmstart_config["pretrain_epochs"]
    lr = warmstart_config["pretrain_lr"]
    device = config["experiment"]["device"]

    # Convert to tensors
    states_t = torch.FloatTensor(states).to(device)
    targets_t = torch.FloatTensor(q_targets).to(device)

    # Use separate optimizer for pre-training
    optimizer = optim.Adam(agent.policy_net.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # Training loop
    batch_size = 256
    n_samples = len(states)
    epoch_losses = []

    print(f"  Pre-training for {epochs} epochs on {n_samples} samples...")

    for epoch in range(epochs):
        # Shuffle
        perm = torch.randperm(n_samples)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n_samples, batch_size):
            batch_idx = perm[i:i + batch_size]
            batch_states = states_t[batch_idx]
            batch_targets = targets_t[batch_idx]

            predictions = agent.policy_net(batch_states)
            loss = loss_fn(predictions, batch_targets)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        epoch_losses.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"    Epoch {epoch + 1}/{epochs} — Loss: {avg_loss:.4f}")

    # Copy pre-trained weights to target network
    agent.target_net.load_state_dict(agent.policy_net.state_dict())
    print(f"  Pre-training complete. Final loss: {epoch_losses[-1]:.4f}")

    return epoch_losses
