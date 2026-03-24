"""
Structured training logger.

Logs per-episode metrics as JSON lines and periodic CSV summaries.
"""

import csv
import json
from pathlib import Path


class TrainingLogger:
    """Logs training metrics to JSON lines file and CSV summary."""

    def __init__(self, log_dir: str | Path, experiment_name: str = ""):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        suffix = f"_{experiment_name}" if experiment_name and experiment_name != "helios_x_v2_main" else ""
        self.jsonl_path = self.log_dir / f"training_log{suffix}.jsonl"
        self.csv_path = self.log_dir / f"training_summary{suffix}.csv"

        self.episodes = []
        self._csv_initialized = False

    def log_episode(self, data: dict):
        """Log a single episode's metrics."""
        self.episodes.append(data)

        # Append to JSON lines
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(data) + "\n")

        # Append to CSV
        if not self._csv_initialized:
            with open(self.csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data.keys())
                writer.writeheader()
                writer.writerow(data)
            self._csv_initialized = True
        else:
            with open(self.csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=data.keys())
                writer.writerow(data)

    def log_summary(self, window: int = 100):
        """Print running average of last `window` episodes."""
        if not self.episodes:
            return

        recent = self.episodes[-window:]
        n = len(recent)

        avg_reward = sum(e.get("total_reward", 0) for e in recent) / n
        avg_physical = sum(e.get("total_physical_energy", 0) for e in recent) / n
        avg_loss = sum(e.get("loss", 0) for e in recent) / n
        avg_escape = sum(e.get("shadow_escape_rate", 0) for e in recent) / n
        avg_epsilon = recent[-1].get("epsilon", 0)

        print(
            f"  [Summary] Last {n} eps: "
            f"physical_energy={avg_physical:.1f}, reward={avg_reward:.1f}, "
            f"loss={avg_loss:.3f}, shadow_escape={avg_escape:.2%}, "
            f"epsilon={avg_epsilon:.3f}"
        )

    def get_all_episodes(self) -> list[dict]:
        """Return all logged episode data."""
        return self.episodes.copy()
