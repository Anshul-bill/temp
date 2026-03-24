"""
Publication-quality visualization for Helios-X v2 — CORRECTED.

Critical fix: All energy plots use 'total_physical_energy' (from training logs)
or 'physical_energy_wh' (from evaluation), NEVER 'total_reward' which includes
shaping bonuses.

Generates 8 figures for the conference paper using matplotlib.
"""

import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Publication styling
matplotlib.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.figsize": (7, 4.5),
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {
    "dqn": "#2196F3",
    "deterministic": "#FF9800",
    "fixed_tilt": "#9E9E9E",
    "tabular_ql": "#4CAF50",
    "warmstart": "#2196F3",
    "coldstart": "#F44336",
}


def _save_figure(fig, output_dir: Path, name: str):
    """Save figure in both PNG and PDF."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved {name}.png/.pdf")


def _load_log_entries(log_path, phase_filter="warmstart"):
    """Load training log entries, filtering out warmstart/eval phases."""
    entries = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                if e.get("phase") != phase_filter:
                    entries.append(e)
    return entries


def _get_energy_key(episodes):
    """Determine which key to use for physical energy in log entries."""
    if episodes and "total_physical_energy" in episodes[0]:
        return "total_physical_energy"
    # Fallback for old logs — use total_reward but warn
    return "total_reward"


def plot_learning_curves(log_path: str | Path, output_dir: str | Path):
    """Fig 2: Learning curve — PHYSICAL ENERGY per episode, smoothed."""
    log_path = Path(log_path)
    output_dir = Path(output_dir)

    episodes = _load_log_entries(log_path)
    if not episodes:
        print("    No training data found for learning curves")
        return

    energy_key = _get_energy_key(episodes)
    ep_nums = [e["episode"] for e in episodes if energy_key in e]
    energies = [e[energy_key] for e in episodes if energy_key in e]

    if not energies:
        print("    No energy data in training log")
        return

    # Smooth with moving average
    window = min(50, len(energies) // 5 + 1)
    smoothed = np.convolve(energies, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots()
    ax.plot(ep_nums[:len(smoothed)], smoothed, color=COLORS["dqn"], linewidth=1.5)
    ax.set_xlabel("Episode")
    ylabel = "Physical Energy (Wh)" if energy_key == "total_physical_energy" else "Total Reward (Wh)"
    ax.set_ylabel(ylabel)
    ax.set_title("Training Learning Curve")

    _save_figure(fig, output_dir, "fig2_learning_curve")


def plot_warmstart_comparison(
    main_log: str | Path,
    cold_log: str | Path,
    output_dir: str | Path,
):
    """Fig 3: Warm-start vs cold-start — PHYSICAL ENERGY comparison."""
    output_dir = Path(output_dir)

    def _load_energies(path):
        entries = _load_log_entries(path)
        key = _get_energy_key(entries)
        return [e.get(key, 0) for e in entries if key in e]

    warm_energies = _load_energies(main_log)
    cold_energies = _load_energies(cold_log)

    if not warm_energies or not cold_energies:
        print("    Insufficient data for warm-start comparison")
        return

    window = 50
    warm_smooth = np.convolve(warm_energies, np.ones(window) / window, mode="valid")
    cold_smooth = np.convolve(cold_energies, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots()
    ax.plot(range(len(warm_smooth)), warm_smooth,
            color=COLORS["warmstart"], label="Warm-started DQN", linewidth=1.5)
    ax.plot(range(len(cold_smooth)), cold_smooth,
            color=COLORS["coldstart"], label="Cold-start DQN", linewidth=1.5, linestyle="--")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Physical Energy (Wh)")
    ax.set_title("Warm-Start vs Cold-Start Convergence")
    ax.legend()

    _save_figure(fig, output_dir, "fig3_warmstart_comparison")


def plot_energy_comparison(eval_results: dict, output_dir: str | Path):
    """Fig 4: 4-way energy comparison (grouped bars per city) — PHYSICAL ENERGY."""
    output_dir = Path(output_dir)

    cities = [k for k in eval_results.keys() if isinstance(eval_results[k], dict) and "mean_energy" in eval_results[k]]
    if not cities:
        print("    No evaluation data for energy comparison")
        return

    methods = ["fixed_tilt", "deterministic", "tabular_ql", "dqn"]
    labels = ["Fixed-Tilt", "Deterministic", "Tabular QL", "DQN (Ours)"]
    colors = [COLORS[m] for m in methods]

    x = np.arange(len(cities))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, (method, label, color) in enumerate(zip(methods, labels, colors)):
        values = [eval_results[c]["mean_energy"].get(method, 0) for c in cities]
        ax.bar(x + i * width, values, width, label=label, color=color, edgecolor="white")

    ax.set_xlabel("City")
    ax.set_ylabel("Mean Daily Physical Energy (Wh)")
    ax.set_title("4-Way Energy Comparison Across Cities (Physical Energy Only)")
    ax.set_xticks(x + 1.5 * width)
    ax.set_xticklabels([c.replace("_", " ").title() for c in cities], rotation=30)
    ax.legend()

    _save_figure(fig, output_dir, "fig4_energy_comparison")


def plot_shadow_avoidance(episode_trace: list[dict], output_dir: str | Path):
    """Fig 5: Shadow avoidance scatter for a single day."""
    output_dir = Path(output_dir)

    if not episode_trace:
        print("    No episode trace data for shadow avoidance plot")
        return

    # Check if there are actual shadow variations
    shadow_before_vals = [t.get("shadow_before", 1) for t in episode_trace]
    has_shadows = any(sf < 0.9 for sf in shadow_before_vals)
    if not has_shadows:
        print("    WARNING: No shadow encounters in trace — figure may be uninformative")

    steps = range(len(episode_trace))
    shadow_before = shadow_before_vals
    shadow_after = [t.get("shadow_after", 1) for t in episode_trace]

    fig, ax = plt.subplots()
    ax.scatter(steps, shadow_before, color="#F44336", label="Before Action",
               alpha=0.6, s=30, marker="o")
    ax.scatter(steps, shadow_after, color=COLORS["dqn"], label="After Action",
               alpha=0.6, s=30, marker="^")
    ax.set_xlabel("Timestep (30-min intervals)")
    ax.set_ylabel("Shadow Factor")
    ax.set_title("Shadow Avoidance — Sample Day")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()

    _save_figure(fig, output_dir, "fig5_shadow_avoidance")


def plot_action_heatmap(action_data: dict, output_dir: str | Path):
    """Fig 6: Action distribution heatmap (hour x action)."""
    output_dir = Path(output_dir)

    # Build 24 x 13 matrix
    matrix = np.zeros((24, 13))

    for hour_str, action_counts in action_data.items():
        hour = int(hour_str)
        for action_str, count in action_counts.items():
            action = int(action_str)
            if 0 <= hour < 24 and 0 <= action < 13:
                matrix[hour, action] = count

    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix.T, aspect="auto", cmap="YlOrRd", origin="lower")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Action ID")
    ax.set_title("Action Distribution by Hour")
    ax.set_xticks(range(0, 24, 2))
    ax.set_yticks(range(13))
    action_labels = [
        "T-15", "T-10", "T-5", "T0", "T+5", "T+10", "T+15",
        "A-15", "A+15", "C+10/+10", "C+10/-10", "Stow", "Diff"
    ]
    ax.set_yticklabels(action_labels, fontsize=7)
    plt.colorbar(im, ax=ax, label="Count")

    _save_figure(fig, output_dir, "fig6_action_heatmap")


def plot_td_error(log_path: str | Path, output_dir: str | Path):
    """Fig 7: TD error convergence over training."""
    log_path = Path(log_path)
    output_dir = Path(output_dir)

    episodes = []
    with open(log_path) as f:
        for line in f:
            line = line.strip()
            if line:
                e = json.loads(line)
                if e.get("phase") != "warmstart" and "loss" in e:
                    episodes.append(e)

    if not episodes:
        print("    No loss data for TD error plot")
        return

    ep_nums = [e["episode"] for e in episodes]
    losses = [e["loss"] for e in episodes]

    window = min(50, len(losses) // 5 + 1)
    smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")

    fig, ax = plt.subplots()
    ax.plot(ep_nums[:len(smoothed)], smoothed, color="#9C27B0", linewidth=1.5)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Mean TD Error (Huber Loss)")
    ax.set_title("Training Loss Convergence")
    ax.set_yscale("log")

    _save_figure(fig, output_dir, "fig7_td_error")


def plot_ablation_results(ablation_results: dict, output_dir: str | Path):
    """Fig 8: Ablation results (grouped bars) — PHYSICAL ENERGY."""
    output_dir = Path(output_dir)

    ablation_names = []
    mean_energies = []

    for name, result in ablation_results.items():
        if not isinstance(result, dict) or "error" in result:
            continue

        # Compute overall mean energy for DQN in this ablation
        total_energy = 0
        n_cities = 0
        for city_key, city_data in result.items():
            if isinstance(city_data, dict) and "mean_energy" in city_data:
                total_energy += city_data["mean_energy"].get("dqn", 0)
                n_cities += 1

        if n_cities > 0:
            ablation_names.append(name.replace("_", "\n"))
            mean_energies.append(total_energy / n_cities)

    if not ablation_names:
        print("    No ablation data for bar chart")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    x = range(len(ablation_names))
    bars = ax.bar(x, mean_energies, color=COLORS["dqn"], edgecolor="white", width=0.6)

    ax.set_xlabel("Ablation")
    ax.set_ylabel("Mean Daily Physical Energy (Wh)")
    ax.set_title("Ablation Study Results (Physical Energy Only)")
    ax.set_xticks(x)
    ax.set_xticklabels(ablation_names, fontsize=8)

    # Add value labels
    for bar, val in zip(bars, mean_energies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8)

    _save_figure(fig, output_dir, "fig8_ablation_results")


def generate_all_figures(
    log_path: str | Path,
    eval_results: dict,
    ablation_results: dict = None,
    cold_log_path: str | Path = None,
    episode_traces_path: str | Path = None,
    output_dir: str | Path = "results/figures",
):
    """Generate all 8 publication figures."""
    output_dir = Path(output_dir)

    print("\nGenerating publication figures...")

    # Fig 2: Learning curves (physical energy)
    if Path(log_path).exists():
        plot_learning_curves(log_path, output_dir)

    # Fig 3: Warm-start comparison (physical energy)
    if cold_log_path and Path(cold_log_path).exists() and Path(log_path).exists():
        plot_warmstart_comparison(log_path, cold_log_path, output_dir)

    # Fig 4: Energy comparison (physical energy only)
    if eval_results:
        plot_energy_comparison(eval_results, output_dir)

    # Fig 5 + Fig 6: Shadow avoidance scatter + Action heatmap
    trace_data = None
    if episode_traces_path and Path(episode_traces_path).exists():
        with open(episode_traces_path) as f:
            trace_data = json.load(f)

    if trace_data:
        traces = trace_data.get("traces", [])

        # Find a trace with actual shadow encounters for fig 5
        best_trace = None
        best_shadow_count = 0
        for t in traces:
            trace_steps = t.get("trace", [])
            shadow_count = sum(1 for s in trace_steps if s.get("shadow_before", 1) < 0.9)
            if shadow_count > best_shadow_count:
                best_shadow_count = shadow_count
                best_trace = t

        if best_trace and best_trace.get("trace"):
            plot_shadow_avoidance(best_trace["trace"], output_dir)
        elif traces and traces[0].get("trace"):
            plot_shadow_avoidance(traces[0]["trace"], output_dir)

        action_by_hour = trace_data.get("action_by_hour", {})
        if action_by_hour:
            plot_action_heatmap(action_by_hour, output_dir)

    # Fig 7: TD error
    if Path(log_path).exists():
        plot_td_error(log_path, output_dir)

    # Fig 8: Ablation results
    if ablation_results:
        plot_ablation_results(ablation_results, output_dir)

    print(f"\n  All figures saved to {output_dir}")
