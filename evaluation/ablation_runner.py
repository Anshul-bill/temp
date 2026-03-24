"""
Ablation experiment runner.

Runs all 5 ablation experiments using the same evaluation protocol.
Each ablation changes ONE thing from the main configuration.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import get_config, CONFIG_DIR
from evaluation.evaluator import Evaluator


ABLATION_CONFIGS = {
    "A1_no_warmstart": "ablation_no_warmstart.yaml",
    "A2_no_shaping": "ablation_no_shaping.yaml",
    "A3_tilt_only": "ablation_tilt_only.yaml",
    "A4_single_city": "ablation_single_city.yaml",
}


def run_ablation(
    ablation_name: str,
    config_filename: str,
    checkpoint_dir: str | Path,
) -> dict:
    """
    Run evaluation for a single ablation experiment.

    Args:
        ablation_name: Ablation identifier (e.g., 'A1_no_warmstart')
        config_filename: Ablation config YAML filename
        checkpoint_dir: Directory containing trained checkpoints

    Returns:
        Evaluation results dict
    """
    checkpoint_dir = Path(checkpoint_dir)
    config_path = CONFIG_DIR / config_filename

    if not config_path.exists():
        return {"error": f"Config not found: {config_path}"}

    config = get_config(str(config_path))

    # Find checkpoint for this ablation (trainer saves with experiment name)
    exp_name = config["experiment"]["name"]
    checkpoint_path = checkpoint_dir / f"dqn_final_{exp_name}.pt"

    if not checkpoint_path.exists():
        # Try ablation key name
        checkpoint_path = checkpoint_dir / f"dqn_final_{ablation_name}.pt"

    if not checkpoint_path.exists():
        # Fallback to generic
        checkpoint_path = checkpoint_dir / "dqn_final.pt"

    print(f"\n  Running ablation: {ablation_name}")
    print(f"  Config: {config_filename}")
    print(f"  Checkpoint: {checkpoint_path}")

    evaluator = Evaluator(
        config=config,
        dqn_checkpoint=str(checkpoint_path) if checkpoint_path.exists() else None,
    )

    results = evaluator.evaluate_all()
    results["ablation_name"] = ablation_name
    results["config_file"] = config_filename

    return results


def run_all_ablations(
    checkpoint_dir: str | Path,
    output_dir: str | Path = None,
) -> dict:
    """
    Run all ablation experiments.

    Args:
        checkpoint_dir: Directory containing all trained checkpoints
        output_dir: Directory to save results

    Returns:
        Dict of all ablation results
    """
    print("\n" + "=" * 60)
    print("ABLATION EXPERIMENTS")
    print("=" * 60)

    all_results = {}

    for ablation_name, config_filename in ABLATION_CONFIGS.items():
        try:
            results = run_ablation(ablation_name, config_filename, checkpoint_dir)
            all_results[ablation_name] = results
        except Exception as e:
            print(f"  {ablation_name} FAILED: {e}")
            all_results[ablation_name] = {"error": str(e)}

    # A5: Tabular on same data (uses main config but tabular agent)
    print("\n  Running ablation: A5_tabular_same_data")
    try:
        config = get_config()
        evaluator = Evaluator(config=config)
        # Tabular agent results are already in the main evaluation
        all_results["A5_tabular_same_data"] = {
            "note": "Uses tabular_ql results from main evaluation"
        }
    except Exception as e:
        all_results["A5_tabular_same_data"] = {"error": str(e)}

    # Save results
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "ablation_results.json"
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\n  Ablation results saved to {output_path}")

    return all_results
