"""
Statistical testing for publication.

Implements Wilcoxon signed-rank test, confidence intervals,
and Cohen's d effect size for comparing scenarios.
"""

import numpy as np
from scipy import stats


def wilcoxon_test(
    method_energies: list[float],
    baseline_energies: list[float],
    alternative: str = "greater",
) -> dict:
    """
    Wilcoxon signed-rank test on paired daily energy totals.

    Tests whether method > baseline (one-sided).

    Args:
        method_energies: Daily energies from our method
        baseline_energies: Daily energies from baseline
        alternative: 'greater', 'less', or 'two-sided'

    Returns:
        Dict with statistic, p_value, significant (at α=0.05)
    """
    method = np.array(method_energies)
    baseline = np.array(baseline_energies)

    # Check we have enough paired samples
    differences = method - baseline
    non_zero = differences[differences != 0]

    if len(non_zero) < 5:
        return {
            "statistic": None,
            "p_value": None,
            "significant": False,
            "reason": "Too few non-zero differences",
            "n_pairs": len(differences),
        }

    try:
        stat, p_value = stats.wilcoxon(
            method, baseline, alternative=alternative
        )
    except ValueError as e:
        return {
            "statistic": None,
            "p_value": None,
            "significant": False,
            "reason": str(e),
        }

    return {
        "statistic": float(stat),
        "p_value": float(p_value),
        "significant": bool(p_value < 0.05),
        "n_pairs": len(differences),
        "mean_difference": float(np.mean(differences)),
        "median_difference": float(np.median(differences)),
    }


def confidence_interval(
    improvements: list[float],
    confidence: float = 0.95,
) -> dict:
    """
    Compute confidence interval for mean improvement.

    Args:
        improvements: List of (method - baseline) values
        confidence: Confidence level (default 0.95)

    Returns:
        Dict with mean, lower, upper bounds
    """
    improvements = np.array(improvements)
    n = len(improvements)

    if n < 2:
        return {"mean": float(np.mean(improvements)), "lower": None, "upper": None}

    mean = np.mean(improvements)
    se = stats.sem(improvements)
    h = se * stats.t.ppf((1 + confidence) / 2, n - 1)

    return {
        "mean": round(float(mean), 4),
        "lower": round(float(mean - h), 4),
        "upper": round(float(mean + h), 4),
        "std": round(float(np.std(improvements, ddof=1)), 4),
        "n": n,
    }


def cohens_d(
    method_energies: list[float],
    baseline_energies: list[float],
) -> float:
    """
    Compute Cohen's d effect size for paired samples.

    Args:
        method_energies: Daily energies from our method
        baseline_energies: Daily energies from baseline

    Returns:
        Cohen's d value (positive = method > baseline)
    """
    differences = np.array(method_energies) - np.array(baseline_energies)
    if np.std(differences, ddof=1) == 0:
        return 0.0
    return float(np.mean(differences) / np.std(differences, ddof=1))


def run_all_tests(eval_results: dict) -> dict:
    """
    Run statistical tests on evaluation results.

    Compares DQN against each baseline across all cities.

    Args:
        eval_results: Output from Evaluator.evaluate_all()

    Returns:
        Dict of test results per baseline comparison
    """
    # Collect all daily energies across cities
    all_dqn = []
    all_fixed = []
    all_det = []
    all_tab = []

    for city_key, city_data in eval_results.items():
        daily = city_data["daily_energy"]
        all_dqn.extend(daily["dqn"])
        all_fixed.extend(daily["fixed_tilt"])
        all_det.extend(daily["deterministic"])
        all_tab.extend(daily["tabular_ql"])

    tests = {}

    # DQN vs Fixed-tilt
    tests["dqn_vs_fixed_tilt"] = {
        "wilcoxon": wilcoxon_test(all_dqn, all_fixed),
        "confidence_interval": confidence_interval(
            [d - f for d, f in zip(all_dqn, all_fixed)]
        ),
        "cohens_d": round(cohens_d(all_dqn, all_fixed), 4),
        "mean_improvement_pct": round(
            (np.mean(all_dqn) - np.mean(all_fixed)) / max(np.mean(all_fixed), 1) * 100, 2
        ),
    }

    # DQN vs Deterministic
    tests["dqn_vs_deterministic"] = {
        "wilcoxon": wilcoxon_test(all_dqn, all_det),
        "confidence_interval": confidence_interval(
            [d - t for d, t in zip(all_dqn, all_det)]
        ),
        "cohens_d": round(cohens_d(all_dqn, all_det), 4),
        "mean_improvement_pct": round(
            (np.mean(all_dqn) - np.mean(all_det)) / max(np.mean(all_det), 1) * 100, 2
        ),
    }

    # DQN vs Tabular QL
    tests["dqn_vs_tabular_ql"] = {
        "wilcoxon": wilcoxon_test(all_dqn, all_tab),
        "confidence_interval": confidence_interval(
            [d - t for d, t in zip(all_dqn, all_tab)]
        ),
        "cohens_d": round(cohens_d(all_dqn, all_tab), 4),
        "mean_improvement_pct": round(
            (np.mean(all_dqn) - np.mean(all_tab)) / max(np.mean(all_tab), 1) * 100, 2
        ),
    }

    return tests
