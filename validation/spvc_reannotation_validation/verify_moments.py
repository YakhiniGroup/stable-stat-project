#!/usr/bin/env python3
"""Verify WRS perturbation identities by exact finite enumeration.

This is a numerical check of exact identities, not Monte Carlo validation.
It includes tied ranks, unequal class counts, q=0 and q=1, homogeneous
probabilities, class-conditional probabilities, and within-class permutations.
No WRS p-values are assigned to configurations: the moment identities are
well-defined even when a hypothetical test has an empty group.

Run: python verify_moments.py
Output: analytical_checks.json beside this script.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.stats import rankdata


def main() -> None:
    x = np.array([-2.0, -1.0, -1.0, 0.5, 0.5, 2.0, 4.0])
    y = np.array([0, 0, 0, 0, 1, 1, 1], dtype=np.int64)
    n = len(y)
    n0, n1 = int(np.sum(y == 0)), int(np.sum(y == 1))
    a = rankdata(x, method="average") - (n + 1) / 2
    s = float(y @ a)
    direction = 1 - 2 * y

    # The reference calculation explicitly enumerates the generated labels.
    flips = np.array(list(itertools.product((0, 1), repeat=n)), dtype=np.int64)
    labels = np.logical_xor(y[None, :], flips).astype(np.int64)
    rank_scores = labels @ a
    positive_counts = labels.sum(axis=1)
    flows_01 = labels[:, y == 0].sum(axis=1)
    flows_10 = (1 - labels[:, y == 1]).sum(axis=1)

    def evaluate(q: np.ndarray) -> tuple[dict, np.ndarray]:
        if q.shape != (n,) or np.any((q < 0) | (q > 1)):
            raise ValueError("Invalid probability vector")
        mass = np.prod(np.where(flips, q, 1 - q), axis=1)
        np.testing.assert_allclose(mass.sum(), 1, rtol=0, atol=1e-14)

        mean_s = float(mass @ rank_scores)
        mean_n = float(mass @ positive_counts)
        enumerated = np.array([
            mean_s,
            mean_n,
            mass @ ((rank_scores - mean_s) ** 2),
            mass @ ((positive_counts - mean_n) ** 2),
            mass @ ((rank_scores - mean_s) * (positive_counts - mean_n)),
        ])

        bernoulli_variance = q * (1 - q)
        predicted = np.array([
            s + np.sum(direction * a * q),
            n1 + np.sum(direction * q),
            np.sum(a * a * bernoulli_variance),
            np.sum(bernoulli_variance),
            np.sum(a * bernoulli_variance),
        ])
        q_means, within_covariances = [], []
        for group in (0, 1):
            mask = y == group
            q_means.append(float(q[mask].mean()))
            within_covariances.append(float(np.mean(
                (a[mask] - a[mask].mean())
                * (q[mask] - q[mask].mean())
            )))
        mean_component = (1 - q_means[0] - q_means[1]) * s
        allocation_component = (
            n0 * within_covariances[0] - n1 * within_covariances[1]
        )
        decomposed_mean = mean_component + allocation_component

        np.testing.assert_allclose(
            enumerated, predicted, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(
            mean_s, decomposed_mean, rtol=1e-12, atol=1e-12
        )

        directional_law = np.zeros((n0 + 1, n1 + 1))
        np.add.at(directional_law, (flows_01, flows_10), mass)
        names = [
            "mean_rank_numerator",
            "mean_positive_count",
            "variance_rank_numerator",
            "variance_positive_count",
            "covariance_rank_and_count",
        ]
        result = {
            "q": q.tolist(),
            "positive_mass_configurations": int(np.sum(mass > 0)),
            "probability_mass_sum": float(mass.sum()),
            "enumerated_moments": dict(zip(names, map(float, enumerated))),
            "formula_moments": dict(zip(names, map(float, predicted))),
            "class_mean_probabilities": q_means,
            "within_class_covariances": within_covariances,
            "mean_average_rate_component": float(mean_component),
            "mean_allocation_component": float(allocation_component),
            "decomposed_mean": float(decomposed_mean),
            "maximum_moment_absolute_error": float(
                np.max(np.abs(enumerated - predicted))
            ),
            "decomposition_absolute_error": float(abs(mean_s - decomposed_mean)),
            "checks_passed": True,
        }
        return result, directional_law

    q = np.array([0.0, 0.05, 0.15, 0.45, 0.0, 0.7, 1.0])
    q_permuted = q.copy()
    q_permuted[:4] = q[[2, 0, 3, 1]]
    q_permuted[4:] = q[[6, 5, 4]]
    cases = {
        "heterogeneous": q,
        "within_class_permutation": q_permuted,
        "uniform": np.full(n, 0.03),
        "class_conditional": np.where(y == 0, 0.12, 0.32),
        "no_flips": np.zeros(n),
        "all_flips": np.ones(n),
    }
    results = {name: evaluate(values) for name, values in cases.items()}

    first_law = results["heterogeneous"][1]
    second_law = results["within_class_permutation"][1]
    np.testing.assert_allclose(
        first_law, second_law, rtol=1e-12, atol=1e-12
    )
    first_mean = results["heterogeneous"][0]["enumerated_moments"][
        "mean_rank_numerator"
    ]
    second_mean = results["within_class_permutation"][0]["enumerated_moments"][
        "mean_rank_numerator"
    ]
    if np.isclose(first_mean, second_mean):
        raise AssertionError("The allocation example did not change its rank mean")

    report = {
        "status": "passed",
        "method": "exact enumeration of all binary flip configurations",
        "configurations_per_case": int(len(flips)),
        "number_of_probability_cases": len(cases),
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "inputs": {
            "measurements": x.tolist(),
            "observed_labels": y.tolist(),
            "centered_average_ranks": a.tolist(),
            "observed_rank_numerator": s,
            "class_counts": {"zero": n0, "one": n1},
            "contains_tied_ranks": bool(np.unique(x).size < n),
            "unequal_class_counts": n0 != n1,
        },
        "cases": {name: result[0] for name, result in results.items()},
        "permutation_checks": {
            "joint_directional_flip_law_preserved": True,
            "maximum_probability_absolute_difference": float(
                np.max(np.abs(first_law - second_law))
            ),
            "rank_mean_changes": True,
            "original_allocation_rank_mean": first_mean,
            "permuted_allocation_rank_mean": second_mean,
        },
        "scope": (
            "Checks conditional moment identities and the directional-count "
            "permutation corollary. Does not validate a normal approximation, "
            "SPVC as a truth probability, or the supplied probabilities."
        ),
    }
    output = Path(__file__).resolve().with_name("analytical_checks.json")
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    maximum_error = max(
        result[0]["maximum_moment_absolute_error"] for result in results.values()
    )
    print(f"All {len(cases)} enumeration cases passed.")
    print(f"Maximum absolute moment error: {maximum_error:.3g}")
    print(
        "Maximum directional-law difference: "
        f"{report['permutation_checks']['maximum_probability_absolute_difference']:.3g}"
    )
    print(output)


if __name__ == "__main__":
    main()
