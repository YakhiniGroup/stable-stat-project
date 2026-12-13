#!/usr/bin/env python3
"""Reproducible conditional-SPVC validation for manuscript revision point 2.

Run with BLAS threads limited to 1, e.g.:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate_spvc.py --mode run
Only NumPy, SciPy, and Matplotlib are required. No external data are used.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
from scipy import special, stats


MASTER_SEED = 2026110102
ALPHA = 0.05
Q = 0.03
STABILITY_CUTOFF = 0.95
MECHANISMS = ("clean", "uniform_error", "differential_error")
ALLOCATIONS = ("adverse", "random", "favorable")


def generator(*keys):
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, *keys]))


def prepare(x):
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    ranks = stats.rankdata(x, method="average") - (n + 1) / 2
    centered = x - x.mean()
    return {
        "n": n,
        "a": ranks,
        "xc": centered,
        "rank_ss": float(ranks @ ranks),
        "x_ss": float(centered @ centered),
        "features": np.column_stack((np.ones(n), ranks, centered)),
    }


def pvalues_from_moments(moments, prepared):
    """Tie-correct asymptotic WRS (no continuity correction) and pooled t."""
    moments = np.asarray(moments, dtype=np.float64)
    n = prepared["n"]
    n1 = moments[..., 0]
    n0 = n - n1
    valid = (n1 > 0) & (n0 > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        variance = n1 * n0 * prepared["rank_ss"] / (n * (n - 1))
        z = moments[..., 1] / np.sqrt(variance)
        p_wrs = 2 * special.ndtr(-np.abs(z))
        reciprocal_n = 1 / n1 + 1 / n0
        within_ss = prepared["x_ss"] - moments[..., 2] ** 2 * reciprocal_n
        if np.any(within_ss[valid] < -1e-10 * max(1.0, prepared["x_ss"])):
            raise ArithmeticError("Materially negative within-group sum of squares")
        within_ss = np.maximum(within_ss, 0)
        t = moments[..., 2] * np.sqrt(reciprocal_n * (n - 2) / within_ss)
        p_t = 2 * special.stdtr(n - 2, -np.abs(t))
    return np.where(valid, p_wrs, np.nan), np.where(valid, p_t, np.nan)


def observed(prepared, y):
    return pvalues_from_moments(y @ prepared["features"], prepared)


def uniform_wrs_approximation(prepared, y):
    """Normal approximation determined by original z, N, class sizes, and q."""
    n = prepared["n"]
    p = float(np.mean(y))
    pq = Q + (1 - 2 * Q) * p
    moments = y @ prepared["features"]
    variance = n * p * (1 - p) * prepared["rank_ss"] / (n - 1)
    z0 = moments[1] / np.sqrt(variance)
    mean = (1 - 2 * Q) * np.sqrt(p * (1 - p) / (pq * (1 - pq))) * z0
    sd = np.sqrt(Q * (1 - Q) * (n - 1) / (n * pq * (1 - pq)))
    cutoff = stats.norm.ppf(1 - ALPHA / 2)
    return float(special.ndtr((mean - cutoff) / sd) + special.ndtr((-cutoff - mean) / sd))


def mc_uniform(prepared, y, k, rng, batch=512):
    base = y @ prepared["features"]
    weights = (1 - 2 * y)[:, None] * prepared["features"]
    successes = np.zeros(2, dtype=np.int64)
    invalid = np.zeros(2, dtype=np.int64)
    for start in range(0, k, batch):
        size = min(batch, k - start)
        flips = (rng.random((size, prepared["n"]), dtype=np.float32) < Q).astype(np.float64)
        pw, pt = pvalues_from_moments(base + flips @ weights, prepared)
        for j, p in enumerate((pw, pt)):
            invalid[j] += np.sum(~np.isfinite(p))
            successes[j] += np.sum(p <= ALPHA)
    if invalid.any():
        raise RuntimeError(f"Undefined perturbation results: {invalid.tolist()}; no summaries produced")
    return successes, invalid


def error_probabilities(x, z, mechanism):
    if mechanism == "clean":
        return np.zeros(z.size)
    if mechanism == "uniform_error":
        return np.full(z.size, 0.05)
    # Outcomes are centered at the midpoint of their two generating means.
    # Positive weights prevent empty eligibility sets in small classes.
    weights = 0.1 + 0.9 * special.expit(-2 * (2 * z - 1) * x)
    e = np.empty(z.size)
    for group in (0, 1):
        mask = z == group
        e[mask] = 0.05 * weights[mask] / weights[mask].mean()
        assert np.isclose(e[mask].mean(), 0.05, atol=1e-14)
    assert np.all((e >= 0) & (e <= 0.5 + 1e-14))
    return e


def wilson(count, n):
    if not n:
        return [None, None]
    p = count / n
    z = stats.norm.ppf(0.975)
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [float(center - half), float(center + half)]


def quantiles(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "min": None, "q25": None, "median": None, "q75": None, "max": None}
    q = np.quantile(a, [0, 0.25, 0.5, 0.75, 1])
    return dict(n=int(a.size), **dict(zip(("min", "q25", "median", "q75", "max"), map(float, q))))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def kernel_checks(out):
    rng = generator(999)
    max_wrs = max_t = 0.0
    comparisons = 0
    for n, tied in itertools.product((17, 50, 500), (False, True)):
        for balance in (0.1, 0.5, 0.9):
            x = rng.normal(size=n)
            if tied:
                x = np.round(x, 0)
            prepared = prepare(x)
            n1 = min(n - 1, max(1, round(n * balance)))
            for _ in range(8):
                y = np.zeros(n, dtype=np.int64)
                y[rng.choice(n, n1, replace=False)] = 1
                actual_w, actual_t = observed(prepared, y)
                reference_w = stats.mannwhitneyu(x[y == 1], x[y == 0], alternative="two-sided", method="asymptotic", use_continuity=False).pvalue
                reference_t = stats.ttest_ind(x[y == 1], x[y == 0], equal_var=True).pvalue
                np.testing.assert_allclose(actual_w, reference_w, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(actual_t, reference_t, rtol=1e-10, atol=1e-12)
                max_wrs = max(max_wrs, float(abs(actual_w - reference_w)))
                max_t = max(max_t, float(abs(actual_t - reference_t)))
                complement = observed(prepared, 1 - y)
                np.testing.assert_allclose([actual_w, actual_t], complement, rtol=1e-10, atol=1e-12)
                # Verify the moment update against explicitly materialized labels.
                flips = rng.random((7, n)) < 0.2
                explicit = np.logical_xor(y, flips).astype(np.int64)
                incremental = y @ prepared["features"] + flips @ ((1 - 2 * y)[:, None] * prepared["features"])
                np.testing.assert_allclose(incremental, explicit @ prepared["features"], atol=1e-10)
                comparisons += 1
    result = {"comparisons_per_test": comparisons, "max_absolute_error_wrs": max_wrs, "max_absolute_error_t": max_t, "label_complement_and_moment_updates": "passed"}
    write_json(out / "kernel_checks.json", result)
    print("Kernel checks:", json.dumps(result), flush=True)
    return result


def protocol(args):
    return {
        "title": "Known-truth and matched-allocation validation of conditional SPVC",
        "master_seed": MASTER_SEED,
        "alpha": ALPHA,
        "uniform_further_flip_probability": Q,
        "descriptive_stability_cutoff": STABILITY_CUTOFF,
        "known_truth": {
            "sample_sizes": [500, 2000], "clean_class_fractions": [0.5, 0.1, 0.03],
            "signal_noncentralities": [0.0, 2.5, 4.0], "replicates_per_cell": args.r_per_cell,
            "inner_draws": args.k_known,
            "outcome_model": "X=(2Z-1)*Delta/2+Normal(0,1), Delta=lambda/sqrt(N*pi*(1-pi)); fixed clean class counts",
            "mechanisms": list(MECHANISMS),
            "differential_errors": "w=.1+.9*expit(-2*(2Z-1)*X); e=.05*w/mean(w within true class); conditional independent Bernoulli errors",
            "expected_original_error_rate_per_true_class": {"clean": 0, "uniform_error": 0.05, "differential_error": 0.05},
            "common_random_numbers": "Three mechanisms share clean data. Uniform and differential errors use the same uniforms. Perturbation streams are independent by mechanism.",
            "spvc_evaluated_when": "At least one observed-label test has p<=.05; summaries for each test condition on that test being initially significant.",
        },
        "allocation_stress_test": {
            "n": 500, "positive_count": 250, "lambda": 2.5,
            "accepted_datasets": args.paired_n, "acceptance_band_original_wrs_p": [0.01, 0.02],
            "inner_draws": args.k_paired, "high_probability": 0.15, "high_probability_count_per_class": 50,
            "remaining_probabilities": 0, "allocations": list(ALLOCATIONS),
            "influence": "h=sign(sum(Y*a))*(2Y-1)*a, a=pooled rank-(N+1)/2; adverse selects largest h within each class, favorable smallest, random uniformly selects 50/class",
            "coupling": "The same Bernoulli draws for 50 risk slots per class are used across allocations, matching realized directional counts in every coupled perturbation.",
            "selection": "First requested number of datasets meeting original-p band; no selection by resulting SPVC.",
        },
        "tests": {"wrs": "two-sided, average-rank tie correction, normal approximation, no continuity correction", "t": "two-sided pooled equal-variance Student t, df=N-2"},
        "invalid_configurations": "Count and abort if encountered; never silently discard or score as nonsignificant.",
        "rounding": "Machine precision in reusable CSV files; manuscript percentages should normally use one decimal.",
        "uncertainty": "Wilson intervals for proportions over independent datasets; inner Monte Carlo uncertainty is distinct. Stability cutoff is descriptive and has finite-K uncertainty.",
        "software": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "interpretation": "Synthetic conditional-sensitivity validation; not calibration of COM/Wine error probabilities, truth probability, or independent reannotation prediction.",
    }


def run_known_truth(args, out):
    fields = ["cell", "replicate", "n", "clean_fraction", "lambda", "delta", "mechanism", "observed_n1", "actual_errors_0_to_1", "actual_errors_1_to_0", "expected_errors_0_to_1", "expected_errors_1_to_0", "p_clean_wrs", "p_clean_t", "p_observed_wrs", "p_observed_t", "k", "successes_wrs", "successes_t", "spvc_wrs", "spvc_t", "spvc_wrs_approx", "invalid_wrs", "invalid_t"]
    start = time.monotonic()
    with (out / "known_truth.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for cell, (n, fraction, signal) in enumerate(itertools.product((500, 2000), (0.5, 0.1, 0.03), (0.0, 2.5, 4.0))):
            n1 = int(round(n * fraction))
            delta = signal / math.sqrt(n * fraction * (1 - fraction))
            evaluated = 0
            for rep in range(args.r_per_cell):
                data_rng = generator(1, cell, rep)
                z = np.zeros(n, dtype=np.int64)
                z[:n1] = 1
                data_rng.shuffle(z)
                x = (2 * z - 1) * delta / 2 + data_rng.normal(size=n)
                prepared = prepare(x)
                clean_w, clean_t = observed(prepared, z)
                error_u = generator(2, cell, rep).random(n)
                for mechanism_id, mechanism in enumerate(MECHANISMS):
                    errors = error_probabilities(x, z, mechanism)
                    corrupted = error_u < errors
                    y = np.logical_xor(z, corrupted).astype(np.int64)
                    pw, pt = observed(prepared, y)
                    row = dict(cell=cell, replicate=rep, n=n, clean_fraction=fraction, **{"lambda": signal}, delta=delta, mechanism=mechanism,
                               observed_n1=int(y.sum()), actual_errors_0_to_1=int(np.sum(corrupted & (z == 0))), actual_errors_1_to_0=int(np.sum(corrupted & (z == 1))),
                               expected_errors_0_to_1=float(errors[z == 0].sum()), expected_errors_1_to_0=float(errors[z == 1].sum()),
                               p_clean_wrs=float(clean_w), p_clean_t=float(clean_t), p_observed_wrs=float(pw), p_observed_t=float(pt),
                               k=0, successes_wrs="", successes_t="", spvc_wrs="", spvc_t="", spvc_wrs_approx=uniform_wrs_approximation(prepared, y), invalid_wrs=0, invalid_t=0)
                    if min(pw, pt) <= ALPHA:
                        successes, invalid = mc_uniform(prepared, y, args.k_known, generator(3, cell, rep, mechanism_id))
                        row.update(k=args.k_known, successes_wrs=int(successes[0]), successes_t=int(successes[1]),
                                   spvc_wrs=float(successes[0] / args.k_known), spvc_t=float(successes[1] / args.k_known),
                                   invalid_wrs=int(invalid[0]), invalid_t=int(invalid[1]))
                        evaluated += 1
                    writer.writerow(row)
            handle.flush()
            print(f"Known truth {cell+1}/18: N={n}, pi={fraction}, lambda={signal}; {evaluated} perturbation ensembles; elapsed {time.monotonic()-start:.1f}s", flush=True)


def run_paired(args, out):
    n = 500
    fraction = 0.5
    signal = 2.5
    delta = signal / math.sqrt(n * fraction * (1 - fraction))
    fields = ["accepted_id", "generation_attempt", "allocation", "n", "n1", "p_observed_wrs", "p_observed_t", "expected_flips_0_to_1", "expected_flips_1_to_0", "k", "successes_wrs", "successes_t", "spvc_wrs", "spvc_t", "invalid_wrs", "invalid_t"]
    accepted = attempts = 0
    dataset_x, dataset_y, allocation_indices = [], [], []
    start = time.monotonic()
    with (out / "paired_allocations.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        while accepted < args.paired_n:
            attempts += 1
            rng = generator(10, attempts)
            y = np.zeros(n, dtype=np.int64)
            y[:250] = 1
            rng.shuffle(y)
            x = (2 * y - 1) * delta / 2 + rng.normal(size=n)
            prepared = prepare(x)
            pw, pt = observed(prepared, y)
            if not (0.01 <= pw <= 0.02):
                continue
            base = y @ prepared["features"]
            signed_influence = np.sign(base[1]) * (2 * y - 1) * prepared["a"]
            selected = {name: [] for name in ALLOCATIONS}
            for group in (0, 1):
                group_indices = np.flatnonzero(y == group)
                order = group_indices[np.argsort(signed_influence[group_indices], kind="stable")]
                selected["adverse"].extend(order[-50:].tolist())
                selected["favorable"].extend(order[:50].tolist())
                selected["random"].extend(generator(11, attempts, group).choice(group_indices, 50, replace=False).tolist())
            weights = {}
            for name, indices in selected.items():
                indices = np.array(indices, dtype=np.int64)
                assert np.sum(y[indices] == 0) == np.sum(y[indices] == 1) == 50
                weights[name] = (1 - 2 * y[indices])[:, None] * prepared["features"][indices]
            counts = {name: np.zeros(2, dtype=np.int64) for name in ALLOCATIONS}
            rng = generator(12, attempts)
            for start_k in range(0, args.k_paired, 512):
                k = min(512, args.k_paired - start_k)
                flips = (rng.random((k, 100), dtype=np.float32) < 0.15).astype(np.float64)
                reference_n1 = None
                for name in ALLOCATIONS:
                    moments = base + flips @ weights[name]
                    if reference_n1 is None:
                        reference_n1 = moments[:, 0]
                    else:
                        np.testing.assert_array_equal(moments[:, 0], reference_n1)
                    ppw, ppt = pvalues_from_moments(moments, prepared)
                    if not (np.isfinite(ppw).all() and np.isfinite(ppt).all()):
                        raise RuntimeError("Undefined paired configuration; no summary produced")
                    counts[name] += [np.sum(ppw <= ALPHA), np.sum(ppt <= ALPHA)]
            for name in ALLOCATIONS:
                writer.writerow(dict(accepted_id=accepted, generation_attempt=attempts, allocation=name, n=n, n1=250,
                                     p_observed_wrs=float(pw), p_observed_t=float(pt), expected_flips_0_to_1=7.5, expected_flips_1_to_0=7.5,
                                     k=args.k_paired, successes_wrs=int(counts[name][0]), successes_t=int(counts[name][1]),
                                     spvc_wrs=float(counts[name][0] / args.k_paired), spvc_t=float(counts[name][1] / args.k_paired), invalid_wrs=0, invalid_t=0))
            dataset_x.append(x)
            dataset_y.append(y)
            allocation_indices.append([selected[name] for name in ALLOCATIONS])
            accepted += 1
            if accepted % 25 == 0 or accepted == args.paired_n:
                handle.flush()
                print(f"Paired allocations: accepted {accepted}/{attempts} generated; elapsed {time.monotonic()-start:.1f}s", flush=True)
    np.savez_compressed(out / "paired_datasets.npz", x=np.array(dataset_x), y=np.array(dataset_y), high_risk_indices=np.array(allocation_indices), allocation_names=np.array(ALLOCATIONS))
    write_json(out / "paired_selection.json", {"generated": attempts, "accepted": accepted, "acceptance_band": [0.01, 0.02], "selection_used_spvc": False})


def load_csv(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for name, value in list(row.items()):
            if name in ("mechanism", "allocation"):
                continue
            row[name] = float(value) if value != "" else np.nan
    return rows


def summarize(out):
    rows = load_csv(out / "known_truth.csv")
    paired = load_csv(out / "paired_allocations.csv")
    summary_rows = []
    for key in sorted({(r["n"], r["clean_fraction"], r["lambda"], r["mechanism"]) for r in rows}):
        group = [r for r in rows if (r["n"], r["clean_fraction"], r["lambda"], r["mechanism"]) == key]
        for test in ("wrs", "t"):
            total = len(group)
            clean_reject = sum(r[f"p_clean_{test}"] <= ALPHA for r in group)
            original_reject = sum(r[f"p_observed_{test}"] <= ALPHA for r in group)
            stable_reject = sum(r[f"p_observed_{test}"] <= ALPHA and r[f"spvc_{test}"] >= STABILITY_CUTOFF for r in group)
            mc_intervals = [wilson(int(r[f"successes_{test}"]), int(r["k"])) for r in group if r[f"p_observed_{test}"] <= ALPHA]
            agreement = sum((r[f"p_clean_{test}"] <= ALPHA) == (r[f"p_observed_{test}"] <= ALPHA) for r in group)
            initially_significant = [r[f"spvc_{test}"] for r in group if r[f"p_observed_{test}"] <= ALPHA]
            q = quantiles(initially_significant)
            original_ci, stable_ci = wilson(original_reject, total), wilson(stable_reject, total)
            summary_rows.append(dict(n=int(key[0]), clean_fraction=key[1], **{"lambda": key[2]}, mechanism=key[3], test=test, datasets=total,
                                     clean_rejections=clean_reject, original_rejections=original_reject, stable_rejections=stable_reject,
                                     original_rate=original_reject / total, original_ci_low=original_ci[0], original_ci_high=original_ci[1],
                                     stable_rate=stable_reject / total, stable_ci_low=stable_ci[0], stable_ci_high=stable_ci[1],
                                     mc_lower_bound_above_stability_cutoff=sum(lo >= STABILITY_CUTOFF for lo, hi in mc_intervals),
                                     mc_intervals_straddling_stability_cutoff=sum(lo < STABILITY_CUTOFF <= hi for lo, hi in mc_intervals),
                                     clean_decision_agreement=agreement / total, initially_significant_spvc_median=q["median"],
                                     initially_significant_spvc_q25=q["q25"], initially_significant_spvc_q75=q["q75"],
                                     mean_realized_error_rate=np.mean([(r["actual_errors_0_to_1"] + r["actual_errors_1_to_0"]) / r["n"] for r in group])))
    with (out / "operating_characteristics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    eligible = [r for r in rows if r["p_observed_wrs"] <= ALPHA]
    errors = np.array([r["spvc_wrs"] - r["spvc_wrs_approx"] for r in eligible])
    observed_s = np.array([r["spvc_wrs"] for r in eligible])
    approx_s = np.array([r["spvc_wrs_approx"] for r in eligible])
    approximation = {"initially_significant_wrs_analyses": len(eligible), "mean_absolute_error": float(np.abs(errors).mean()),
                     "median_absolute_error": float(np.median(np.abs(errors))), "q95_absolute_error": float(np.quantile(np.abs(errors), .95)),
                     "max_absolute_error": float(np.abs(errors).max()), "mean_signed_error_mc_minus_approx": float(errors.mean()),
                     "pearson_correlation": float(np.corrcoef(observed_s, approx_s)[0, 1]),
                     "rmse": float(np.sqrt(np.mean(errors ** 2))), "by_sample_size_and_prevalence": []}
    for n, pi in itertools.product((500, 2000), (0.5, 0.1, 0.03)):
        subset = [r for r in eligible if r["n"] == n and r["clean_fraction"] == pi]
        diffs = np.array([r["spvc_wrs"] - r["spvc_wrs_approx"] for r in subset])
        approximation["by_sample_size_and_prevalence"].append(dict(n=n, clean_fraction=pi, analyses=len(subset), mae=float(np.abs(diffs).mean()), q95_absolute_error=float(np.quantile(np.abs(diffs), .95))))
    approximation["additional_descriptive_p_band_checks"] = []
    for lo, hi in ((0.001, 0.05), (0.005, 0.05)):
        subset = [r for r in eligible if lo < r["p_observed_wrs"] <= hi]
        diffs = np.array([r["spvc_wrs"] - r["spvc_wrs_approx"] for r in subset])
        approximation["additional_descriptive_p_band_checks"].append(dict(p_lower_exclusive=lo, p_upper_inclusive=hi, analyses=len(subset), mae=float(np.abs(diffs).mean()), q95_absolute_error=float(np.quantile(np.abs(diffs), .95))))
    write_json(out / "uniform_approximation_summary.json", approximation)

    paired_summary = {}
    for test in ("wrs", "t"):
        paired_summary[test] = {name: quantiles([r[f"spvc_{test}"] for r in paired if r["allocation"] == name]) for name in ALLOCATIONS}
        by_id = {}
        for r in paired:
            by_id.setdefault(int(r["accepted_id"]), {})[r["allocation"]] = r[f"spvc_{test}"]
        paired_summary[test]["favorable_minus_adverse"] = quantiles([s["favorable"] - s["adverse"] for s in by_id.values()])
        paired_summary[test]["random_minus_adverse"] = quantiles([s["random"] - s["adverse"] for s in by_id.values()])
        paired_summary[test]["original_p"] = quantiles([r[f"p_observed_{test}"] for r in paired if r["allocation"] == "random"])
        paired_summary[test]["originally_significant"] = sum(r[f"p_observed_{test}"] <= ALPHA for r in paired if r["allocation"] == "random")
    write_json(out / "paired_summary.json", paired_summary)
    print("Uniform approximation:", json.dumps(approximation), flush=True)
    print("Paired summary:", json.dumps(paired_summary), flush=True)
    return rows, paired, summary_rows, approximation, paired_summary


def make_figures(out, rows, paired, summaries):
    os.environ.setdefault("MPLCONFIGDIR", str(out / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none"})
    colors = ["#546E7A", "#287D8E", "#B74646"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    ax = axes[0]
    for j, mechanism in enumerate(MECHANISMS):
        row = next(s for s in summaries if s["n"] == 2000 and s["clean_fraction"] == .5 and s["lambda"] == 0 and s["mechanism"] == mechanism and s["test"] == "wrs")
        for offset, field, color, label in [(-.18, "original", "#8FA5AE", "Original p ≤ .05"), (.18, "stable", "#224B63", "Also estimated SPVC ≥ .95")]:
            value = row[field + "_rate"]
            low, high = row[field + "_ci_low"], row[field + "_ci_high"]
            ax.bar(j + offset, value * 100, width=.32, color=color, label=label if j == 0 else None)
            ax.errorbar(j + offset, value * 100, yerr=[[100 * (value-low)], [100 * (high-value)]], color="#263238", capsize=2, lw=1)
    ax.set(xticks=range(3), xticklabels=["Clean", "Uniform\nerrors", "Differential\nerrors"], ylim=(0, 105), ylabel="Datasets meeting criterion (%)", title="A  Clean-label null, N = 2,000\nBalanced clean classes; 200 datasets")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax = axes[1]
    subset = [r for r in rows if r["p_observed_wrs"] <= ALPHA]
    ax.scatter([100*r["spvc_wrs_approx"] for r in subset], [100*r["spvc_wrs"] for r in subset], s=5, alpha=.14, rasterized=True, color="#287D8E")
    ax.plot([0, 100], [0, 100], color="#263238", lw=1, ls="--")
    ax.set(xlim=(0, 101), ylim=(0, 101), xlabel="Normal approximation (%)", ylabel="Monte Carlo SPVC (%)", title="B  Uniform further flips\nInitially significant WRS analyses")
    ax = axes[2]
    data = [[r["spvc_wrs"]*100 for r in paired if r["allocation"] == name] for name in ALLOCATIONS]
    ax.plot(np.arange(1, 4), np.array(data), color="#9CB0BB", alpha=.12, lw=.5, zorder=0)
    ax.boxplot(data, tick_labels=["Adverse", "Random", "Favorable"], widths=.45, showfliers=False, medianprops={"color":"#B74646", "linewidth":1.5})
    ax.set(ylim=(-2, 104), ylabel="SPVC (%)", title="C  Same data and flip-count distributions\nOriginal WRS p between .01 and .02")
    fig.savefig(out / "validation_figure.png", dpi=200)
    fig.savefig(out / "validation_figure.svg")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=True, sharey=True, constrained_layout=True)
    for row_i, n in enumerate((500, 2000)):
        for col_i, pi in enumerate((.5, .1, .03)):
            ax = axes[row_i, col_i]
            for mechanism, color in zip(MECHANISMS, colors):
                subset = sorted([s for s in summaries if s["n"] == n and s["clean_fraction"] == pi and s["mechanism"] == mechanism and s["test"] == "wrs"], key=lambda s:s["lambda"])
                signal = [s["lambda"] for s in subset]
                ax.plot(signal, [100*s["original_rate"] for s in subset], ls="--", marker="o", ms=4, color=color, alpha=.7)
                ax.plot(signal, [100*s["stable_rate"] for s in subset], marker="s", ms=4, color=color, label=mechanism.replace("_", " "))
            ax.set(title=f"N = {n:,}; clean minority = {pi:.0%}", ylim=(-2, 102), xticks=[0, 2.5, 4])
            if row_i == 1:
                ax.set_xlabel("Signal noncentrality λ")
            if col_i == 0:
                ax.set_ylabel("Datasets meeting criterion (%)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("WRS operating characteristics: dashed = original significance; solid = also estimated SPVC ≥ .95")
    fig.savefig(out / "operating_characteristics_figure.png", dpi=200)
    fig.savefig(out / "operating_characteristics_figure.svg")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--mode", choices=("check", "benchmark", "run", "summarize"), default="run")
    parser.add_argument("--r-per-cell", type=int, default=200)
    parser.add_argument("--k-known", type=int, default=2000)
    parser.add_argument("--paired-n", type=int, default=150)
    parser.add_argument("--k-paired", type=int, default=5000)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("check", "benchmark", "run"):
        kernel_checks(args.out_dir)
    if args.mode == "check":
        return
    if args.mode == "benchmark":
        rng = generator(1000)
        x = rng.normal(size=2000)
        y = np.r_[np.zeros(1000, dtype=np.int64), np.ones(1000, dtype=np.int64)]
        prepared = prepare(x)
        start = time.monotonic()
        for _ in range(10):
            mc_uniform(prepared, y, 2000, rng)
        elapsed = time.monotonic() - start
        print(f"Benchmark: 40 million Bernoulli draws plus both tests in {elapsed:.3f}s", flush=True)
        return
    if args.mode == "run":
        write_json(args.out_dir / "protocol.json", protocol(args))
        start = time.monotonic()
        run_known_truth(args, args.out_dir)
        run_paired(args, args.out_dir)
        write_json(args.out_dir / "run_metadata.json", {"completed": True, "elapsed_seconds": time.monotonic()-start, "argv": sys.argv})
    rows, paired, summaries, _, _ = summarize(args.out_dir)
    make_figures(args.out_dir, rows, paired, summaries)


if __name__ == "__main__":
    main()
