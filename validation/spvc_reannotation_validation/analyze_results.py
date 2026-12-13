#!/usr/bin/env python3
"""Analyze the independently specified CIFAR-10H reannotation experiment.

Reads only the simulation's predictions.csv, never raw annotation panels.
Primary: split 0, N=250, WRS, reference p<=.05. The pooled per-analysis mean
is the estimand; its uncertainty resamples entire cohorts and keeps all
tasks/features together. Secondary N=100/500 analyses resample master blocks.

The finite-Monte-Carlo Brier correction assumes that forecast and target
ensembles use independent random streams. Forecast models may be coupled.

Example:
  OPENBLAS_NUM_THREADS=1 python analyze_results.py

Required packages: NumPy, pandas, Matplotlib.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd


MODELS = ("full", "classmean", "uniform", "shuffle")
BASELINES = ("classmean", "shuffle", "uniform")
MODEL_LABELS = {
    "full": "Sample-specific",
    "classmean": "Class means",
    "uniform": "Uniform",
    "shuffle": "Within-class shuffle",
}
FEATURE_LABELS = {
    "brightness": "Brightness",
    "contrast": "Contrast",
    "edge_energy": "Edge energy",
}
ALPHA = 0.05
NEAR_LOWER = 0.001
DEFAULT_SEED = 2026110107
IDENTIFIERS = ("split", "n", "block", "cohort", "task", "feature", "test")


def rng_for(seed, name):
    digest = hashlib.sha256(name.encode("utf-8")).digest()
    words = np.frombuffer(digest[:16], dtype="<u4").astype(np.uint32)
    return np.random.default_rng(np.random.SeedSequence([seed, *map(int, words)]))


def finite_or_none(value):
    value = float(value)
    return value if np.isfinite(value) else None


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return finite_or_none(value)
    return value


def load_predictions(path):
    data = pd.read_csv(path)
    required = set(IDENTIFIERS) | {"p_original", "n1", "k", "target", *MODELS}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Missing required prediction columns: {missing}")
    if data.empty:
        raise ValueError("The prediction file is empty")
    for name in ("split", "n", "n1", "k"):
        converted = pd.to_numeric(data[name], errors="raise")
        if not np.isfinite(converted).all() or not np.equal(converted, np.round(converted)).all():
            raise ValueError(f"{name} must contain finite integers")
        data[name] = converted.astype(np.int64)
    for name in ("p_original", "target", *MODELS):
        data[name] = pd.to_numeric(data[name], errors="raise")
        values = data[name].to_numpy(dtype=float)
        if not (np.isfinite(values).all() and np.all((values >= 0) & (values <= 1))):
            raise ValueError(f"{name} must contain finite probabilities in [0,1]")
    if (data["k"] <= 1).any():
        raise ValueError("k must exceed one for the Monte Carlo Brier correction")
    if not ((data["n1"] > 0) & (data["n1"] < data["n"])).all():
        raise ValueError("Reference rows must contain two nonempty groups")
    data["test"] = data["test"].astype(str).str.lower().replace({
        "t-test": "t", "t_test": "t", "ttest": "t", "student_t": "t",
        "mannwhitneyu": "wrs", "wilcoxon": "wrs",
    })
    for name in ("block", "cohort", "task", "feature"):
        data[name] = data[name].astype(str)
    if "task_name" not in data:
        data["task_name"] = data["task"]
    data["task_name"] = data["task_name"].astype(str)
    duplicates = data.duplicated(list(IDENTIFIERS), keep=False)
    if duplicates.any():
        examples = data.loc[duplicates, list(IDENTIFIERS)].head(8).to_dict("records")
        raise ValueError(f"Duplicate prediction cases: {examples}")
    return data


def add_scores(data):
    """The target enters linearly; only forecast quadratic MC bias is removed."""
    data = data.copy()
    t = data["target"].to_numpy(dtype=float)
    k = data["k"].to_numpy(dtype=float)
    for model in MODELS:
        r = data[model].to_numpy(dtype=float)
        raw = r * r - 2 * r * t + t
        correction = r * (1 - r) / (k - 1)
        data[f"brier_raw__{model}"] = raw
        data[f"brier_correction__{model}"] = correction
        data[f"brier__{model}"] = raw - correction
        data[f"mae__{model}"] = np.abs(r - t)
    for baseline in BASELINES:
        data[f"brier_gain__{baseline}"] = data[f"brier__{baseline}"] - data["brier__full"]
        data[f"mae_gain__{baseline}"] = data[f"mae__{baseline}"] - data["mae__full"]
    return data


def cluster_labels(data, unit):
    # Including block prevents collisions when cohort numbers restart per block.
    if unit == "cohort":
        return data["block"].astype(str) + "/" + data["cohort"].astype(str)
    if unit == "block":
        return data["block"].astype(str)
    raise ValueError(f"Unknown cluster unit: {unit}")


class ClusterBootstrap:
    """Cached paired cluster draws; empty eligible clusters remain in the design."""
    def __init__(self, repetitions=5000, seed=DEFAULT_SEED):
        self.repetitions = repetitions
        self.seed = seed
        self.weights = {}

    def draw_weights(self, universe, seed_key):
        universe = tuple(universe)
        key = (seed_key, universe)
        if key not in self.weights:
            count = len(universe)
            if count == 0:
                raise ValueError("An empty cluster universe cannot be bootstrapped")
            rng = rng_for(self.seed, seed_key + "|" + "|".join(universe))
            self.weights[key] = rng.multinomial(count, np.full(count, 1 / count), size=self.repetitions)
        return self.weights[key]

    def evaluate(self, values, labels, universe, seed_key):
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            values = values[:, None]
        if values.shape[0] != len(labels):
            raise ValueError("Values and cluster labels have different row counts")
        universe = tuple(sorted(set(map(str, universe))))
        mapping = {name: i for i, name in enumerate(universe)}
        index = np.array([mapping[str(label)] for label in labels], dtype=int)
        count = np.bincount(index, minlength=len(universe)).astype(float)
        total = np.zeros((len(universe), values.shape[1]), dtype=float)
        np.add.at(total, index, values)
        active = int(np.count_nonzero(count))
        if len(values) == 0:
            return dict(mean=np.full(values.shape[1], np.nan), low=np.full(values.shape[1], np.nan), high=np.full(values.shape[1], np.nan), active_clusters=0, valid_replicates=0)
        weights = self.draw_weights(universe, seed_key)
        denominators = weights @ count
        valid = denominators > 0
        sampled = (weights[valid] @ total) / denominators[valid, None]
        # An interval from only one contributing cluster is not an informative
        # estimate of between-cluster uncertainty, even if other clusters are empty.
        if active >= 2 and sampled.shape[0] >= 100:
            low, high = np.quantile(sampled, [0.025, 0.975], axis=0)
        else:
            low = high = np.full(values.shape[1], np.nan)
        return dict(mean=values.mean(axis=0), low=low, high=high, active_clusters=active, valid_replicates=int(np.sum(valid)))


def subset_population(base, selection):
    if selection == "significant":
        return base.loc[base["p_original"] <= ALPHA]
    if selection == "near_threshold":
        return base.loc[(base["p_original"] > NEAR_LOWER) & (base["p_original"] <= ALPHA)]
    if selection == "all":
        return base
    raise ValueError(selection)


def metric_names():
    names = ["target"]
    for model in MODELS:
        names.extend((f"brier__{model}", f"brier_raw__{model}", f"brier_correction__{model}", f"mae__{model}", model))
    for baseline in BASELINES:
        names.extend((f"brier_gain__{baseline}", f"mae_gain__{baseline}"))
    return names


def summarize_subset(base, selected, bootstrap, label, selection, feature=None, task=None):
    if base.empty:
        raise ValueError("A summary requires a nonempty design population")
    split_values = base["split"].unique()
    n_values = base["n"].unique()
    test_values = base["test"].unique()
    if not (len(split_values) == len(n_values) == len(test_values) == 1):
        raise ValueError("Each summary must use a single split, sample size and test")
    split, n, test = int(split_values[0]), int(n_values[0]), str(test_values[0])
    unit = "cohort" if n == 250 else "block"
    universe = sorted(cluster_labels(base, unit).unique())
    labels = cluster_labels(selected, unit).to_numpy()
    fields = metric_names()
    stats = bootstrap.evaluate(selected[fields].to_numpy(dtype=float), labels, universe, f"split={split}|n={n}|unit={unit}")
    lookup = {name: i for i, name in enumerate(fields)}

    def metric(name):
        i = lookup[name]
        return {"mean": finite_or_none(stats["mean"][i]), "ci95": [finite_or_none(stats["low"][i]), finite_or_none(stats["high"][i])]}

    output = {
        "analysis": label, "split": split, "n": n, "test": test,
        "selection": selection, "feature": feature, "task": task,
        "cases": len(selected), "design_cases": len(base),
        "cluster_unit": unit, "design_clusters": len(universe),
        "active_clusters": stats["active_clusters"],
        "bootstrap_repetitions": bootstrap.repetitions,
        "valid_bootstrap_repetitions": stats["valid_replicates"],
        "weighting": "Pooled per-analysis means; whole-cluster resampling with a resampled row-count denominator",
        "uncertainty_scope": "Conditional on the selected reference, estimation and evaluation panels; does not resample annotation workers or refit probabilities",
        "target_retention": metric("target"),
        "models": {}, "comparisons": {},
    }
    for model in MODELS:
        output["models"][model] = {
            "brier": metric(f"brier__{model}"),
            "brier_uncorrected": metric(f"brier_raw__{model}"),
            "brier_mc_bias_removed": metric(f"brier_correction__{model}"),
            "mae": metric(f"mae__{model}"),
            "predicted_retention": metric(model),
        }
    for baseline in BASELINES:
        output["comparisons"][baseline] = {
            "definition": "Baseline minus full; positive values favor the sample-specific model",
            "brier_gain": metric(f"brier_gain__{baseline}"),
            "mae_gain": metric(f"mae_gain__{baseline}"),
        }
    return output


def summary_to_rows(summary):
    rows = []
    for model in MODELS:
        models = summary["models"][model]
        row = {key: summary[key] for key in ("analysis", "split", "n", "test", "selection", "feature", "task", "cases", "design_cases", "cluster_unit", "design_clusters", "active_clusters", "valid_bootstrap_repetitions")}
        row["model"] = model
        row["mean_target_retention"] = summary["target_retention"]["mean"]
        for name in ("brier", "brier_uncorrected", "brier_mc_bias_removed", "mae", "predicted_retention"):
            row[name] = models[name]["mean"]
            row[name + "_ci_low"], row[name + "_ci_high"] = models[name]["ci95"]
        for name in ("brier_gain", "mae_gain"):
            if model in BASELINES:
                value = summary["comparisons"][model][name]
                row[name + "_baseline_minus_full"] = value["mean"]
                row[name + "_ci_low"], row[name + "_ci_high"] = value["ci95"]
            else:
                row[name + "_baseline_minus_full"] = None
                row[name + "_ci_low"] = row[name + "_ci_high"] = None
        rows.append(row)
    return rows


def calibration_summary(base, primary, bootstrap):
    universe = sorted(cluster_labels(base, "cohort").unique())
    bins = np.linspace(0, 1, 11)
    output = {"bin_edges": bins.tolist(), "binning": "Fixed deciles of predicted retention; membership is fixed during the conditional cohort bootstrap", "models": {}}
    for model in MODELS:
        membership = np.minimum(np.searchsorted(bins, primary[model].to_numpy(), side="right") - 1, 9)
        model_rows = []
        for bin_id in range(10):
            group = primary.loc[membership == bin_id]
            if group.empty:
                continue
            stats = bootstrap.evaluate(group[[model, "target"]].to_numpy(dtype=float), cluster_labels(group, "cohort").to_numpy(), universe, "split=0|n=250|unit=cohort")
            model_rows.append({
                "bin": bin_id, "lower": bins[bin_id], "upper": bins[bin_id + 1],
                "cases": len(group), "active_cohorts": stats["active_clusters"],
                "mean_prediction": stats["mean"][0], "mean_target": stats["mean"][1],
                "target_ci95": [stats["low"][1], stats["high"][1]],
                "valid_bootstrap_repetitions": stats["valid_replicates"],
            })
        output["models"][model] = model_rows
    return output


def repeated_split_summary(primary, repeated):
    summaries = [primary, *repeated]
    result = {
        "interpretation": "Descriptive sensitivity to prespecified worker partitions; partitions overlap in annotations and items and are not independent replications",
        "splits": [s["split"] for s in summaries],
        "comparisons": {},
    }
    for baseline in BASELINES:
        gains = [s["comparisons"][baseline]["brier_gain"]["mean"] for s in summaries]
        valid = [g for g in gains if g is not None]
        result["comparisons"][baseline] = {
            "brier_gains_by_split": dict(zip((str(s["split"]) for s in summaries), gains)),
            "minimum_gain": min(valid) if valid else None,
            "maximum_gain": max(valid) if valid else None,
            "positive_splits": sum(g > 0 for g in valid),
            "evaluated_splits": len(valid),
        }
    return result


def compute_summaries(data, bootstrap, expected_primary_cohorts):
    base = data.loc[(data["split"] == 0) & (data["n"] == 250) & (data["test"] == "wrs")]
    if base.empty:
        raise ValueError("Primary split 0, N=250, WRS rows are absent")
    actual_cohorts = cluster_labels(base, "cohort").nunique()
    if expected_primary_cohorts and actual_cohorts != expected_primary_cohorts:
        raise ValueError(f"Expected {expected_primary_cohorts} primary cohorts, found {actual_cohorts}; input may be incomplete")
    primary_rows = subset_population(base, "significant")
    primary = summarize_subset(base, primary_rows, bootstrap, "primary", "significant")
    all_summaries = [primary]
    secondary = []
    for n in (100, 250, 500):
        for test in ("wrs", "t"):
            selected_base = data.loc[(data["split"] == 0) & (data["n"] == n) & (data["test"] == test)]
            if selected_base.empty:
                continue
            for selection in ("significant", "near_threshold", "all"):
                if (n, test, selection) == (250, "wrs", "significant"):
                    continue
                label = f"secondary_n{n}_{test}_{selection}"
                item = summarize_subset(selected_base, subset_population(selected_base, selection), bootstrap, label, selection)
                secondary.append(item)
                all_summaries.append(item)
    by_feature = []
    for feature in sorted(base["feature"].unique()):
        selected = primary_rows.loc[primary_rows["feature"] == feature]
        item = summarize_subset(base, selected, bootstrap, "primary_feature_" + feature, "significant", feature=feature)
        by_feature.append(item)
        all_summaries.append(item)
    by_task = []
    for task in sorted(base["task"].unique(), key=lambda x: (not str(x).isdigit(), int(x) if str(x).isdigit() else str(x))):
        selected = primary_rows.loc[primary_rows["task"] == task]
        task_names = base.loc[base["task"] == task, "task_name"].unique()
        item = summarize_subset(base, selected, bootstrap, "primary_task_" + task, "significant", task=task)
        item["task_name"] = str(task_names[0]) if len(task_names) == 1 else "/".join(map(str, task_names))
        by_task.append(item)
        all_summaries.append(item)
    repeated = []
    for split in sorted(data["split"].unique()):
        if split == 0:
            continue
        selected_base = data.loc[(data["split"] == split) & (data["n"] == 250) & (data["test"] == "wrs")]
        if selected_base.empty:
            continue
        item = summarize_subset(selected_base, subset_population(selected_base, "significant"), bootstrap, f"worker_partition_{split}", "significant")
        repeated.append(item)
        all_summaries.append(item)
    calibration = calibration_summary(base, primary_rows, bootstrap)
    known_columns = set(IDENTIFIERS) | {"task_name", "p_original", "n1", "k", "target", *MODELS}
    invalid_summary = {}
    for column in data.columns:
        if column.startswith("invalid_"):
            values = pd.to_numeric(data[column], errors="raise")
            invalid_summary[column] = {"sum_across_analysis_rows": float(values.sum()), "maximum_in_one_row": float(values.max())}
    result = {
        "methodology": {
            "primary": "split=0, N=250, WRS, reference p<=.05",
            "primary_weighting": "Every eligible analysis row has equal weight; tasks and features within cohorts are kept paired in resampling",
            "near_threshold_band": "0.001 < reference p <= 0.05",
            "brier_raw": "r*r - 2*r*target + target",
            "brier_mc_bias_removed": "r*(1-r)/(k-1)",
            "brier_mc_independence_requirement": "Forecast Monte Carlo estimates must be independent of target Monte Carlo estimates; coupling forecast models to each other is permitted",
            "brier_gain": "Corrected baseline score minus corrected full-model score; positive favors the full model",
            "mae": "abs(forecast-target); descriptive and not corrected for finite forecast or target Monte Carlo noise",
            "bootstrap": "Percentile paired bootstrap, whole N250 cohorts or N100/N500 master blocks, with random row-count denominators; all original design clusters remain eligible for resampling even if none of their analyses pass selection",
            "bootstrap_repetitions": bootstrap.repetitions,
            "bootstrap_seed": bootstrap.seed,
            "conditional_inference": "Intervals condition on the selected annotation panels and fitted probabilities. Worker uncertainty is analyzed separately by the simulation owner.",
            "repeated_partitions": "Prespecified sensitivity checks, not independent replications; no pooled confidence interval across partitions",
            "undefined_events": "As specified upstream, a non-estimable test does not meet the event of a valid significant result; input forecasts retain these events in their denominators",
            "calibration_intervals": "Pointwise conditional cohort-bootstrap intervals, with prediction-bin membership held fixed",
            "no_multiplicity_claim": "Performance summaries do not assert scientific discoveries among the many measured class-feature associations",
        },
        "diagnostics": {
            "input_rows": len(data), "primary_design_rows": len(base),
            "primary_selected_rows": len(primary_rows), "primary_design_cohorts": actual_cohorts,
            "splits_present": sorted(map(int, data["split"].unique())),
            "sample_sizes_present": sorted(map(int, data["n"].unique())),
            "tests_present": sorted(data["test"].unique()),
            "monte_carlo_sizes_present": sorted(map(int, data["k"].unique())),
            "invalid_test_counts": invalid_summary,
            "additional_input_columns": sorted(c for c in known_columns.symmetric_difference(set(data.columns)) if "__" not in c and not c.startswith("invalid_")),
        },
        "primary": primary,
        "secondary": secondary,
        "by_feature": by_feature,
        "by_task": by_task,
        "repeated_worker_partitions": repeated,
        "worker_partition_sensitivity": repeated_split_summary(primary, repeated),
        "calibration": calibration,
    }
    aggregate = pd.DataFrame([row for summary in all_summaries for row in summary_to_rows(summary)])
    return result, aggregate


def draw_interval(ax, mean, ci, position, color, marker="o", label=None, offset=0):
    if mean is None:
        return
    y = position + offset
    if ci[0] is not None and ci[1] is not None:
        # Percentile intervals need not contain their corresponding point estimate.
        ax.hlines(y, ci[0], ci[1], color=color, linewidth=1.5, alpha=.9)
        ax.plot([ci[0], ci[1]], [y, y], marker="|", linestyle="none", color=color, markersize=6)
    ax.plot(mean, y, marker=marker, color=color, markersize=6, linestyle="none", label=label)


def make_figure(summary, output):
    os.environ.setdefault("MPLCONFIGDIR", str(output / ".matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter, MaxNLocator

    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })
    colors = {"full": "#244B68", "classmean": "#BD6537", "shuffle": "#21847B", "uniform": "#73787D"}
    fig, axes = plt.subplots(1, 3, figsize=(15.1, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.03, 1.04]})
    fig.suptitle("Independent reannotation validation: primary WRS analyses, N = 250", fontsize=13)

    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#8A8F92", linewidth=1, zorder=0)
    for model, marker in (("full", "o"), ("classmean", "s")):
        rows = summary["calibration"]["models"][model]
        if not rows:
            continue
        x = np.array([r["mean_prediction"] for r in rows])
        y = np.array([r["mean_target"] for r in rows])
        ax.plot(x, y, marker=marker, color=colors[model], linewidth=1.3, markersize=4, label=MODEL_LABELS[model])
        for row in rows:
            ci = row["target_ci95"]
            if all(v is not None and np.isfinite(v) for v in ci):
                ax.vlines(row["mean_prediction"], ci[0], ci[1], color=colors[model], linewidth=1, alpha=.65)
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel="Predicted retention", ylabel="Held-out retention", title="A  Calibration")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False, fontsize=8, loc="upper left")

    ax = axes[1]
    ax.axvline(0, color="#6C7276", linestyle="--", linewidth=1)
    for i, baseline in enumerate(BASELINES):
        metric = summary["primary"]["comparisons"][baseline]["brier_gain"]
        draw_interval(ax, metric["mean"], metric["ci95"], i, colors[baseline])
    ax.set(yticks=range(len(BASELINES)), yticklabels=[MODEL_LABELS[m] for m in BASELINES], xlabel="Brier gain (baseline − full)", title="B  Paired forecast comparison", ylim=(len(BASELINES)-.5, -.5))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useOffset=False)

    ax = axes[2]
    by_feature = {r["feature"]: r for r in summary["by_feature"]}
    features = [f for f in ("brightness", "contrast", "edge_energy") if f in by_feature]
    features.extend(sorted(set(by_feature) - set(features)))
    ax.axvline(0, color="#6C7276", linestyle="--", linewidth=1)
    for i, feature in enumerate(features):
        for baseline, offset, marker in (("classmean", -.13, "o"), ("shuffle", .13, "s")):
            metric = by_feature[feature]["comparisons"][baseline]["brier_gain"]
            draw_interval(ax, metric["mean"], metric["ci95"], i, colors[baseline], marker=marker, offset=offset, label=MODEL_LABELS[baseline] if i == 0 else None)
    ax.set(yticks=range(len(features)), yticklabels=[FEATURE_LABELS.get(f, f.replace("_", " ").title()) for f in features], xlabel="Brier gain (baseline − full)", title="C  Comparison by measurement", ylim=(len(features)-.45, -.55))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3), useOffset=False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2)

    cases = summary["primary"]["cases"]
    cohorts = summary["primary"]["design_clusters"]
    fig.text(.5, -.035, f"{cases:,} initially significant analyses; {cohorts} cohort clusters. Positive gains favor sample-specific probabilities.\nIntervals resample whole cohorts and condition on the selected annotation panels.", ha="center", va="top", fontsize=8.5)
    for suffix in ("png", "svg"):
        fig.savefig(output / f"reannotation_validation_figure.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "results" / "predictions.csv")
    parser.add_argument("--output", type=Path, default=root / "results")
    parser.add_argument("--bootstrap", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--expected-primary-cohorts", type=int, default=32, help="Set 0 to disable the completeness gate")
    parser.add_argument("--allow-incomplete", action="store_true", help="Development use only: skip the completed-run metadata gate")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"Prediction input is not present: {args.input}; no analysis outputs were written")
    completion_path = args.input.parent / "run_metadata.json"
    if not args.allow_incomplete:
        if not completion_path.is_file() or json.loads(completion_path.read_text()).get("completed") is not True:
            parser.error(f"Completed-run metadata is not available at {completion_path}; no analysis outputs were written")
    if args.bootstrap < 100:
        parser.error("Use at least 100 bootstrap repetitions; the prespecified default is 5000")
    data = add_scores(load_predictions(args.input))
    bootstrap = ClusterBootstrap(args.bootstrap, args.seed)
    summary, aggregate = compute_summaries(data, bootstrap, args.expected_primary_cohorts)
    summary["provenance"] = {
        "input_path": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "command": sys.argv,
    }
    summary = json_safe(summary)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    aggregate.to_csv(args.output / "aggregate_results.csv", index=False, float_format="%.12g")
    if not args.no_figure:
        make_figure(summary, args.output)
    print(json.dumps({
        "input_rows": len(data), "primary_cases": summary["primary"]["cases"],
        "primary_cohorts": summary["primary"]["design_clusters"],
        "primary_models": summary["primary"]["models"],
        "primary_comparisons": summary["primary"]["comparisons"],
        "output": str(args.output.resolve()),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
