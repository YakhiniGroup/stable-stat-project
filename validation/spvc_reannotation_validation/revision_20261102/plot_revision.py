#!/usr/bin/env python3
"""Render main/supplement figures from saved results; no statistics are rerun."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator, FormatStrFormatter


COLORS = {"full": "#244B68", "classmean": "#BD6537", "shuffle": "#21847B", "uniform": "#73787D"}
LABELS = {"full": "Individual probabilities", "classmean": "Class averages", "shuffle": "Within-class shuffle", "uniform": "Uniform"}
BASELINES = ("classmean", "shuffle", "uniform")
FEATURES = ("brightness", "contrast", "edge_energy")
FEATURE_LABELS = {"brightness": "Brightness", "contrast": "Contrast", "edge_energy": "Edge energy"}


def interval(ax, metric, y, color, marker="o", label=None):
    mean = metric["mean"]
    lo, hi = metric["ci95"]
    ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt=marker,
                markersize=6.5, capsize=3.5, elinewidth=1.4, color=color,
                label=label, zorder=3)


def save(fig, basename):
    for extension in ("png", "svg"):
        fig.savefig(ROOT / f"{basename}.{extension}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def main():
    source = ROOT.parent / "results" / "summary.json"
    summary = json.loads(source.read_text())
    assert summary["primary"]["cases"] == 403
    assert summary["primary"]["design_clusters"] == 32
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), gridspec_kw={"width_ratios": [1, 1.05]})
    fig.subplots_adjust(left=.075, right=.985, bottom=.22, top=.82, wspace=.48)
    fig.suptitle("Prediction of significance retention under independent reannotation", y=.97, fontsize=13.5)

    ax = axes[0]
    ax.plot([0, 1], [0, 1], "--", color="#92989D", linewidth=1.1, zorder=0)
    for model, marker in (("full", "o"), ("classmean", "s")):
        rows = summary["calibration"]["models"][model]
        ax.plot([r["mean_prediction"] for r in rows], [r["mean_target"] for r in rows],
                marker=marker, markersize=4.3, linewidth=1.3, color=COLORS[model], label=LABELS[model])
        for row in rows:
            ci = row["target_ci95"]
            if all(v is not None for v in ci):
                ax.vlines(row["mean_prediction"], ci[0], ci[1], color=COLORS[model], linewidth=1, alpha=.65)
    ax.set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel="Predicted retention",
           ylabel="Held-out retention", title="A  Calibration")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_locator(MultipleLocator(.2))
    ax.yaxis.set_major_locator(MultipleLocator(.2))
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    ax = axes[1]
    ax.axvline(0, color="#92989D", linestyle="--", linewidth=1.1)
    for i, baseline in enumerate(BASELINES):
        interval(ax, summary["primary"]["comparisons"][baseline]["brier_gain"], i, COLORS[baseline])
    ax.set(yticks=range(3), yticklabels=[LABELS[k] for k in BASELINES],
           ylim=(2.5, -.5), xlim=(-.002, .040),
           xlabel="Brier gain (comparator − individual)", title="B  Paired forecast comparison")
    ax.xaxis.set_major_locator(MultipleLocator(.01))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.text(.5, .075, "403 initially significant WRS analyses in 32 cohorts (N = 250). Positive gains favor individual probabilities.",
             ha="center", fontsize=9)
    fig.text(.5, .025, "95% intervals resample whole cohorts and condition on the selected annotation panels.",
             ha="center", fontsize=9)
    save(fig, "main_validation_figure")

    by_feature = {row["feature"]: row for row in summary["by_feature"]}
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    fig.subplots_adjust(left=.19, right=.97, bottom=.29, top=.83)
    fig.suptitle("Prediction improvement by image measurement", y=.97, fontsize=13)
    ax.axvline(0, color="#92989D", linestyle="--", linewidth=1.1)
    for i, feature in enumerate(FEATURES):
        for baseline, offset, marker in (("classmean", -.13, "o"), ("shuffle", .13, "s")):
            interval(ax, by_feature[feature]["comparisons"][baseline]["brier_gain"], i+offset,
                     COLORS[baseline], marker=marker, label=LABELS[baseline] if i == 0 else None)
    ax.set(yticks=range(3), yticklabels=[FEATURE_LABELS[f] for f in FEATURES], ylim=(2.5, -.5),
           xlim=(-.003, .071), xlabel="Brier gain (comparator − individual)")
    ax.xaxis.set_major_locator(MultipleLocator(.015))
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.24), fontsize=9)
    fig.text(.5, .070, "403 initially significant WRS analyses in 32 cohorts (N = 250).", ha="center", fontsize=9)
    fig.text(.5, .025, "95% intervals resample whole cohorts, conditional on the annotation panels.", ha="center", fontsize=9)
    save(fig, "supplementary_measurement_figure")

    manifest = {
        "source": str(source.relative_to(ROOT.parent)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "statistical_recomputation": False,
        "intervals": "Existing 5000-replicate paired cohort bootstrap; conditional on selected annotation panels. Worker resampling intervals are not used in these figures.",
        "outputs": [f"{name}.{extension}" for name in ("main_validation_figure", "supplementary_measurement_figure") for extension in ("png", "svg")],
    }
    (ROOT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
