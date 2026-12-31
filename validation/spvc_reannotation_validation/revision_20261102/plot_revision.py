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


COLORS = {"full": "#244B68", "classmean": "#BD6537", "shuffle": "#21847B", "p_only": "#5F5F5F"}
LABELS = {"full": "Individual probabilities", "classmean": "Class averages", "shuffle": "Within-class shuffle"}
VOTES = ("1", "2", "3", "5", "10", "all")
FEATURES = ("brightness", "contrast", "edge_energy")
FEATURE_LABELS = {"brightness": "Brightness", "contrast": "Contrast", "edge_energy": "Edge energy"}


def interval(ax, metric, y, color, marker="o", label=None):
    mean = metric["mean"]
    lo, hi = metric["ci95"]
    ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt=marker,
                markersize=6.5, capsize=3.5, elinewidth=1.4, color=color,
                label=label, zorder=3)


def save(fig, basename, dpi=240):
    for extension in ("png", "svg"):
        fig.savefig(ROOT / f"{basename}.{extension}", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main_figure(summary, votes):
    """Calibration, and retention error by number of annotations per image."""
    dark_orange = "#9A4E26"  # class-average color, darkened for text
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.7, 2.55), layout="constrained", width_ratios=[1, 1.25])
    fig.get_layout_engine().set(wspace=.08)

    ax.plot([0, 1], [0, 1], linestyle=(0, (3, 2)), color="#8A8A8A", linewidth=1, zorder=0)
    for model, marker in (("classmean", "s"), ("full", "o")):
        rows = summary["calibration"]["models"][model]
        for row in rows:
            ci = row["target_ci95"]
            if all(v is not None for v in ci):
                ax.vlines(row["mean_prediction"], ci[0], ci[1], color=COLORS[model], linewidth=1, alpha=.65)
        ax.plot([r["mean_prediction"] for r in rows], [r["mean_target"] for r in rows],
                marker=marker, markersize=4, linewidth=1.4, color=COLORS[model], zorder=3)
    ax.set(xlim=(-.03, 1.03), ylim=(-.03, 1.03), xlabel="Predicted retention", ylabel="Held-out retention")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1))
        axis.set_major_locator(MultipleLocator(.2))
    ax.text(.42, .80, LABELS["classmean"], color=dark_orange, fontsize=8, ha="right", va="bottom")
    ax.text(1.02, .46, "Individual\nprobabilities", color=COLORS["full"], fontsize=8, ha="right", va="center")
    ax.text(1.02, .10, "Dashed: perfect calibration", color=COLORS["p_only"], fontsize=8, ha="right", va="center")

    for baseline, label, style, text_color in (
            ("classmean", "Class averages, all annotations", (0, (4, 2)), dark_orange),
            ("p_only", "Original $p$-value alone", "-", COLORS["p_only"])):
        mean, lo, hi = votes["baselines"][baseline]
        bx.axhspan(lo, hi, color=COLORS[baseline], alpha=.12, linewidth=0)
        bx.axhline(mean, color=COLORS[baseline], linewidth=1.2, linestyle=style)
        bx.text(5.35, mean+.12, f"{label}: {mean:.1f}", color=text_color, fontsize=8, ha="right", va="bottom")
    mean, lo, hi = zip(*(votes["votes"][m]["mae"] for m in VOTES))
    bx.errorbar(range(len(VOTES)), mean,
                yerr=[[m-l for m, l in zip(mean, lo)], [h-m for m, h in zip(mean, hi)]],
                color=COLORS["full"], marker="o", markersize=5, linewidth=1.6, capsize=2.5, elinewidth=1.1, zorder=3)
    bx.text(5.35, 4.3, LABELS["full"], color=COLORS["full"], fontsize=8, ha="right", va="bottom")
    bx.set_xticks(range(len(VOTES)), [*VOTES[:-1], "all\n(median 21)"])
    bx.set(xlim=(-.4, 5.45), ylim=(0, 12), xlabel="Annotations per image",
           ylabel="Error in predicted retention\n(percentage points)")
    bx.yaxis.set_major_locator(MultipleLocator(2))
    for axes, letter in ((ax, "A"), (bx, "B")):
        axes.text(-.18, 1.02, letter, transform=axes.transAxes, fontsize=10, fontweight="bold", va="bottom")
    save(fig, "main_validation_figure", dpi=400)


def main():
    source = ROOT.parent / "results" / "summary.json"
    votes_source = ROOT.parent / "results" / "votes_per_image_retention_summary.json"
    if not votes_source.exists():
        raise SystemExit("Run votes_per_image.py first: the main figure shows its results.")
    summary, votes = json.loads(source.read_text()), json.loads(votes_source.read_text())
    assert summary["primary"]["cases"] == votes["comparisons"] == 403
    assert summary["primary"]["design_clusters"] == votes["cohorts"] == 32
    assert votes["worker_partition"] == 0
    # With all annotations, both files must give the same error up to Monte Carlo noise.
    assert abs(votes["votes"]["all"]["mae"][0]-100*summary["primary"]["models"]["full"]["mae"]["mean"]) < .1
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5,
        "axes.titlesize": 12, "axes.labelsize": 11,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.fonttype": "none", "savefig.facecolor": "white",
    })

    # The main figure is drawn at its printed width, with type of 7 to 9 points.
    ticks = {f"{axis}tick.{key}": value for axis in "xy" for key, value in
             (("labelsize", 7), ("major.size", 3), ("major.width", .6))}
    with plt.rc_context({"font.size": 9, "axes.labelsize": 9, "axes.linewidth": .6, **ticks}):
        main_figure(summary, votes)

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
        "votes_source": str(votes_source.relative_to(ROOT.parent)),
        "votes_source_sha256": hashlib.sha256(votes_source.read_bytes()).hexdigest(),
        "statistical_recomputation": False,
        "intervals": "Existing 5000-replicate paired cohort bootstrap; conditional on selected annotation panels. Worker resampling intervals are not used in these figures.",
        "outputs": [f"{name}.{extension}" for name in ("main_validation_figure", "supplementary_measurement_figure") for extension in ("png", "svg")],
    }
    (ROOT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
