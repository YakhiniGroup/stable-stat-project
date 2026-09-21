from typing import Optional, Tuple

import pandas as pd
import numpy as np

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from stable_statistics.stable_stats import StableStats, StableStatsResult

def __is_notebook() -> bool:
    try:
        shell = get_ipython().__class__.__name__
        if shell == 'ZMQInteractiveShell':
            return True   # Jupyter notebook or qtconsole
        elif shell == 'TerminalInteractiveShell':
            return False  # Terminal running IPython
        else:
            return False  # Other type (?)
    except NameError:
        return False      # Probably standard Python interpreter

def plot_stable_stats_result(
    stable_stats_result: StableStatsResult,
    plot_delta: float = 0.05,
    plot_tau: float = 0.05,
    header: str = None,
    plot_pvalue_scatter=False,
    plot_pvalue_hist=True,
    plot_image_path: Optional[str] = None,
    plot_xlim: Optional[Tuple[float, float]] = None,
    plot_ylim: Optional[Tuple[float, float]] = None,
    add_spvc_to_legend: bool = False
) -> None:
    num_plots = int(plot_pvalue_scatter) + int(plot_pvalue_hist)
    if num_plots == 0:
        return

    fig, ax = plt.subplots(num_plots)

    if header is not None:
        fig.suptitle(header)

    plt.tight_layout()

    current_subplot_idx = 0

    x_axis = range(len(stable_stats_result.all_pvalues))

    all_pvalues = stable_stats_result.all_pvalues
    original_pvalue = stable_stats_result.original_pvalue
    spv_low = stable_stats_result.stochastic_pvalue_low(delta=plot_delta)
    spv_up = stable_stats_result.stochastic_pvalue_up(delta=plot_delta)
    spvc = stable_stats_result.SPVC(tau=plot_tau)

    if plot_pvalue_scatter:
        current_axes = ax[current_subplot_idx] if num_plots > 1 else ax

        sns.scatterplot(ax=current_axes, x=x_axis, y=all_pvalues, color="blue", marker="o")

        ####################################
        if add_spvc_to_legend:
            # Add "empty" just to show delta,tau and spvc on the legend
            sns.scatterplot(
                ax=current_axes, x=[x_axis[0]], y=[all_pvalues[0]], color="purple", alpha=0,
                label=f"$\delta$={plot_delta}"
            )
        ####################################

        current_axes.axhline(
            original_pvalue,
            color="black",
            linestyle='--',
            label=f"Original P-val={original_pvalue:.3f}"
        )

        current_axes.axhline(
            spv_low,
            color="green",
            linestyle='--',
            label=f"Stochastic P-val Low={spv_low:.3f}"
        )

        current_axes.axhline(
            spv_up,
            color="red",
            linestyle='--',
            label=f"SPV (Stochastic P-val Up)={spv_up:.3f}"
        )

        current_axes.legend()

        current_subplot_idx += 1

    if plot_pvalue_hist:
        current_axes = ax[current_subplot_idx] if num_plots > 1 else ax

        sns.histplot(ax=current_axes, x=all_pvalues)
        current_axes.set_xlabel("P-Value")

        ####################################
        # Add "empty" just to show delta on the legend
        # sns.scatterplot(
        #     ax=current_axes, x=[all_pvalues[0]], y=[1], color="purple", alpha=0,
        #     label=f"$\delta$={plot_delta}"
        # )

        # Add "empty" just to show SPVC on the legend
        if add_spvc_to_legend:
            sns.scatterplot(
                ax=current_axes, x=[all_pvalues[0]], y=[1], color="purple", alpha=0,
                label=f"SPVC(tau={plot_tau}) = {spvc}"
            )
        ####################################

        current_axes.axvline(
            original_pvalue,
            color="black",
            label=f"original pvalue = {original_pvalue:.3f}"
        )
        current_axes.axvline(
            spv_low,
            color="green",
            label=f"$StochP_L$ = {spv_low:.3f}"
        )
        current_axes.axvline(
            spv_up,
            color="red",
            label=f"SPV ($\delta$={plot_delta}) = {spv_up:.3f}"
        )

        if plot_xlim is not None:
            current_axes.set_xlim(plot_xlim[0], plot_xlim[1])

        if plot_ylim is not None:
            current_axes.set_ylim(plot_ylim[0], plot_ylim[1])

        current_axes.legend()

    if plot_image_path is not None:
        plt.savefig(plot_image_path, bbox_inches='tight')

    if not __is_notebook():
        fig.show()


def run_stable_stat_analysis(
    x,
    stat_test_wrapper,
    labels_modifier,
    header=None,
    plot: bool = True,
    plot_delta: float = 0.05,
    plot_tau: float = 0.05,
    plot_pvalue_scatter: Optional[bool] = None,
    plot_pvalue_hist: Optional[bool] = None,
    plot_image_path: Optional[str] = None,
    plot_xlim: Optional[Tuple[float, float]] = None,
    plot_ylim: Optional[Tuple[float, float]] = None,
    add_spvc_to_legend: bool = False
):
    if plot_pvalue_scatter is None:
        plot_pvalue_scatter = False

    if plot_pvalue_hist is None:
        plot_pvalue_hist = plot

    modified_labels = labels_modifier.last_modified_labels_list
    original_labels = labels_modifier.last_original_labels

    stable_stats = StableStats(
        x=x,
        modified_labels_list=modified_labels,
        stat_test_wrapper=stat_test_wrapper,
        original_labels=original_labels
    )

    stable_stats_result = stable_stats.calculate_stable_stats()

    plot_stable_stats_result(
        stable_stats_result=stable_stats_result,
        plot_delta=plot_delta,
        plot_tau=plot_tau,
        header=header,
        plot_pvalue_scatter=plot_pvalue_scatter,
        plot_pvalue_hist=plot_pvalue_hist,
        plot_image_path=plot_image_path,
        plot_xlim=plot_xlim,
        plot_ylim=plot_ylim,
        add_spvc_to_legend=add_spvc_to_legend
    )

    return stable_stats_result
