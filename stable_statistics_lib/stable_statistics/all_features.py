"""Wilcoxon rank-sum stability of many features (e.g. genes) in one call."""
from typing import List, Union

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from stable_statistics.stable_stats import StableStatsResult, warn_about_empty_groups

# Sizes of the blocks that the calculation is split into. They limit memory and do not change the results.
P_VALUES_PER_BLOCK = 10_000_000
LABEL_SETS_PER_BLOCK = 2_000


def stable_wilcoxon_all_features(
    x: Union[np.ndarray, pd.DataFrame],
    modified_labels_list: List[np.ndarray],
    original_labels: np.ndarray,
    tau: float = StableStatsResult.DEFAULT_TAU,
    delta: float = StableStatsResult.DEFAULT_DELTA
) -> pd.DataFrame:
    """SPVC(tau) and SPV(delta) of the two-sided Wilcoxon rank-sum test for every column of x.

    All features are tested with the same modified label sets. The results equal those of
    StableStats with WilcoxonRankSumStatTestWrapper(), run on each feature with these label sets.

    x: one row per sample, in the order of the labels, and one column per feature.
    modified_labels_list: the output of a labels modifier.
    original_labels: the labels that the modifier was given.

    Returns one row per feature with the columns original_pvalue, SPVC and SPV. A feature
    with missing values, or with the same value in all samples, gives NaN.
    """
    names = x.columns if isinstance(x, pd.DataFrame) else None
    x = np.asarray(x, dtype=float)
    original_labels = np.asarray(original_labels)
    n = len(original_labels)
    if x.ndim != 2 or len(x) != n:
        raise ValueError(f"x must have one row per sample and one column per feature: "
                         f"there are {n} labels, and x has shape {x.shape}.")

    groups = np.unique(original_labels)
    if len(groups) != 2:
        raise ValueError(f"Data must have exactly 2 labels ({len(groups)} were found).")

    label_sets = np.asarray(modified_labels_list)
    if label_sets.ndim != 2 or label_sets.shape[1] != n:
        raise ValueError(f"Every modified label set must have {n} labels, one per sample.")
    in_group = label_sets == groups[1]
    if not np.all(in_group | (label_sets == groups[0])):
        raise ValueError("The modified labels contain values that are not in the original labels.")
    k = len(in_group)
    n1 = in_group.sum(axis=1)
    has_one_group = (n1 == 0) | (n1 == n)
    warn_about_empty_groups(int(has_one_group.sum()), k)

    # Centered average ranks. For a group of size m, the rank sum has variance m*(n-m)*rank_variance,
    # which includes the correction for ties.
    ranks = rankdata(x, axis=0)-(n+1)/2
    rank_variance = (ranks**2).sum(axis=0)/(n*(n-1))
    # Rank sums are multiples of 1/2 of at most n**2/8, so single precision is exact up to n = 8000.
    precision = np.float32 if n <= 8000 else np.float64

    critical_z = norm.isf(tau/2)
    # SPV(delta) is the p-value at this position in increasing order, as in StableStatsResult.
    position = int(np.percentile(np.arange(k), (1-delta)*100, method="inverted_cdf"))

    num_features = x.shape[1]
    spvc, spv = np.empty(num_features), np.empty(num_features)
    features_per_block = max(1, P_VALUES_PER_BLOCK//k)
    with np.errstate(divide="ignore", invalid="ignore"):
        original_group = (original_labels == groups[1]).astype(float)
        m = original_group.sum()
        original_z = np.abs(original_group@ranks)/np.sqrt(m*(n-m)*rank_variance)

        for start in range(0, num_features, features_per_block):
            block = slice(start, start+features_per_block)
            block_ranks = ranks[:, block].T.astype(precision)
            z = np.empty((len(block_ranks), k))
            for first in range(0, k, LABEL_SETS_PER_BLOCK):
                sets = slice(first, first+LABEL_SETS_PER_BLOCK)
                z[:, sets] = block_ranks@in_group[sets].T.astype(precision)
            np.abs(z, out=z)
            z /= np.sqrt(n1*(n-n1))
            z /= np.sqrt(rank_variance[block, None])
            z[:, has_one_group] = 0  # p = 1
            spvc[block] = (z >= critical_z).mean(axis=1)
            # The p-values decrease with z, so this is the same position counted from the top.
            from_top = k-1-position
            spv[block] = 2*norm.sf(np.partition(z, from_top, axis=1)[:, from_top])

    result = pd.DataFrame({"original_pvalue": 2*norm.sf(original_z), "SPVC": spvc, "SPV": spv}, index=names)
    result[~(rank_variance > 0)] = np.nan
    return result
