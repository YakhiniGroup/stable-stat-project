from typing import Dict, Optional, Callable

import numpy as np
from scipy.stats import CensoredData, mannwhitneyu, logrank, ttest_ind


class StatTestWrapper:

    def __init__(
        self,
        # stat_test(x, labels, stat_test_kwargs) -> pvalue
        stat_test_callback: Callable[[np.ndarray, np.ndarray, Optional[Dict]], float],
        stat_test_func_kwargs: Optional[Dict] = None
    ):
        self._stat_test_callback = stat_test_callback
        self._stat_test_func_kwargs = stat_test_func_kwargs

        if self._stat_test_func_kwargs is None:
            self._stat_test_func_kwargs = dict()

    def calculate_pval(self, x: np.ndarray, labels: np.ndarray):
        pval = self._stat_test_callback(
            x,
            labels,
            self._stat_test_func_kwargs
        )

        return pval


class RankSumStatTestWrapperBase(StatTestWrapper):
    def __init__(self, scipy_stat_function, stat_test_func_kwargs=None):
        self._scipy_stat_function = scipy_stat_function

        super().__init__(
            stat_test_callback=self._rank_sum_function_wrapper,
            stat_test_func_kwargs=stat_test_func_kwargs
        )

    def _rank_sum_function_wrapper(self, x, labels, stat_test_func_kwargs=None):
        if stat_test_func_kwargs is None:
            stat_test_func_kwargs = dict()

        unique_labels = np.unique(labels, return_counts=False)

        if len(unique_labels) != 2:
            raise ValueError(f"Data must have exactly 2 labels ({len(unique_labels)} were found).")

        x_label_0 = x[labels == unique_labels[0]]
        x_label_1 = x[labels == unique_labels[1]]

        res = self._scipy_stat_function(x=x_label_0, y=x_label_1, **stat_test_func_kwargs)
        p_value = res.pvalue

        return p_value


class WilcoxonRankSumStatTestWrapper(RankSumStatTestWrapperBase):
    """Two-sided, tie-corrected asymptotic WRS, without continuity correction.

    Equivalent to the Mann-Whitney U test with average ranks. Explicit keyword
    overrides are passed to scipy.stats.mannwhitneyu.
    """

    def __init__(self, stat_test_func_kwargs=None):
        kwargs = dict(alternative="two-sided", method="asymptotic", use_continuity=False)
        if stat_test_func_kwargs is not None:
            kwargs.update(stat_test_func_kwargs)
        super().__init__(
            scipy_stat_function=mannwhitneyu,
            stat_test_func_kwargs=kwargs
        )


class LogRankStatTestWrapper(StatTestWrapper):
    """Two-sided log-rank test for rows [time, event].

    event=1 denotes an observed event; event=0 denotes right censoring.
    Data rows and labels must be in the same order. Sorting is unnecessary.
    Event indicators alone are not valid survival data.
    """

    def __init__(self, stat_test_func_kwargs=None):
        super().__init__(
            stat_test_callback=self._logrank_callback,
            stat_test_func_kwargs=stat_test_func_kwargs
        )

    @staticmethod
    def _logrank_callback(x, labels, stat_test_func_kwargs):
        x = np.asarray(x, dtype=float)
        labels = np.asarray(labels)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("Log-rank data must have shape (n, 2): [time, event].")
        if labels.ndim != 1 or len(labels) != len(x):
            raise ValueError("Labels must be a vector aligned with the survival rows.")
        if not np.isfinite(x).all() or np.any(x[:, 0] < 0):
            raise ValueError("Survival times must be finite and nonnegative.")
        if not np.isin(x[:, 1], [0, 1]).all():
            raise ValueError("Event indicators must be 0 (censored) or 1 (event).")
        values = np.unique(labels)
        if len(values) != 2:
            raise ValueError("Log-rank requires exactly two label groups.")
        groups = []
        for value in values:
            rows = x[labels == value]
            groups.append(CensoredData.right_censored(rows[:, 0], rows[:, 1] == 0))
        return logrank(groups[0], groups[1], **stat_test_func_kwargs).pvalue


class TTestWrapper(StatTestWrapper):

    def __init__(
        self,
        stat_test_func_kwargs: Dict = None
    ):
        super().__init__(
            stat_test_callback=self._ttest_callback,
            stat_test_func_kwargs=stat_test_func_kwargs
        )

        self._ttest_result = None

    def _ttest_callback(self, x, labels, stat_test_func_kwargs=None):
        if stat_test_func_kwargs is None:
            stat_test_func_kwargs = dict()

        vals = np.unique(labels)

        if len(vals) != 2:
            raise ValueError(f"labels array must contain exactly 2 unique labels! (2 != {len(vals)})")

        group_0 = x[labels == vals[0]]
        group_1 = x[labels == vals[1]]

        self._ttest_result = ttest_ind(group_0, group_1, **stat_test_func_kwargs)
        p_value = self._ttest_result.pvalue

        return p_value

    @property
    def ttest_result(self):
        return self._ttest_result
