import warnings
from typing import List, Optional, Tuple

import numpy as np

from stable_statistics.labels_modifier import EquiprobableSwapModifier
from stable_statistics.stat_test_wrappers import StatTestWrapper, WilcoxonRankSumStatTestWrapper


def warn_about_empty_groups(num_undefined: int, num_label_sets: int) -> None:
    if num_undefined > 0:
        warnings.warn(
            f"{num_undefined} of {num_label_sets} modified label sets have only one group, so they have no p-value. "
            f"They count as not significant (p = 1).",
            stacklevel=3
        )


class StableStatsResult:
    DEFAULT_DELTA: float = 0.05
    DEFAULT_TAU: float = 0.05

    def __init__(
        self,
        all_pvalues: np.ndarray,
        original_pvalue: float,
        num_undefined: int = 0
    ):
        self._all_pvalues = all_pvalues
        self._K = len(all_pvalues)
        self._num_undefined = num_undefined

        self._original_pvalue = original_pvalue

        self._avg_pvalue = all_pvalues.mean()
        self._median_pvalue = float(np.median(all_pvalues))

    def __str__(self) -> str:
        tau = self.DEFAULT_TAU
        delta = self.DEFAULT_DELTA

        out_str = \
            f"""StableStatsResult:
\tSPVC(tau={tau})={self.SPVC(tau=tau):.4f}
\toriginal_pvalue={self.original_pvalue:.4f}
\tstochastic_pvalue_low(delta={delta})={self.stochastic_pvalue_low(delta=delta):.4f}
\tSPV(delta={delta})={self.SPV(delta=delta):.4f}
"""

        return out_str

    def __repr__(self) -> str:
        out_str = self.__str__()
        out_str = out_str.replace("\t", ",")
        out_str = out_str.replace("\n", "")
        out_str = out_str.replace(":,", ":")

        return out_str

    def stochastic_pvalue_low(self, delta: float = DEFAULT_DELTA) -> float:
        """
        Stochastic p-value low: inverse empirical CDF at delta, without interpolation.
        """
        percentile = delta * 100
        return np.percentile(self._all_pvalues, percentile, method="inverted_cdf")

    def stochastic_pvalue_up(self, delta: float = DEFAULT_DELTA) -> float:
        """
        Stochastic p-value up: inverse empirical CDF at 1 - delta, without interpolation.
        """
        percentile = (1 - delta) * 100
        return np.percentile(self._all_pvalues, percentile, method="inverted_cdf")

    def SSI(self, delta: float = DEFAULT_DELTA) -> Tuple[float, float]:
        """
        Stochastic Stability Interval at threshold delta.
        Returns a tuple of [Stochastic p-value low, Stochastic p-value up].

        Stochastic p-value low: inverse empirical CDF at delta, without interpolation.
        Stochastic p-value up: inverse empirical CDF at 1 - delta, without interpolation.
        """
        stoch_pval_low: float = self.stochastic_pvalue_low(delta=delta)
        stoch_pval_up: float = self.stochastic_pvalue_up(delta=delta)

        return stoch_pval_low, stoch_pval_up

    def SPVC(self, tau: float = DEFAULT_TAU) -> float:
        """
        Stochastic Stable p-value Confidence at threshold tau:
            SPVC(tau) = (#p-values <= tau) / K
        (The number of p-values smaller than or equal to tau divided by K (the total number of p-values)).
        """
        spvc: float = np.sum(self._all_pvalues <= tau) / self._K
        return spvc

    def SPV(self, delta: float = DEFAULT_DELTA) -> float:
        """
        Stochastic Stable p-value at threshold delta.

        (Same as Stochastic p-value up: inverse empirical CDF at 1 - delta, without interpolation.)
        """
        return self.stochastic_pvalue_up(delta=delta)

    def delta_at_tau(self, tau: float = DEFAULT_TAU):
        """
        We can derive delta for a given tau:
            1 - delta = (#p-values <= tau) / K = SPVC(tau)
            delta = 1 - SPVC(tau)
        """
        spvc_at_tau = self.SPVC(tau=tau)
        delta = 1 - spvc_at_tau
        return delta

    def tau_at_delta(self, delta: float = DEFAULT_DELTA) -> float:
        """
        We can derive tau for a given delta:
            1 - delta = (#p-values <= tau) / K

        And we define:
        tau[delta] = min[p-values]
        such that:
            (#p-values <= p-value_i) / K >= (1 - delta)
            0 <= i <= K

        We can prove that:
            tau = SPV(delta)
        """

        ##########################
        # Direct calculation approach
        # For every p-value - calculate SPVC(p-value)
        # spvcs_arr: np.ndarray = np.zeros((self._K,))
        #
        # for idx, pval in enumerate(self.all_pvalues):
        #     spvcs_arr[idx] = np.sum(self._all_pvalues <= pval) / self._K
        #
        # match_conf_mask = (spvcs_arr >= (1 - delta))
        # match_pvals = self.all_pvalues[match_conf_mask]
        #
        # min_pval = np.min(match_pvals)
        # return min_pval
        ##########################

        return self.SPV(delta=delta)

    @property
    def K(self):
        return self._K

    @property
    def num_undefined(self) -> int:
        """Number of modified label sets with only one group. Their p-value is set to 1."""
        return self._num_undefined

    @property
    def all_pvalues(self) -> np.ndarray:
        return self._all_pvalues

    @property
    def original_pvalue(self) -> float:
        return self._original_pvalue

    @property
    def avg_pvalue(self) -> float:
        return self._avg_pvalue

    @property
    def median_pvalue(self) -> float:
        return self._median_pvalue


class StableStats:

    def __init__(
        self,
        x: np.ndarray,
        modified_labels_list: Optional[List[np.ndarray]] = None,
        stat_test_wrapper: Optional[StatTestWrapper] = None,
        original_labels: np.ndarray = None
    ):
        if stat_test_wrapper is None:
            stat_test_wrapper = WilcoxonRankSumStatTestWrapper()

        if modified_labels_list is None:
            if original_labels is None:
                raise ValueError("You must either pass a non-None value for modified_labels_list, "
                                 "or pass original_labels so StableStats can automatically generate the modified list.")
            modified_labels_list = EquiprobableSwapModifier().modify_labels(
                original_labels=original_labels
            )

        self._x = x
        self._modified_labels_list = modified_labels_list
        self._stat_test_wrapper = stat_test_wrapper
        self._original_labels = original_labels

    def calculate_stable_stats(self) -> StableStatsResult:
        all_pvals = []
        num_undefined = 0

        for labels in self._modified_labels_list:
            label_values = np.asarray(labels)
            if np.all(label_values == label_values[0]):
                # The changes emptied one group: there is no test, so the association is not retained
                num_undefined += 1
                pval = 1.0
            else:
                pval = self._stat_test_wrapper.calculate_pval(
                    self._x,
                    labels
                )
            all_pvals.append(pval)

        all_pvals = np.asarray(all_pvals)
        warn_about_empty_groups(num_undefined, len(all_pvals))

        original_pval = None
        if self._original_labels is not None:
            original_pval = self._stat_test_wrapper.calculate_pval(
                self._x,
                self._original_labels
            )

        res = StableStatsResult(
            all_pvalues=all_pvals,
            original_pvalue=original_pval,
            num_undefined=num_undefined
        )

        return res
