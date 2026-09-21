import unittest
import numpy as np
from scipy.stats import chi2, norm, rankdata, ranksums
from statsmodels.duration.survfunc import survdiff
from stable_statistics.stable_stats import StableStatsResult
from stable_statistics.stat_test_wrappers import LogRankStatTestWrapper, WilcoxonRankSumStatTestWrapper
from stable_statistics.sweep import largest_satisfying_rate


class QuantileTests(unittest.TestCase):
    def test_inverse_cdf_and_ties(self):
        result = StableStatsResult(np.array([.01, .02, .02, .08, .9]), .01)
        self.assertEqual(result.SSI(.2), (.01, .08))
        self.assertEqual(result.SPV(.2), .08)
        self.assertEqual(result.tau_at_delta(.2), .08)
        self.assertEqual(result.SPVC(.02), .6)

    def test_duality_including_boundary(self):
        values = np.array([.01, .02, .02, .05, .08, .9])
        result = StableStatsResult(values, .01)
        for delta in [.01, .05, .1, .2, .5]:
            for tau in np.unique(np.r_[values, np.linspace(0, 1, 201)]):
                self.assertEqual(result.SPV(delta) <= tau, result.SPVC(tau) >= 1-delta)


class RankSumTests(unittest.TestCase):
    def test_ties_use_corrected_variance_without_continuity_correction(self):
        x = np.array([1, 1, 2, 2, 2, 3, 3, 4, 4, 4], dtype=float)
        labels = np.array([0]*5 + [1]*5)
        ranks = rankdata(x)
        counts = np.unique(x, return_counts=True)[1].astype(float)
        n, n0, n1 = len(x), 5, 5
        variance = n0*n1/12 * (n+1 - np.sum(counts**3-counts)/(n*(n-1)))
        score = ranks[labels == 0].sum() - n0*(n+1)/2
        expected = 2*norm.sf(abs(score)/np.sqrt(variance))
        actual = WilcoxonRankSumStatTestWrapper().calculate_pval(x, labels)
        self.assertAlmostEqual(actual, expected, places=14)
        self.assertGreater(abs(actual-ranksums(x[:5], x[5:]).pvalue), 1e-4)

    def test_no_ties_agrees_with_original_rank_sum_and_relabeling(self):
        x = np.array([1, 4, 7, 9, 2, 3, 5, 6], dtype=float)
        labels = np.array([0]*4 + [1]*4)
        test = WilcoxonRankSumStatTestWrapper()
        expected = ranksums(x[:4], x[4:]).pvalue
        self.assertAlmostEqual(test.calculate_pval(x, labels), expected, places=14)
        self.assertAlmostEqual(test.calculate_pval(x, 1-labels), expected, places=14)


class LogRankTests(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[1, 1], [2, 0], [3, 1], [4, 1], [1, 0], [2, 1], [3, 0], [5, 1]])
        self.labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.test = LogRankStatTestWrapper()

    def test_matches_independent_survival_implementation(self):
        statistic, expected = survdiff(self.x[:, 0], self.x[:, 1], self.labels)
        self.assertAlmostEqual(self.test.calculate_pval(self.x, self.labels), expected, places=13)
        self.assertAlmostEqual(expected, chi2.sf(statistic, 1), places=13)

    def test_joint_row_permutation_invariant(self):
        order = np.array([7, 0, 6, 2, 5, 4, 1, 3])
        self.assertAlmostEqual(self.test.calculate_pval(self.x, self.labels),
                               self.test.calculate_pval(self.x[order], self.labels[order]), places=14)

    def test_rejects_event_only_input(self):
        with self.assertRaisesRegex(ValueError, "shape"):
            self.test.calculate_pval(self.x[:, 1], self.labels)

    def test_rejects_invalid_survival_inputs(self):
        for time, event in [(-1, 1), (1, 2), (np.nan, 1), (1, np.inf)]:
            x = self.x.astype(float)
            x[0] = [time, event]
            with self.assertRaises(ValueError):
                self.test.calculate_pval(x, self.labels)


class SweepTests(unittest.TestCase):
    def test_largest_satisfying_despite_reentry(self):
        self.assertEqual(largest_satisfying_rate([0, .01, .02, .03], [True, False, True, False]), .02)

    def test_empty_and_zero_boundary(self):
        self.assertIsNone(largest_satisfying_rate([0, .01], [False, False]))
        self.assertEqual(largest_satisfying_rate([0, .01], [True, False]), 0)


if __name__ == "__main__":
    unittest.main()
