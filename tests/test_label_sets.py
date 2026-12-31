import unittest
import warnings

import numpy as np
import pandas as pd

from stable_statistics.all_features import stable_wilcoxon_all_features
from stable_statistics.labels_modifier import EquiprobableSwapModifier, ProbabilityPerSampleLabelsModifier
from stable_statistics.stable_stats import StableStats
from stable_statistics.stat_test_wrappers import (
    LogRankStatTestWrapper, TTestWrapper, WilcoxonRankSumStatTestWrapper)


def seeded_label_sets(modifier, labels, number_of_sets, seed=1):
    np.random.seed(seed)
    return modifier.modify_labels(labels, number_of_sets)


class LabelCodingTests(unittest.TestCase):
    def setUp(self):
        self.group = np.repeat([False, True], [22, 18])
        rng = np.random.default_rng(3)
        self.x = rng.normal(size=40) + .8*self.group
        self.codings = {
            "0/1": self.group.astype(int),
            "1/2": self.group + 1,
            "-1/1": 2*self.group - 1,
            "-1/0": self.group.astype(int) - 1,
            "0/2": 2*self.group,
            "float": self.group + .5,
            "text": np.where(self.group, "LumA", "other"),
            "object": np.where(self.group, "LumA", "other").astype(object),
            "Series": pd.Series(np.where(self.group, "LumA", "other"), index=range(100, 140)),
        }

    def test_every_coding_gives_the_same_result(self):
        for wrapper in [WilcoxonRankSumStatTestWrapper, TTestWrapper]:
            sets = seeded_label_sets(EquiprobableSwapModifier(.1), self.group, 60)
            expected = StableStats(self.x, sets, wrapper(), self.group).calculate_stable_stats()
            for name, labels in self.codings.items():
                with self.subTest(coding=name, test=wrapper.__name__):
                    sets = seeded_label_sets(EquiprobableSwapModifier(.1), labels, 60)
                    result = StableStats(self.x, sets, wrapper(), np.asarray(labels)).calculate_stable_stats()
                    np.testing.assert_allclose(result.all_pvalues, expected.all_pvalues, rtol=1e-12)
                    self.assertAlmostEqual(result.original_pvalue, expected.original_pvalue, places=14)

    def test_modified_labels_keep_the_coding_and_change_the_same_samples(self):
        expected = np.array(seeded_label_sets(EquiprobableSwapModifier(.1), self.group, 60)) != self.group
        self.assertTrue(expected.any())
        for name, labels in self.codings.items():
            with self.subTest(coding=name):
                modifier = EquiprobableSwapModifier(.1)
                sets = np.array(seeded_label_sets(modifier, labels, 60))
                self.assertEqual(set(np.unique(sets)), set(np.unique(labels)))
                np.testing.assert_array_equal(sets != np.asarray(labels), expected)
                self.assertAlmostEqual(modifier.last_avg_num_of_modified_labels, expected.sum()/60)

    def test_boolean_labels_stay_boolean(self):
        sets = seeded_label_sets(EquiprobableSwapModifier(.1), self.group, 5)
        self.assertTrue(all(labels.dtype == bool for labels in sets))

    def test_probabilities_may_be_a_series(self):
        q = np.linspace(0, .3, 40)
        sets = [seeded_label_sets(ProbabilityPerSampleLabelsModifier(p), self.group, 20)
                for p in (q, pd.Series(q, index=range(100, 140)))]
        np.testing.assert_array_equal(*sets)


class EmptyGroupTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([0, 0, 0, 1, 1, 1])
        self.sets = [self.labels, np.zeros(6, int), np.array([0, 0, 1, 1, 1, 1]), np.ones(6, int)]

    def test_empty_group_counts_as_not_significant(self):
        x = np.array([1., 2, 3, 10, 11, 12])
        survival = np.column_stack((x, np.ones(6)))
        for data, wrapper in [(x, WilcoxonRankSumStatTestWrapper()), (x, TTestWrapper()),
                              (survival, LogRankStatTestWrapper())]:
            with self.subTest(test=type(wrapper).__name__):
                with self.assertWarnsRegex(UserWarning, "2 of 4 modified label sets"):
                    result = StableStats(data, self.sets, wrapper, self.labels).calculate_stable_stats()
                self.assertEqual(result.num_undefined, 2)
                self.assertEqual(result.K, 4)
                np.testing.assert_array_equal(result.all_pvalues[[1, 3]], 1)
                self.assertEqual(result.SPVC(.999), .5)
                self.assertEqual(result.SPV(.25), 1)

    def test_no_warning_without_empty_groups(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = StableStats(np.arange(6.), self.sets[:1], None, self.labels).calculate_stable_stats()
        self.assertEqual(result.num_undefined, 0)

    def test_small_groups_run_to_the_end(self):
        labels = np.repeat([1, 2], 3)
        sets = seeded_label_sets(EquiprobableSwapModifier(.3), labels, 500)
        with self.assertWarns(UserWarning):
            result = StableStats(np.arange(6.), sets, None, labels).calculate_stable_stats()
        self.assertEqual(result.num_undefined, sum(len(np.unique(s)) == 1 for s in sets))
        self.assertGreater(result.num_undefined, 0)


class AllFeaturesTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.labels = np.where(np.arange(45) < 17, "LumA", "other")
        x = rng.normal(size=(45, 12)) + np.linspace(0, 1.2, 12)*(self.labels == "LumA")[:, None]
        x[:, 3:6] = np.round(x[:, 3:6])           # ties
        x[:, 6] = (x[:, 6] > 0)                   # two values
        x[:, 7] = np.exp(3*x[:, 7])               # long tail
        self.x = pd.DataFrame(x, columns=[f"gene{i}" for i in range(12)])
        self.q = rng.beta(.6, 4, size=45)

    def assert_same_as_one_feature_at_a_time(self, x, sets, labels, tau, delta):
        table = stable_wilcoxon_all_features(x, sets, labels, tau=tau, delta=delta)
        for i, name in enumerate(table.index):
            one = StableStats(np.asarray(x)[:, i], sets, WilcoxonRankSumStatTestWrapper(), labels)
            one = one.calculate_stable_stats()
            np.testing.assert_allclose(
                table.loc[name].to_numpy(), [one.original_pvalue, one.SPVC(tau), one.SPV(delta)], rtol=1e-9)
        return table

    def test_same_as_one_feature_at_a_time(self):
        for modifier in [EquiprobableSwapModifier(.05), ProbabilityPerSampleLabelsModifier(self.q)]:
            for tau, delta in [(.05, .05), (.01, .2), (.3, .01)]:
                with self.subTest(modifier=type(modifier).__name__, tau=tau, delta=delta):
                    sets = seeded_label_sets(modifier, self.labels, 333)
                    table = self.assert_same_as_one_feature_at_a_time(self.x, sets, self.labels, tau, delta)
                    self.assertEqual(list(table.index), list(self.x.columns))
                    self.assertEqual(list(table.columns), ["original_pvalue", "SPVC", "SPV"])

    def test_blocks_do_not_change_the_result(self):
        import stable_statistics.all_features as module
        sets = seeded_label_sets(EquiprobableSwapModifier(.05), self.labels, 333)
        expected = stable_wilcoxon_all_features(self.x, sets, self.labels)
        saved = module.P_VALUES_PER_BLOCK, module.LABEL_SETS_PER_BLOCK
        try:
            module.P_VALUES_PER_BLOCK, module.LABEL_SETS_PER_BLOCK = 1000, 50
            pd.testing.assert_frame_equal(stable_wilcoxon_all_features(self.x, sets, self.labels), expected)
        finally:
            module.P_VALUES_PER_BLOCK, module.LABEL_SETS_PER_BLOCK = saved

    def test_empty_groups_count_as_not_significant(self):
        labels = np.repeat([0, 1], 4)
        x = np.random.default_rng(1).normal(size=(8, 5)) + 2*labels[:, None]
        sets = seeded_label_sets(EquiprobableSwapModifier(.35), labels, 400)
        self.assertTrue(any(len(np.unique(s)) == 1 for s in sets))
        with self.assertWarnsRegex(UserWarning, "only one group"):
            self.assert_same_as_one_feature_at_a_time(x, sets, labels, .2, .05)

    def test_missing_or_constant_feature_gives_nan(self):
        x = self.x.copy()
        x.loc[4, "gene2"] = np.nan
        x["gene8"] = 7.
        sets = seeded_label_sets(EquiprobableSwapModifier(.05), self.labels, 100)
        table = stable_wilcoxon_all_features(x, sets, self.labels)
        self.assertEqual(list(table.index[table.isna().all(axis=1)]), ["gene2", "gene8"])
        self.assertEqual(int(table.isna().any(axis=1).sum()), 2)
        rest = [c for c in x if c not in ("gene2", "gene8")]
        pd.testing.assert_frame_equal(table.loc[rest], stable_wilcoxon_all_features(x[rest], sets, self.labels))

    def test_rejects_misaligned_input(self):
        sets = seeded_label_sets(EquiprobableSwapModifier(.05), self.labels, 10)
        with self.assertRaisesRegex(ValueError, "one row per sample"):
            stable_wilcoxon_all_features(self.x.T, sets, self.labels)
        with self.assertRaisesRegex(ValueError, "45 labels"):
            stable_wilcoxon_all_features(self.x, [s[:40] for s in sets], self.labels)
        with self.assertRaisesRegex(ValueError, "not in the original labels"):
            stable_wilcoxon_all_features(self.x, sets, np.where(self.labels == "LumA", 1, 0))


if __name__ == "__main__":
    unittest.main()
