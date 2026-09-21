"""Synthetic example; no study data or reference outputs required."""
import numpy as np
from stable_statistics.labels_modifier import ProbabilityPerSampleLabelsModifier
from stable_statistics.stable_stats import StableStats
from stable_statistics.stat_test_wrappers import WilcoxonRankSumStatTestWrapper

rng = np.random.RandomState(2026)
labels = np.r_[np.zeros(50, dtype=int), np.ones(50, dtype=int)]
x = rng.normal(size=100) + 0.5*labels
probabilities = np.full(len(labels), 0.03)  # Supply your own sample-aligned vector.
np.random.seed(42)
perturbed = ProbabilityPerSampleLabelsModifier(probabilities).modify_labels(labels, 1000)
result = StableStats(x, perturbed, WilcoxonRankSumStatTestWrapper(), labels).calculate_stable_stats()
print(f'Original p: {result.original_pvalue:.7f}')
print(f'SPVC(0.05): {result.SPVC(0.05):.3f}')
print(f'SPV(0.05): {result.SPV(0.05):.7f}')
