"""Range of the MAINZ log-rank p-value when up to three labels change.

Run from the repository root after placing MAINZ_pam50.csv in examples/data,
with requirements-paper.txt. See REPRODUCIBILITY.md.

LoRSI (Galili et al., 2021) gives the range of the log-rank p-value over every
possible change of a given number of labels. This script finds that range for
LumA versus the other subtypes by trying every set of one, two and three
samples. It reports two-sided p-values, as in the paper, and one-sided p-values,
as in Galili et al. (2021). The result does not depend on random numbers.
"""
from itertools import chain, combinations
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'stable_statistics_lib'))
from stable_statistics.stat_test_wrappers import LogRankStatTestWrapper

TAU = .05
MAX_CHANGES = 3
RANDOM_CHECKS, CHECK_SEED = 300, 20261230


class LogRankChanges:
    """Log-rank p-values after flipping the labels of chosen samples.

    The pooled risk sets do not depend on the labels, so the log-rank score is
    linear in the labels and its hypergeometric variance is quadratic. A set of
    flips therefore adds one term per sample to the score, and one term per
    sample and one per pair of samples to the variance. No approximation is
    made.
    """

    def __init__(self, survival, y):
        self.survival, self.y = survival, y
        t, e = survival.T
        event_times = np.unique(t[e == 1])
        at_risk = (t[:, None] >= event_times).astype(float)
        events = (t[:, None] == event_times) & (e[:, None] == 1)
        r, d = at_risk.sum(axis=0), events.sum(axis=0)
        r1 = at_risk[y].sum(axis=0)
        weight = np.divide(d*(r-d), r**2*(r-1), out=np.zeros_like(r), where=r > 1)
        residual = e-at_risk@(d/r)
        shared = (at_risk*weight)@at_risk.T
        sign = np.where(y, -1., 1.)
        self.score = residual[y].sum()
        self.variance = np.sum(weight*r1*(r-r1))
        self.score_change = sign*residual
        self.variance_change = sign*(at_risk@(weight*(r-2*r1)))-np.diag(shared)
        self.pair_change = -2*np.outer(sign, sign)*shared

    def pvalues(self, sets):
        """Two-sided and one-sided p-values, one per row of sample indices.

        The one-sided test keeps the direction of the original difference.
        """
        score = self.score+self.score_change[sets].sum(axis=1)
        variance = self.variance+self.variance_change[sets].sum(axis=1)
        for i, j in combinations(range(sets.shape[1]), 2):
            variance += self.pair_change[sets[:, i], sets[:, j]]
        z = np.sign(self.score)*score/np.sqrt(variance)
        return 2*stats.norm.sf(np.abs(z)), stats.norm.sf(z)

    def direct_pvalue(self, changed):
        """Two-sided p-value from the package's own log-rank test."""
        labels = self.y.copy()
        labels[changed] = ~labels[changed]
        return LogRankStatTestWrapper().calculate_pval(self.survival, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=ROOT/'examples/data')
    parser.add_argument('--output', type=Path, default=ROOT/'output/lorsi')
    args = parser.parse_args()
    path = args.data/'MAINZ_pam50.csv'
    if not path.exists():
        parser.error(f'{path.name} not found in {args.data}; see REPRODUCIBILITY.md')
    args.output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(path)
    n = len(df)
    changes = LogRankChanges(df[['time', 'event']].to_numpy(float), df.PAM50.eq('LumA').to_numpy())
    original, original_one_sided = (p[0] for p in changes.pvalues(np.empty((1, 0), dtype=int)))
    np.testing.assert_allclose(original, changes.direct_pvalue([]), rtol=1e-8)

    rng = np.random.default_rng(CHECK_SEED)
    rows, errors = [], []
    two_sided, one_sided = [original, original], [original_one_sided, original_one_sided]
    for k in range(1, MAX_CHANGES+1):
        sets = np.fromiter(chain.from_iterable(combinations(range(n), k)), dtype=int).reshape(-1, k)
        p, p1 = changes.pvalues(sets)
        # Check the extremes and random sets (every set when k = 1) directly.
        checked = np.arange(len(sets)) if len(sets) <= RANDOM_CHECKS else np.concatenate(
            [[p.argmin(), p.argmax()], rng.choice(len(sets), RANDOM_CHECKS, replace=False)])
        direct = np.array([changes.direct_pvalue(sets[i]) for i in checked])
        np.testing.assert_allclose(p[checked], direct, rtol=1e-8, atol=1e-12)
        errors.append(np.abs(p[checked]-direct))
        # Ranges are over at most k changes, so they include the smaller sets.
        two_sided = [min(two_sided[0], p.min()), max(two_sided[1], p.max())]
        one_sided = [min(one_sided[0], p1.min()), max(one_sided[1], p1.max())]
        rows.append(dict(max_labels_changed=k, sets_of_this_size=len(sets),
                         p_min=two_sided[0], p_max=two_sided[1],
                         p_min_one_sided=one_sided[0], p_max_one_sided=one_sided[1],
                         sets_above_tau=int(np.sum(p > TAU))))
    table, errors = pd.DataFrame(rows), np.concatenate(errors)

    table.to_csv(args.output/'logrank_range.csv', index=False)
    manifest = dict(comparison='MAINZ survival, LumA versus other subtypes', n=n, tau=TAU,
                    original_p=original, original_p_one_sided=original_one_sided,
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, pandas=pd.__version__),
                    input_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()},
                    validation=dict(direct_checks=len(errors), max_abs_error=float(errors.max())),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

    print(f'MAINZ log-rank, LumA versus other subtypes (n = {n})')
    print(f'Original p: {original:.4f} two-sided, {original_one_sided:.4f} one-sided\n')
    print('Range of p over every change of up to k labels')
    for r in table.itertuples():
        print(f'  k = {r.max_labels_changed}: {r.p_min:.4f} to {r.p_max:.4f} two-sided, '
              f'{r.p_min_one_sided:.4f} to {r.p_max_one_sided:.4f} one-sided; '
              f'p > {TAU} in {r.sets_above_tau} of the {r.sets_of_this_size} sets of size '
              f'{r.max_labels_changed}')
    print(f'\n{len(errors)} p-values checked with the package, '
          f'largest difference {errors.max():.1e}')


if __name__ == '__main__':
    start = time.monotonic()
    main()
    print(f'Finished in {time.monotonic()-start:.1f}s', flush=True)
