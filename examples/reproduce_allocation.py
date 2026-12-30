"""Separate the number of centroid-based label flips from their allocation.

Run from the repository root after placing MAINZ_pam50.csv and Micma_pam50.csv
in examples/data, with requirements-paper.txt. See REPRODUCIBILITY.md.

For each cohort (theta = 0.7, tau = 0.05) the script reports
1. SPVC when every flip probability is replaced by its average over the observed
   class (class-average column of Table 2). This keeps the expected number of
   flips in each direction. Seeds and draws repeat reproduce_robustness.py.
2. the expected WRS rank contrast in main-text Eq. 15, split into the effect of
   the flip rates and the effect of their allocation.
3. a reassignment test: the same probabilities are shuffled among the samples of
   each observed class, and SPVC is estimated again for every assignment.
"""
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
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'stable_statistics_lib'))
from stable_statistics.stat_test_wrappers import (
    LogRankStatTestWrapper, TTestWrapper, WilcoxonRankSumStatTestWrapper)

SEEDS = [42, 123, 2024, 2025, 2026]
BLOCK, PER_SEED = 1000, 10000
THETA, TAU = .7, .05
REASSIGNMENT_SEED = 20261230
NAMES = {'wrs': 'WRS', 'ttest': 't-test', 'logrank': 'log-rank'}
checks = {'direct_checks': 0, 'max_abs_error': 0.}


def wilson(count, n):
    z = stats.norm.ppf(.975)
    p = count/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0., center-radius), min(1., center+radius)


class Cohort:
    """Labels, centroid-based flip probabilities and vectorized tests."""

    def __init__(self, name, path):
        df = pd.read_csv(path)
        self.name, self.n = name, len(df)
        self.y = df.PAM50.eq('LumA').to_numpy()
        self.x = df.Lympho.to_numpy(float)
        other = [c for c in df if c.startswith('DistanceToCom_') and c != 'DistanceToCom_LumA']
        ep = np.exp(-df.DistanceToCom_LumA.to_numpy())
        eo = np.exp(-df[other].min(axis=1).to_numpy())
        confidence = np.where(self.y, ep/(ep+eo), 1-ep/(ep+eo))
        self.q = 1-np.minimum(confidence/THETA, 1)

        ties = np.unique(self.x, return_counts=True)[1].astype(float)
        self.ranks = stats.rankdata(self.x)-(self.n+1)/2
        self.rank_scale = (self.n+1-np.sum(ties**3-ties)/(self.n*(self.n-1)))/12
        self.centered = self.x-self.x.mean()
        self.tests = ['wrs', 'ttest']
        if name == 'MAINZ':
            self.tests.append('logrank')
            self.survival = df[['time', 'event']].to_numpy(float)
            t, e = self.survival.T
            event_times = np.unique(t[e == 1])[:, None]
            self.at_risk = (t >= event_times).astype(float)
            self.events = ((t == event_times) & (e == 1)).astype(float)
            r, d = self.at_risk.sum(axis=1)[:, None], self.events.sum(axis=1)[:, None]
            self.r, self.d = r, d
            self.hyper = np.divide(d*(r-d), r-1, out=np.zeros_like(r), where=r > 1)
            # reproduce_robustness.py draws survival labels in order of time.
            # Tied times follow NumPy's default sort, which can differ between
            # processors and move log-rank SPVC by a few thousandths.
            self.time_row = np.argsort(df.sort_values('time').index.to_numpy())

    def pvalues(self, test, labels):
        """Two-sided p-values for a boolean samples-by-draws label matrix."""
        n1 = labels.sum(axis=0).astype(float)
        n0 = self.n-n1
        assert np.all((n1 > 1) & (n0 > 1))
        if test == 'wrs':
            return 2*stats.norm.sf(np.abs(self.ranks@labels)/np.sqrt(n1*n0*self.rank_scale))
        if test == 'ttest':
            s1 = self.centered@labels
            pooled = (np.sum(self.centered**2)-s1**2/n1-s1**2/n0)/(self.n-2)
            return 2*stats.t.sf(np.abs(s1/n1+s1/n0)/np.sqrt(pooled*(1/n1+1/n0)), self.n-2)
        at_risk = self.at_risk@labels
        score = (self.events@labels-at_risk*self.d/self.r).sum(axis=0)
        share = at_risk/self.r
        return 2*stats.norm.sf(np.abs(score)/np.sqrt((share*(1-share)*self.hyper).sum(axis=0)))

    def check_direct(self, test, labels, p):
        """Compare a few draws with the package's own test wrappers."""
        wrapper = {'wrs': WilcoxonRankSumStatTestWrapper, 'ttest': TTestWrapper,
                   'logrank': LogRankStatTestWrapper}[test]()
        x = self.survival if test == 'logrank' else self.x
        idx = np.linspace(0, labels.shape[1]-1, 12, dtype=int)
        direct = np.array([wrapper.calculate_pval(x, labels[:, i]) for i in idx], float)
        np.testing.assert_allclose(p[idx], direct, rtol=1e-8, atol=1e-12)
        checks['direct_checks'] += len(idx)
        checks['max_abs_error'] = max(checks['max_abs_error'], float(np.abs(p[idx]-direct).max()))


def class_average(cohort):
    """SPVC under the centroid model and under its class averages, same draws."""
    y, q = cohort.y, cohort.q
    models = {'centroid': q, 'class_average': np.where(y, q[y].mean(), q[~y].mean())}
    hits = {(m, t): [] for m in models for t in cohort.tests}
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        for block in range(PER_SEED//BLOCK):
            draws = {'wrs': rng.random_sample((cohort.n, BLOCK))}
            draws['ttest'] = draws['wrs']
            if 'logrank' in cohort.tests:
                draws['logrank'] = rng.random_sample((cohort.n, BLOCK))[cohort.time_row]
            for (model, test), found in hits.items():
                labels = y[:, None] ^ (draws[test] <= models[model][:, None])
                p = cohort.pvalues(test, labels)
                found.append(int(np.sum(p <= TAU)))
                if seed == SEEDS[0] and block == 0:
                    cohort.check_direct(test, labels, p)
    rows = []
    for (model, test), found in hits.items():
        k = len(SEEDS)*PER_SEED
        per_seed = np.reshape(found, (len(SEEDS), -1)).sum(axis=1)/PER_SEED
        low, high = wilson(sum(found), k)
        rows.append(dict(cohort=cohort.name, model=model, test=test,
                         expected_flips=float(models[model].sum()), K=k, spvc=sum(found)/k,
                         wilson_low=low, wilson_high=high,
                         spvc_seed_min=per_seed.min(), spvc_seed_max=per_seed.max()))
    return pd.DataFrame(rows)


def wrs_contrast(cohort):
    """E[S*]/S from Eq. 15: flip rates alone, allocation, and their sum."""
    a, y, q = cohort.ranks, cohort.y, cohort.q
    s = a[y].sum()
    allocation = (np.sum((a[~y]-a[~y].mean())*(q[~y]-q[~y].mean()))
                  - np.sum((a[y]-a[y].mean())*(q[y]-q[y].mean())))/s
    row = dict(cohort=cohort.name, observed_contrast=s, flip_rates=1-q[~y].mean()-q[y].mean(),
               allocation=allocation)
    row['total'] = row['flip_rates']+allocation
    np.testing.assert_allclose(row['total'], 1+np.sum(np.where(y, -1, 1)*a*q)/s, rtol=1e-10)
    return row


def lympho_means(cohort):
    """Mean Lympho of samples that can and cannot be flipped, by observed class."""
    rows = []
    for group, members in [('LumA', cohort.y), ('not-LumA', ~cohort.y)]:
        for can_flip in [True, False]:
            chosen = members & ((cohort.q > 0) == can_flip)
            rows.append(dict(cohort=cohort.name, observed_class=group, can_flip=can_flip,
                             n=int(chosen.sum()), mean_lympho=float(cohort.x[chosen].mean())))
    return rows


def reassignment_test(cohort, observed, assignments, draws):
    """How often random allocations of the same probabilities reach the observed SPVC."""
    rng = np.random.default_rng(REASSIGNMENT_SEED)
    classes = [np.flatnonzero(cohort.y), np.flatnonzero(~cohort.y)]

    def spvc(q, k):
        labels = cohort.y[:, None] ^ (rng.random((cohort.n, k), dtype=np.float32) < q[:, None])
        return [np.mean(cohort.pvalues(test, labels) <= TAU) for test in cohort.tests]

    # Consistency check: the centroid model itself with this generator, K = 50000.
    repeat = np.mean([spvc(cohort.q, 2000) for _ in range(25)], axis=0)
    values = np.empty((assignments, len(cohort.tests)))
    for i in range(assignments):
        q = np.empty(cohort.n)
        for members in classes:
            q[members] = cohort.q[rng.permutation(members)]
        values[i] = spvc(q, draws)
    rows = []
    for j, test in enumerate(cohort.tests):
        reached = int(np.sum(values[:, j] >= observed[test]))
        low, high = np.quantile(values[:, j], [.025, .975])
        rows.append(dict(cohort=cohort.name, test=test, centroid_spvc=observed[test],
                         centroid_spvc_repeat=repeat[j], assignments=assignments,
                         draws_per_assignment=draws, mean_spvc=values[:, j].mean(),
                         spvc_q025=low, spvc_q975=high, reached=reached,
                         share_reached=reached/assignments,
                         permutation_p=(reached+1)/(assignments+1)))
    return pd.DataFrame(rows), values


def compare_with_robustness(table, path):
    """Centroid SPVC must repeat reproduce_robustness.py run on the same computer."""
    if not path.exists():
        print(f'\n{path} not found; compare the centroid values with Table 2.')
        return
    saved = pd.read_csv(path)
    saved = saved[saved.K_per_seed.eq(PER_SEED)].set_index('analysis').spvc
    different = []
    for r in table[table.model.eq('centroid')].itertuples():
        expected = saved[f'{r.cohort}_theta_0p7_{r.test}']
        if abs(expected-r.spvc) > 1e-12:
            different.append(f'  {r.cohort} {NAMES[r.test]}: {r.spvc:.4f} here, {expected:.4f} there')
    print(f'\nCentroid values {"differ from" if different else "match"} {path}')
    for line in different:
        print(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=ROOT/'examples/data')
    parser.add_argument('--output', type=Path, default=ROOT/'output/allocation')
    parser.add_argument('--robustness-results', type=Path, default=ROOT/'output/robustness')
    parser.add_argument('--cohorts', nargs='+', choices=['MAINZ', 'Micma'], default=['MAINZ', 'Micma'])
    parser.add_argument('--assignments', type=int, default=10000)
    parser.add_argument('--draws', type=int, default=2000, help='label draws per assignment')
    args = parser.parse_args()
    missing = [f'{n}_pam50.csv' for n in args.cohorts if not (args.data/f'{n}_pam50.csv').exists()]
    if missing:
        parser.error(f'{" and ".join(missing)} not found in {args.data}; see REPRODUCIBILITY.md')
    args.output.mkdir(parents=True, exist_ok=True)

    tables, contrasts, means, reassigned, values, inputs = [], [], [], [], {}, {}
    for name in args.cohorts:
        path = args.data/f'{name}_pam50.csv'
        inputs[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        cohort = Cohort(name, path)
        table = class_average(cohort)
        tables.append(table)
        contrasts.append(wrs_contrast(cohort))
        means += lympho_means(cohort)
        observed = table[table.model.eq('centroid')].set_index('test').spvc
        result, values[name] = reassignment_test(cohort, observed, args.assignments, args.draws)
        reassigned.append(result)
        print(f'{name}: complete', flush=True)
    table, reassigned = pd.concat(tables), pd.concat(reassigned)
    contrasts, means = pd.DataFrame(contrasts), pd.DataFrame(means)

    table.to_csv(args.output/'class_average.csv', index=False)
    contrasts.to_csv(args.output/'wrs_contrast.csv', index=False)
    means.to_csv(args.output/'lympho_means.csv', index=False)
    reassigned.to_csv(args.output/'reassignment.csv', index=False)
    np.savez_compressed(args.output/'reassignment_spvc.npz', **values)
    manifest = dict(theta=THETA, tau=TAU, seeds=SEEDS, K=len(SEEDS)*PER_SEED, block_size=BLOCK,
                    class_average_rng='NumPy legacy RandomState/MT19937, as in reproduce_robustness.py',
                    assignments=args.assignments, draws_per_assignment=args.draws,
                    reassignment_rng=f'NumPy default_rng/PCG64, seed {REASSIGNMENT_SEED} for each cohort',
                    versions=dict(python=platform.python_version(), numpy=np.__version__,
                                  scipy=scipy.__version__, pandas=pd.__version__),
                    input_sha256=inputs, validation=checks,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')

    print('\nTable 2: SPVC at tau = 0.05 [95% Monte Carlo interval]')
    for (name, test), rows in table.groupby(['cohort', 'test'], sort=False):
        average, centroid = (rows[rows.model.eq(m)].iloc[0] for m in ['class_average', 'centroid'])
        print(f'  {name:5s} {NAMES[test]:8s}  class average {average.spvc:.4f} '
              f'[{average.wilson_low:.4f}, {average.wilson_high:.4f}]   centroid {centroid.spvc:.4f}')
    print('\nEq. 15: expected WRS contrast as a share of the observed contrast')
    for r in contrasts.itertuples():
        print(f'  {r.cohort:5s} flip rates alone {r.flip_rates:.3f}, with allocation {r.total:.3f}')
    print('\nMean Lympho (number of samples)')
    for r in means.itertuples():
        print(f'  {r.cohort:5s} {r.observed_class:8s} {"can" if r.can_flip else "cannot":6s} flip '
              f'{r.mean_lympho:.2f} ({r.n})')
    print(f'\nRandom assignments that reach the centroid SPVC, of {args.assignments}')
    for r in reassigned.itertuples():
        print(f'  {r.cohort:5s} {NAMES[r.test]:8s} {r.reached:5d} ({100*r.share_reached:.1f}%), '
              f'permutation p {r.permutation_p:.4f}')
    compare_with_robustness(table, args.robustness_results/'pooled.csv')


if __name__ == '__main__':
    start = time.monotonic()
    with threadpool_limits(limits=2):
        main()
    print(f'\nFinished in {time.monotonic()-start:.1f}s', flush=True)
