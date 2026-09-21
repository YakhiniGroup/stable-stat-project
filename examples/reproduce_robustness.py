"""Reproduce the supplementary convergence and parameter-sensitivity study.

Run after examples/reproduce_paper.py with requirements-paper.txt.
Uses exact vectorized test formulas, checked against SciPy and saved paper runs.
"""
from pathlib import Path
from collections import defaultdict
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
REPO = ROOT
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=ROOT/'output/robustness')
parser.add_argument('--primary-results', type=Path, default=ROOT/'output/paper')
args = parser.parse_args()
OUT = args.output
PRIMARY_RESULTS = args.primary_results
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'pvalues').mkdir(exist_ok=True)
(OUT / 'probabilities').mkdir(exist_ok=True)
SEEDS = [42, 123, 2024, 2025, 2026]
KS = [1000, 5000, 10000]
BLOCK = 1000
THETAS = [.6, .7, .8]
SIGMAS = [.25, .5, 1.0]
sys.path.insert(0, str(REPO / 'stable_statistics_lib'))
from stable_statistics.stat_test_wrappers import LogRankStatTestWrapper

validation = {'direct_scipy_checks': 0, 'direct_scipy_max_abs_error': 0.,
              'paper_arrays_checked': 0, 'paper_pvalues_checked': 0,
              'paper_max_abs_error': 0., 'paper_threshold_counts_match': True}
metadata = {}
results = defaultdict(dict)
flip_results = defaultdict(dict)
model_metadata = {}


def slug(x):
    return str(x).replace('.', 'p').replace(' ', '_')


def wilson(count, n):
    z = stats.norm.ppf(.975)
    p = count / n
    denom = 1 + z*z/n
    center = (p + z*z/(2*n)) / denom
    radius = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denom
    return max(0., center-radius), min(1., center+radius)


class RankTests:
    def __init__(self, x):
        x = np.asarray(x, float)
        self.x = x if x.ndim == 2 else x[:, None]
        self.n, self.f = self.x.shape
        self.ranks = stats.rankdata(self.x, axis=0) - (self.n+1)/2
        self.var_scale = np.empty(self.f)
        for j in range(self.f):
            counts = np.unique(self.x[:, j], return_counts=True)[1].astype(float)
            self.var_scale[j] = (self.n+1 - np.sum(counts**3-counts)/(self.n*(self.n-1))) / 12
        self.centered = self.x - self.x.mean(axis=0)

    def wrs(self, labels):
        n1 = labels.sum(axis=0).astype(float)
        n0 = self.n-n1
        assert np.all((n1 > 0) & (n0 > 0))
        z = (labels.T @ self.ranks) / np.sqrt((n1*n0)[:, None]*self.var_scale[None, :])
        return 2*stats.norm.sf(np.abs(z))

    def ttest(self, labels):
        n1 = labels.sum(axis=0).astype(float)[:, None]
        n0 = self.n-n1
        assert np.all((n1 > 1) & (n0 > 1))
        s1 = labels.T @ self.centered
        ss1 = labels.T @ (self.centered**2)
        s0 = self.centered.sum(axis=0)-s1
        ss0 = (self.centered**2).sum(axis=0)-ss1
        pooled = (ss1-s1*s1/n1+ss0-s0*s0/n0)/(self.n-2)
        t = (s1/n1-s0/n0)/np.sqrt(pooled*(1/n1+1/n0))
        return 2*stats.t.sf(np.abs(t), self.n-2)


class SurvivalTest:
    def __init__(self, x):
        self.x = np.asarray(x, float)
        t, e = self.x.T
        event_times = np.unique(t[e == 1])
        self.at_risk = (t[None, :] >= event_times[:, None]).astype(float)
        self.events = ((t[None, :] == event_times[:, None]) & (e[None, :] == 1)).astype(float)
        self.n = self.at_risk.sum(axis=1)[:, None]
        self.d = self.events.sum(axis=1)[:, None]

    def pvalues(self, labels):
        n1 = self.at_risk @ labels
        d1 = self.events @ labels
        score = (d1 - n1*self.d/self.n).sum(axis=0)
        frac = n1/self.n
        factor = np.divide(self.d*(self.n-self.d), self.n-1,
                           out=np.zeros_like(self.n), where=self.n > 1)
        variance = (frac*(1-frac)*factor).sum(axis=0)
        assert np.all(variance > 0)
        return 2*stats.norm.sf(np.abs(score)/np.sqrt(variance))


def check_direct(x, labels, p, test):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    idx = np.linspace(0, labels.shape[1]-1, 12, dtype=int)
    for i in idx:
        y = labels[:, i]
        if test == 'logrank':
            direct = np.asarray([LogRankStatTestWrapper().calculate_pval(x, y)])
            got = np.asarray([p[i]])
        elif test == 'wrs':
            direct = np.asarray([stats.mannwhitneyu(x[y,j], x[~y,j], alternative='two-sided',
                     method='asymptotic', use_continuity=False).pvalue for j in range(x.shape[1])])
            got = p[i]
        else:
            direct = np.asarray([stats.ttest_ind(x[y,j], x[~y,j], equal_var=True).pvalue
                                 for j in range(x.shape[1])])
            got = p[i]
        np.testing.assert_allclose(got, direct, rtol=1e-8, atol=1e-12)
        validation['direct_scipy_checks'] += len(direct)
        validation['direct_scipy_max_abs_error'] = max(validation['direct_scipy_max_abs_error'],
                                                      float(np.max(np.abs(got-direct))))


def model(name, dataset, scenario, param, value, q, sample_names):
    q = np.asarray(q, float)
    assert np.isfinite(q).all() and np.all((q >= 0) & (q <= 1))
    model_metadata[name] = {'dataset': dataset, 'scenario': scenario, 'parameter': param,
                            'parameter_value': value, 'N': len(q),
                            'expected_flips': float(q.sum()), 'mean_swap_probability': float(q.mean()),
                            'max_swap_probability': float(q.max())}
    pd.DataFrame({'sample': sample_names, 'swap_probability': q}).to_csv(
        OUT/'probabilities'/f'{name}.csv', index=False)


def record(key, model_name, test, feature, paper_key, seed, block_p, block_flips):
    p = np.concatenate(block_p)
    flips = np.concatenate(block_flips)
    assert len(p) == max(KS) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    metadata[key] = dict(model_metadata[model_name], model=model_name, test=test,
                         feature=feature, paper_key=paper_key)
    results[key][seed] = p
    flip_results[key][seed] = flips
    if seed == 42 and paper_key:
        saved = np.load(PRIMARY_RESULTS/f'{paper_key}.npz')['pvalues']
        np.testing.assert_allclose(p[:BLOCK], saved, rtol=1e-8, atol=1e-12)
        for tau in [.05, .02, .01]:
            np.testing.assert_array_equal(p[:BLOCK] <= tau, saved <= tau)
        validation['paper_arrays_checked'] += 1
        validation['paper_pvalues_checked'] += len(saved)
        validation['paper_max_abs_error'] = max(validation['paper_max_abs_error'],
                                                float(np.max(np.abs(p[:BLOCK]-saved))))


def run_cohort(dataset):
    df = pd.read_csv(REPO/'examples/data'/f'{dataset}_pam50.csv')
    y = df.PAM50.eq('LumA').to_numpy()
    x = df.Lympho.to_numpy()
    rank = RankTests(x)
    other = [c for c in df if c.startswith('DistanceToCom_') and c != 'DistanceToCom_LumA']
    ep = np.exp(-df.DistanceToCom_LumA.to_numpy())
    eo = np.exp(-df[other].min(axis=1).to_numpy())
    confidence = np.where(y, ep/(ep+eo), 1-ep/(ep+eo))
    probs = {theta: 1-np.minimum(confidence/theta, 1) for theta in THETAS}
    uniform_name = f'{dataset}_uniform'
    model(uniform_name, dataset, 'uniform', 'swap_probability', .03,
          np.full(len(df), .03), df.samplename)
    for theta, q in probs.items():
        model(f'{dataset}_theta_{slug(theta)}', dataset, 'centroid', 'theta', theta, q, df.samplename)
    if dataset == 'MAINZ':
        sdf = df.sort_values('time')
        order = sdf.index.to_numpy()
        sy = y[order]
        sx = sdf[['time', 'event']].to_numpy()
        survival = SurvivalTest(sx)
    tests = ['wrs', 'ttest'] + (['logrank'] if dataset == 'MAINZ' else [])
    for seed in SEEDS:
        ru, rc = np.random.RandomState(seed), np.random.RandomState(seed)
        accum, flips = defaultdict(list), defaultdict(list)
        for block in range(max(KS)//BLOCK):
            for test in tests:
                yy = sy if test == 'logrank' else y
                u = ru.random_sample((len(df), BLOCK))
                labels = yy[:, None] ^ (u <= .03)
                p = survival.pvalues(labels) if test == 'logrank' else getattr(rank, test)(labels)[:, 0]
                accum[(uniform_name, test)].append(p)
                flips[(uniform_name, test)].append((u <= .03).sum(axis=0))
                if block == 0 and seed == 42:
                    check_direct(sx if test == 'logrank' else x, labels,
                                 p if test == 'logrank' else p[:, None], test)
            u = rc.random_sample((len(df), BLOCK))
            us = rc.random_sample((len(df), BLOCK)) if dataset == 'MAINZ' else None
            for theta, q in probs.items():
                mn = f'{dataset}_theta_{slug(theta)}'
                labels = y[:, None] ^ (u <= q[:, None])
                for test in ['wrs', 'ttest']:
                    p = getattr(rank, test)(labels)[:, 0]
                    accum[(mn, test)].append(p)
                    flips[(mn, test)].append((u <= q[:, None]).sum(axis=0))
                    if block == 0 and seed == 42:
                        check_direct(x, labels, p[:, None], test)
                if dataset == 'MAINZ':
                    slabels = sy[:, None] ^ (us <= q[order, None])
                    p = survival.pvalues(slabels)
                    accum[(mn, 'logrank')].append(p)
                    flips[(mn, 'logrank')].append((us <= q[order, None]).sum(axis=0))
                    if block == 0 and seed == 42:
                        check_direct(sx, slabels, p, 'logrank')
        for (mn, test), pp in accum.items():
            base = mn == uniform_name or mn == f'{dataset}_theta_0p7'
            pk = f'{dataset}_{"uniform" if mn == uniform_name else "centroid"}_{test}' if base else None
            record(f'{mn}_{test}', mn, test, 'survival' if test == 'logrank' else 'Lympho',
                   pk, seed, pp, flips[(mn, test)])
        print(f'{dataset} seed {seed}: complete', flush=True)


def run_wine():
    df = pd.read_csv(REPO/'examples/data/wine_data.csv').dropna()
    y = df.quality.gt(7.5).to_numpy()
    features = [f for f in df.columns if f not in ['quality', 'type'] and
                stats.mannwhitneyu(df.loc[y,f], df.loc[~y,f], alternative='two-sided',
                   method='asymptotic', use_continuity=False).pvalue <= .05]
    x = df[features].to_numpy()
    rank = RankTests(x)
    probs = {}
    for sigma in SIGMAS:
        g = stats.norm(loc=7.5, scale=sigma).pdf(df.quality)
        confidence = 1-g
        confidence = .9+.1*(confidence-confidence.min())/(confidence.max()-confidence.min())
        probs[sigma] = 1-confidence
        model(f'wine_sigma_{slug(sigma)}', 'Wine', 'gaussian', 'sigma', sigma,
              probs[sigma], np.arange(len(df)))
    model('wine_uniform', 'Wine', 'uniform', 'swap_probability', .02,
          np.full(len(df), .02), np.arange(len(df)))
    for seed in SEEDS:
        rng = np.random.RandomState(seed)
        accum, flips = defaultdict(list), defaultdict(list)
        for block in range(max(KS)//BLOCK):
            u = rng.random_sample((len(df), BLOCK))
            labels = y[:, None] ^ (u <= .02)
            p = rank.wrs(labels)
            accum['wine_uniform'].append(p)
            flips['wine_uniform'].append((u <= .02).sum(axis=0))
            if seed == 42 and block == 0:
                check_direct(x, labels, p, 'wrs')
            del u, labels
            u = rng.random_sample((len(df), BLOCK))
            for sigma, q in probs.items():
                mn = f'wine_sigma_{slug(sigma)}'
                labels = y[:, None] ^ (u <= q[:, None])
                p = rank.wrs(labels)
                accum[mn].append(p)
                flips[mn].append((u <= q[:, None]).sum(axis=0))
                if seed == 42 and block == 0:
                    check_direct(x, labels, p, 'wrs')
            del u, labels
        for mn, pp in accum.items():
            for j, feature in enumerate(features):
                base = mn in ['wine_uniform', 'wine_sigma_0p5']
                pk = f'wine_{"uniform" if mn == "wine_uniform" else "gaussian"}_{slug(feature)}' if base else None
                record(f'{mn}_{slug(feature)}', mn, 'wrs', feature, pk,
                       seed, [p[:, j] for p in pp], flips[mn])
        print(f'Wine seed {seed}: complete', flush=True)


def summarize():
    rows, pooled = [], []
    for key, by_seed in results.items():
        pmat = np.stack([by_seed[s] for s in SEEDS])
        np.savez_compressed(OUT/'pvalues'/f'{key}.npz', seeds=np.array(SEEDS), pvalues=pmat)
        meta = metadata[key]
        for k in KS:
            estimates = []
            for seed, p in by_seed.items():
                a = p[:k]
                count = int(np.sum(a <= .05))
                lo, hi = wilson(count, k)
                spvc = count/k
                estimates.append(spvc)
                rows.append(dict(analysis=key, **meta, seed=seed, K=k, significant_count=count,
                                 spvc=spvc, wilson_low=lo, wilson_high=hi,
                                 spvc_02=float(np.mean(a <= .02)), spvc_01=float(np.mean(a <= .01)),
                                 spv=float(np.quantile(a, .95, method='inverted_cdf'))))
            a = pmat[:, :k].ravel()
            count = int(np.sum(a <= .05))
            lo, hi = wilson(count, len(a))
            spvs = np.quantile(pmat[:, :k], .95, axis=1, method='inverted_cdf')
            pooled.append(dict(analysis=key, **meta, K_per_seed=k, total_K=len(a),
                               spvc=count/len(a), wilson_low=lo, wilson_high=hi,
                               spvc_seed_min=min(estimates), spvc_seed_max=max(estimates),
                               spvc_seed_sd=float(np.std(estimates, ddof=1)),
                               spv=float(np.quantile(a, .95, method='inverted_cdf')),
                               spv_seed_min=float(spvs.min()), spv_seed_max=float(spvs.max())))
    pd.DataFrame(rows).to_csv(OUT/'per_seed.csv', index=False)
    pd.DataFrame(pooled).to_csv(OUT/'pooled.csv', index=False)
    pd.DataFrame([dict(model=k, **v) for k,v in model_metadata.items()]).to_csv(OUT/'models.csv', index=False)
    pd.DataFrame([dict(analysis=key, model=metadata[key]['model'], seed=seed,
                       mean_flips=float(a.mean()), sd_flips=float(a.std(ddof=1)))
                  for key, vv in flip_results.items() for seed,a in vv.items()]).to_csv(OUT/'flips.csv', index=False)
    assert validation['paper_arrays_checked'] == 26
    manifest = dict(seeds=SEEDS, K_values=KS, block_size=BLOCK, theta_values=THETAS,
                    wine_sigma_values=SIGMAS, wine_center=7.5, wine_max_swap_probability=.1,
                    significance_threshold=.05, spv_delta=.05,
                    parameter_values_are_illustrative=True,
                    rng='NumPy legacy RandomState/MT19937; N x 1000 sample-major blocks',
                    nesting='K=1000,5000,10000 are prefixes of the same run within each seed and setting.',
                    coupling='Common uniforms across theta values and across Gaussian widths. Different seeds use separate streams. Cohort uniform tests retain separate ensembles; centroid WRS/t-test share labels. All Wine features share each model ensemble.',
                    paper_match='First block at seed 42 reproduces all 26 saved, tie-corrected paper analyses. Original MAINZ rate sweep is not repeated in this supplementary study.',
                    scope='Fixed observed datasets and selected Wine features; no parameter fitting, new-data bootstrap, or validation of real-world label-error probabilities.',
                    versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__),
                    input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                  [REPO/'examples/data'/f for f in ['MAINZ_pam50.csv','Micma_pam50.csv','wine_data.csv']]},
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    number_of_analysis_settings=len(results),
                    number_of_computed_pvalues=sum(len(p) for vv in results.values() for p in vv.values()),
                    validation=validation)
    (OUT/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == '__main__':
    start = time.monotonic()
    with threadpool_limits(limits=2):
        run_cohort('MAINZ')
        run_cohort('Micma')
        run_wine()
        summarize()
    print(f'Finished in {time.monotonic()-start:.1f}s', flush=True)
