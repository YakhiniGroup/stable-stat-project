"""Pool verified robustness runs and reproduce the 103-rate MAINZ sweep.

Run after reproduce_paper.py and reproduce_robustness.py with requirements-paper.txt.
No datasets are downloaded or published.
"""
from pathlib import Path
import argparse, json, hashlib, platform
import numpy as np
import pandas as pd
import scipy
from scipy import stats
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--reference-results', type=Path, default=ROOT/'output/paper')
parser.add_argument('--robustness-results', type=Path, default=ROOT/'output/robustness')
parser.add_argument('--data', type=Path, default=ROOT/'examples/data')
parser.add_argument('--output', type=Path, default=ROOT/'output/primary')
args = parser.parse_args()
OUT = args.output
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [42, 123, 2024, 2025, 2026]
BLOCK, PER_SEED, K = 1000, 10000, 50000

def wilson(count, n=K):
    z = stats.norm.ppf(.975)
    p = count/n
    center = (p+z*z/(2*n))/(1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [max(0., float(center-radius)), min(1., float(center+radius))]

old = json.loads((args.reference_results/'summary.json').read_text())
manifest = json.loads((args.robustness_results/'manifest.json').read_text())
for name, checksum in old['input_sha256'].items():
    actual = hashlib.sha256((args.data/name).read_bytes()).hexdigest()
    if actual != checksum or manifest['input_sha256'].get(name, checksum) != checksum:
        raise ValueError(f'Input provenance mismatch: {name}')
summary = {k:v for k,v in old.items() if k not in ['seed','K','rng','analyses','sweep']}
summary.update(K=K, K_per_seed=PER_SEED, seeds=SEEDS, block_size=BLOCK,
    rng='NumPy legacy RandomState/MT19937; N x 1000 sample-major blocks',
    analyses={}, sweep=[], source_sha256={})
for name, rec in old['analyses'].items():
    source_name = name.replace('_centroid_', '_theta_0p7_').replace('_gaussian_', '_sigma_0p5_')
    path = args.robustness_results/'pvalues'/f'{source_name}.npz'
    data = np.load(path)
    np.testing.assert_array_equal(data['seeds'], SEEDS)
    assert data['pvalues'].shape == (5,10000)
    p = data['pvalues'].ravel()
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    summary['source_sha256'][source_name] = hashlib.sha256(path.read_bytes()).hexdigest()
    np.savez_compressed(OUT/f'{name}.npz', pvalues=p, seeds=SEEDS, per_seed=data['pvalues'])
    summary['analyses'][name] = dict(original_p=rec['original_p'],
        spv_05=float(np.quantile(p,.95,method='inverted_cdf')),
        lower_05=float(np.quantile(p,.05,method='inverted_cdf')),
        spvc={str(t):float(np.mean(p<=t)) for t in [.05,.02,.01]},
        counts={str(t):int(np.sum(p<=t)) for t in [.05,.02,.01]},
        wilson_95={str(t):wilson(np.sum(p<=t)) for t in [.05,.02,.01]})

flips = pd.read_csv(args.robustness_results/'flips.csv')
for model, analysis in [('MAINZ_centroid', 'MAINZ_theta_0p7_wrs'),
                        ('Micma_centroid', 'Micma_theta_0p7_wrs'),
                        ('wine_gaussian', 'wine_sigma_0p5_fixed_acidity')]:
    rows = flips[flips.analysis.eq(analysis)]
    np.testing.assert_array_equal(sorted(rows.seed), sorted(SEEDS))
    summary['models'][model]['mean_flips'] = float(rows.mean_flips.mean())
summary['versions'] = {'python':platform.python_version(), 'numpy':np.__version__,
                       'scipy':scipy.__version__, 'pandas':pd.__version__}
df = pd.read_csv(args.data/'MAINZ_pam50.csv')
x, y = df.Lympho.to_numpy(), df.PAM50.eq('LumA').to_numpy()
n = len(y)
ranks = stats.rankdata(x)-(n+1)/2
counts = np.unique(x,return_counts=True)[1].astype(float)
var_scale = (n+1-np.sum(counts**3-counts)/(n*(n-1)))/12
rates = np.arange(0,.1025,.001)
allp = np.empty((len(rates),len(SEEDS),PER_SEED))
validation = {'direct_scipy_checks':0,'max_scipy_abs_error':0.}
with threadpool_limits(limits=1):
    for s, seed in enumerate(SEEDS):
        rng = np.random.RandomState(seed)
        # Retain the original first sweep block: three primary ensembles precede it.
        for _ in range(3):
            rng.random_sample((n,BLOCK))
        for block in range(PER_SEED//BLOCK):
            for j,rate in enumerate(rates):
                labels = y[:,None] ^ (rng.random_sample((n,BLOCK)) <= rate)
                n1 = labels.sum(axis=0).astype(float)
                assert ((n1>0)&(n1<n)).all()
                p = 2*stats.norm.sf(np.abs(labels.T@ranks)/np.sqrt(n1*(n-n1)*var_scale))
                allp[j,s,block*BLOCK:(block+1)*BLOCK] = p
                if block in [0,9] and j in [0,1,10,30,50,102]:
                    for col in [0,499,999]:
                        lab = labels[:,col]
                        direct = stats.mannwhitneyu(x[lab],x[~lab],method='asymptotic',
                            alternative='two-sided',use_continuity=False).pvalue
                        error = abs(p[col]-direct)
                        assert error < 1e-12
                        validation['direct_scipy_checks'] += 1
                        validation['max_scipy_abs_error'] = max(validation['max_scipy_abs_error'],float(error))
        print('Sweep complete:', seed, flush=True)
assert np.isfinite(allp).all() and ((allp>=0)&(allp<=1)).all()
reference = np.load(args.reference_results/'MAINZ_sweep.npz')
np.testing.assert_array_equal(rates, reference['rates'])
np.testing.assert_allclose(allp[:,0,:1000],reference['pvalues'],rtol=1e-12,atol=1e-14)
validation.update(reference_pvalues_checked=int(reference['pvalues'].size),
    reference_max_abs_error=float(np.max(np.abs(allp[:,0,:1000]-reference['pvalues']))),
    all_finite=True, sweep_pvalues=int(allp.size))
pooled = allp.reshape(len(rates),K)
np.savez_compressed(OUT/'MAINZ_sweep.npz',rates=rates,pvalues=pooled,per_seed=allp,seeds=SEEDS)
for param in [.01,.02,.05,.1]:
    spv = np.quantile(pooled,1-param,axis=1,method='inverted_cdf')
    spvc = np.mean(pooled<=param,axis=1)
    np.testing.assert_array_equal(spv<=.05,np.mean(pooled<=.05,axis=1)>=1-param)
    def largest(ok):
        return float(rates[ok].max()) if np.any(ok) else None
    summary['sweep'].append(dict(delta_tau=param,max_spv_rate=largest(spv<=.05),max_spvc_rate=largest(spvc>=.95)))
summary['sweep_rng'] = ('Separate RandomState per seed, discard three N x 1000 arrays, then iterate '
    'over ten blocks and all 103 rates within each block. Seed 42 block 1 reproduces the initial sweep.')
summary['sweep_validation'] = validation
summary['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(OUT/'sweep_validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(json.dumps({'sweep':summary['sweep'],'validation':validation},indent=2))
