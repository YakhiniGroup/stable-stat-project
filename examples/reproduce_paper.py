"""Reproduce the corrected paper using the original library and original seed.

Run from the repository root: python examples/reproduce_paper.py --output output/paper
Requires the five externally supplied example CSV files; see REPRODUCIBILITY.md.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'stable_statistics_lib'))
from stable_statistics.labels_modifier import EquiprobableSwapModifier, ProbabilityPerSampleLabelsModifier
from stable_statistics.stable_stats import StableStats
from stable_statistics.stat_test_wrappers import WilcoxonRankSumStatTestWrapper, TTestWrapper, LogRankStatTestWrapper
from stable_statistics.sweep import largest_satisfying_rate

K = 1000
TESTS = {'wrs': WilcoxonRankSumStatTestWrapper, 'ttest': TTestWrapper, 'logrank': LogRankStatTestWrapper}


def interval(count, n=K):
    z = stats.norm.ppf(.975)
    p = count / n
    center = (p + z*z/(2*n)) / (1+z*z/n)
    radius = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(max(0, center-radius)), float(min(1, center+radius))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'output/paper')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    summary = {'seed': 42, 'K': K, 'rng': 'NumPy legacy RandomState/MT19937, sample-by-simulation (N,K)',
               'versions': {'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__, 'pandas': pd.__version__},
               'input_sha256': {}, 'analyses': {}, 'models': {}, 'sweep': [],
               'original_revision': '77a28a8b4db5c5fb2e8b6211de3dbbea5b3e030e',
               'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted((ROOT/'stable_statistics_lib/stable_statistics').glob('*.py'))}}

    def read(name, **kwargs):
        path = ROOT/'examples/data'/name
        summary['input_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
        return pd.read_csv(path, **kwargs)

    def evaluate(name, x, labels, groups, test):
        result = StableStats(np.asarray(x), groups, TESTS[test](), labels).calculate_stable_stats()
        if not np.isfinite(result.all_pvalues).all():
            raise ValueError(f'Nonfinite p-values in {name}')
        np.savez_compressed(out/f'{name}.npz', pvalues=result.all_pvalues)
        record = {'original_p': float(result.original_pvalue), 'spv_05': float(result.SPV(.05)),
                  'lower_05': float(result.stochastic_pvalue_low(.05)), 'spvc': {}, 'wilson_95': {}}
        for tau in [.05, .02, .01]:
            count = int(np.count_nonzero(result.all_pvalues <= tau))
            record['spvc'][str(tau)] = count/K
            record['wilson_95'][str(tau)] = interval(count)
        summary['analyses'][name] = record
        print(name, record['original_p'], record['spvc'], flush=True)
        return result

    # The Wine notebook draws one ensemble per model, reused across features.
    w = read('wine_data.csv').dropna()
    labels = (w.quality > 7.5).to_numpy()
    g = stats.norm(loc=7.5, scale=.5).pdf(w.quality)
    # Preserve the original arithmetic, including its 0.1 amplitude.
    confidence = 1-g
    confidence = .9+.1*(confidence-confidence.min())/(confidence.max()-confidence.min())
    q = 1-confidence
    np.random.seed(42)
    uniform = EquiprobableSwapModifier(.02)
    gu = uniform.modify_labels(labels, K)
    gaussian = ProbabilityPerSampleLabelsModifier(q)
    gg = gaussian.modify_labels(labels, K)
    summary['models']['wine_gaussian'] = {'max_probability': float(q.max()), 'expected_flips': float(q.sum()), 'mean_flips': float(gaussian.last_avg_num_of_modified_labels)}
    pd.DataFrame({'sample_index': np.arange(len(w)), 'swap_probability': q}).to_csv(out/'wine_probability_vector.csv', index=False)
    for feature in w.columns.drop(['type', 'quality']):
        if WilcoxonRankSumStatTestWrapper().calculate_pval(w[feature].to_numpy(), labels) <= .05:
            for model, groups in [('uniform', gu), ('gaussian', gg)]:
                evaluate(f'wine_{model}_{feature.replace(" ", "_")}', w[feature], labels, groups, 'wrs')

    for name in ['MAINZ', 'Micma']:
        df = read(f'{name}_pam50.csv')
        labels = df.PAM50.eq('LumA').to_numpy()
        gene_list = read(f'{name}_pam50_gene_list.csv', header=None).iloc[:, 0].tolist()
        if len(gene_list) != 38 or gene_list[0] != 'ACTR3B' or not set(gene_list).issubset(df.columns):
            raise ValueError(f'Unexpected PAM50 gene metadata for {name}')
        summary['models'][f'{name}_genes'] = gene_list
        np.random.seed(42)
        for test in ['wrs', 'ttest']:
            groups = EquiprobableSwapModifier(.03).modify_labels(labels, K)
            evaluate(f'{name}_uniform_{test}', df.Lympho, labels, groups, test)
        if name == 'MAINZ':
            sorted_df = df.sort_values('time')
            sorted_labels = sorted_df.PAM50.eq('LumA').to_numpy()
            groups = EquiprobableSwapModifier(.03).modify_labels(sorted_labels, K)
            evaluate('MAINZ_uniform_logrank', sorted_df[['time', 'event']], sorted_labels, groups, 'logrank')
            # Continue the notebook RNG stream after the three tests.
            rates = np.arange(0, .1025, .001)
            sweep = []
            for rate in rates:
                groups = EquiprobableSwapModifier(rate).modify_labels(labels, K)
                result = StableStats(df.Lympho.to_numpy(), groups, WilcoxonRankSumStatTestWrapper(), labels).calculate_stable_stats()
                sweep.append(result.all_pvalues)
            sweep = np.asarray(sweep)
            np.savez_compressed(out/'MAINZ_sweep.npz', rates=rates, pvalues=sweep)
            for value in [.01, .02, .05, .1]:
                spv = np.quantile(sweep, 1-value, axis=1, method='inverted_cdf')
                spvc = np.mean(sweep <= value, axis=1)
                np.testing.assert_array_equal(spv <= .05, np.mean(sweep <= .05, axis=1) >= 1-value)
                summary['sweep'].append({'delta_tau': value,
                    'max_spv_rate': largest_satisfying_rate(rates, spv <= .05),
                    'max_spvc_rate': largest_satisfying_rate(rates, spvc >= .95)})
            print('Sweep complete', summary['sweep'], flush=True)
        dpos = df.DistanceToCom_LumA.to_numpy()
        cols = [c for c in df if c.startswith('DistanceToCom_') and c != 'DistanceToCom_LumA']
        dother = df[cols].min(axis=1).to_numpy()
        ppos = np.exp(-dpos)/(np.exp(-dpos)+np.exp(-dother))
        confidence = np.where(labels, ppos, 1-ppos)
        q = 1-np.minimum(confidence/.7, 1)
        np.random.seed(42)
        modifier = ProbabilityPerSampleLabelsModifier(q)
        groups = modifier.modify_labels(labels, K)
        summary['models'][f'{name}_centroid'] = {'expected_flips': float(q.sum()), 'mean_flips': float(modifier.last_avg_num_of_modified_labels)}
        pd.DataFrame({'samplename': df.samplename, 'swap_probability': q}).to_csv(out/f'{name}_probability_vector.csv', index=False)
        for test in ['wrs', 'ttest']:
            evaluate(f'{name}_centroid_{test}', df.Lympho, labels, groups, test)
        if name == 'MAINZ':
            # Apply the same row permutation to labels, observations and probabilities.
            sorted_df = df.sort_values('time')
            sorted_labels = sorted_df.PAM50.eq('LumA').to_numpy()
            groups = ProbabilityPerSampleLabelsModifier(q[sorted_df.index.to_numpy()]).modify_labels(sorted_labels, K)
            evaluate('MAINZ_centroid_logrank', sorted_df[['time', 'event']], sorted_labels, groups, 'logrank')
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('Saved', out, flush=True)


if __name__ == '__main__':
    main()
