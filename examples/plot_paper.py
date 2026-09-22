"""Generate the paper figures from reproduce_paper.py output (no new simulation)."""
from pathlib import Path
import argparse
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results', type=Path)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
summary = json.loads((args.results/'summary.json').read_text())
plt.rcParams.update({'font.size': 12, 'axes.labelsize': 12, 'axes.titlesize': 12, 'legend.fontsize': 10,
                     'figure.dpi': 150, 'savefig.dpi': 200, 'axes.spines.top': False, 'axes.spines.right': False})
for cohort in ['MAINZ', 'Micma']:
    for model in ['uniform', 'centroid']:
        for test in ['wrs', 'ttest', 'logrank']:
            name = f'{cohort}_{model}_{test}'
            if name not in summary['analyses']:
                continue
            p = np.load(args.results/f'{name}.npz')['pvalues']
            rec = summary['analyses'][name]
            fig, ax = plt.subplots(figsize=(6.5, 2.8), layout='constrained')
            ax.hist(p, bins=40, color='#6BAED6', edgecolor='white', linewidth=.4)
            for value, color, label in [(rec['original_p'], 'black', 'Original'),
                                         (rec['lower_05'], '#16803A', r'$\mathrm{StochP}_L$'),
                                         (rec['spv_05'], '#C12828', r'SPV ($\delta=0.05$)')]:
                ax.axvline(value, color=color, linewidth=1.6, label=f'{label} = {value:.4f}')
            ax.set(xlabel='$p$-value', ylabel='Simulations', xlim=(0, max(p.max()*1.03, rec['spv_05']*1.15)))
            ax.legend(loc='upper right', frameon=False)
            ax.set_title(f'SPVC(0.05) = {rec["spvc"]["0.05"]:.4f}     K = {len(p):,}', loc='left')
            suffix = 'equiprobable_swap' if model == 'uniform' else 'conf'
            fig.savefig(args.output/f'{cohort.lower()}_{test}_{suffix}_hist.png')
            plt.close(fig)

sweep = np.load(args.results/'MAINZ_sweep.npz')
rates, values = sweep['rates'], sweep['pvalues']
colors = ['#1f77b4', '#e68113', '#268441', '#8955a5']
for measure in ['spv', 'spvc']:
    fig, ax = plt.subplots(figsize=(6.5, 3.1 if measure=='spv' else 3.5), layout='constrained')
    for param, color in zip([.01, .02, .05, .1], colors):
        y = np.quantile(values, 1-param, axis=1, method='inverted_cdf') if measure=='spv' else np.mean(values<=param, axis=1)
        label = (r'$\delta$' if measure=='spv' else r'$\tau$')+f' = {param:.2f}'
        ax.plot(rates, y, '.', markersize=3.2, color=color, label=label)
    ax.axhline(.05 if measure=='spv' else .95, color='black', linestyle='--', linewidth=1.2,
               label='Threshold = 0.05' if measure=='spv' else 'Target = 0.95')
    if measure=='spv':
        ax.axhline(summary['analyses']['MAINZ_uniform_wrs']['original_p'], color='#C12828', linestyle='--', linewidth=1,
                   label='Original p = 0.0141')
    ax.set(xlim=(0,.06), ylim=(0,.5 if measure=='spv' else 1.03), xlabel='Swap probability', ylabel=measure.upper())
    if measure == 'spv':
        ax.legend(loc='upper left', frameon=False, ncol=2)
    else:
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.23), frameon=False, ncol=3)
    fig.savefig(args.output/f'mainz_wrs_how_stable_{measure}.png')
    plt.close(fig)
print('Generated', len(list(args.output.glob('*.png'))), 'figures')
