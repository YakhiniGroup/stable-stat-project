"""Create summary tables and scientific figures from the robustness run."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('results', type=Path, nargs='?', default=ROOT/'output/robustness')
OUT = parser.parse_args().results
pooled = pd.read_csv(OUT/'pooled.csv')
runs = pd.read_csv(OUT/'per_seed.csv')
models = pd.read_csv(OUT/'models.csv')
manifest = json.loads((OUT/'manifest.json').read_text())
full = pooled[pooled.K_per_seed.eq(10000)].copy()
baseline = full[full.paper_key.notna()].copy()
original = runs[runs.K.eq(1000) & runs.seed.eq(42)].set_index('analysis')
baseline['paper_spvc'] = baseline.analysis.map(original.spvc)
baseline['paper_spv'] = baseline.analysis.map(original.spv)
baseline['spvc_difference'] = baseline.spvc-baseline.paper_spvc
baseline.to_csv(OUT/'baseline_comparison.csv', index=False)


def label(row):
    dataset = 'MICMA' if row.dataset == 'Micma' else row.dataset
    name = row.feature if row.dataset == 'Wine' else {'wrs':'WRS', 'ttest':'t-test', 'logrank':'log-rank'}[row.test]
    scenario = {'uniform':'uniform', 'centroid':'centroid', 'gaussian':'Gaussian'}[row.scenario]
    return f'{dataset} / {scenario} / {name}'


def fmt(x):
    return f'{x:.4f}' if x >= .001 else f'{x:.3g}'


def interval(row):
    return f'{row.spvc:.4f} [{row.wilson_low:.4f}, {row.wilson_high:.4f}]'


lines = [
    '# Supplementary robustness analysis',
    '',
    'Supplementary analysis accompanying the synchronized manuscript. Reproduction settings and input hashes are recorded in manifest.json.',
    '',
    'The original scenarios retain the same SPVC ≥ 0.95 classifications across all five seeds and all three simulation sizes. Parameter changes do alter some classifications. This distinguishes simulation uncertainty from sensitivity to the supplied label-perturbation model.',
    '',
    '## Design and verification',
    '',
    '- Seeds: 42, 123, 2024, 2025, 2026. Each seed uses 10,000 perturbations per setting, with nested prefixes of 1,000 and 5,000.',
    '- MAINZ/MICMA centroid thresholds: θ = 0.6, 0.7, 0.8. Wine Gaussian widths: σ = 0.25, 0.5, 1.0; center 7.5 and maximum swap probability 0.1 are fixed.',
    '- Data, labels, statistical-test definitions, and the eight originally selected Wine features are held fixed. SPVC uses τ = 0.05; SPV uses the inverse empirical 95th percentile (δ = 0.05).',
    '- Common uniform draws are reused across parameter values within a model to make comparisons less noisy. All Wine features share their model ensemble. Cohort centroid WRS and t-test share an ensemble; survival uses its separately drawn, correctly aligned ensemble.',
    '- Each random draw block has shape N × 1000, preserving sample-major order. The first block with seed 42 reproduces all 26 original analyses; larger runs extend these blocks. Thus comparisons across K are nested, not independent repetitions.',
    '- Parameter tables pool the five 10,000-iteration runs: 50,000 simulations per setting. Brackets are pointwise 95% Wilson Monte Carlo intervals, conditional on the observed data and specified probability vector. They are not intervals for sampling across new datasets or for model uncertainty, and are not simultaneous across settings.',
    '- 52 analysis settings and 2,600,000 p-values were evaluated. All 26,000 saved paper p-values were reproduced to maximum absolute error 4.9 × 10⁻¹⁵, with identical significance decisions. An additional 624 direct SciPy comparisons agreed to maximum absolute error 1.5 × 10⁻¹⁵.',
    '- The existing MAINZ equiprobable-rate sweep was not rerun in this supplement. Raw-to-processed data preparation was not reconstructed.',
    '',
    '## Monte Carlo convergence',
    '',
    'For the 26 original analysis/model combinations, every one of the 390 seed-by-K summaries remained on the same side of SPVC = 0.95 as the original result. The largest across-seed SPVC range was 0.0530 at K = 1,000, 0.0282 at K = 5,000, and 0.0166 at K = 10,000. These are observed ranges across five seeds, not confidence intervals or universal error bounds.',
    '',
    'The largest absolute change between a published K = 1,000 point estimate and the pooled 50,000-simulation estimate was 0.01698 (Wine volatile acidity, uniform: 0.931 → 0.91402). Increasing K refines numerical estimates without changing these particular stability classifications. Five seeds and finite K provide an empirical convergence check, not a proof of exact convergence.',
    '',
    '### Original point estimates and higher-precision estimates',
    '',
    '| Analysis | Original SPVC (K=1,000, seed 42) | Pooled SPVC [95% MC interval] | Seed range at K=10,000 | Original SPV | Pooled SPV |',
    '|---|---:|---:|---:|---:|---:|'
]
for row in baseline.itertuples():
    lines.append(f'| {label(row)} | {row.paper_spvc:.3f} | {interval(row)} | {row.spvc_seed_min:.4f}–{row.spvc_seed_max:.4f} | {fmt(row.paper_spv)} | {fmt(row.spv)} |')
lines += ['', 'No uncertainty interval for SPV is claimed here. The file `pooled.csv` supplies its across-seed minimum and maximum at each K; `per_seed.csv` contains every estimate. For example, Wine Gaussian sulphates has an SPV range of 0.6325–0.7047 at K = 1,000 and 0.6454–0.6690 at K = 10,000.', '',
          '### All convergence ranges', '',
          '| Analysis | SPVC range, K=1,000 | SPVC range, K=5,000 | SPVC range, K=10,000 |',
          '|---|---:|---:|---:|']
for row in baseline.itertuples():
    pp = pooled[pooled.analysis.eq(row.analysis)].set_index('K_per_seed')
    ranges = [f'{pp.loc[k,"spvc_seed_min"]:.4f}–{pp.loc[k,"spvc_seed_max"]:.4f}' for k in [1000,5000,10000]]
    lines.append(f'| {label(row)} | '+ ' | '.join(ranges)+' |')

lines += ['', '## Sensitivity to centroid threshold', '',
          '| Cohort | θ | Expected flips | WRS SPVC [95% MC interval] | t-test SPVC [95% MC interval] | Log-rank SPVC [95% MC interval] |',
          '|---|---:|---:|---:|---:|---:|']
for dataset in ['MAINZ','Micma']:
    for theta in [.6,.7,.8]:
        dd = full[full.dataset.eq(dataset) & full.scenario.eq('centroid') & full.parameter_value.eq(theta)].set_index('test')
        def cell(test):
            return interval(dd.loc[test]) if test in dd.index else '—'
        lines.append(f'| {"MICMA" if dataset == "Micma" else dataset} | {theta:.1f} | {dd.iloc[0].expected_flips:.3f} | {cell("wrs")} | {cell("ttest")} | {cell("logrank")} |')
lines += ['', 'MAINZ WRS drops from 0.9783 at θ = 0.7 to 0.9411 at θ = 0.8; MICMA t-test drops from 0.9859 to 0.9343. Both cross the 0.95 criterion. Their pointwise intervals at θ = 0.8 lie below 0.95. MAINZ log-rank stays below the criterion for all three θ values, while its SPVC changes substantially (0.7106, 0.5930, 0.4520).', '',
          'Increasing θ raises the total expected number of swaps and changes their allocation. These comparisons therefore assess the full parameterized scenario; they do not isolate the effect of allocation at a fixed perturbation budget.', '',
          '## Sensitivity to Wine Gaussian width', '',
          '| Feature or model property | σ=0.25 | σ=0.5 (paper setting) | σ=1.0 |',
          '|---|---:|---:|---:|']
wd = full[full.dataset.eq('Wine') & full.scenario.eq('gaussian')]
lines.append('| Expected flips | '+ ' | '.join(f'{wd[wd.parameter_value.eq(s)].iloc[0].expected_flips:.3f}' for s in [.25,.5,1.])+' |')
lines.append('| Expected fraction flipped | '+ ' | '.join(f'{100*wd[wd.parameter_value.eq(s)].iloc[0].mean_swap_probability:.3f}%' for s in [.25,.5,1.])+' |')
for feature in wd.feature.drop_duplicates():
    vals = [interval(wd[wd.parameter_value.eq(s) & wd.feature.eq(feature)].iloc[0]) for s in [.25,.5,1.]]
    lines.append(f'| {feature} | '+' | '.join(vals)+' |')
lines += ['', 'At σ = 1.0, fixed acidity and free sulfur dioxide fall below SPVC = 0.95. Citric acid and sulphates stay below 0.95 at all three widths; their estimates decrease as the width increases. At σ = 0.25 and 0.5 the original above/below-0.95 pattern is preserved.', '',
          'The maximum swap probability remains 0.1, but the wider Gaussian assigns appreciable probability to more quality scores: expected flips increase from 132.405 at σ = 0.5 to 242.394 at σ = 1.0. This is not a comparison at a fixed overall error rate. Quality is integer-valued, so the discretization of scores also shapes the effect of changing Gaussian width.', '',
          'An SPVC reported as 1.0000 means all 50,000 simulations retained significance; its Wilson lower bound is approximately 0.999923. It does not establish a population retention probability of exactly one.', '',
          '## Reproduction and files', '',
          '- `reproduce_robustness.py`: full numerical experiment; `summarize_robustness.py`: tables and figures.',
          '- `manifest.json`: settings, software versions, input checksums, script checksum, and numerical validation.',
          '- `per_seed.csv`, `pooled.csv`, `baseline_comparison.csv`, `models.csv`, `flips.csv`: full tabular results.',
          '- `probabilities/`: sample-aligned input vectors; `pvalues/`: all 52 settings as arrays with shape (5 seeds, 10,000 simulations).',
          '- `parameter_sensitivity.png/.svg` and `monte_carlo_convergence.png/.svg`: standalone figures.',
          '',
          'From the repository root, run `python examples/reproduce_robustness.py` and `python examples/summarize_robustness.py` using the Python environment recorded in `manifest.json`. First run examples/reproduce_paper.py to produce the primary arrays. See REPRODUCIBILITY.md for the complete workflow.', '']
(OUT/'REPORT.md').write_text('\n'.join(lines))

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'savefig.dpi':220, 'svg.fonttype':'none'})
colors = ['#0072B2','#D55E00','#009E73','#CC79A7']
fig, axes = plt.subplots(1,3,figsize=(14,4.7),sharey=True)
for ax, dataset in zip(axes[:2], ['MAINZ','Micma']):
    dd = full[full.dataset.eq(dataset)&full.scenario.eq('centroid')]
    for col,test in zip(colors,['wrs','ttest','logrank']):
        a = dd[dd.test.eq(test)].sort_values('parameter_value')
        if a.empty: continue
        ax.errorbar(a.parameter_value,a.spvc,yerr=np.vstack([a.spvc-a.wilson_low,a.wilson_high-a.spvc]),
                    color=col,marker='o',capsize=3,label={'wrs':'WRS','ttest':'t-test','logrank':'Log-rank'}[test])
    ax.set(title='MICMA' if dataset=='Micma' else dataset,xlabel='Centroid threshold θ',xticks=[.6,.7,.8])
    ax.legend(loc='lower left',frameon=False)
for col,feature in zip(colors,['fixed acidity','citric acid','free sulfur dioxide','sulphates']):
    a=wd[wd.feature.eq(feature)].sort_values('parameter_value')
    axes[2].errorbar(a.parameter_value,a.spvc,yerr=np.vstack([a.spvc-a.wilson_low,a.wilson_high-a.spvc]),
                    color=col,marker='o',capsize=3,label=feature.capitalize())
axes[2].set(title='Wine: four sensitive features',xlabel='Gaussian width σ',xticks=[.25,.5,1.])
axes[2].legend(loc='center left',frameon=False,fontsize=9)
for ax in axes:
    ax.axhline(.95,color='#666666',ls='--',lw=1)
    ax.set_ylim(0,1.03)
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('SPVC at significance threshold 0.05')
fig.suptitle('Sensitivity to example-model parameters',fontsize=15)
fig.text(.5,.025,'Points pool 5 × 10,000 simulations; bars are pointwise 95% Wilson MC intervals. Dashed line: SPVC = 0.95.\nExpected flip counts vary with θ and σ; these comparisons do not hold the total perturbation rate fixed.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.13,1,.94))
for ext in ['png','svg']: fig.savefig(OUT/f'parameter_sensitivity.{ext}')
plt.close(fig)

selected=[('MAINZ_uniform_wrs','MAINZ: uniform, WRS'),
          ('MAINZ_theta_0p7_logrank','MAINZ: centroid, log-rank'),
          ('Micma_theta_0p7_ttest','MICMA: centroid, t-test'),
          ('wine_uniform_volatile_acidity','Wine: uniform, volatile acidity'),
          ('wine_sigma_0p5_free_sulfur_dioxide','Wine: Gaussian, free sulfur dioxide'),
          ('wine_sigma_0p5_sulphates','Wine: Gaussian, sulphates')]
fig,axes=plt.subplots(2,3,figsize=(13,7))
for ax,(key,title) in zip(axes.flat,selected):
    a=pooled[pooled.analysis.eq(key)].sort_values('K_per_seed')
    x=a.K_per_seed.to_numpy()
    ax.fill_between(x,a.spvc_seed_min.to_numpy(),a.spvc_seed_max.to_numpy(),color=colors[0],alpha=.18)
    ax.plot(x,a.spvc,marker='o',color=colors[0],lw=1.4)
    ax.set(title=title,xlabel='Simulations per seed (K)',ylabel='SPVC(0.05)',xticks=[1000,5000,10000])
    ax.set_xticklabels(['1,000','5,000','10,000'])
    ax.grid(axis='y',alpha=.2)
fig.suptitle('Monte Carlo variability across five seeds',fontsize=15)
fig.text(.5,.018,'Line: mean of five seed estimates. Shading: observed minimum–maximum across seeds, not a confidence interval.\nRuns are nested within each seed. Panels use different vertical scales to show simulation variability.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.08,1,.95))
for ext in ['png','svg']: fig.savefig(OUT/f'monte_carlo_convergence.{ext}')
plt.close(fig)
print('Created REPORT.md, two PNG/SVG figures, and baseline_comparison.csv')
