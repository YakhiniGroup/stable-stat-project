import argparse
import json
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description='Generate supplementary LaTeX tables from reproduction output.')
parser.add_argument('--results', type=Path, default=root/'output/robustness')
parser.add_argument('--output', type=Path)
parser.add_argument('--primary-results', type=Path, default=root/'output/primary')
args = parser.parse_args()
primary = json.loads((args.primary_results/'summary.json').read_text())
if primary['K'] != 50000 or primary['sweep_validation']['sweep_pvalues'] != 5150000:
    raise ValueError('Run promote_primary.py before generating the revised supplement')
out = args.results
p = pd.read_csv(out/'pooled.csv')
full = p[p.K_per_seed.eq(10000)]
base = full[full.paper_key.notna()]

def label(r):
    ds = 'MICMA' if r.dataset == 'Micma' else r.dataset
    scenario = {'uniform':'U','centroid':'C','gaussian':'G'}[r.scenario]
    feature = r.feature.replace('free sulfur dioxide',r'free SO$_2$') if ds == 'Wine' else {'wrs':'WRS','ttest':r'$t$-test','logrank':'log-rank'}[r.test]
    return f'{ds} {scenario}: {feature}'

def ci(r):
    return f'{r.spvc:.4f} [{r.wilson_low:.4f}, {r.wilson_high:.4f}]'

def number(x):
    if x >= .001:
        return f'{x:.4f}'
    a,e=f'{x:.2e}'.split('e')
    return rf'${a}\times10^{{{int(e)}}}$'

def span(lo,hi):
    return number(lo)+'--'+number(hi)

def table(header, rows, caption, key, columns, fontsize=r'\footnotesize'):
    return '\n'.join([r'\begin{table}[H]',r'\centering',fontsize,
        r'\setlength{\tabcolsep}{4pt}',r'\renewcommand{\arraystretch}{1.13}',
        r'\begin{tabular}{@{}'+columns+r'@{}}',r'\toprule',header+r' \\',r'\midrule',
        *[row+r' \\' for row in rows],r'\botrule',r'\end{tabular}',
        r'\caption{'+caption+'}',r'\label{'+key+'}',r'\end{table}',''])

s = r'''% Generated directly from the verified robustness-review CSV results.
\setcounter{table}{0}
\renewcommand{\thetable}{S\arabic{table}}
\providecommand{\theHtable}{}
\renewcommand{\theHtable}{supp.\arabic{table}}
\section{Supplementary robustness analyses}\label{sec:supp_robustness}

\subsection{Simulation design}

We evaluated the 26 primary analysis/model combinations using seeds 42, 123, 2024, 2025, and 2026, with $K=1000$, $5000$, and $10000$ perturbations per seed. These comprise six MAINZ, four MICMA, and sixteen Wine analyses. The primary results pool the five runs of 10000 simulations, giving $K=50000$ per analysis. The MAINZ equiprobable-rate sweep was also repeated with 50000 perturbations at each of its 103 rates, as described below. Data, labels, statistical tests, and the eight selected Wine features were held fixed. We used Python 3.11.4, NumPy 1.26.4, SciPy 1.13.1, and pandas 2.2.3, with the test conventions described in the main manuscript's Implementation and reproducibility subsection. We set $\tau=0.05$ for SPVC and $\delta=0.05$ for SPV.

For each seed, NumPy's legacy MT19937 generator produced successive $N\times1000$ blocks in sample-major order, retaining the initial experiments' ordering of ensembles within each block. The first block at seed 42 reproduced the saved initial $K=1000$ results. The larger $K$ values use nested prefixes of the same run, so comparisons across $K$ are not independent. Centroid WRS and $t$-test share label ensembles; survival uses a separately drawn ensemble with probabilities aligned to the time-sorted samples. Each Wine ensemble is shared across features. For parameter sensitivity, the same uniform draws are reused across centroid thresholds and across Gaussian widths. Each setting has five runs of 10000 simulations, pooled to 50000 for the primary results and supplementary parameter-sensitivity point estimates and intervals.

All 26000 initial simulated $p$-values were reproduced within $4.9\times10^{-15}$ absolute error, with identical significance decisions; 624 direct SciPy checks verified the vectorized test calculations within $1.5\times10^{-15}$. Across 52 analysis/parameter settings, the study produced 2.6 million $p$-values. The pooled estimates for the 26 primary combinations are those reported in the main manuscript.

For the MAINZ WRS sweep, a separate legacy MT19937 generator is initialized with each of the same five seeds. Three $N\times1000$ uniform arrays are discarded to retain the initial sweep sequence. Each of ten subsequent blocks draws a separate $N\times1000$ array for each rate, in ascending order from 0 to 0.102 in steps of 0.001. The ten blocks provide 10000 simulations per rate and seed, pooled to 50000 per rate. The first block at seed 42 exactly reproduced all 103000 saved initial sweep $p$-values. An additional 180 direct SciPy checks agreed exactly with the vectorized WRS calculations. The sweep produced 5.15 million $p$-values. At each rate, SPV and SPVC are calculated from the same pooled ensemble; the sweep and the primary 3\% WRS analysis use separate simulation ensembles.

\subsection{Monte Carlo variability}

All 390 seed-by-$K$ summaries of the 26 primary combinations remained on the same side of $\mathrm{SPVC}(0.05)=0.95$ as the initial $K=1000$, seed-42 reference result. The largest across-seed range was 0.0530, 0.0282, and 0.0166 at $K=1000$, 5000, and 10000, respectively. The largest absolute difference between an initial reference point estimate and its pooled estimate was 0.01698 (Wine volatile acidity, equiprobable model). These finite-run checks quantify numerical variability; they do not establish exact convergence or model validity.

'''
rows=[]
for r in base.itertuples():
    d=p[p.analysis.eq(r.analysis)].set_index('K_per_seed')
    ranges=[f'{d.loc[k,"spvc_seed_min"]:.4f}--{d.loc[k,"spvc_seed_max"]:.4f}' for k in [1000,5000,10000]]
    rows.append(' & '.join([label(r),*ranges,ci(r)]))
s += table(r'Analysis & $K=1000$ & $K=5000$ & $K=10000$ & Pooled SPVC [95\% MC interval]',rows,
    r'SPVC convergence for all primary combinations. The three $K$ columns give the observed minimum--maximum across five seeds, not confidence intervals. U: equiprobable; C: centroid ($\theta=0.7$); G: Gaussian ($\sigma=0.5$). Pooled estimates are the primary results and use 50000 simulations; brackets give pointwise 95\% Wilson Monte Carlo intervals conditional on the data and specified model, not simultaneous intervals across rows. These intervals do not include uncertainty about the model or sampling across new datasets.',
    'tab:supp_spvc','lcccc')

s += r'''
\clearpage
\subsection{Variability of the upper empirical quantile}

SPV is the empirical 95th percentile, computed without interpolation. Table~\ref{tab:supp_spv} reports its observed range across seeds at $K=1000$ and $10000$, together with the quantile of the pooled 50000 simulated $p$-values. Seed ranges are descriptive and are not confidence intervals for the underlying quantile. For example, the Wine Gaussian sulphates range narrows from 0.6325--0.7047 to 0.6454--0.6690. Neither individual estimates nor their ranges are required to change monotonically with $K$.

'''
rows=[]
for r in base.itertuples():
    d=p[p.analysis.eq(r.analysis)].set_index('K_per_seed')
    rows.append(' & '.join([label(r),span(d.loc[1000,'spv_seed_min'],d.loc[1000,'spv_seed_max']),
                           span(d.loc[10000,'spv_seed_min'],d.loc[10000,'spv_seed_max']),number(r.spv)]))
s += table(r'Analysis & SPV range, $K=1000$ & SPV range, $K=10000$ & Pooled SPV',rows,
    r'SPV ($\delta=0.05$) across the same five seeds. U, C, and G denote the models defined in Table~\ref{tab:supp_spvc}. The pooled column is the inverse empirical quantile of all 50000 values, not the mean of the five individual quantiles.',
    'tab:supp_spv','lccc')
s += r'''
The corresponding SPVC and SPV summaries satisfy the empirical threshold equivalence in the main text at every evaluated seed and $K$. The simulation checks address Monte Carlo variability conditional on the fixed observations and probability vector; they do not assess sampling variability across independent datasets.

\clearpage
\subsection{Sensitivity to illustrative model parameters}

For the centroid construction we varied $\theta\in\{0.6,0.7,0.8\}$. For Wine we varied the Gaussian standard deviation $\sigma\in\{0.25,0.5,1.0\}$, retaining the center 7.5, the min--max normalization, and maximum swap probability 0.1. These grids are illustrative rather than fitted or externally calibrated. Tables~\ref{tab:supp_theta} and~\ref{tab:supp_sigma} report pooled SPVC and the expected number of flips, $\sum_i p_i^{\mathrm{swap}}$.

'''
rows=[]
for ds in ['MAINZ','Micma']:
    for th in [.6,.7,.8]:
        d=full[full.dataset.eq(ds)&full.scenario.eq('centroid')&full.parameter_value.eq(th)].set_index('test')
        cells=[ci(d.loc[test]) if test in d.index else '---' for test in ['wrs','ttest','logrank']]
        rows.append(' & '.join(['MICMA' if ds=='Micma' else ds,f'{th:.1f}',f'{d.iloc[0].expected_flips:.3f}',*cells]))
s += table(r'Cohort & $\theta$ & Expected flips & WRS & $t$-test & Log-rank',rows,
    r'Centroid-threshold sensitivity. Entries for each test are SPVC at $\tau=0.05$ with pointwise 95\% Wilson Monte Carlo intervals in brackets, based on five runs of 10000 simulations (50000 pooled). MAINZ contains 200 samples and MICMA 104. The primary setting is $\theta=0.7$.',
    'tab:supp_theta','lccccc')
s += r'''
MAINZ WRS decreases from 0.9783 at $\theta=0.7$ to 0.9411 at $\theta=0.8$, and MICMA $t$-test decreases from 0.9859 to 0.9343. Both cross the 0.95 stability criterion, with their intervals at $\theta=0.8$ entirely below it. MAINZ log-rank remains below 0.95 throughout the evaluated grid. Increasing $\theta$ raises the expected number of swaps and changes their allocation, so this comparison does not isolate allocation at a fixed perturbation rate.

'''
w=full[full.dataset.eq('Wine')&full.scenario.eq('gaussian')]
rows=[]
for property_name,attr in [('Expected flips','expected_flips'),('Expected fraction flipped','mean_swap_probability')]:
    vals=[getattr(w[w.parameter_value.eq(si)].iloc[0],attr) for si in [.25,.5,1.]]
    formatted=[f'{v:.3f}' if attr=='expected_flips' else f'{100*v:.3f}\\%' for v in vals]
    rows.append(' & '.join([property_name,*formatted]))
for f in w.feature.drop_duplicates():
    rows.append(' & '.join([f,*[ci(w[w.parameter_value.eq(si)&w.feature.eq(f)].iloc[0]) for si in [.25,.5,1.]]]))
s += table(r'Feature or model property & $\sigma=0.25$ & $\sigma=0.5$ & $\sigma=1.0$',rows,
    r'Wine Gaussian-width sensitivity ($N=6497$). Feature entries are pooled SPVC at $\tau=0.05$ with pointwise 95\% Wilson Monte Carlo intervals, using the same simulation counts as Table~\ref{tab:supp_theta}. The primary setting is $\sigma=0.5$.',
    'tab:supp_sigma','lccc')
s += r'''
At $\sigma=1.0$, fixed acidity and free sulfur dioxide fall below SPVC $=0.95$; citric acid and sulphates remain below it at all three widths. Although the maximum swap probability stays at 0.1, increasing $\sigma$ from 0.5 to 1.0 raises expected flips from 132.405 to 242.394. The comparisons therefore change both the amount and distribution of perturbation. They demonstrate sensitivity to analyst-supplied scenarios rather than identifying a correct model of actual labeling errors.

For pooled estimates in the supplementary tables, SPVC $=1.0000$ denotes 50000/50000 significant simulations, with a Wilson lower bound of approximately 0.999923. It does not establish a retention probability of exactly one. All intervals describe simulation uncertainty only. External calibration of the probability vectors and broader sensitivity to alternative confidence functions remain unaddressed.
'''
(args.output or out/'supplementary_robustness.tex').write_text(s)
print('Saved supplementary_robustness.tex:',len(s),'characters; four tables generated from verified CSVs')
