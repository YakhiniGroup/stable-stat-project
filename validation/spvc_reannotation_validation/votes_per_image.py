#!/usr/bin/env python3
"""How many annotations per image does the forecast need?

Exploratory. The comparisons, reference labels, measurements and held-out targets
are those of the main study. Only the estimation panel changes: at most m of its
annotations are kept per image, chosen at random, and the individual flip
probabilities are refitted from them. Smoothing is the value that
smoothing_by_retention.py chose for that number of annotations. With
--rule logloss it is selected again for every subsample by the rule in
prepare_data.py. Both rules see the same subsamples.

Run after smoothing_by_retention.py and run_validation.py --mode main:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python votes_per_image.py
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import scipy
from sklearn.isotonic import IsotonicRegression

import crossfit_diagnostic as crossfit
import prepare_data as prep
import run_validation as rv

ROOT = Path(__file__).resolve().parent
PREP, OUT = ROOT/'prepared', ROOT/'results'
SEED = 2026123101
VOTES = (1, 2, 3, 5, 10)
KAPPAS = np.array([.01, .1, .5, 1., 2., 5.])
N, FOLDS, BOOTSTRAP = 250, 3, 5000


def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED, *keys]))


def keep_votes(item, m, random):
    """Positions of at most m votes per image, chosen at random."""
    if m is None:
        return np.arange(len(item))
    order = random.permutation(len(item))
    order = order[np.argsort(item[order], kind='stable')]
    place = np.arange(len(order))
    first = np.r_[True, np.diff(item[order]) != 0]
    return order[place-np.maximum.accumulate(np.where(first, place, 0)) < m]


def probabilities(item, label, kappa, development):
    """Smoothed vote proportions, with the prior from the development images."""
    counts = np.zeros((10000, 10))
    np.add.at(counts, (item, label), 1)
    prior = counts[development].sum(axis=0)
    prior = prior/prior.sum()
    kappa = np.asarray(kappa, dtype=float).reshape(-1, 1, 1)
    return (counts+kappa*prior)/(counts.sum(axis=1, keepdims=True)+kappa)


def fit(item, label, fold, development, m, random, chosen=None):
    """Keep m votes per image, set kappa (chosen, or by log loss) and return theta."""
    wanted = np.zeros(10000, dtype=bool)
    wanted[development] = True
    loss = np.zeros(len(KAPPAS))
    for held in range(FOLDS):
        train = np.flatnonzero(fold != held)
        kept = train[keep_votes(item[train], m, random)]
        theta = probabilities(item[kept], label[kept], KAPPAS, development)
        test = np.flatnonzero((fold == held) & wanted[item])
        loss -= np.log(theta[:, item[test], label[test]]).sum(axis=1)
    kappa = float(KAPPAS[np.argmin(loss)]) if chosen is None else float(chosen)
    kept = keep_votes(item, m, random)
    return probabilities(item[kept], label[kept], kappa, development)[0], kappa, len(kept)/10000


def forecasts(prepared, y, thetas, k, random):
    """WRS retention under each set of flip probabilities, with shared draws."""
    base = y@prepared['features']
    weights = (1-2*y)[:, None]*prepared['features']
    uniforms = random.random((k, len(y)), dtype=np.float32)
    result = np.empty((len(thetas), 3))
    for row, theta in zip(result, thetas):
        q = np.where(y == 0, theta, 1-theta)
        moments = base+(uniforms < q).astype(np.float64)@weights
        row[:] = np.mean(rv.tests(moments, prepared)[0] <= rv.ALPHA, axis=0)
    return result


def p_only(frame):
    """Cross-fitted isotonic curve in the original p-value, as in crossfit_diagnostic.py."""
    x = -np.log10(np.clip(frame.p_original.to_numpy(), crossfit.P_FLOOR, 1))
    prediction = np.full(len(frame), np.nan)
    for part in crossfit.fold_design(np.sort(frame.block.unique())):
        train, test = (np.isin(frame.block, part[key]) for key in ('train_blocks', 'test_blocks'))
        curve = IsotonicRegression(increasing=True, y_min=0, y_max=1, out_of_bounds='clip')
        prediction[test] = curve.fit(x[train], frame.target.to_numpy()[train]).predict(x[test])
    return prediction


def interval(values, cohorts, weights):
    """Mean over comparisons and its 95% interval from resampled cohorts."""
    sums = np.bincount(cohorts, values, minlength=weights.shape[1])
    counts = np.bincount(cohorts, minlength=weights.shape[1])
    draws = weights@sums/(weights@counts)
    return [float(np.mean(values)), *np.quantile(draws, [.025, .975]).tolist()]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--draws', type=int, default=10000)
    parser.add_argument('--rule', choices=('retention', 'logloss'), default='retention')
    parser.add_argument('--split', type=int, choices=range(5), default=0, help='worker partition')
    args = parser.parse_args()
    split = args.split
    stem = f'votes_per_image_{args.rule}'+(f'_split{split}' if split else '')
    started = time.monotonic()

    design = np.load(PREP/f'split_{split}'/'design.npz')
    xall = np.load(PREP/'features.npz')['features']
    frame = pd.read_csv(OUT/'predictions.csv')
    frame = frame[(frame.split == split) & (frame.n == N) & (frame.test == 'wrs')].reset_index(drop=True)
    frame['p_only'] = p_only(frame)
    primary = frame[frame.p_original <= rv.ALPHA].reset_index(drop=True)
    target = primary.target.to_numpy()

    votes = prep.read_annotations()
    votes = votes[votes.annotator_id.isin(design['a_workers'])]
    item, label = votes.item.to_numpy(), votes.chosen_label.to_numpy()
    # The same three annotator folds as the main study
    folds = np.array_split(prep.rng(4, split).permutation(design['a_workers']), FOLDS)
    fold = votes.annotator_id.map({w: f for f, part in enumerate(folds) for w in part}).to_numpy()

    chosen = {}
    if args.rule == 'retention':
        scores = json.loads((PREP/'smoothing_by_retention.json').read_text())
        chosen = scores['splits'][str(split)]['selected']
    runs = [(None, 0)]+[(m, r) for m in VOTES for r in range(args.repeats)]
    thetas, records = [], []
    for m, r in runs:
        theta, kappa, mean_votes = fit(item, label, fold, design['development'], m,
                                       rng(1, m or 0, r, *([split] if split else [])),
                                       chosen.get('all' if m is None else str(m)))
        thetas.append(theta)
        records.append(dict(votes='all' if m is None else m, repeat=r, kappa=kappa,
                            mean_votes_per_image=mean_votes))
    counts, kappa = design['counts_a'], records[0]['kappa']
    expected = (counts+kappa*design['prior'])/(counts.sum(axis=1, keepdims=True)+kappa)
    np.testing.assert_allclose(thetas[0], expected, rtol=1e-12)
    print(f'{len(runs)} sets of probabilities fitted; {time.monotonic()-started:.0f}s', flush=True)

    blocks, reference = design['blocks'], design['reference']
    r = np.empty((len(runs), len(primary)))
    for done, ((cohort, task), rows) in enumerate(primary.groupby(['cohort', 'task'])):
        items = blocks[cohort//2, (cohort % 2)*N:(cohort % 2+1)*N]
        y = (reference[items] == task).astype(np.int64)
        result = forecasts(rv.prepare(xall[items]), y, [t[items, task] for t in thetas],
                           args.draws, rng(2, cohort, task))
        r[:, rows.index] = result[:, [rv.FEATURES.index(f) for f in rows.feature]]
        if (done+1) % 60 == 0:
            print(f'{done+1} cohort-category pairs; {time.monotonic()-started:.0f}s', flush=True)

    # Scores as in the main study; the Brier score removes the forecast's Monte Carlo variance.
    error = np.abs(r-target)
    brier = r*r-2*r*target+target-r*(1-r)/(args.draws-1)
    for i, record in enumerate(records):
        record.update(mae_points=100*error[i].mean(), brier=brier[i].mean(), mean_forecast=r[i].mean())
    table = pd.DataFrame(records)
    table.to_csv(OUT/f'{stem}.csv', index=False)

    cohorts = primary.cohort.to_numpy()
    total = int(frame.cohort.max())+1
    weights = rng(3).multinomial(total, np.full(total, 1/total), size=BOOTSTRAP)
    baselines = {name: np.abs(primary[name].to_numpy()-target) for name in ('p_only', 'uniform', 'classmean')}
    summary = dict(status='EXPLORATORY', smoothing_rule=args.rule,
                   worker_partition=split, comparisons=len(primary),
                   cohorts=total, draws=args.draws, repeats=args.repeats, bootstrap_replicates=BOOTSTRAP,
                   interval='95%, resampling cohorts; averaged over random subsamples of votes',
                   unit='mean absolute retention error, percentage points',
                   baselines={k: interval(100*v, cohorts, weights) for k, v in baselines.items()}, votes={})
    names = np.array([str(record['votes']) for record in records])
    for m in [*map(str, VOTES), 'all']:
        average = 100*error[names == m].mean(axis=0)
        each = table.mae_points.to_numpy()[names == m]
        summary['votes'][m] = dict(
            mae=interval(average, cohorts, weights), range_over_subsamples=[each.min(), each.max()],
            brier=float(brier[names == m].mean()), mean_forecast=float(r[names == m].mean()),
            kappa_selected=table.kappa[names == m].value_counts().sort_index().to_dict(),
            **{f'gain_over_{k}': interval(100*v-average, cohorts, weights) for k, v in baselines.items()})
    summary['versions'] = dict(python=platform.python_version(), numpy=np.__version__,
                               scipy=scipy.__version__, pandas=pd.__version__)
    summary['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/f'{stem}_summary.json').write_text(json.dumps(summary, indent=2)+'\n')

    print(f'\nPartition {split}, smoothing by {args.rule}: {len(primary)} initially significant '
          'WRS comparisons; mean absolute error in points')
    for name, value in summary['baselines'].items():
        print(f'  {name:<10} {value[0]:5.2f} [{value[1]:.2f}, {value[2]:.2f}]')
    print('  votes   error [95% interval]    gain over p-value only')
    for m, value in summary['votes'].items():
        a, g = value['mae'], value['gain_over_p_only']
        print(f'  {m:>5}   {a[0]:5.2f} [{a[1]:.2f}, {a[2]:.2f}]   {g[0]:+5.2f} [{g[1]:+.2f}, {g[2]:+.2f}]'
              f'   kappa {value["kappa_selected"]}')
    print(f'Finished in {time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
