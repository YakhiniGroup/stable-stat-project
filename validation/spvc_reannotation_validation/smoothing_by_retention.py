#!/usr/bin/env python3
"""Choose the smoothing constant by how well it predicts significance retention.

prepare_data.py chooses kappa by the log loss of single held-out annotations.
This script replaces that choice. Kappa becomes the grid value whose forecasts
have the lowest Brier score for retention under held-out annotators of the
estimation panel. The grid, the three annotator folds and the development images
are those of prepare_data.py. No evaluation image and no Panel B label is used.

The Brier score is linear in the held-out retention, so the small number of
held-out votes per image adds noise to the comparison but does not bias it.

Run after prepare_data.py and before run_validation.py:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python smoothing_by_retention.py

It writes the chosen kappa and the Panel A probabilities that it gives to every
prepared/split_*/design.npz, and all scores to
prepared/smoothing_by_retention.json. The choice is also made for each number of
annotations per image that votes_per_image.py uses. With --kappa it stores the
given value and chooses nothing.
"""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import time
import numpy as np
import pandas as pd

import prepare_data as prep
import run_validation as rv
import votes_per_image as vpi

SEED = 2026123102
SPLITS = 5


def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED, *keys]))


def retention_scores(annotations, split, votes, partitions, draws):
    """Mean Brier score of every kappa, for each number of votes in `votes`."""
    design = np.load(vpi.PREP/f'split_{split}'/'design.npz')
    features = np.load(vpi.PREP/'features.npz')['features']
    development, reference = design['development'], design['reference']
    a = annotations[annotations.annotator_id.isin(design['a_workers'])]
    item, label = a.item.to_numpy(), a.chosen_label.to_numpy()
    folds = np.array_split(prep.rng(4, split).permutation(design['a_workers']), vpi.FOLDS)
    fold = a.annotator_id.map({w: f for f, part in enumerate(folds) for w in part}).to_numpy()

    keys, thetas, held_out, seen = [], [], [], []
    for held in range(vpi.FOLDS):
        counts = np.zeros((10000, 10))
        np.add.at(counts, (item[fold == held], label[fold == held]), 1)
        seen.append(counts.sum(axis=1))
        held_out.append(counts/np.maximum(counts.sum(axis=1, keepdims=True), 1))
        train = np.flatnonzero(fold != held)
        for m in votes:
            kept = train[vpi.keep_votes(item[train], m, rng(1, split, held, m or 0))]
            keys += [(held, 'all' if m is None else m, kappa) for kappa in vpi.KAPPAS]
            thetas += list(vpi.probabilities(item[kept], label[kept], vpi.KAPPAS, development))
    usable = development[np.min(seen, axis=0)[development] > 0]

    loss, comparisons = np.zeros(len(keys)), 0
    for partition in range(partitions):
        order = rng(2, split, partition).permutation(usable)
        for cohort, items in enumerate(order[:len(order)//vpi.N*vpi.N].reshape(-1, vpi.N)):
            prepared = rv.prepare(features[items])
            for task in range(10):
                y = (reference[items] == task).astype(np.int64)
                if min(y.sum(), vpi.N-y.sum()) < 5:
                    continue
                significant = rv.tests(y@prepared['features'], prepared)[0][0] <= rv.ALPHA
                if not significant.any():
                    continue
                r = vpi.forecasts(prepared, y, [t[items, task] for t in thetas], draws,
                                  rng(3, split, partition, cohort, task))[:, significant]
                target = vpi.forecasts(prepared, y, [t[items, task] for t in held_out], draws,
                                       rng(4, split, partition, cohort, task))[:, significant]
                target = target[[key[0] for key in keys]]
                loss += (r*r-2*r*target+target-r*(1-r)/(draws-1)).sum(axis=1)
                comparisons += int(significant.sum())
    table = pd.DataFrame(keys, columns=['fold', 'votes', 'kappa'])
    table['brier'] = loss/comparisons
    return table.groupby(['votes', 'kappa'], sort=False).brier.mean().unstack('kappa'), comparisons


def write_probabilities(split, kappa):
    """Store kappa and the Panel A probabilities that it gives."""
    path = vpi.PREP/f'split_{split}'/'design.npz'
    with np.load(path) as saved:
        design = dict(saved)
    counts = design['counts_a']
    design['theta_a'] = (counts+kappa*design['prior'])/(counts.sum(axis=1, keepdims=True)+kappa)
    design['kappa'] = np.array(kappa)
    np.savez_compressed(path, **design)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--partitions', type=int, default=10,
                        help='random divisions of the development images into cohorts')
    parser.add_argument('--draws', type=int, default=2000)
    parser.add_argument('--workers', type=int, default=1, help='parallel processes')
    parser.add_argument('--kappa', type=float, help='store this value instead of choosing one')
    args = parser.parse_args()
    if args.kappa is not None:
        for split in range(SPLITS):
            write_probabilities(split, args.kappa)
        return
    started = time.monotonic()
    annotations = prep.read_annotations()
    result = dict(rule='lowest Brier score for retention under held-out estimation-panel annotators',
                  images='development images only', grid=vpi.KAPPAS.tolist(),
                  partitions=args.partitions, draws=args.draws, splits={})
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(retention_scores, annotations, split, (*vpi.VOTES, None),
                            args.partitions, args.draws) for split in range(SPLITS)]
        for split, job in enumerate(jobs):
            scores, comparisons = job.result()
            selected = {str(m): float(kappa) for m, kappa in scores.idxmin(axis=1).items()}
            result['splits'][split] = dict(
                comparisons=comparisons, selected=selected,
                brier={str(m): row.round(6).to_dict() for m, row in scores.iterrows()})
            print(f'Split {split}: {comparisons} comparisons, selected {selected}; '
                  f'{time.monotonic()-started:.0f}s\n{scores.round(5).to_string()}', flush=True)
    for split, record in result['splits'].items():
        write_probabilities(split, record['selected']['all'])
    (vpi.PREP/'smoothing_by_retention.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
