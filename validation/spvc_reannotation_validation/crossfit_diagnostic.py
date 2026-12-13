#!/usr/bin/env python3
"""Late exploratory grouped cross-fit diagnostic for the SPVC benchmark.

The design is written before fitting. This diagnostic was chosen after the
primary readout; it is not prespecified or confirmatory. Outer held-out scores
never select model complexity, feature sets, or which models are reported.

Run after the main study:
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python crossfit_diagnostic.py
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 2026110105
ALPHA = 0.05
LEAVES = (3, 7, 15)
BOOTSTRAP_REPLICATES = 5000
P_FLOOR = 1e-12

BASE_FEATURES = ["negative_log10_p", "log_n", "logit_class_fraction"]
FLOW_FEATURES = [
    "mean_q_0", "mean_q_1",
    "class_normalized_flip_variance_0",
    "class_normalized_flip_variance_1",
]
MODEL_FEATURES = {
    "M0": BASE_FEATURES,
    "M1": BASE_FEATURES + FLOW_FEATURES,
    "M2": BASE_FEATURES + FLOW_FEATURES + ["full"],
    "M3": BASE_FEATURES + FLOW_FEATURES + ["shuffle"],
    "M4": BASE_FEATURES + FLOW_FEATURES + ["shuffle", "full"],
}
MODEL_DESCRIPTIONS = {
    "M0": "Original p-value, sample size, and observed class balance",
    "M1": "M0 plus class-specific mean flip probabilities and normalized flip-count variances",
    "M2": "M1 plus full SPVC",
    "M3": "M1 plus the count-law-matched shuffled-allocation forecast",
    "M4": "M3 plus full SPVC",
    "isotonic_p": "Separate p-only monotone benchmark, trained at N=250",
    "direct_full": "Uncalibrated full-SPVC forecast from the primary study",
    "direct_shuffle": "Uncalibrated shuffled-allocation forecast from the primary study",
}
SCORE_MODELS = [*MODEL_FEATURES, "isotonic_p", "direct_full", "direct_shuffle"]
COMPARISONS = [
    ("M0", "direct_full"),
    ("M1", "direct_full"),
    ("M3", "direct_full"),
    ("isotonic_p", "direct_full"),
    ("M0", "M1"),
    ("M1", "M2"),
    ("M1", "M3"),
    ("M3", "M4"),
    ("M0", "M4"),
    ("direct_full", "M4"),
    ("direct_shuffle", "M3"),
]


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def generator(*keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, *keys]))


def expected_brier(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    return prediction * prediction - 2 * prediction * target + target


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["negative_log10_p"] = -np.log10(
        np.clip(frame.p_original.to_numpy(), P_FLOOR, 1)
    )
    frame["log_n"] = np.log(frame.n.to_numpy())
    fraction = np.clip(frame.n1.to_numpy() / frame.n.to_numpy(), 1e-6, 1 - 1e-6)
    frame["logit_class_fraction"] = np.log(fraction / (1 - fraction))
    design = np.load(ROOT / "prepared" / "split_0" / "design.npz")
    reference, theta = design["reference"], design["theta_a"]
    blocks = design["blocks"]
    cache = {}
    variance0, variance1 = [], []
    for row in frame.itertuples(index=False):
        key = (int(row.n), int(row.block), int(row.cohort), int(row.task))
        if key not in cache:
            n, block, cohort, task = key
            sub = cohort % (500 // n)
            items = blocks[block, sub * n:(sub + 1) * n]
            labels = (reference[items] == task).astype(np.int64)
            if len(items) != n or labels.sum() != row.n1:
                raise AssertionError("Cohort mapping does not reproduce class counts")
            q = np.where(labels == 0, theta[items, task], 1 - theta[items, task])
            mean0, mean1 = q[labels == 0].mean(), q[labels == 1].mean()
            np.testing.assert_allclose(
                [mean0, mean1], [row.mean_q_0, row.mean_q_1],
                rtol=1e-12, atol=1e-12,
            )
            v = q * (1 - q)
            cache[key] = (
                float(v[labels == 0].mean()),
                float(v[labels == 1].mean()),
            )
        v0, v1 = cache[key]
        variance0.append(v0)
        variance1.append(v1)
    frame["class_normalized_flip_variance_0"] = variance0
    frame["class_normalized_flip_variance_1"] = variance1
    return frame


def fold_design(block_ids: np.ndarray) -> list[dict]:
    shuffled = generator(1).permutation(block_ids)
    folds = []
    for outer, test_groups in enumerate(np.array_split(shuffled, 4)):
        train_groups = np.setdiff1d(block_ids, test_groups)
        inner_order = generator(2, outer).permutation(train_groups)
        inner_folds = []
        for inner, validation_groups in enumerate(np.array_split(inner_order, 3)):
            inner_folds.append({
                "inner_fold": inner,
                "train_blocks": np.setdiff1d(
                    train_groups, validation_groups
                ).astype(int).tolist(),
                "validation_blocks": validation_groups.astype(int).tolist(),
            })
        folds.append({
            "outer_fold": outer,
            "train_blocks": train_groups.astype(int).tolist(),
            "test_blocks": test_groups.astype(int).tolist(),
            "inner_folds": inner_folds,
        })
    return folds


def estimator(leaves: int, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="squared_error",
        max_leaf_nodes=leaves,
        max_iter=150,
        learning_rate=0.05,
        min_samples_leaf=30,
        l2_regularization=1,
        early_stopping=False,
        random_state=seed,
    )


def bootstrap_means(
    primary: pd.DataFrame,
    all_primary_size_rows: pd.DataFrame,
    losses: np.ndarray,
    cluster: str,
    seed_key: int,
) -> tuple[np.ndarray, dict]:
    groups = np.sort(all_primary_size_rows[cluster].unique())
    group_index = np.searchsorted(groups, primary[cluster].to_numpy())
    counts = np.bincount(group_index, minlength=len(groups))
    sums = np.zeros((len(groups), losses.shape[1]))
    np.add.at(sums, group_index, losses)
    multiplicities = generator(200, seed_key).multinomial(
        len(groups), np.full(len(groups), 1 / len(groups)),
        size=BOOTSTRAP_REPLICATES,
    )
    denominators = multiplicities @ counts
    if np.any(denominators == 0):
        raise RuntimeError("Bootstrap replicate has no eligible analyses")
    means = (multiplicities @ sums) / denominators[:, None]
    return means, {
        "cluster": cluster,
        "number_of_clusters": int(len(groups)),
        "replicates": BOOTSTRAP_REPLICATES,
        "eligible_rows_by_cluster": {
            str(int(g)): int(c) for g, c in zip(groups, counts)
        },
    }


def main() -> None:
    started = time.monotonic()
    metadata = json.loads((OUT / "run_metadata.json").read_text())
    if metadata.get("completed") is not True:
        raise RuntimeError("The main validation must be complete before this diagnostic")
    input_path = OUT / "predictions.csv"
    frame = pd.read_csv(input_path)
    frame = frame[
        (frame.split == 0)
        & (frame.test == "wrs")
        & frame.n.isin([100, 250, 500])
    ].copy().reset_index(drop=True)
    primary_mask = (frame.n.to_numpy() == 250) & (
        frame.p_original.to_numpy() <= ALPHA
    )
    if int(primary_mask.sum()) != 403:
        raise AssertionError("The fixed primary population must contain 403 rows")
    if not np.isfinite(
        frame[["p_original", "target", "full", "shuffle"]].to_numpy()
    ).all():
        raise AssertionError("Nonfinite diagnostic input")
    frame = add_features(frame)
    block_ids = np.sort(frame.block.unique())
    if len(block_ids) != 16:
        raise AssertionError("Expected sixteen disjoint 500-item master blocks")
    folds = fold_design(block_ids)
    design = {
        "status": "ADDITIONAL EXPLORATORY DIAGNOSTIC",
        "chosen_after_primary_readout": True,
        "not_prespecified_or_confirmatory": True,
        "expanded_feature_sets_fixed_before_any_diagnostic_model_fit_or_outer_score": True,
        "purpose": "Assess predictive information beyond flexible original-evidence and perturbation-count comparators",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "source": "Completed split-0 WRS outputs",
        "input_predictions_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "main_protocol_sha256": hashlib.sha256(
            (ROOT / "protocol.json").read_bytes()
        ).hexdigest(),
        "training_rows": int(len(frame)),
        "training_sample_sizes": [100, 250, 500],
        "training_population": "All original p-values within each outer training partition",
        "evaluation_population": "N=250 and original WRS p<=0.05",
        "evaluation_rows": int(primary_mask.sum()),
        "feature_sets": MODEL_FEATURES,
        "model_descriptions": MODEL_DESCRIPTIONS,
        "transforms": {
            "negative_log10_p": "-log10(clip(p_original,1e-12,1))",
            "log_n": "natural logarithm of N",
            "logit_class_fraction": "logit(clip(n1/N,1e-6,1-1e-6))",
            "class_normalized_flip_variance_g": "mean(q_i*(1-q_i) within observed class g)",
        },
        "estimator": {
            "class": "HistGradientBoostingRegressor",
            "loss": "squared_error",
            "max_leaf_nodes_grid": list(LEAVES),
            "max_iter": 150,
            "learning_rate": 0.05,
            "min_samples_leaf": 30,
            "l2_regularization": 1,
            "early_stopping": False,
            "predictions_clipped_to": [0, 1],
        },
        "selection": "Three inner block-group folds; pooled held-out Brier on N250 originally significant analyses; ties choose fewer leaves",
        "outer_validation": "Four folds grouped by disjoint 500-item master blocks; no image overlap across training and testing",
        "isotonic": "Separate increasing p-only benchmark, fit to -log10(p) using all N250 rows in outer training blocks, predictions clipped at boundaries",
        "folds": folds,
        "score": "Expected Brier r^2-2*r*target+target; direct full/shuffle scores subtract r*(1-r)/(K-1), matching the primary Monte Carlo correction; fitted models get no such correction",
        "mae": "Descriptive absolute difference from the empirical held-out retention estimate; includes finite Monte Carlo error",
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "primary_cluster": "500-item block",
            "secondary_cluster": "N250 cohort",
            "paired": True,
            "models_refitted_within_bootstrap": False,
            "scope": "Conditional/exploratory fixed-OOF-loss bootstrap; approximate because outer fitted models share training data; does not include a full refit or worker-panel bootstrap",
        },
        "comparisons": [
            {"baseline": a, "candidate": b} for a, b in COMPARISONS
        ],
        "outer_scores_used_for_tuning_or_selective_reporting": False,
        "report_all_specified_models": True,
    }
    # Lock the complete exploratory design before fitting any diagnostic model.
    write_json(ROOT / "diagnostic_design.json", design)

    target = frame.target.to_numpy()
    blocks = frame.block.to_numpy()
    matrices = {
        name: frame[columns].to_numpy(dtype=float)
        for name, columns in MODEL_FEATURES.items()
    }
    predictions = {
        name: np.full(len(frame), np.nan)
        for name in [*MODEL_FEATURES, "isotonic_p"]
    }
    assigned_fold = np.full(len(frame), -1, dtype=int)
    choices = []
    for fold in folds:
        outer = fold["outer_fold"]
        train = np.isin(blocks, fold["train_blocks"])
        test = np.isin(blocks, fold["test_blocks"])
        if np.any(assigned_fold[test] != -1):
            raise AssertionError("An outer evaluation row appears in multiple folds")
        assigned_fold[test] = outer
        fold_record = {
            "outer_fold": outer,
            "train_blocks": fold["train_blocks"],
            "test_blocks": fold["test_blocks"],
            "train_rows": int(train.sum()),
            "test_rows": int(test.sum()),
            "test_primary_rows": int(np.sum(test & primary_mask)),
            "choices": {},
        }
        for model_index, (name, matrix) in enumerate(matrices.items()):
            candidates = []
            for leaves in LEAVES:
                total_loss = 0.0
                total_rows = 0
                fold_losses = []
                for inner in fold["inner_folds"]:
                    fit = np.isin(blocks, inner["train_blocks"])
                    validate = np.isin(blocks, inner["validation_blocks"]) & primary_mask
                    if not validate.any():
                        raise RuntimeError("An inner validation fold has no primary rows")
                    fitted = estimator(
                        leaves, SEED + 1000 * outer + 100 * model_index + inner["inner_fold"]
                    )
                    fitted.fit(matrix[fit], target[fit])
                    probability = np.clip(fitted.predict(matrix[validate]), 0, 1)
                    losses = expected_brier(probability, target[validate])
                    total_loss += float(losses.sum())
                    total_rows += int(validate.sum())
                    fold_losses.append({
                        "inner_fold": inner["inner_fold"],
                        "training_rows": int(fit.sum()),
                        "evaluation_rows": int(validate.sum()),
                        "mean_brier": float(losses.mean()),
                    })
                candidates.append({
                    "max_leaf_nodes": leaves,
                    "inner_mean_brier": total_loss / total_rows,
                    "inner_evaluation_rows": total_rows,
                    "inner_folds": fold_losses,
                })
            winner = min(
                candidates,
                key=lambda row: (row["inner_mean_brier"], row["max_leaf_nodes"]),
            )
            fitted = estimator(
                winner["max_leaf_nodes"], SEED + 10000 + 100 * outer + model_index
            )
            fitted.fit(matrix[train], target[train])
            predictions[name][test] = np.clip(fitted.predict(matrix[test]), 0, 1)
            fold_record["choices"][name] = {
                "selected_max_leaf_nodes": winner["max_leaf_nodes"],
                "inner_candidates": candidates,
            }
        isotonic_train = train & (frame.n.to_numpy() == 250)
        isotonic = IsotonicRegression(
            increasing=True, y_min=0, y_max=1, out_of_bounds="clip"
        )
        isotonic.fit(
            frame.negative_log10_p.to_numpy()[isotonic_train],
            target[isotonic_train],
        )
        predictions["isotonic_p"][test] = isotonic.predict(
            frame.negative_log10_p.to_numpy()[test]
        )
        choices.append(fold_record)
        chosen = {
            name: value["selected_max_leaf_nodes"]
            for name, value in fold_record["choices"].items()
        }
        print(
            f"Completed outer fold {outer + 1}/4; selected leaves {chosen}; "
            f"elapsed {time.monotonic() - started:.1f}s",
            flush=True,
        )

    if np.any(assigned_fold < 0):
        raise AssertionError("Some rows lack outer predictions")
    for name, probability in predictions.items():
        if not np.isfinite(probability).all():
            raise AssertionError(f"Nonfinite predictions for {name}")
        frame[f"prediction_{name}"] = probability
    frame["outer_fold"] = assigned_fold
    frame["primary_evaluation"] = primary_mask
    frame["prediction_direct_full"] = frame.full.to_numpy()
    frame["prediction_direct_shuffle"] = frame.shuffle.to_numpy()

    score_arrays, mae_arrays = [], []
    for name in SCORE_MODELS:
        probability = frame[f"prediction_{name}"].to_numpy()
        losses = expected_brier(probability, target)
        if name in ("direct_full", "direct_shuffle"):
            losses = losses - probability * (1 - probability) / (
                frame.k.to_numpy() - 1
            )
        absolute_error = np.abs(probability - target)
        frame[f"brier_{name}"] = losses
        frame[f"absolute_error_{name}"] = absolute_error
        score_arrays.append(losses[primary_mask])
        mae_arrays.append(absolute_error[primary_mask])
    frame.to_csv(OUT / "crossfit_predictions.csv", index=False)

    primary = frame.loc[primary_mask].copy()
    all_n250 = frame[frame.n == 250]
    brier = np.column_stack(score_arrays)
    mae = np.column_stack(mae_arrays)
    paired_bootstrap = {}
    bootstrap_info = {}
    for cluster, seed_key in (("block", 0), ("cohort", 1)):
        # Identical resampling weights are used for both metrics and all models.
        boot_brier, info = bootstrap_means(
            primary, all_n250, brier, cluster, seed_key
        )
        boot_mae, _ = bootstrap_means(
            primary, all_n250, mae, cluster, seed_key
        )
        paired_bootstrap[cluster] = (boot_brier, boot_mae)
        bootstrap_info[cluster] = info

    scores = {}
    for j, name in enumerate(SCORE_MODELS):
        scores[name] = {
            "description": MODEL_DESCRIPTIONS[name],
            "mean_brier": float(brier[:, j].mean()),
            "mean_absolute_error": float(mae[:, j].mean()),
        }
    comparisons = []
    for baseline, candidate in COMPARISONS:
        j0, j1 = SCORE_MODELS.index(baseline), SCORE_MODELS.index(candidate)
        item = {
            "baseline": baseline,
            "candidate": candidate,
            "positive_difference_favors": candidate,
            "mean_brier_improvement": float(
                (brier[:, j0] - brier[:, j1]).mean()
            ),
            "mean_mae_improvement": float(
                (mae[:, j0] - mae[:, j1]).mean()
            ),
            "intervals_95": {},
        }
        for cluster, (boot_brier, boot_mae) in paired_bootstrap.items():
            item["intervals_95"][cluster] = {
                "brier_improvement": np.quantile(
                    boot_brier[:, j0] - boot_brier[:, j1], [0.025, 0.975]
                ).tolist(),
                "mae_improvement": np.quantile(
                    boot_mae[:, j0] - boot_mae[:, j1], [0.025, 0.975]
                ).tolist(),
            }
        comparisons.append(item)
    summary = {
        "status": "completed",
        "analysis_status": "late exploratory diagnostic chosen after the primary readout",
        "training_rows": len(frame),
        "primary_evaluation_rows": len(primary),
        "primary_population": "Split 0, WRS, N=250, original p<=0.05",
        "elapsed_seconds": time.monotonic() - started,
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "diagnostic_design_sha256": hashlib.sha256(
            (ROOT / "diagnostic_design.json").read_bytes()
        ).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scores": scores,
        "comparisons": comparisons,
        "fold_choices": choices,
        "bootstrap": bootstrap_info,
        "limits": [
            "This diagnostic and its expanded feature sets were chosen after the primary readout; every expanded model was fixed before diagnostic fitting and outer scoring.",
            "No shared images occur across outer train/test blocks; annotation worker pools and source dataset remain shared.",
            "All hyperparameter choices use inner held-out blocks only; no outer-score-driven model or feature selection was performed.",
            "OOF fitted models share training data. Fixed-prediction bootstrap intervals are conditional/exploratory and approximate, and do not capture complete training or worker-panel uncertainty.",
            "Direct full and direct shuffle use the primary forecast Monte Carlo variance correction; fitted predictors receive no such correction.",
            "MAE is descriptive and includes finite Monte Carlo error in empirical retention estimates.",
            "This evaluates an empirical reannotation process, not correction to unknown true labels or independent sampling of a new image population.",
        ],
    }
    write_json(OUT / "crossfit_summary.json", summary)
    print(json.dumps({
        "status": summary["status"],
        "primary_evaluation_rows": summary["primary_evaluation_rows"],
        "scores": scores,
        "comparisons": comparisons,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
