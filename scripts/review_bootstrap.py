"""Paired test-set bootstrap for the post-review report (descriptive only).

For each dataset, resample test cases with replacement and reuse the same
resample across all methods and across the three trained seeds.  The statistic
is the seed-averaged metric difference (method minus CE).  This quantifies
test-sampling uncertainty conditional on the three trained models; it does not
replace independent training-seed replication or a significance test.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def metric_rows(
    probs: np.ndarray, labels: np.ndarray, n_bins: int = 15
) -> dict[str, np.ndarray]:
    """Return vectors of metrics for a stack of bootstrap probability matrices."""
    b, n, k = probs.shape
    pred = probs.argmax(axis=2)
    conf = probs.max(axis=2)
    rows = np.arange(n)[None, :]
    # Accept either one shared label vector or one resampled label vector per row.
    y = labels if labels.ndim == 2 else labels[None, :]
    p_true = probs[np.arange(b)[:, None], rows, y]
    onehot_sum_sq = np.ones((b, 1), dtype=np.float64)
    brier = (np.sum(probs * probs, axis=2) - 2 * p_true + onehot_sum_sq).mean(axis=1)
    accuracy = (pred == y).mean(axis=1)
    nll = -np.log(np.clip(p_true, 1e-12, 1.0)).mean(axis=1)
    # Macro-F1 over all labelled classes, with zero_division=0 semantics.
    f1s = []
    for c in range(k):
        tp = np.sum((pred == c) & (y == c), axis=1)
        fp = np.sum((pred == c) & (y != c), axis=1)
        fn = np.sum((pred != c) & (y == c), axis=1)
        denom = 2 * tp + fp + fn
        f1s.append(np.divide(2 * tp, denom, out=np.zeros(b), where=denom > 0))
    macro_f1 = np.mean(f1s, axis=0)
    correct = pred == y
    ece = np.zeros(b)
    for j in range(n_bins):
        lo, hi = j / n_bins, (j + 1) / n_bins
        mask = conf > lo
        if j == 0:
            mask |= conf == 0.0
        mask &= conf <= hi
        # |mean(acc)-mean(conf)| * count/n
        ece += np.abs(np.sum(correct & mask, axis=1) - np.sum(conf * mask, axis=1)) / n
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "nll": nll,
        "brier": brier,
        "ece": ece,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--output-root", default="outputs")
    p.add_argument("--save-dir", default="outputs/review_analysis")
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--bse", type=int, default=25)
    p.add_argument("--seed", type=int, default=20261219)
    args = p.parse_args()
    root, out = Path(args.output_root), Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    seeds = (42, 7, 2026)
    methods = {
        "pneumoniamnist": {
            "ce": "pneumonia_ce",
            "focal": "pneumonia_focal",
            "bsce_g2": "pneumonia_bsce_g2",
            "bg_g1p1": "pneumonia_bsce_gra_g1p1",
            "bg_g1p2": "pneumonia_bsce_g1_norm2",
            "bg_g4p2": "pneumonia_bsce_gra",
        },
        "dermamnist": {
            "ce": "derma_ce",
            "focal": "derma_focal",
            "bsce_g2": "derma_bsce_g2",
            "bg_g1p1": "derma_bsce_gra_g1p1",
            "bg_g4p2": "derma_bsce_gra",
        },
    }
    rng = np.random.default_rng(args.seed)
    metric_names = ("accuracy", "macro_f1", "nll", "brier", "ece")
    point_rows, boot_rows, coverage_rows = [], [], []
    for dataset, mapping in methods.items():
        data = {}
        for short, exp in mapping.items():
            for seed in seeds:
                path = root / exp / f"seed{seed}" / "predictions_test.csv"
                frame = pd.read_csv(path)
                cols = [c for c in frame if c.startswith("p") and c[1:].isdigit()]
                data[(short, seed)] = (
                    frame[cols].to_numpy(float),
                    frame["label"].to_numpy(int),
                )
        n = len(next(iter(data.values()))[1])
        idx = rng.integers(0, n, size=(args.bootstrap, n), dtype=np.int32)
        boot = {
            key: {m: np.zeros(args.bootstrap) for m in metric_names} for key in data
        }
        for key, (probs, y) in data.items():
            for start in range(0, args.bootstrap, args.bse):
                sel = idx[start : start + args.bse]
                # Shape (chunk, n, k)
                sampled = probs[sel]
                # The resampled rows must be paired with their own labels.
                got = metric_rows(sampled, y[sel])
                for m in metric_names:
                    boot[key][m][start : start + args.bse] = got[m]
            for m in metric_names:
                boot[key][m] -= boot[("ce", key[1])][m] if key[0] != "ce" else 0
        # Point estimates recomputed from the frozen per-sample predictions.
        for short in mapping:
            for m in metric_names:
                vals = []
                for seed in seeds:
                    probs, y = data[(short, seed)]
                    vals.append(float(metric_rows(probs[None], y)[m][0]))
                point_rows.append(
                    {
                        "dataset": dataset,
                        "method": short,
                        "metric": m,
                        "seed_mean": np.mean(vals),
                        "seed_sd": np.std(vals, ddof=1),
                        "seeds": "/".join(map(str, seeds)),
                    }
                )
        for short in mapping:
            if short == "ce":
                continue
            for m in metric_names:
                # Average difference across the three seeds for each resample.
                diffs = np.mean([boot[(short, seed)][m] for seed in seeds], axis=0)
                lo, hi = np.quantile(diffs, [0.025, 0.975])
                # Report the observed paired difference, not the bootstrap mean.
                diff_point = float(
                    next(
                        row["seed_mean"]
                        for row in point_rows
                        if row["dataset"] == dataset
                        and row["method"] == short
                        and row["metric"] == m
                    )
                    - next(
                        row["seed_mean"]
                        for row in point_rows
                        if row["dataset"] == dataset
                        and row["method"] == "ce"
                        and row["metric"] == m
                    )
                )
                boot_rows.append(
                    {
                        "dataset": dataset,
                        "contrast": f"{short}-ce",
                        "metric": m,
                        "difference": diff_point,
                        "ci95_low": lo,
                        "ci95_high": hi,
                        "bootstrap_reps": args.bootstrap,
                        "seed": args.seed,
                    }
                )
        for i in range(args.bootstrap):
            coverage_rows.append(
                {
                    "dataset": dataset,
                    "replicate": i,
                    "distinct_test_cases": len(np.unique(idx[i])),
                }
            )
    pd.DataFrame(point_rows).to_csv(out / "bootstrap_point_estimates.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "bootstrap_differences.csv", index=False)
    pd.DataFrame(coverage_rows).to_csv(out / "bootstrap_coverage.csv", index=False)
    print("wrote bootstrap analysis to", out)


if __name__ == "__main__":
    main()
