"""Post-review diagnostics computed from frozen checkpoints and predictions.

No checkpoint is modified.  Validation logits are re-read only to describe
the direction of miscalibration on the split used to fit temperature; test
predictions are used for confidence direction and per-class error analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from medcalib.calibration import apply_temperature
from medcalib.config import ExperimentConfig
from medcalib.data import build_dataloaders
from medcalib.evaluate import load_model_from_checkpoint
from medcalib.metrics import ece_with_bins
from medcalib.train import collect_logits, split_metrics
from medcalib.utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--save-dir", default="outputs/review_analysis")
    args = parser.parse_args()
    root = Path(args.output_root)
    out = Path(args.save_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    bundle_cache: dict[str, object] = {}
    rows: list[dict[str, object]] = []
    bin_rows: list[dict[str, object]] = []
    class_rows: list[dict[str, object]] = []
    for metrics_path in sorted(root.glob("*/*/metrics.json")):
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        name, seed = payload["experiment_name"], int(payload["seed"])
        cfg = ExperimentConfig._from_dict(payload["config"])
        dataset = cfg.data.dataset
        if dataset not in bundle_cache:
            bundle_cache[dataset] = build_dataloaders(cfg)
        bundle = bundle_cache[dataset]
        model = load_model_from_checkpoint(
            cfg, metrics_path.parent / "best.pt", bundle.in_channels, bundle.num_classes
        ).to(device)
        val_logits, val_y = collect_logits(model, bundle.val, device)
        T = float(payload["temperature"])
        raw = apply_temperature(val_logits, 1.0)
        scaled = apply_temperature(val_logits, T)
        row: dict[str, object] = {
            "experiment": name,
            "dataset": dataset,
            "seed": seed,
            "temperature": T,
            "n_val": len(val_y),
            "val_accuracy": float(np.mean(raw.argmax(1) == val_y)),
        }
        for state, probs in (("raw", raw), ("scaled", scaled)):
            m = split_metrics(val_y, probs, bundle.num_classes, cfg.eval.ece_bins)
            ece, bins = ece_with_bins(val_y, probs, n_bins=cfg.eval.ece_bins)
            assert abs(ece - float(m["ece"])) < 1e-12
            mean_conf = float(probs.max(1).mean())
            row[f"val_mean_conf_{state}"] = mean_conf
            row[f"val_gap_{state}"] = mean_conf - float(m["accuracy"])
            for key in ("nll", "brier", "ece"):
                row[f"val_{key}_{state}"] = float(m[key])
            for b in bins:
                bin_rows.append(
                    {
                        "experiment": name,
                        "dataset": dataset,
                        "seed": seed,
                        "state": state,
                        "temperature": T,
                        "lower": b["lower"],
                        "upper": b["upper"],
                        "conf": b["conf"],
                        "acc": b["acc"],
                        "count": b["count"],
                        "frac": b["frac"],
                    }
                )

        # Frozen raw test predictions: confidence direction and per-class errors.
        pred = pd.read_csv(metrics_path.parent / "predictions_test.csv")
        probs = pred[
            [c for c in pred.columns if c.startswith("p") and c[1:].isdigit()]
        ].to_numpy()
        y = pred["label"].to_numpy(int)
        yhat = pred["pred"].to_numpy(int)
        row["n_test"] = len(y)
        row["test_mean_conf_raw"] = float(probs.max(1).mean())
        row["test_gap_raw"] = row["test_mean_conf_raw"] - float(
            payload["metrics_raw"]["accuracy"]
        )
        logits = np.log(np.clip(probs, 1e-300, 1.0))
        z = logits / T
        z -= z.max(1, keepdims=True)
        scaled_test = np.exp(z)
        scaled_test /= scaled_test.sum(1, keepdims=True)
        row["test_mean_conf_scaled"] = float(scaled_test.max(1).mean())
        row["test_gap_scaled"] = row["test_mean_conf_scaled"] - float(
            payload["metrics_temperature_scaled"]["accuracy"]
        )
        row["test_ece_raw"] = float(payload["metrics_raw"]["ece"])
        row["test_ece_scaled"] = float(payload["metrics_temperature_scaled"]["ece"])
        # Keep the frozen test metrics beside the validation diagnostics so
        # every table in the report can be regenerated from this one export.
        for suffix, payload_key in (
            ("raw", "metrics_raw"),
            ("scaled", "metrics_temperature_scaled"),
        ):
            for key in ("accuracy", "macro_f1", "auroc", "nll", "brier", "ece", "aurc"):
                row[f"test_{key}_{suffix}"] = float(payload[payload_key][key])
            for coverage in ("0.8", "0.9", "1.0"):
                row[f"test_risk_{suffix}_at_{coverage}"] = float(
                    payload[payload_key]["risk_at_coverage"][coverage]
                )
        rows.append(row)
        for cls in range(bundle.num_classes):
            tp = int(((yhat == cls) & (y == cls)).sum())
            fp = int(((yhat == cls) & (y != cls)).sum())
            fn = int(((yhat != cls) & (y == cls)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            class_rows.append(
                {
                    "experiment": name,
                    "dataset": dataset,
                    "seed": seed,
                    "class": cls,
                    "support": int((y == cls).sum()),
                    "predicted": int((yhat == cls).sum()),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "precision": prec,
                    "recall": rec,
                    "f1": f1,
                }
            )
        print(
            f"diagnostics {name} seed{seed}: val ECE raw={row['val_ece_raw']:.4f} "
            f"scaled={row['val_ece_scaled']:.4f}",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(out / "validation_and_confidence.csv", index=False)
    pd.DataFrame(bin_rows).to_csv(out / "validation_reliability_bins.csv", index=False)
    pd.DataFrame(class_rows).to_csv(out / "classwise_test.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
