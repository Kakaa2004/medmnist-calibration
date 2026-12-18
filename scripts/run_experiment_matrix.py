"""Run the main experiment matrix: losses x seeds, then evaluate each run.

The matrix matches the minimum completion line of the project guide:
3 losses (CE / Focal / BSCE-GRA) x 3 seeds per dataset, temperature scaling
on, test evaluated once per run.

Usage:
    python scripts/run_experiment_matrix.py --dataset pneumoniamnist
    python scripts/run_experiment_matrix.py --dataset pneumoniamnist \
        --losses ce bsce_gra --seeds 42 7 2026
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SEEDS = (42, 7, 2026)
LOSSES = ("ce", "focal", "bsce_gra")

ROOT = Path(__file__).resolve().parents[1]


def run_command(command: list[str]) -> None:
    """Run a CLI command and abort the matrix on the first failure."""
    print("+", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"Command failed with code {completed.returncode}: {command}")


def main() -> None:
    """Loop over loss x seed, train and evaluate each configuration."""
    parser = argparse.ArgumentParser(description="Run the experiment matrix")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["pneumoniamnist", "dermamnist"],
        help="Dataset prefix used to select configs/<dataset>_<loss>.yaml",
    )
    parser.add_argument(
        "--losses",
        nargs="+",
        default=list(LOSSES),
        choices=LOSSES,
        help="Subset of losses to run",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=[int(s) for s in SEEDS],
        type=int,
        help="Random seeds; the guide requires at least 3",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override (smoke runs)",
    )
    args = parser.parse_args()

    for loss in args.losses:
        config = ROOT / "configs" / f"{args.dataset}_{loss}.yaml"
        if not config.exists():
            raise SystemExit(f"Missing config: {config}")
        for seed in args.seeds:
            train_cmd = [
                sys.executable,
                "-m",
                "medcalib.cli",
                "train",
                "--config",
                str(config),
                "--seed",
                str(seed),
            ]
            evaluate_cmd = [
                sys.executable,
                "-m",
                "medcalib.cli",
                "evaluate",
                "--config",
                str(config),
                "--seed",
                str(seed),
            ]
            if args.epochs is not None:
                # Quick smoke: shrink the epoch budget via a temp config AND
                # isolate the namespace, so smoke runs can never be confused
                # with (or overwrite) formal results.
                import yaml

                with config.open("r", encoding="utf-8") as handle:
                    payload = yaml.safe_load(handle)
                payload["train"]["epochs"] = args.epochs
                payload["output_root"] = str(ROOT / "outputs_smoke")
                payload["experiment_name"] = f"{payload['experiment_name']}_smoke"
                smoke_dir = ROOT / "outputs_smoke"
                smoke_dir.mkdir(exist_ok=True)
                temp = smoke_dir / f"_smoke_{args.dataset}_{loss}.yaml"
                with temp.open("w", encoding="utf-8") as handle:
                    yaml.safe_dump(payload, handle)
                for cmd in (train_cmd, evaluate_cmd):
                    index = cmd.index("--config") + 1
                    cmd[index] = str(temp)
            run_command(train_cmd)
            run_command(evaluate_cmd)

    run_command(
        [
            sys.executable,
            "scripts/summarize_results.py",
            "--output-root",
            str(ROOT / "outputs"),
        ]
    )


if __name__ == "__main__":
    main()
