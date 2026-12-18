"""Command-line entry points: ``python -m medcalib.cli train|evaluate``."""

from __future__ import annotations

import argparse
import logging

from medcalib.config import ExperimentConfig

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Create the top-level argument parser with train/evaluate subcommands."""
    parser = argparse.ArgumentParser(
        prog="medcalib",
        description=(
            "Calibration and selective prediction on MedMNIST "
            "(BSCE-GRA course replication)"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Train one experiment run")
    _add_common_arguments(train)

    evaluate = subparsers.add_parser(
        "evaluate", help="Evaluate the best checkpoint on the test split"
    )
    _add_common_arguments(evaluate)
    evaluate.add_argument(
        "--run-dir",
        default=None,
        help="Run directory (defaults to <output_root>/<name>/seed<seed>)",
    )
    evaluate.add_argument(
        "--overwrite",
        action="store_true",
        help=(
            "Allow replacing an existing metrics.json (the test split is "
            "evaluated once by default; repeats must be explicit)"
        ),
    )
    return parser


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments shared by all subcommands."""
    parser.add_argument(
        "--config", required=True, help="Path to the experiment YAML config"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Override the configured seed"
    )
    parser.add_argument(
        "--device",
        default=None,
        choices=["auto", "cuda", "cpu"],
        help="Override the configured device",
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help="Override the configured output directory",
    )


def apply_overrides(cfg: ExperimentConfig, args: argparse.Namespace) -> None:
    """Apply command-line overrides on top of the YAML config."""
    if args.seed is not None:
        cfg.seed = args.seed
    if args.device is not None:
        cfg.device = args.device
    if args.output_root is not None:
        cfg.output_root = args.output_root


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and dispatch to training or evaluation."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    args = build_parser().parse_args(argv)
    cfg = ExperimentConfig.from_yaml(args.config)
    apply_overrides(cfg, args)

    if args.command == "train":
        from medcalib.train import run_training

        run_dir = run_training(cfg)
        print(f"Training finished. Artifacts: {run_dir}")
    elif args.command == "evaluate":
        from medcalib.evaluate import run_evaluation

        run_evaluation(cfg, run_dir=args.run_dir, overwrite=args.overwrite)
    else:  # pragma: no cover - argparse rejects other values
        raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
