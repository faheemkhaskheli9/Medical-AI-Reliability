import argparse
import json
from pathlib import Path

from .experiment import DEFAULT_CONFIG, run
from .repeated import run_repeated
from .image_experiment import run_image


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic reliability benchmark")
    parser.add_argument("command", choices=["run"])
    parser.add_argument("experiment", choices=["synthetic", "image", "repeat"])
    parser.add_argument("--profile", choices=["toy"], default="toy")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/rel-toy"))
    parser.add_argument("--dataset", type=Path, help="Verified local 28x28 binary NPZ")
    parser.add_argument("--sha256", help="Expected SHA256 of the local dataset")
    parser.add_argument("--confirm-data-terms", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data-seed", type=int)
    args = parser.parse_args(argv)
    if args.experiment == "repeat":
        if args.config:
            parser.error("repeat does not accept tabular config")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        if not args.dataset and (args.sha256 or args.confirm_data_terms):
            parser.error("--sha256 and --confirm-data-terms require --dataset")
        extra = ({"path": args.dataset, "sha256": args.sha256,
                  "terms_confirmed": args.confirm_data_terms} if args.dataset else None)
        run_repeated(
            args.output, run_image, seeds=args.seeds or (41, 42, 43),
            data_seed=41 if args.data_seed is None else args.data_seed,
            group_keys=('corruption', 'severity', 'method'),
            metric_keys=('brier', 'nll', 'ece', 'coverage', 'accepted_error', 'aurc'),
            comparator=(2, 'raw'),
            synthetic=not bool(args.dataset), runner_kwargs=extra,
        )
        print(f"Repeatability artifacts: {args.output}")
        return
    if args.seeds is not None or args.data_seed is not None:
        parser.error("seed overrides are only for repeat")

    if args.experiment == "image":
        if args.config:
            parser.error("image pilot does not accept tabular config")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        run_image(args.output, args.dataset, args.sha256, args.confirm_data_terms)
        print(f"Image pilot artifacts: {args.output}")
        return
    if args.dataset or args.sha256 or args.confirm_data_terms:
        parser.error("dataset arguments are only for image")
    config = json.loads(args.config.read_text()) if args.config else DEFAULT_CONFIG
    run(args.output, config)
    print(f"Reliability synthetic artifacts: {args.output}")
