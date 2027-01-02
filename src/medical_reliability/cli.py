import argparse
import json
from pathlib import Path

from .conformal import run_conformal
from .dialogue import run_dialogue
from .experiment import DEFAULT_CONFIG, run
from .image_experiment import run_image
from .monitoring import run_monitoring
from .ood import run_ood
from .recalibration import run_recalibration_audit
from .release import run_release_suite
from .repeated import run_repeated
from .selective_experiment import run_selective
from .site_shift import run_site_shift
from .subgroup import run_subgroup_benchmark
from .viewer import render_viewer


def main(argv=None):
    parser = argparse.ArgumentParser(description="Synthetic reliability benchmark")
    parser.add_argument("command", choices=["run", "view"])
    parser.add_argument("experiment", nargs="?", choices=["synthetic", "image", "repeat", "selective", "monitor", "release", "ood", "site", "dialogue", "conformal", "subgroup", "recalibrate"])
    parser.add_argument("--profile", choices=["toy"], default="toy")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("runs/rel-toy"))
    parser.add_argument("--runs", nargs="+", type=Path, help="Completed run directories for view")
    parser.add_argument("--dataset", type=Path, help="Verified local 28x28 binary NPZ")
    parser.add_argument("--sha256", help="Expected SHA256 of the local dataset")
    parser.add_argument("--confirm-data-terms", action="store_true")
    parser.add_argument("--medmnistc", type=Path, help="Verified local MedMNIST-C zip archive")
    parser.add_argument("--medmnistc-sha256", help="Expected SHA256 of the MedMNIST-C zip archive")
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--mc-passes", type=int, default=16)
    parser.add_argument("--target-coverage", type=float, default=0.8)
    parser.add_argument("--label-delay", type=int, default=3)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--data-seed", type=int)
    args = parser.parse_args(argv)
    if args.command == "view":
        if args.experiment is not None or not args.runs:
            parser.error("view requires --runs <dir...> and does not take an experiment name")
        render_viewer(args.runs, args.output)
        print(f"Research viewer HTML: {args.output}")
        return
    if args.runs:
        parser.error("--runs is only for view")
    if args.experiment is None:
        parser.error("run requires an experiment (synthetic, image, repeat, selective, monitor, release, ood, site, dialogue, conformal, subgroup, recalibrate)")
    if args.experiment == "recalibrate":
        if args.config or args.dataset or args.sha256 or args.confirm_data_terms or args.medmnistc or args.medmnistc_sha256 or args.seeds is not None or args.data_seed is not None:
            parser.error("recalibrate only accepts --output")
        run_recalibration_audit(args.output)
        print(f"Recalibration audit artifacts: {args.output}")
        return
    if args.experiment == "subgroup":
        if args.config or args.dataset or args.sha256 or args.confirm_data_terms or args.medmnistc or args.medmnistc_sha256 or args.seeds is not None or args.data_seed is not None:
            parser.error("subgroup only accepts --output")
        run_subgroup_benchmark(args.output)
        print(f"Subgroup calibration artifacts: {args.output}")
        return
    if args.experiment == "conformal":
        if args.config or args.dataset or args.sha256 or args.confirm_data_terms or args.medmnistc or args.medmnistc_sha256 or args.seeds is not None or args.data_seed is not None:
            parser.error("conformal only accepts --output")
        run_conformal(args.output)
        print(f"Conformal set coverage artifacts: {args.output}")
        return
    if args.experiment == "dialogue":
        if args.config or args.dataset or args.sha256 or args.confirm_data_terms or args.medmnistc or args.medmnistc_sha256 or args.seeds is not None or args.data_seed is not None:
            parser.error("dialogue only accepts --output")
        run_dialogue(args.output)
        print(f"Dialogue reliability artifacts: {args.output}")
        return
    if args.experiment == "site":
        if args.config or args.medmnistc or args.medmnistc_sha256 or args.seeds is not None:
            parser.error("site does not accept --config, --medmnistc, or --seeds")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        if not args.dataset and (args.sha256 or args.confirm_data_terms):
            parser.error("--sha256 and --confirm-data-terms require --dataset")
        run_site_shift(args.output, args.dataset, args.sha256, args.confirm_data_terms, data_seed=args.data_seed)
        print(f"Multi-site shift artifacts: {args.output}")
        return
    if args.experiment == "ood":
        if args.config or args.medmnistc or args.medmnistc_sha256 or args.seeds is not None:
            parser.error("ood does not accept --config, --medmnistc, or --seeds")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        if not args.dataset and (args.sha256 or args.confirm_data_terms):
            parser.error("--sha256 and --confirm-data-terms require --dataset")
        run_ood(args.output, args.dataset, args.sha256, args.confirm_data_terms, data_seed=args.data_seed)
        print(f"OOD detection artifacts: {args.output}")
        return
    if args.experiment in ("monitor", "release"):
        if args.config or args.dataset or args.sha256 or args.confirm_data_terms or args.medmnistc or args.medmnistc_sha256 or args.seeds is not None or args.data_seed is not None:
            parser.error(f"{args.experiment} does not accept dataset, config, or seed-list overrides")
        if args.experiment == "monitor":
            run_monitoring(args.output, label_delay=args.label_delay)
            print(f"Monitoring replay artifacts: {args.output}")
        else:
            run_release_suite(args.output)
            print(f"Release regression gate artifacts: {args.output}")
        return
    if args.experiment == "selective":
        if args.config or args.seeds is not None:
            parser.error("selective does not accept --config or --seeds")
        if args.dataset and (not args.sha256 or not args.confirm_data_terms):
            parser.error("local data requires --sha256 and --confirm-data-terms")
        if not args.dataset and (args.sha256 or args.confirm_data_terms):
            parser.error("--sha256 and --confirm-data-terms require --dataset")
        if args.medmnistc and (not args.dataset or not args.medmnistc_sha256):
            parser.error("--medmnistc requires --dataset and --medmnistc-sha256")
        if args.medmnistc_sha256 and not args.medmnistc:
            parser.error("--medmnistc-sha256 requires --medmnistc")
        run_selective(
            args.output,
            args.dataset,
            args.sha256,
            args.confirm_data_terms,
            medmnistc_path=args.medmnistc,
            medmnistc_sha256=args.medmnistc_sha256,
            data_seed=args.data_seed,
            ensemble_size=args.ensemble_size,
            mc_passes=args.mc_passes,
            target_coverage=args.target_coverage,
        )
        print(f"Selective uncertainty artifacts: {args.output}")
        return
    if args.medmnistc or args.medmnistc_sha256:
        parser.error("--medmnistc arguments are only for selective")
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
