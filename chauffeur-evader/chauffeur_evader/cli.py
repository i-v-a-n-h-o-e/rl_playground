"""Launch training, evaluation and read-only verification of the main protocol."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from chauffeur_evader.protocol import MAIN, ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m chauffeur_evader", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train one new run of the main protocol")
    train.add_argument("--output", type=Path, required=True, help="new run directory")
    train.add_argument("--seed", type=int, default=MAIN.reference_model.seed)
    train.add_argument(
        "--steps", type=int, nargs="+", metavar="DECISIONS",
        help="increasing snapshot budgets, multiples of n_steps (default: main protocol)",
    )
    evaluate = commands.add_parser("evaluate", help="compare PPO, classical and heuristic")
    evaluate.add_argument("--output", type=Path, required=True, help="new result directory")
    evaluate.add_argument(
        "--checkpoint", type=Path, help="ZIP with adjacent manifest.json (default: reference_model)"
    )
    evaluate.add_argument("--dataset", choices=("grid", "tuning", "benchmarks"), default="grid")
    commands.add_parser("verify", help="run stage 1 A+B without updating the reference")
    args = parser.parse_args(argv)

    if args.command == "verify":
        # The runner and its pytest child must find this checkout even if the caller
        # launched the package from a subdirectory with a relative PYTHONPATH.
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run(
            [sys.executable, "-B", str(ROOT / "tests/verify.py")], cwd=ROOT, env=env, check=False
        ).returncode

    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Output already exists: {args.output}")
    try:
        if args.command == "train":
            from chauffeur_evader.training import train_main

            budgets = None if args.steps is None else tuple(args.steps)
            train_main(args.output, args.seed, budgets)
            print(f"Training saved to {args.output}")
        else:
            from chauffeur_evader.chauffeur_evaluation import evaluate_run

            report = evaluate_run(args.output, args.checkpoint, args.dataset)
            print(f"Evaluation saved to {args.output}")
            if report["unsupported"]:
                print(
                    f"Evaluation has {report['unsupported']} unsupported outcomes; "
                    f"see {args.output / 'unsupported.json'}",
                    file=sys.stderr,
                )
                return 1
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0
