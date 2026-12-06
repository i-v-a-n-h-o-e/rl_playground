"""Run A (pytest) and B (fresh ordered grid against frozen outcomes), read-only."""

import csv
import gzip
import math
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from itertools import batched

from reference import ROOT, digest, fixture, manifest, ordered_hash

from chauffeur_evader.chauffeur_classical import DEFAULT_CONFIG, classical_pursuer
from chauffeur_evader.chauffeur_evaluation import (
    DEFAULT_CLEARANCE,
    EpisodeResult,
    evaluate_pursuer,
    final_grid,
    heuristic_pursuer,
)

DRIVERS = ("classical", "heuristic", "ppo")


def expected_grid(starts):
    if len(starts) != 6532 or len(set(starts)) != len(starts):
        raise ValueError("Expected 6532 distinct grid starts")
    if ordered_hash(starts) != manifest()["grid_starts_sha256"]:
        raise ValueError("Grid coordinates or order changed")
    expected = {name: [] for name in DRIVERS}
    with gzip.open(fixture("grid.csv.gz"), "rt", newline="") as file:
        rows = csv.DictReader(file)
        keys = ((name, start) for name in DRIVERS for start in starts)
        for (name, start), row in zip(keys, rows, strict=True):
            if (row["driver"], (float(row["x"]), float(row["y"]))) != (name, start):
                raise ValueError(f"Expected exactly one ordered row for {name} {start}, got {row}")
            outcome = row["outcome"]
            time = float(row["capture_time"]) if row["capture_time"] else None
            if not (
                (outcome == "capture" and time is not None and 0 <= time <= 20)
                or (outcome == "time_limit" and time is None)
            ):
                raise ValueError(f"Invalid reference outcome: {row}")
            expected[name].append(EpisodeResult(start, outcome, time))
    return expected


def check_protocol(spec):
    from chauffeur_evader.chauffeur_task10 import common

    model = spec["model"]
    path = ROOT / model["path"]
    if digest(path) != model["sha256"]:
        raise ValueError(f"Wrong reference weights SHA-256: {path}")
    sidecar = path.with_name("settings.json")
    if sidecar.exists() and digest(sidecar) != model["settings_sha256"]:
        raise ValueError(f"Training settings SHA-256 mismatch: {sidecar}")
    settings = spec["settings"]
    actual = {
        "environment": asdict(DEFAULT_CONFIG),
        "clearance": DEFAULT_CLEARANCE,
        "ppo": {**common.PPO_SETTINGS, "policy": "MlpPolicy", "net_arch": common.NETWORKS["wide"]},
    }
    if (
        any(settings[k] != v for k, v in actual.items())
        or settings["seed"] != model["seed"]
        or settings["budgets"][-1] != model["decisions"]
        or settings["reward"] != "potential"
        or common.POTENTIAL_SCALE != spec["potential_scale"]
        or common.DISCOUNT != settings["ppo"]["gamma"]
    ):
        raise ValueError("Reference model and evaluation/training protocol disagree")


def load_worker(spec):
    import torch

    from chauffeur_evader.chauffeur_task10.clearance import load_checkpoint

    global policy
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    ref = spec["model"]
    policy, _ = load_checkpoint(
        ROOT / ref["path"], ref["sha256"], ref["seed"], ref["decisions"], ref["decisions"]
    )


def evaluate_batch(starts):
    from chauffeur_evader.chauffeur_task10.common import evaluate_model

    return {
        "classical": evaluate_pursuer(classical_pursuer, starts, clearance=DEFAULT_CLEARANCE),
        "heuristic": evaluate_pursuer(heuristic_pursuer, starts, clearance=DEFAULT_CLEARANCE),
        "ppo": evaluate_model(policy, starts, clearance=DEFAULT_CLEARANCE),
    }


def compare_driver(name, expected, actual, tolerance):
    counts = Counter()
    maximum = failures = 0
    first_difference = first_failure = None
    for ref, got in zip(expected, actual, strict=True):
        counts[got.outcome] += 1
        if got.start != ref.start:
            raise ValueError(f"{name}: missing, duplicated or reordered start: {ref} vs {got}")
        error = 0.0
        if ref.capture_time is not None and got.capture_time is not None:
            error = abs(ref.capture_time - got.capture_time)
            maximum = max(maximum, error if math.isfinite(error) else math.inf)
        if ref != got and first_difference is None:
            first_difference = (ref, got)
        if (
            got.outcome not in ("capture", "time_limit")
            or got.outcome != ref.outcome
            or (got.capture_time is None) != (ref.capture_time is None)
            or not math.isfinite(error)
            or error > tolerance
        ):
            failures += 1
            first_failure = first_failure or (ref, got)
    print(
        f"{name}: capture={counts['capture']} time_limit={counts['time_limit']} "
        f"unsupported={counts['unsupported']} max |Δt|={maximum:.17g} "
        f"first difference={first_difference} failures={failures} first failure={first_failure}"
    )
    return failures


def verify_grid():
    spec = manifest()
    check_protocol(spec)
    starts = final_grid()
    expected = expected_grid(starts)
    actual = {name: [] for name in DRIVERS}
    with ProcessPoolExecutor(max_workers=6, initializer=load_worker, initargs=(spec,)) as pool:
        for batch in pool.map(evaluate_batch, batched(starts, 64)):
            for name in DRIVERS:
                actual[name].extend(batch[name])
    tolerance = spec["absolute_tolerance"]["capture_time"]
    if sum(compare_driver(k, expected[k], actual[k], tolerance) for k in DRIVERS):
        raise ValueError("Full grid differs from the reference")


if __name__ == "__main__":
    print("A: tests and short trajectories", flush=True)
    subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(ROOT / "tests")],
        check=True,
    )
    print("B: full grid", flush=True)
    try:
        verify_grid()
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(f"B FAILED: {exc}")
    print("A+B passed")
