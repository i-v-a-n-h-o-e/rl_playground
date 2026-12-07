"""Reproducible finite-horizon evaluation against the classical evader."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from math import atan2
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np

from chauffeur_evader.chauffeur_ppo import ppo_observation
from chauffeur_evader.episode import (
    Outcome,
    Rollout,
    requested_radius,
    rollout_classical,
    rollout_feedback,
)
from chauffeur_evader.homicidal_chauffeur import GameConfig, Observation, is_captured
from chauffeur_evader.policy import Policy, State, classical_pursuer
from chauffeur_evader.protocol import MAIN, ROOT

if TYPE_CHECKING:
    from stable_baselines3 import PPO

GRID_SCALE = MAIN.grid.scale
GRID_MIN = round(MAIN.game.initial_low * GRID_SCALE)
GRID_MAX = round(MAIN.game.initial_high * GRID_SCALE)
TUNING_SEED, TUNING_COUNT = MAIN.tuning.seed, MAIN.tuning.count
DEFAULT_CLEARANCE = MAIN.clearance
RolloutPolicy = Callable[[State, GameConfig, Observation], float | None]


def heuristic_pursuer(state: State, config: GameConfig) -> float:
    """Turn toward the current bearing, at most one radian per unit time."""
    x, y = state
    bearing = atan2(x, y) if x != 0 or y > 0 else np.pi
    return max(-1.0, min(1.0, bearing / config.dt))


def final_grid() -> list[State]:
    """Return the 0.1-spaced grid on [-4, 4]^2, outside the capture disk."""
    axis = [i / GRID_SCALE for i in range(GRID_MIN, GRID_MAX + 1)]
    return [(x, y) for y in axis for x in axis if not is_captured((x, y), MAIN.game.beta)]


def tuning_starts() -> list[State]:
    """Sample a fixed set from the same square, disjoint from the final grid."""
    rng = np.random.default_rng(TUNING_SEED)
    excluded = set(final_grid())
    starts = []
    while len(starts) < TUNING_COUNT:
        x, y = rng.uniform(GRID_MIN / GRID_SCALE, GRID_MAX / GRID_SCALE, size=2)
        state = float(x), float(y)
        if state not in excluded and not is_captured(state, MAIN.game.beta):
            starts.append(state)
            excluded.add(state)
    return starts


@dataclass(frozen=True)
class EpisodeResult:
    start: State
    outcome: Outcome
    capture_time: float | None


def _episode_result(run: Rollout) -> EpisodeResult:
    time = run.trajectory[-1].time if run.outcome == "capture" else None
    return EpisodeResult(run.trajectory[0].state, run.outcome, time)


def evaluate_pursuer(
    pursuer: Policy,
    starts: Iterable[State],
    config: GameConfig = MAIN.game,
    *,
    clearance: float = DEFAULT_CLEARANCE,
    rollout: Callable[[Policy, State, GameConfig], Rollout] | None = None,
) -> list[EpisodeResult]:
    """Apply one episode protocol to a feedback policy on each start.

    By default, use the shared policy step with the classical pedestrian
    and mark missing actions unsupported. For another protocol,
    pass a rollout accepting the pursuer, start and config and returning the
    trajectory from reset. Use the same rollout for every compared policy.
    """
    return [
        _episode_result(run)
        for run in _pursuer_rollouts(pursuer, starts, config, rollout, clearance=clearance)
    ]


def _pursuer_rollouts(
    pursuer: Policy,
    starts: Iterable[State],
    config: GameConfig,
    rollout: Callable[[Policy, State, GameConfig], Rollout] | None = None,
    *,
    clearance: float = DEFAULT_CLEARANCE,
) -> Iterator[Rollout]:
    radius = requested_radius(config, clearance)
    for start in starts:
        if rollout is None:
            yield rollout_classical(start, config, pursuer=pursuer, virtual_radius=radius)
        else:
            yield rollout(pursuer, start, config)


def evaluate_ppo(
    policy: RolloutPolicy,
    starts: Iterable[State],
    config: GameConfig = MAIN.game,
    *,
    clearance: float = DEFAULT_CLEARANCE,
) -> list[EpisodeResult]:
    """Use the same decisions and opponent as the baselines, with PPO observations."""
    return [
        _episode_result(run) for run in _ppo_rollouts(policy, starts, config, clearance=clearance)
    ]


def evaluate_model(
    model: PPO, starts: list[State], *, clearance: float = MAIN.clearance
) -> list[EpisodeResult]:
    def predict(_state, _config, observation):
        action, _ = model.predict(observation, deterministic=True)
        return float(action.item())

    return evaluate_ppo(predict, starts, clearance=clearance)


def _ppo_rollouts(
    policy: RolloutPolicy,
    starts: Iterable[State],
    config: GameConfig,
    *,
    clearance: float = DEFAULT_CLEARANCE,
) -> Iterator[Rollout]:
    def steer(state: State, config: GameConfig, elapsed_time: float) -> float | None:
        return policy(state, config, ppo_observation(state, config, elapsed_time))

    radius = requested_radius(config, clearance)
    for start in starts:
        yield rollout_feedback(start, config, pursuer=steer, virtual_radius=radius)


def _outcome_summary(counts: Counter, total: int) -> dict:
    captures = counts["capture"]
    return {
        "counts": {outcome: counts[outcome] for outcome in ("capture", "time_limit", "unsupported")},
        "capture_rate_bounds": [captures / total, (captures + counts["unsupported"]) / total],
    }


def compare(candidate: Sequence[EpisodeResult], reference: Sequence[EpisodeResult]) -> dict:
    """Summarize paired outcomes, with whole-grid bounds for unknown results."""
    pairs = list(zip(candidate, reference, strict=True))
    if not pairs or any(a.start != b.start for a, b in pairs):
        raise ValueError("Both policies must be evaluated on the same nonempty ordered starts")

    total = len(pairs)
    candidate_counts = Counter(result.outcome for result in candidate)
    reference_counts = Counter(result.outcome for result in reference)
    both_resolved = [(a, b) for a, b in pairs if "unsupported" not in (a.outcome, b.outcome)]
    capture_times = [
        (a.capture_time, b.capture_time)
        for a, b in both_resolved
        if a.capture_time is not None and b.capture_time is not None
    ]
    map_disagreement = sum(a.outcome != b.outcome for a, b in pairs)
    outcome_disagreement = sum(a.outcome != b.outcome for a, b in both_resolved)
    capture_delta = candidate_counts["capture"] - reference_counts["capture"]
    summary = {
        "starts": total,
        "both_resolved": len(both_resolved),
        "outcome_disagreement_count": outcome_disagreement,
        "outcome_disagreement_rate": (
            outcome_disagreement / len(both_resolved) if both_resolved else None
        ),
        "map_status_disagreement_count": map_disagreement,
        "map_status_disagreement_rate": map_disagreement / total,
        "capture_rate_delta_bounds": [
            (capture_delta - reference_counts["unsupported"]) / total,
            (capture_delta + candidate_counts["unsupported"]) / total,
        ],
        "both_captured": len(capture_times),
        "mean_capture_time_delta": mean(a - b for a, b in capture_times) if capture_times else None,
    }
    for index, (name, counts) in enumerate(
        (("candidate", candidate_counts), ("reference", reference_counts))
    ):
        paired_captures = sum(pair[index].outcome == "capture" for pair in both_resolved)
        summary[name] = {
            **_outcome_summary(counts, total),
            "capture_rate_on_both_resolved": (
                paired_captures / len(both_resolved) if both_resolved else None
            ),
            "mean_capture_time_on_both_captured": (
                mean(pair[index] for pair in capture_times) if capture_times else None
            ),
        }
    return summary


def evaluate_run(
    output: Path, checkpoint: Path | None = None, dataset: str = "grid"
) -> dict:
    """Evaluate the main protocol and save paired outcomes in a new directory.

    Explicit ZIPs always require a run manifest, including copies of the reference.
    Unsupported episodes remain unknown; the caller decides the command exit code
    after the evidence has been saved.
    """
    from chauffeur_evader.checkpoints import load_main_checkpoint

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    if dataset == "grid":
        starts = final_grid()
    elif dataset == "tuning":
        path = ROOT / MAIN.tuning.path
        if hashlib.sha256(path.read_bytes()).hexdigest() != MAIN.tuning.sha256:
            raise ValueError(f"Tuning starts SHA-256 mismatch: {path}")
        with path.open(encoding="utf-8", newline="") as file:
            starts = [(float(row["x"]), float(row["y"])) for row in csv.DictReader(file)]
        if len(starts) != MAIN.tuning.count or len(set(starts)) != len(starts):
            raise ValueError("Invalid tuning start count or duplicate coordinates")
    elif dataset == "benchmarks":
        starts = [start for _, start in MAIN.benchmarks]
    else:
        raise ValueError(f"Unknown evaluation dataset: {dataset}")
    ordered_hash = hashlib.sha256(json.dumps(starts, separators=(",", ":")).encode()).hexdigest()
    if dataset == "grid" and (
        len(starts) != MAIN.grid.count or ordered_hash != MAIN.grid.ordered_sha256
    ):
        raise ValueError("Grid coordinates or order changed")
    model, identity = load_main_checkpoint(
        checkpoint,
        manifest_path=None if checkpoint is None else checkpoint.with_name("manifest.json"),
    )

    def predict(_state, _config, observation):
        action, _ = model.predict(observation, deterministic=True)
        return float(action.item())

    output.mkdir(parents=True)
    policies = {}
    trajectories = {}
    unsupported = []
    rollouts = {
        "classical": _pursuer_rollouts(classical_pursuer, starts, MAIN.game),
        "heuristic": _pursuer_rollouts(heuristic_pursuer, starts, MAIN.game),
        "ppo": _ppo_rollouts(predict, starts, MAIN.game),
    }
    for driver, runs in rollouts.items():
        policies[driver] = []
        if dataset == "benchmarks":
            trajectories[driver] = []
        for index, run in enumerate(runs):
            result = _episode_result(run)
            policies[driver].append(result)
            if dataset == "benchmarks":
                trajectories[driver].append(run)
            if result.outcome == "unsupported":
                unsupported.append({
                    "pursuer": driver,
                    "start_index": index,
                    "start": result.start,
                    "outcome": "unsupported",
                    "completed_intervals": len(run.trajectory) - 1,
                    "last_completed_point": asdict(run.trajectory[-1]),
                })

    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("pursuer", "start_index", "x", "y", "outcome", "capture_time"))
        for driver, results in policies.items():
            writer.writerows(
                (driver, index, *result.start, result.outcome, result.capture_time)
                for index, result in enumerate(results)
            )
    report = {
        "training_protocol": asdict(MAIN.identity),
        "config": asdict(MAIN.game),
        "clearance": MAIN.clearance,
        "checkpoint": identity,
        "deterministic": True,
        "dataset": {"name": dataset, "count": len(starts), "ordered_sha256": ordered_hash},
        "policies": {
            driver: _outcome_summary(Counter(r.outcome for r in results), len(results))
            for driver, results in policies.items()
        },
        "comparisons": {
            f"{candidate}_vs_{reference}": compare(policies[candidate], policies[reference])
            for candidate, reference in (
                ("heuristic", "classical"), ("ppo", "classical"), ("ppo", "heuristic")
            )
        },
        "unsupported": len(unsupported),
        "status": "unsupported" if unsupported else "complete",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "unsupported.json").write_text(
        json.dumps(unsupported, indent=2) + "\n", encoding="utf-8"
    )
    if dataset == "benchmarks":
        import matplotlib

        from chauffeur_evader.chauffeur_benchmarks import save_benchmarks

        matplotlib.use("Agg")
        save_benchmarks(output, trajectories, MAIN.game)
    return report


def _save_maps(
    target: Path,
    candidate: Sequence[EpisodeResult],
    classical: Sequence[EpisodeResult],
    config: GameConfig,
    labels: tuple[str, str] = ("Heuristic", "Classical"),
) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    colors = {
        "outside evaluation": "#ffffff",
        "capture": "#116f70",
        "time_limit": "#324b70",
        "unsupported": "#e1e6eb",
        "one unsupported": "#f0a325",
        "capture vs. time limit": "#bf416d",
    }
    codes = {label: index for index, label in enumerate(colors)}
    size = GRID_MAX - GRID_MIN + 1
    maps = np.zeros((3, size, size), dtype=int)
    for a, b in zip(candidate, classical, strict=True):
        x, y = a.start
        col, row = round(x * GRID_SCALE) - GRID_MIN, round(y * GRID_SCALE) - GRID_MIN
        if a.outcome == b.outcome:
            comparison = a.outcome
        elif "unsupported" in (a.outcome, b.outcome):
            comparison = "one unsupported"
        else:
            comparison = "capture vs. time limit"
        maps[:, row, col] = [codes[a.outcome], codes[b.outcome], codes[comparison]]

    fig, axes = plt.subplots(1, 3, figsize=(11, 5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.25, top=0.84, wspace=0.12)
    fig.suptitle(
        f"Capture by T = {config.horizon:g} against the classical evader",
        fontsize=17,
        fontweight="bold",
    )
    step = 1 / GRID_SCALE
    lower, upper = GRID_MIN / GRID_SCALE - step / 2, GRID_MAX / GRID_SCALE + step / 2
    for ax, values, title in zip(axes, maps, (*labels, "Paired outcomes")):
        ax.imshow(
            values,
            origin="lower",
            extent=(lower, upper, lower, upper),
            cmap=ListedColormap(list(colors.values())),
            vmin=0,
            vmax=len(colors) - 1,
            interpolation="nearest",
        )
        ax.set(title=title, xlabel="x", xticks=range(-4, 5, 2), yticks=range(-4, 5, 2))
    axes[0].set_ylabel("y")
    labels = {
        "outside evaluation": "Inside capture disk",
        "capture": "Capture",
        "time_limit": "Time limit",
        "unsupported": "Unsupported",
        "one unsupported": "One unsupported",
        "capture vs. time limit": "Capture vs. time limit",
    }
    fig.legend(
        handles=[
            Patch(facecolor=color, edgecolor="#75808c", label=labels[label])
            for label, color in colors.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncols=3,
        frameon=False,
    )
    fig.savefig(target, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dt", type=float, default=MAIN.game.dt)
    parser.add_argument(
        "--clearance",
        type=float,
        default=DEFAULT_CLEARANCE,
        help="pedestrian clearance above beta (0 replays the original protocol)",
    )
    ppo_option = parser.add_mutually_exclusive_group()
    ppo_option.add_argument("--checkpoint", type=Path, help="evaluate a checkpoint of the main protocol")
    ppo_option.add_argument(
        "--legacy-checkpoint", type=Path, help="explicitly evaluate an older PPO without a run manifest"
    )
    ppo_option.add_argument(
        "--audited-ppo", action="store_true", help="evaluate the verified Task 10 checkpoint (seed 43)"
    )
    ppo_option.add_argument(
        "--benchmarks", action="store_true", help="plot P1–P8 with the main reference checkpoint"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output or root / "data" / (
        "evaluation-benchmarks" if args.benchmarks else "chauffeur_baseline"
    )

    checkpoint = args.checkpoint or args.legacy_checkpoint
    audited_settings = {}
    if args.audited_ppo:
        protocol_path = root / "experiments/chauffeur-task10-v1/protocol.json"
        control = json.loads(protocol_path.read_text(encoding="utf-8"))["control"]
        entry = control["checkpoints"]["43"]
        checkpoint = root / entry["path"]
        try:
            with checkpoint.open("rb") as file:
                digest = hashlib.file_digest(file, "sha256").hexdigest()
        except OSError as error:
            parser.error(str(error))
        if digest != entry["sha256"]:
            parser.error(f"Checkpoint SHA-256 does not match the audit: {checkpoint}")
        audited_settings = {
            "sha256": digest,
            "architecture": control["architecture"],
            "training_reward": control["reward"],
        }

    import matplotlib

    matplotlib.use("Agg")
    config = replace(MAIN.game, dt=args.dt)
    run_settings = {
        "config": asdict(config),
        "evader": "classical_evader",
        "mode": "first_contact",
        "clearance": args.clearance,
    }
    predict = None
    if checkpoint is not None or args.benchmarks:
        if args.audited_ppo or args.legacy_checkpoint:
            from stable_baselines3 import PPO

            model = PPO.load(checkpoint, device="cpu")
        else:
            from chauffeur_evader.checkpoints import load_main_checkpoint

            if config != MAIN.game or args.clearance != MAIN.clearance:
                parser.error("Main protocol checkpoints require the main dt and clearance")
            try:
                model, audited_settings = load_main_checkpoint(checkpoint)
            except (OSError, ValueError) as error:
                parser.error(str(error))
            checkpoint = Path(audited_settings["loaded_path"])

        def predict(_state, _config, observation):
            action, _ = model.predict(observation, deterministic=True)
            return float(action.item())

        run_settings["checkpoint"] = str(checkpoint)
        run_settings["ppo"] = {
            "seed": model.seed,
            "num_timesteps": model.num_timesteps,
            "device": "cpu",
            "deterministic": True,
            **audited_settings,
        }
        if args.benchmarks:
            from chauffeur_evader.chauffeur_benchmarks import BENCHMARKS, save_benchmarks

            starts = tuple(BENCHMARKS.values())
            runs = {
                "classical": list(
                    _pursuer_rollouts(classical_pursuer, starts, config, clearance=args.clearance)
                ),
                "heuristic": list(
                    _pursuer_rollouts(heuristic_pursuer, starts, config, clearance=args.clearance)
                ),
                "ppo": list(_ppo_rollouts(predict, starts, config, clearance=args.clearance)),
            }
            save_benchmarks(output, runs, config)
            (output / "benchmark_run.json").write_text(
                json.dumps(run_settings, indent=2) + "\n", encoding="utf-8"
            )
            print(f"Saved trajectories and figures for {len(starts)} benchmarks to {output}")
            return

    starts = final_grid()
    heuristic = evaluate_pursuer(heuristic_pursuer, starts, config, clearance=args.clearance)
    classical = evaluate_pursuer(classical_pursuer, starts, config, clearance=args.clearance)
    comparisons = {("heuristic", "classical"): compare(heuristic, classical)}
    output.mkdir(parents=True, exist_ok=True)
    policies = {"heuristic": heuristic, "classical": classical}
    extra = {}
    if predict is not None:
        ppo = evaluate_ppo(predict, starts, config, clearance=args.clearance)
        policies["ppo"] = ppo
        comparisons["ppo", "heuristic"] = compare(ppo, heuristic)
        comparisons["ppo", "classical"] = compare(ppo, classical)
        extra = {
            "ppo_vs_heuristic": comparisons["ppo", "heuristic"],
            "ppo_vs_classical": comparisons["ppo", "classical"],
        }
        _save_maps(
            output / "ppo_vs_heuristic.png",
            ppo,
            heuristic,
            config,
            ("PPO", "Heuristic"),
        )
        _save_maps(
            output / "ppo_vs_classical.png",
            ppo,
            classical,
            config,
            ("PPO", "Classical"),
        )
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("pursuer", "x", "y", "outcome", "capture_time"))
        for name, results in policies.items():
            writer.writerows(
                (name, *result.start, result.outcome, result.capture_time) for result in results
            )
    with (output / "tuning_starts.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("x", "y"))
        writer.writerows(tuning_starts())
    policy_summaries = {
        name: _outcome_summary(Counter(result.outcome for result in results), len(results))
        for name, results in policies.items()
    }
    report = {
        **run_settings,
        "grid": {
            "min": GRID_MIN / GRID_SCALE,
            "max": GRID_MAX / GRID_SCALE,
            "step": 1 / GRID_SCALE,
            "count": len(starts),
        },
        "tuning": {"seed": TUNING_SEED, "count": TUNING_COUNT},
        "candidate": "heuristic_pursuer",
        "reference": "classical_pursuer",
        "policies": policy_summaries,
        "metrics": comparisons["heuristic", "classical"],
        **extra,
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Chauffeur evaluation",
        "",
        f"{len(starts):,} fixed starts per policy against the classical evader, "
        f"with first-contact capture and T = {config.horizon:g}.",
    ]
    if checkpoint is not None:
        lines += [
            "",
            f"PPO checkpoint `{checkpoint.name}`, training seed {model.seed}, "
            f"{model.num_timesteps:,} training steps. Inference uses deterministic actions on CPU.",
        ]
    lines += [
        "",
        "| Driver | Captures | Time limits | Unsupported | Capture rate bounds |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, metrics in policy_summaries.items():
        counts = metrics["counts"]
        low, high = metrics["capture_rate_bounds"]
        lines.append(
            f"| {name} | {counts['capture']} | {counts['time_limit']} | {counts['unsupported']} "
            f"| [{low:.2%}, {high:.2%}] |"
        )
    lines += [
        "",
        "Differences are candidate minus reference. Mean time differences use shared captures.",
        "",
        "| Candidate | Reference | Capture rate difference (pp) | Resolved pairs | "
        "Status disagreements | Outcome disagreements on resolved pairs | Shared captures | "
        "Mean capture time difference |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (candidate, reference), metrics in comparisons.items():
        low, high = metrics["capture_rate_delta_bounds"]
        dt = metrics["mean_capture_time_delta"]
        time_delta = "—" if dt is None else f"{dt:+.3f}"
        lines.append(
            f"| {candidate} | {reference} | [{100 * low:+.2f}, {100 * high:+.2f}] "
            f"| {metrics['both_resolved']} | {metrics['map_status_disagreement_count']} "
            f"| {metrics['outcome_disagreement_count']} | {metrics['both_captured']} | {time_delta} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _save_maps(output / "maps.png", heuristic, classical, config)
    print(f"Evaluated {len(starts)} starts per policy. Results saved to {output}")


if __name__ == "__main__":
    main()
