"""Reproducible finite-horizon evaluation against the classical evader."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from math import atan2
from pathlib import Path
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np

from chauffeur_evader.chauffeur_ppo import ppo_observation
from chauffeur_evader.episode import (
    Outcome,
    Rollout,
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
DRIVER_LABELS = {"classical": "Classical", "heuristic": "Heuristic", "ppo": "PPO"}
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
    """Load the fixed, ordered tuning starts recorded in the protocol."""
    path = ROOT / MAIN.tuning.path
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MAIN.tuning.sha256:
        raise ValueError(f"Tuning starts SHA-256 mismatch: {path}")
    rows = csv.DictReader(payload.decode("utf-8").splitlines())
    starts = [(float(row["x"]), float(row["y"])) for row in rows]
    if len(starts) != MAIN.tuning.count or len(set(starts)) != len(starts):
        raise ValueError("Invalid tuning start count or duplicate coordinates")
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
) -> list[EpisodeResult]:
    """Apply the shared episode protocol and mark missing actions unsupported."""
    return [_episode_result(run) for run in _pursuer_rollouts(pursuer, starts, config)]


def _pursuer_rollouts(
    pursuer: Policy, starts: Iterable[State], config: GameConfig
) -> Iterator[Rollout]:
    for start in starts:
        yield rollout_classical(start, config, pursuer=pursuer)


def evaluate_ppo(
    policy: RolloutPolicy,
    starts: Iterable[State],
    config: GameConfig = MAIN.game,
) -> list[EpisodeResult]:
    """Use the same decisions and opponent as the baselines, with PPO observations."""
    return [_episode_result(run) for run in _ppo_rollouts(policy, starts, config)]


def evaluate_model(model: PPO, starts: list[State]) -> list[EpisodeResult]:
    def predict(_state, _config, observation):
        action, _ = model.predict(observation, deterministic=True)
        return float(action.item())

    return evaluate_ppo(predict, starts)


def _ppo_rollouts(
    policy: RolloutPolicy,
    starts: Iterable[State],
    config: GameConfig,
) -> Iterator[Rollout]:
    def steer(state: State, config: GameConfig, elapsed_time: float) -> float | None:
        return policy(state, config, ppo_observation(state, config, elapsed_time))

    for start in starts:
        yield rollout_feedback(start, config, pursuer=steer)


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
        starts = tuning_starts()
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
    pairs = (("heuristic", "classical"), ("ppo", "classical"), ("ppo", "heuristic"))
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
            for candidate, reference in pairs
        },
        "unsupported": len(unsupported),
        "status": "unsupported" if unsupported else "complete",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (output / "unsupported.json").write_text(
        json.dumps(unsupported, indent=2) + "\n", encoding="utf-8"
    )
    if dataset in ("grid", "benchmarks"):
        import matplotlib

        matplotlib.use("Agg")
    if dataset == "grid":
        figures = output / "figures"
        figures.mkdir()
        _save_capture_times(figures / "capture-times.png", policies, MAIN.game)
        for candidate, reference in pairs:
            _save_maps(
                figures / f"{candidate}_vs_{reference}.png",
                policies[candidate],
                policies[reference],
                MAIN.game,
                (DRIVER_LABELS[candidate], DRIVER_LABELS[reference]),
            )
    elif dataset == "benchmarks":
        from chauffeur_evader.chauffeur_benchmarks import save_benchmarks

        save_benchmarks(output, trajectories, MAIN.game)
    return report


def _save_capture_times(
    target: Path, policies: dict[str, list[EpisodeResult]], config: GameConfig
) -> None:
    from matplotlib import pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, to_rgba
    from matplotlib.patches import Patch

    colors = {"time_limit": "#b42d68", "unsupported": "#a5abb3"}
    cmap, norm = plt.colormaps["viridis"], Normalize(0, config.horizon)
    size = GRID_MAX - GRID_MIN + 1
    low, high = (GRID_MIN - 0.5) / GRID_SCALE, (GRID_MAX + 0.5) / GRID_SCALE
    fig, axes = plt.subplots(
        1, len(policies), figsize=(11, 5), sharex=True, sharey=True, layout="constrained"
    )
    for (driver, results), ax in zip(policies.items(), axes, strict=True):
        pixels = np.ones((size, size, 4))
        for result in results:
            x, y = result.start
            row, col = round(y * GRID_SCALE) - GRID_MIN, round(x * GRID_SCALE) - GRID_MIN
            pixels[row, col] = (
                cmap(norm(result.capture_time))
                if result.capture_time is not None
                else to_rgba(colors[result.outcome])
            )
        ax.imshow(pixels, origin="lower", extent=(low, high, low, high), interpolation="nearest")
        ax.set_title(DRIVER_LABELS[driver])
    fig.supxlabel("x")
    fig.supylabel("y")
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.83, label="Capture time")
    fig.legend(
        handles=[
            Patch(facecolor=colors["time_limit"], label="Time limit"),
            Patch(facecolor=colors["unsupported"], label="Unsupported"),
        ],
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    fig.savefig(target, dpi=160)
    plt.close(fig)


def _save_maps(
    target: Path,
    candidate: Sequence[EpisodeResult],
    reference: Sequence[EpisodeResult],
    config: GameConfig,
    labels: tuple[str, str],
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
    for a, b in zip(candidate, reference, strict=True):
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
    legend_labels = {
        "outside evaluation": "Inside capture disk",
        "capture": "Capture",
        "time_limit": "Time limit",
        "unsupported": "Unsupported",
        "one unsupported": "One unsupported",
        "capture vs. time limit": "Capture vs. time limit",
    }
    fig.legend(
        handles=[
            Patch(facecolor=color, edgecolor="#75808c", label=legend_labels[label])
            for label, color in colors.items()
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncols=3,
        frameon=False,
    )
    fig.savefig(target, dpi=180)
    plt.close(fig)
