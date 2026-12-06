"""Training diagnostics and snapshots for a single chauffeur environment."""

from collections import Counter
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

SHORT_STEP = 0.001


class TrainingDiagnostics(BaseCallback):
    def __init__(self) -> None:
        super().__init__()
        self.time = 0.0
        self.short_steps = 0
        self.outcomes: Counter[str] = Counter()
        self.first_unsupported: dict | None = None

    def _on_step(self) -> bool:
        (info,) = self.locals["infos"]
        actual_dt = info["dt"]
        self.time += actual_dt
        self.short_steps += 0 < actual_dt < SHORT_STEP
        reason = info["termination_reason"]
        if reason is not None:
            self.outcomes[reason] += 1
        if reason == "unsupported" and self.first_unsupported is None:
            self.first_unsupported = {
                "decision": self.num_timesteps,
                "actual_dt": actual_dt,
                "state": info["state"].tolist(),
                **{key: info[key] for key in ("elapsed_time", "step_count", "phi", "psi", "event")},
            }
        return True

    def record(self, seconds: float) -> dict:
        record = {
            "seconds": seconds,
            "simulated_time": self.time,
            "short_steps": self.short_steps,
            "finished_episodes": dict(self.outcomes),
            "unsupported": self.outcomes["unsupported"],
        }
        if self.first_unsupported is not None:
            record["first_unsupported"] = self.first_unsupported
        return record


class TrainingSnapshots(TrainingDiagnostics):
    def __init__(self, checkpoints: dict[int, Path], *, stop_on_unsupported: bool = False) -> None:
        super().__init__()
        self.checkpoints = checkpoints
        self.stop_on_unsupported = stop_on_unsupported

    def _on_step(self) -> bool:
        super()._on_step()
        return not (self.stop_on_unsupported and self.outcomes["unsupported"])

    def _on_rollout_start(self) -> None:
        # The previous rollout has already been used for an optimizer update.
        checkpoint = self.checkpoints.get(self.model.num_timesteps)
        if checkpoint is not None:
            self.model.save(checkpoint)
