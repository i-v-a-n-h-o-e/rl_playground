"""C: trace one real run of the main protocol in a new directory."""

import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from chauffeur_evader import training
from chauffeur_evader.callbacks import TrainingSnapshots
from chauffeur_evader.chauffeur_benchmarks import BENCHMARKS
from chauffeur_evader.chauffeur_evaluation import evaluate_model
from chauffeur_evader.checkpoints import load_main_checkpoint
from chauffeur_evader.protocol import MAIN
from reference import ROOT, digest, fixture, manifest, runtime

BUDGETS = (1024, 2048)


def parameters(model):
    return {k: v.detach().cpu().numpy().copy() for k, v in model.policy.named_parameters()}


class Trace(TrainingSnapshots):
    def _on_rollout_start(self):
        super()._on_rollout_start()
        if not self.num_timesteps:
            self.weights = {0: parameters(self.model)}
            self.rows = []
        else:
            self.weights[self.num_timesteps] = parameters(self.model)
        self.previous = self.training_env.envs[0].unwrapped.state

    def _on_step(self):
        data = self.locals
        info = data["infos"][0]
        reason = info["termination_reason"]
        done = bool(data["dones"][0])
        assert reason in (None, "capture", "time_limit")
        assert done == (reason is not None) and not info["TimeLimit.truncated"]
        before = 0.1 / (1 + (np.hypot(*self.previous) - 0.3) / 4)
        after = 0 if done else 0.1 / (1 + (info["distance"] - 0.3) / 4)
        reward = (reason == "capture") - info["dt"] / 20 + (0.99 * after - before)
        assert data["rewards"][0] == np.float32(reward)
        self.rows.append(
            {
                "obs": self.model._last_obs[0].copy(),
                "action": data["actions"][0, 0],
                "next_obs": info["terminal_observation"] if done else data["new_obs"][0].copy(),
                "reward": data["rewards"][0],
                "reason": reason or "",
                "event": info["event"] or "",
                **{k: info[k] for k in ("state", "dt", "elapsed_time", "step_count", "phi", "psi")},
            }
        )
        self.previous = self.training_env.envs[0].unwrapped.state
        return super()._on_step()

    def _on_rollout_end(self):
        buffer = self.model.rollout_buffer
        assert buffer.full
        rows = self.rows[-buffer.buffer_size :]
        np.testing.assert_array_equal(buffer.rewards[:, 0], [r["reward"] for r in rows])

    def _on_training_end(self):
        self.weights[self.num_timesteps] = parameters(self.model)


def run(output):
    traces = []

    def observe(checkpoints, *, stop_on_unsupported):
        traces.append(Trace(checkpoints, stop_on_unsupported=stop_on_unsupported))
        return traces[-1]

    with patch.object(training, "TrainingSnapshots", observe):
        training.train_main(output, 43, BUDGETS)
    (trace,) = traces
    assert len(trace.rows) == 2048 and set(trace.weights) == {0, *BUDGETS}
    settings = json.loads((output / "settings.json").read_text())
    expected = dict(manifest()["settings"], budgets=list(BUDGETS))
    for key in ("torch", "stable_baselines3"):
        expected[key] = settings[key]
    assert settings == expected
    run_manifest = json.loads((output / "manifest.json").read_text())
    assert run_manifest["training_protocol"] == asdict(MAIN.identity)
    assert run_manifest["settings_sha256"] == digest(output / "settings.json")
    assert run_manifest["source_sha256"] == {
        path.relative_to(ROOT).as_posix(): digest(path)
        for path in sorted((ROOT / "chauffeur_evader").rglob("*.py"))
    }
    arrays = {k: np.asarray([row[k] for row in trace.rows]) for k in trace.rows[0]}
    for step, weights in trace.weights.items():
        arrays.update({f"{step}.{key}": value for key, value in weights.items()})
    report = json.loads((output / "training.json").read_text())
    del report["seconds"]
    assert report.pop("unsupported") == 0 and "first_unsupported" not in report
    assert report["finished_episodes"] == dict(Counter(filter(None, arrays["reason"])))
    assert report["simulated_time"] == sum(arrays["dt"])
    assert report["short_steps"] == sum(0 < dt < 0.001 for dt in arrays["dt"])
    report["events"] = dict(Counter(filter(None, arrays["event"])))
    assert report["events"] and report["finished_episodes"]
    for step in BUDGETS:
        path = output / f"ppo-{step}.zip"
        model, identity = load_main_checkpoint(path)
        assert (identity["seed"], identity["decisions"], identity["training_budget"]) == (
            43,
            step,
            2048,
        )
        updates = {state["step"].item() for state in model.policy.optimizer.state.values()}
        assert updates == {step // model.batch_size * model.n_epochs}
        weights = parameters(model)
        assert weights.keys() == trace.weights[step].keys()
        for key, value in weights.items():
            np.testing.assert_array_equal(value, trace.weights[step][key])
        assert any(not np.array_equal(v, trace.weights[step - 1024][k]) for k, v in weights.items())
        runs = evaluate_model(model, [(0.0, 0.31), BENCHMARKS["P4"]])
        assert len(runs) == 2 and all(r.outcome in ("capture", "time_limit") for r in runs)
        report[str(step)] = {
            "epochs": identity["optimizer_epochs"],
            "evaluation": [asdict(r) for r in runs],
        }
    np.savez_compressed(output / "training.npz", **arrays)
    (output / "trace.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not __debug__:
        sys.exit("Usage: python tests/check_training.py NEW_DIRECTORY (without -O)")
    output = Path(sys.argv[1])
    run(output)
    if runtime() != manifest()["runtime"]:
        print(
            "C structural checks passed on a different stack. Inspect trace.json and "
            "training.npz numerically before accepting. Exact replay was not required."
        )
        sys.exit(0)
    with np.load(fixture("training.npz")) as expected, np.load(output / "training.npz") as actual:
        assert set(actual.files) == set(expected.files)
        for key in expected.files:
            np.testing.assert_array_equal(actual[key], expected[key], strict=True, err_msg=key)
    assert json.loads((output / "trace.json").read_text()) == manifest()["short_training"]
    print("C passed, including all transitions and policy parameters at 0, 1024 and 2048")
