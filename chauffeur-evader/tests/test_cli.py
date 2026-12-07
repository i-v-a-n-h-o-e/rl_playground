"""CLI contracts, with no training or external weights in the A checks."""

import csv
import json
import os
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
from chauffeur_evader import checkpoints, cli
from chauffeur_evader.policy import Feedback
from chauffeur_evader.protocol import MAIN, ROOT


def invoke(cwd, *args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "chauffeur_evader", *map(str, args)],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("command", [(), ("train",), ("evaluate",), ("verify",)])
def test_help_from_subdirectory(tmp_path, command):
    result = invoke(tmp_path, *command, "--help")
    assert result.returncode == 0, result.stderr
    assert "usage:" in result.stdout


@pytest.mark.parametrize("command", ["train", "evaluate"])
def test_existing_output_is_untouched(tmp_path, command):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "settings.json"
    sentinel.write_bytes(b"existing run")
    result = invoke(tmp_path, command, "--output", output)
    assert result.returncode != 0
    assert "Output already exists" in result.stderr
    assert sentinel.read_bytes() == b"existing run"
    assert list(output.iterdir()) == [sentinel]


@pytest.mark.parametrize("with_manifest", [False, True])
def test_checkpoint_requires_compatible_manifest(tmp_path, with_manifest):
    checkpoint = tmp_path / "snapshot.zip"
    checkpoint.write_bytes(b"never deserialize weights with an unverified manifest")
    if with_manifest:
        (tmp_path / "manifest.json").write_text(json.dumps({
            "schema_version": 1,
            "training_protocol": {**asdict(MAIN.identity), "reward_version": "incompatible"},
            "checkpoints": [{
                "path": checkpoint.name,
                "sha256": sha256(checkpoint.read_bytes()).hexdigest(),
                "seed": 43,
                "decisions": 1024,
                "training_budget": 2048,
            }],
        }))
    output = tmp_path / "result"
    result = invoke(tmp_path, "evaluate", "--output", output, "--checkpoint", checkpoint)
    assert result.returncode != 0
    assert (
        "Incompatible checkpoint training_protocol reward_version" if with_manifest
        else "Missing checkpoint manifest"
    ) in result.stderr
    assert not output.exists()


def test_invalid_training_budget_does_not_create_run(tmp_path):
    output = tmp_path / "result"
    result = invoke(tmp_path, "train", "--output", output, "--steps", 1025)
    assert result.returncode != 0 and "multiples of n_steps" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("explicit", [False, True])
def test_unsupported_is_saved_as_unknown_before_command_fails(tmp_path, monkeypatch, explicit):
    output = tmp_path / "result"
    checkpoint = tmp_path / "copy.zip" if explicit else None
    calls = []

    def load(path, *, manifest_path):
        calls.append((path, manifest_path))
        return SimpleNamespace(predict=lambda *a, **k: (np.array([0.0]), None)), {}

    monkeypatch.setattr(checkpoints, "load_main_checkpoint", load)
    monkeypatch.setattr(Feedback, "response", lambda self, phi: None)
    args = ["evaluate", "--output", str(output), "--dataset", "benchmarks"]
    if explicit:
        args += ["--checkpoint", str(checkpoint)]
    assert cli.main(args) == 1
    assert calls == [(checkpoint, tmp_path / "manifest.json" if explicit else None)]
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "unsupported" and report["unsupported"] == 24
    for driver in ("classical", "heuristic", "ppo"):
        assert report["policies"][driver]["counts"] == {
            "capture": 0, "time_limit": 0, "unsupported": 8,
        }
        assert report["policies"][driver]["capture_rate_bounds"] == [0, 1]
    assert report["comparisons"]["ppo_vs_classical"]["both_resolved"] == 0
    with (output / "episodes.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 24 and all(
        row["outcome"] == "unsupported" and not row["capture_time"] for row in rows
    )
    failures = json.loads((output / "unsupported.json").read_text())
    assert len(failures) == 24 and all(
        row["completed_intervals"] == row["last_completed_point"]["time"] == 0
        for row in failures
    )
    assert sorted(p.name for p in (output / "figures").glob("*.png")) == [
        f"P{i}.png" for i in range(1, 9)
    ]
    assert (output / "benchmarks.csv").exists()


def test_verify_delegates_to_frozen_runner_from_checkout(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=7)

    monkeypatch.setattr(cli.subprocess, "run", run)
    assert cli.main(["verify"]) == 7
    (command, options), = calls
    assert command == [sys.executable, "-B", str(ROOT / "tests/verify.py")]
    assert options["cwd"] == ROOT
    assert options["env"]["PYTHONPATH"].split(os.pathsep)[0] == str(ROOT)
