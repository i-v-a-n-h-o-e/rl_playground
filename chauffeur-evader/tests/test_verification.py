"""Exercise failures without depending on either local checkpoint."""

import json
from dataclasses import asdict
from shutil import copyfile

import pytest
from reference import digest, manifest
from stable_baselines3 import PPO
from verify import check_protocol, compare_driver

from chauffeur_evader import checkpoints
from chauffeur_evader.chauffeur_evaluation import EpisodeResult
from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv
from chauffeur_evader.protocol import MAIN, MAIN_PATH, load_protocol, read_json


def test_model_preflight(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "ROOT", tmp_path)
    spec = manifest()
    path = tmp_path / MAIN.reference_model.path
    with pytest.raises(FileNotFoundError, match="Missing external PPO checkpoint weights"):
        check_protocol(spec)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        check_protocol(spec)
    spec["settings"]["clearance"] = 0
    with pytest.raises(ValueError, match="protocol"):
        check_protocol(spec)


@pytest.mark.parametrize("field", ["environment_version", "observation_version", "reward_version"])
def test_main_manifest_rejects_unsupported_versions(tmp_path, field):
    data = read_json(MAIN_PATH)
    data[field] = "unknown"
    path = tmp_path / "main.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=field):
        load_protocol(path)


def test_run_checkpoint_compatibility_and_identity(tmp_path):
    path = tmp_path / "checkpoint.zip"
    settings = asdict(MAIN.ppo)
    policy, net_arch = settings.pop("policy"), settings.pop("net_arch")
    with ChauffeurPPOEnv() as env:
        model = PPO(policy, env, seed=43, policy_kwargs={"net_arch": net_arch}, **settings)
        model.num_timesteps = model._total_timesteps = MAIN.ppo.n_steps
        model._n_updates = MAIN.ppo.n_epochs
        model.save(path)

    sidecar = tmp_path / "manifest.json"
    with pytest.raises(FileNotFoundError, match="Missing checkpoint manifest"):
        checkpoints.load_main_checkpoint(path)
    protocol = asdict(MAIN.identity)
    checkpoint = {
        "path": path.name,
        "sha256": digest(path),
        "seed": 43,
        "decisions": MAIN.ppo.n_steps,
        "training_budget": MAIN.ppo.n_steps,
    }

    def write(*, identity=protocol, entry=checkpoint):
        sidecar.write_text(
            json.dumps({"schema_version": 1, "training_protocol": identity, "checkpoints": [entry]})
        )

    for field in (
        "environment_version",
        "observation_version",
        "reward_version",
        "configuration_sha256",
    ):
        write(identity={**protocol, field: "wrong"})
        with pytest.raises(ValueError, match=field):
            checkpoints.load_main_checkpoint(path)
    write(entry={**checkpoint, "sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        checkpoints.load_main_checkpoint(path)
    write(entry={**checkpoint, "seed": 44})
    with pytest.raises(ValueError, match="PPO metadata seed"):
        checkpoints.load_main_checkpoint(path)
    write()
    _, identity = checkpoints.load_main_checkpoint(path)
    assert identity["training_protocol"] == protocol
    assert identity["sha256"] == checkpoint["sha256"]
    renamed = path.rename(tmp_path / "renamed.zip")
    _, same_run = checkpoints.load_main_checkpoint(renamed)
    assert same_run == {**identity, "loaded_path": str(renamed.resolve())}

    moved = tmp_path / "elsewhere" / "copied.zip"
    moved.parent.mkdir()
    copyfile(renamed, moved)
    _, relocated = checkpoints.load_main_checkpoint(moved, manifest_path=sidecar)
    assert relocated == {**identity, "loaded_path": str(moved.resolve())}


def test_grid_requires_each_ordered_pair_and_time(capsys):
    a, b = (1.0, 1.0), (2.0, 2.0)
    hit = EpisodeResult(a, "capture", 1.0)
    limit = EpisodeResult(b, "time_limit", None)
    expected = [hit, limit]
    tol = manifest()["absolute_tolerance"]["capture_time"]
    for bad in ([hit], [hit, hit], [limit, hit], [hit, limit, limit]):
        with pytest.raises(ValueError):
            compare_driver("ppo", expected, bad, tol)
    near = EpisodeResult(a, "capture", 1 + tol / 2)
    assert compare_driver("ppo", expected, [near, limit], tol) == 0
    capsys.readouterr()
    late = EpisodeResult(a, "capture", 1.25)
    unknown = EpisodeResult(b, "unsupported", None)
    assert compare_driver("ppo", expected, [late, unknown], tol) == 2
    log = capsys.readouterr().out
    assert "unsupported=1" in log and "max |Δt|=0.25" in log and str(hit) in log
