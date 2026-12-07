"""Write run manifests and load PPO ZIPs against verified identities."""

import json
import platform
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from pathlib import Path

from stable_baselines3 import PPO

from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv
from chauffeur_evader.protocol import MAIN, ROOT, Checkpoint, check_budgets, read_json


def write_main_manifest(
    output: Path,
    seed: int,
    budgets: tuple[int, ...],
    source_sha256: dict[str, str],
) -> None:
    checkpoints = []
    for steps in budgets:
        path = output / f"ppo-{steps}.zip"
        checkpoints.append(
            asdict(
                Checkpoint(
                    path.name, sha256(path.read_bytes()).hexdigest(), seed, steps, budgets[-1]
                )
            )
        )
    record = {
        "schema_version": 1,
        "training_protocol": asdict(MAIN.identity),
        "settings_sha256": sha256((output / "settings.json").read_bytes()).hexdigest(),
        "source_sha256": source_sha256,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{name: version(name) for name in ("numpy", "gymnasium", "stable-baselines3", "torch")},
        },
        "checkpoints": checkpoints,
    }
    temporary = output / "manifest.json.tmp"
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.rename(output / "manifest.json")


def _read_weights(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing external PPO checkpoint weights: {path}") from exc


def _manifest_checkpoint(manifest_path: Path, digest: str) -> Checkpoint:
    try:
        manifest = read_json(manifest_path)
        if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
            raise ValueError("Unsupported training manifest schema_version")
        MAIN.identity.check(manifest["training_protocol"])
        entries = [Checkpoint(**entry) for entry in manifest["checkpoints"]]
        matches = [entry for entry in entries if entry.sha256 == digest]
        if not matches:
            raise ValueError(f"SHA-256 mismatch: no checkpoint entry for {digest}")
        if len(matches) != 1:
            raise ValueError(f"Expected one checkpoint entry for SHA-256 {digest}")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Missing checkpoint manifest: {manifest_path}") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid checkpoint manifest {manifest_path}: {exc}") from exc
    return matches[0]


def load_main_checkpoint(
    path: Path | None = None,
    *,
    manifest_path: Path | None = None,
) -> tuple[PPO, dict]:
    """Load the reference by default, or match a ZIP to its reference or run digest."""
    reference = MAIN.reference_model
    source = (ROOT / reference.path if path is None else path).absolute()
    payload = _read_weights(source)
    digest = sha256(payload).hexdigest()
    if manifest_path is None and (path is None or digest == reference.sha256):
        spec = reference
    else:
        spec = _manifest_checkpoint(manifest_path or source.with_name("manifest.json"), digest)
    check_budgets(tuple(sorted({spec.decisions, spec.training_budget})), MAIN.ppo.n_steps)
    model, identity = _load_verified(source.resolve(), payload, digest, spec)
    with ChauffeurPPOEnv() as env:
        if (model.observation_space, model.action_space) != (
            env.observation_space,
            env.action_space,
        ):
            raise ValueError(f"Loaded PPO observation or action space does not match: {source}")
    return model, {**identity, "training_protocol": asdict(MAIN.identity)}


def _load_recorded_checkpoint(path: Path, spec: Checkpoint, recorded_ppo: dict) -> tuple[PPO, dict]:
    """Check historical report metadata against the one supported PPO configuration."""
    if recorded_ppo != asdict(MAIN.ppo):
        raise ValueError(f"Incompatible recorded PPO settings: {path}")
    path = path.resolve()
    payload = _read_weights(path)
    return _load_verified(path, payload, sha256(payload).hexdigest(), spec)


def _load_verified(
    path: Path,
    payload: bytes,
    digest: str,
    spec: Checkpoint,
) -> tuple[PPO, dict]:
    if digest != spec.sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {spec.sha256}, got {digest}")
    ppo = asdict(MAIN.ppo)
    model = PPO.load(BytesIO(payload), device=ppo["device"])
    expected = {
        **{key: value for key, value in ppo.items() if key not in ("policy", "net_arch")},
        "seed": spec.seed,
        "num_timesteps": spec.decisions,
        "_total_timesteps": spec.training_budget,
        "_n_updates": spec.decisions // ppo["n_steps"] * ppo["n_epochs"],
        "n_envs": 1,
        "policy_class": PPO.policy_aliases[ppo["policy"]],
    }
    for key, value in expected.items():
        actual = str(model.device) if key == "device" else getattr(model, key, None)
        if actual != value:
            raise ValueError(
                f"Loaded PPO metadata {key} mismatch in {path}: {actual!r} != {value!r}"
            )
    if model.policy_kwargs.get("net_arch") != ppo["net_arch"]:
        raise ValueError(f"Loaded PPO metadata net_arch mismatch in {path}")
    return model, {
        "loaded_path": str(path),
        "sha256": digest,
        "seed": model.seed,
        "decisions": model.num_timesteps,
        "training_budget": model._total_timesteps,
        "optimizer_epochs": model._n_updates,
    }
