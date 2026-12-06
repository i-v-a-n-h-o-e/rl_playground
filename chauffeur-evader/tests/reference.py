"""Read the frozen stage 1 evidence. No update mode."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests/fixtures"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_hash(values):
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def runtime():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        **{p: version(p) for p in ("numpy", "gymnasium", "stable-baselines3", "torch")},
    }


def manifest():
    path = FIXTURES / "manifest.json"
    if digest(path) != "1ef051bdc5e90493a0a086cee9aba1a0b39c434b64eb4b245accd1ec80c8d169":
        raise ValueError(f"Changed stage 1 manifest: {path}")
    return json.loads(path.read_text())


def fixture(name):
    path = FIXTURES / name
    if digest(path) != manifest()["fixtures_sha256"][name]:
        raise ValueError(f"Changed reference fixture: {path}")
    return path
