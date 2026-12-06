"""Typed configuration and checkpoint identities for the supported training protocol."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path

from chauffeur_evader.chauffeur_theory import BETA, GAMMA
from chauffeur_evader.homicidal_chauffeur import GameConfig

ROOT = Path(__file__).resolve().parents[1]
MAIN_PATH = ROOT / "protocols/main.json"


def _number(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _positive_int(value: object) -> bool:
    return type(value) is int and value > 0


def _seed(value: object) -> bool:
    return type(value) is int and 0 <= value < 2**32


def _digest(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _relative_path(value: str) -> Path:
    path = Path(value)
    if path == Path(".") or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a relative file path, got {value!r}")
    return path


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError(f"Expected a JSON object in {path}")
    return data


@dataclass(frozen=True)
class ProtocolIdentity:
    id: str
    environment_version: str
    observation_version: str
    reward_version: str
    configuration_sha256: str

    def check(self, recorded: dict) -> None:
        expected = asdict(self)
        if not isinstance(recorded, dict) or set(recorded) != set(expected):
            raise ValueError("Invalid checkpoint training_protocol metadata")
        for field, value in expected.items():
            if recorded[field] != value:
                raise ValueError(
                    f"Incompatible checkpoint training_protocol {field}: "
                    f"expected {value!r}, got {recorded[field]!r}"
                )


@dataclass(frozen=True)
class ObservationSpec:
    dtype: str
    features: tuple[str, ...]
    distance_transform: str
    distance_scale: float


@dataclass(frozen=True)
class RewardSpec:
    base: str
    shaping: str
    potential: str
    scale: float
    distance_scale: float
    terminal_potential: float
    discount_unit: str


@dataclass(frozen=True)
class PPOSettings:
    policy: str
    net_arch: dict[str, list[int]]
    device: str
    n_steps: int
    gamma: float
    batch_size: int
    n_epochs: int
    learning_rate: float
    gae_lambda: float
    ent_coef: float

    def __post_init__(self) -> None:
        if (self.policy, self.device) != ("MlpPolicy", "cpu"):
            raise ValueError("The main protocol requires MlpPolicy on CPU")
        if (
            not isinstance(self.net_arch, dict)
            or set(self.net_arch) != {"pi", "vf"}
            or any(
                not isinstance(layers, list) or not layers or not all(map(_positive_int, layers))
                for layers in self.net_arch.values()
            )
        ):
            raise ValueError("Invalid PPO actor/critic net_arch")
        if (
            not all(map(_positive_int, (self.n_steps, self.batch_size, self.n_epochs)))
            or self.batch_size < 2
            or self.n_steps % self.batch_size
        ):
            raise ValueError("Invalid PPO rollout length, batch size or epoch count")
        if (
            not all(map(_number, (self.gamma, self.gae_lambda, self.learning_rate, self.ent_coef)))
            or not 0 < self.gamma <= 1
            or not 0 <= self.gae_lambda <= 1
            or self.learning_rate <= 0
            or self.ent_coef < 0
        ):
            raise ValueError("Invalid PPO discount, GAE, learning rate or entropy coefficient")


@dataclass(frozen=True)
class TrainingSpec:
    architecture: str
    seeds: tuple[int, ...]
    budgets: tuple[int, ...]
    torch_threads: int


def check_budgets(budgets: tuple[int, ...], n_steps: int) -> None:
    if (
        not budgets
        or any(not _positive_int(steps) or steps % n_steps for steps in budgets)
        or budgets != tuple(sorted(set(budgets)))
    ):
        raise ValueError("Checkpoint budgets must be increasing positive multiples of n_steps")


@dataclass(frozen=True)
class GridSpec:
    scale: int
    count: int
    ordered_sha256: str


@dataclass(frozen=True)
class TuningSpec:
    seed: int
    count: int
    path: str
    sha256: str


@dataclass(frozen=True)
class Checkpoint:
    path: str
    sha256: str
    seed: int
    decisions: int
    training_budget: int

    def __post_init__(self) -> None:
        if _relative_path(self.path).suffix != ".zip" or not _digest(self.sha256):
            raise ValueError("Invalid checkpoint ZIP path or SHA-256")
        if (
            not _seed(self.seed)
            or not _positive_int(self.decisions)
            or not _positive_int(self.training_budget)
            or self.decisions > self.training_budget
        ):
            raise ValueError("Invalid checkpoint seed, decisions or training_budget metadata")


@dataclass(frozen=True)
class ReferenceProvenance:
    original_path: str
    settings_path: str
    settings_sha256: str
    source_fingerprint_path: str
    source_fingerprint_sha256: str


@dataclass(frozen=True)
class Protocol:
    identity: ProtocolIdentity
    game: GameConfig
    clearance: float
    observation: ObservationSpec
    reward: RewardSpec
    ppo: PPOSettings
    training: TrainingSpec
    grid: GridSpec
    tuning: TuningSpec
    benchmarks: tuple[tuple[str, tuple[float, float]], ...]
    reference_model: Checkpoint
    reference_provenance: ReferenceProvenance


def load_protocol(path: Path = MAIN_PATH) -> Protocol:
    try:
        data = read_json(path)
        versions = {
            key: data.pop(key)
            for key in ("id", "environment_version", "observation_version", "reward_version")
        }
        supported = (
            "chauffeur-main-v1",
            "classical-first-contact-v1",
            "scaled-state-6-v1",
            "capture-time-potential-v1",
        )
        for (field, actual), expected in zip(versions.items(), supported, strict=True):
            if actual != expected:
                raise ValueError(f"Unsupported {field}: {actual!r}")
        configuration = {
            key: data.pop(key)
            for key in ("environment", "clearance", "observation", "reward", "ppo")
        }
        encoded = json.dumps(configuration, sort_keys=True, separators=(",", ":")).encode()
        identity = ProtocolIdentity(**versions, configuration_sha256=sha256(encoded).hexdigest())
        game, clearance, observation, reward, ppo = _configuration(**configuration)
        training = data.pop("training")
        training = TrainingSpec(
            **(
                training
                | {"seeds": tuple(training["seeds"]), "budgets": tuple(training["budgets"])}
            )
        )
        if (
            training.architecture != "wide"
            or not _positive_int(training.torch_threads)
            or not training.seeds
            or not all(map(_seed, training.seeds))
            or len(set(training.seeds)) != len(training.seeds)
        ):
            raise ValueError("Invalid main training settings")
        check_budgets(training.budgets, ppo.n_steps)
        grid, tuning, benchmarks = _starts(**data.pop("starts"))
        reference = data.pop("reference_model")
        identity.check(reference.pop("training_protocol"))
        provenance = ReferenceProvenance(**reference.pop("provenance"))
        for original in (
            provenance.original_path,
            provenance.settings_path,
            provenance.source_fingerprint_path,
        ):
            _relative_path(original)
        if not all(
            map(_digest, (provenance.settings_sha256, provenance.source_fingerprint_sha256))
        ):
            raise ValueError("Invalid reference model provenance SHA-256")
        checkpoint = Checkpoint(**reference)
        if (
            checkpoint.path != f"data/models/{checkpoint.sha256}.zip"
            or checkpoint.seed not in training.seeds
            or checkpoint.decisions not in training.budgets
            or checkpoint.training_budget != training.budgets[-1]
        ):
            raise ValueError("Reference model path, seed or budget disagree with the protocol")
        if data:
            raise ValueError(f"Unknown fields: {', '.join(data)}")
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid main protocol {path}: {exc}") from exc
    return Protocol(
        identity,
        game,
        clearance,
        observation,
        reward,
        ppo,
        training,
        grid,
        tuning,
        benchmarks,
        checkpoint,
        provenance,
    )


def _configuration(
    environment: dict, clearance: float, observation: dict, reward: dict, ppo: dict
) -> tuple[GameConfig, float, ObservationSpec, RewardSpec, PPOSettings]:
    if set(environment) != set(GameConfig.__dataclass_fields__) or not all(
        map(_number, environment.values())
    ):
        raise ValueError("Invalid environment settings")
    game = GameConfig(**environment)
    if (game.gamma, game.beta) != (GAMMA, BETA) or not _number(clearance) or clearance <= 0:
        raise ValueError(
            "The main environment requires the fixed classical evader and positive clearance"
        )
    observation = ObservationSpec(**(observation | {"features": tuple(observation["features"])}))
    features = (
        "scaled_x",
        "scaled_y",
        "scaled_radius",
        "x_over_radius",
        "y_over_radius",
        "time_left_fraction",
    )
    if (observation.dtype, observation.distance_transform, observation.features) != (
        "float32",
        "two_over_pi_atan2",
        features,
    ) or observation.distance_scale != max(
        abs(game.initial_low), abs(game.initial_high), game.beta
    ):
        raise ValueError("Unsupported observation settings")
    reward = RewardSpec(**reward)
    if (
        reward.base != "capture_minus_actual_dt_over_horizon"
        or reward.shaping != "potential"
        or reward.potential != "inverse_normalized_clearance"
        or reward.discount_unit != "decision"
        or reward.terminal_potential != 0
        or not all(map(_number, (reward.scale, reward.distance_scale)))
        or min(reward.scale, reward.distance_scale) <= 0
    ):
        raise ValueError("Unsupported reward settings")
    return game, clearance, observation, reward, PPOSettings(**ppo)


def _starts(
    grid: dict, tuning: dict, benchmarks: dict[str, list[float]]
) -> tuple[GridSpec, TuningSpec, tuple[tuple[str, tuple[float, float]], ...]]:
    grid, tuning = GridSpec(**grid), TuningSpec(**tuning)
    _relative_path(tuning.path)
    if (
        not all(map(_positive_int, (grid.scale, grid.count, tuning.count)))
        or not _seed(tuning.seed)
        or not all(map(_digest, (grid.ordered_sha256, tuning.sha256)))
    ):
        raise ValueError("Invalid grid or tuning dataset")
    if list(benchmarks) != [f"P{i}" for i in range(1, 9)] or any(
        len(start) != 2 or not all(map(_number, start)) for start in benchmarks.values()
    ):
        raise ValueError("Invalid ordered P1–P8 benchmark starts")
    return grid, tuning, tuple((name, (x, y)) for name, (x, y) in benchmarks.items())


MAIN = load_protocol()
