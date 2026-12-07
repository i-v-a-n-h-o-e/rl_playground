"""Train chauffeur PPO and save snapshots at rollout boundaries."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from chauffeur_evader.callbacks import TrainingSnapshots
from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv
from chauffeur_evader.checkpoints import write_main_manifest
from chauffeur_evader.protocol import MAIN, ROOT, check_budgets


def train_main(output: Path, seed: int, budgets: tuple[int, ...] | None = None) -> None:
    budgets = MAIN.training.budgets if budgets is None else budgets
    check_budgets(budgets, MAIN.ppo.n_steps)
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Training seed must be an unsigned 32-bit integer")
    threads = MAIN.training.torch_threads
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != threads:
        torch.set_num_interop_threads(threads)
    source_sha256 = {
        path.relative_to(ROOT).as_posix(): sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "chauffeur_evader").rglob("*.py"))
    }
    env = ChauffeurPPOEnv()
    ppo = asdict(MAIN.ppo)
    output.mkdir(parents=True)
    settings = {
        "seed": seed,
        "budgets": budgets,
        "architecture": MAIN.training.architecture,
        "reward": MAIN.reward.shaping,
        "ppo": ppo,
        "environment": asdict(env.config),
        "clearance": MAIN.clearance,
        "stable_baselines3": stable_baselines3.__version__,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "tuning_seed": MAIN.tuning.seed,
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    diagnostics = TrainingSnapshots(
        {steps: output / f"ppo-{steps}.zip" for steps in budgets[:-1]},
        stop_on_unsupported=True,
    )
    options = dict(ppo)
    policy, net_arch = options.pop("policy"), options.pop("net_arch")
    with Monitor(env, filename=str(output / "training")) as monitored:
        model = PPO(policy, monitored, seed=seed, policy_kwargs={"net_arch": net_arch}, **options)
        model.set_logger(configure(str(output), ["csv"]))
        started = perf_counter()
        model.learn(total_timesteps=budgets[-1], callback=diagnostics)
        failure = diagnostics.first_unsupported
        if failure is None:
            model.save(output / f"ppo-{budgets[-1]}.zip")
    report_path = output / "training.json"
    record = diagnostics.record(perf_counter() - started)
    report_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    if failure is not None:
        raise RuntimeError(
            f"PPO training stopped at decision {failure['decision']}: unsupported evader response. "
            f"See {report_path}"
        )
    write_main_manifest(output, seed, budgets, source_sha256)
