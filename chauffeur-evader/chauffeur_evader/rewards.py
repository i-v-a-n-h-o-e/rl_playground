"""Potential-based shaping for chauffeur PPO."""

from math import hypot

from chauffeur_evader.chauffeur_ppo import ChauffeurPPOEnv
from chauffeur_evader.homicidal_chauffeur import GameConfig, Observation, Transition
from chauffeur_evader.protocol import MAIN


class PotentialRewardEnv(ChauffeurPPOEnv):
    def __init__(
        self,
        config: GameConfig = MAIN.game,
        *,
        clearance: float = MAIN.clearance,
        scale: float = MAIN.reward.scale,
        distance_scale: float = MAIN.reward.distance_scale,
        discount: float = MAIN.ppo.gamma,
    ) -> None:
        super().__init__(config, clearance=clearance)
        self._potential_scale = scale
        self._potential_distance_scale = distance_scale
        self._discount = discount

    def _potential(self, distance: float) -> float:
        return self._potential_scale / (
            1 + (distance - self.config.beta) / self._potential_distance_scale
        )

    def step(self, action: Observation) -> Transition:
        before = self._potential(hypot(*self.state))
        observation, reward, terminated, truncated, info = super().step(action)
        after = (
            MAIN.reward.terminal_potential
            if terminated or truncated
            else self._potential(info["distance"])
        )
        return observation, reward + (self._discount * after - before), terminated, truncated, info


def main_training_env() -> PotentialRewardEnv:
    return PotentialRewardEnv()
