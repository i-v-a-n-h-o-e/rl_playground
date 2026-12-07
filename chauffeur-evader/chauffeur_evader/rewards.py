"""Potential-based shaping for chauffeur PPO."""

from chauffeur_evader.protocol import MAIN


def potential(distance: float) -> float:
    return MAIN.reward.scale / (1 + (distance - MAIN.game.beta) / MAIN.reward.distance_scale)
