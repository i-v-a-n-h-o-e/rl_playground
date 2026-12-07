from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from chauffeur_evader.chauffeur_evaluation import (
    EpisodeResult,
    compare,
    evaluate_ppo,
    evaluate_pursuer,
    final_grid,
    heuristic_pursuer,
    tuning_starts,
)
from chauffeur_evader.homicidal_chauffeur import GameConfig
from chauffeur_evader.protocol import MAIN


class ChauffeurEvaluationTests(unittest.TestCase):
    def test_heuristic_turns_toward_the_bearing_with_saturation(self) -> None:
        config = GameConfig(dt=0.05)
        for state, expected in (
            ((0, 2), 0),
            ((2, 1), 1),
            ((-2, 1), -1),
            ((-0.0, -1), 1),
            ((0.01, 1), 0.1999933337333),
        ):
            with self.subTest(state=state):
                self.assertAlmostEqual(heuristic_pursuer(state, config), expected)

    def test_fixed_disjoint_start_sets(self) -> None:
        grid = final_grid()
        tuning = tuning_starts()
        self.assertEqual(len(set(grid)), 6532)
        self.assertEqual(len(set(tuning)), 512)
        self.assertEqual(tuning, tuning_starts())
        self.assertTrue(set(grid).isdisjoint(tuning))
        self.assertIn((4.0, -4.0), grid)
        self.assertNotIn((0.0, 0.3), grid)

    def test_tuning_rejects_modified_csv(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / MAIN.tuning.path
            path.parent.mkdir(parents=True)
            path.write_text("x,y\n0,1\n", encoding="utf-8")
            with (
                patch("chauffeur_evader.chauffeur_evaluation.ROOT", root),
                self.assertRaisesRegex(ValueError, "Tuning starts SHA-256 mismatch"),
            ):
                tuning_starts()

    def test_same_driver_classifies_capture_timeout_and_unsupported(self) -> None:
        starts = [(0.0, 0.4), (0.0, 2.3), (2.0, -2.0)]
        config = GameConfig(horizon=0.4)

        def steering(state, config):
            return None if state == starts[2] else heuristic_pursuer(state, config)

        candidate = evaluate_ppo(lambda state, config, _: steering(state, config), starts, config)
        reference = evaluate_pursuer(steering, starts, config)
        self.assertEqual(candidate, reference)
        self.assertEqual([result.start for result in candidate], starts)
        self.assertEqual(
            [result.outcome for result in candidate],
            ["capture", "time_limit", "unsupported"],
        )
        self.assertAlmostEqual(candidate[0].capture_time, 0.2)
        self.assertIsNone(candidate[1].capture_time)
        self.assertIsNone(candidate[2].capture_time)

    def test_evaluation_uses_protected_pedestrian(self) -> None:
        start = (0.45, 1.0)
        (protected,) = evaluate_pursuer(heuristic_pursuer, [start])
        self.assertEqual(protected.outcome, "time_limit")
        self.assertEqual(
            evaluate_ppo(lambda z, c, _: heuristic_pursuer(z, c), [start]), [protected]
        )

    def test_heuristic_nearly_zero_steering_during_capture(self) -> None:
        # The event must remain well conditioned as the steering approaches zero.
        (result,) = evaluate_pursuer(heuristic_pursuer, [(0.1, 2.3)])
        self.assertEqual(result.outcome, "capture")
        self.assertAlmostEqual(result.capture_time, 4.00438, places=5)

    def test_rollout_preserves_start_and_capture_time(self) -> None:
        starts = [(2.0, -2.0), (0.0, 0.4)]
        config = GameConfig(horizon=0.4)

        def steering(state, settings):
            self.assertIs(settings, config)
            return heuristic_pursuer(state, settings)

        timeout, capture = evaluate_pursuer(steering, iter(starts), config)
        self.assertEqual(timeout, EpisodeResult(starts[0], "time_limit", None))
        self.assertEqual((capture.start, capture.outcome), (starts[1], "capture"))
        self.assertAlmostEqual(capture.capture_time, 0.2)

    def test_paired_metrics_distinguish_unknown_results_and_use_common_captures(
        self,
    ) -> None:
        candidate = [
            EpisodeResult((0, 1), "capture", 1.0),
            EpisodeResult((0, 2), "capture", 9.0),
            EpisodeResult((0, 3), "unsupported", None),
            EpisodeResult((0, 4), "time_limit", None),
        ]
        reference = [
            EpisodeResult((0, 1), "capture", 3.0),
            EpisodeResult((0, 2), "time_limit", None),
            EpisodeResult((0, 3), "capture", 4.0),
            EpisodeResult((0, 4), "time_limit", None),
        ]
        summary = compare(candidate, reference)
        self.assertEqual(summary["both_resolved"], 3)
        self.assertEqual(summary["outcome_disagreement_rate"], 1 / 3)
        self.assertEqual(summary["map_status_disagreement_rate"], 0.5)
        self.assertEqual(summary["capture_rate_delta_bounds"], [0.0, 0.25])
        self.assertEqual(summary["candidate"]["capture_rate_on_both_resolved"], 2 / 3)
        self.assertEqual(summary["reference"]["capture_rate_on_both_resolved"], 1 / 3)
        self.assertEqual(summary["both_captured"], 1)
        self.assertEqual(summary["mean_capture_time_delta"], -2.0)
        self.assertIsNone(compare(candidate[2:3], reference[2:3])["mean_capture_time_delta"])
        self.assertIsNone(compare(candidate[2:3], reference[2:3])["outcome_disagreement_rate"])
        with self.assertRaisesRegex(ValueError, "same nonempty ordered starts"):
            compare(candidate, reference[::-1])
