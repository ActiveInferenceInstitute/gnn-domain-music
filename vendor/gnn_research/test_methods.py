"""Reusable contract tests, run against every consumer, including the publisher."""

import unittest
import math
from .probability import posterior, normalize
from .simulation import quick
from .decisions import plan, epistemic_cost, information
from .inference import replay, gaussian_update
from .models import Kernel
from .evaluation import binary_loss, describe
from .runtime import rng, released, project_root


class SharedMethods(unittest.TestCase):
    def test_gaussian(self):
        self.assertEqual(gaussian_update(0, 2, 2, 2), (1.0, 1.0))
        with self.assertRaises(ValueError):
            gaussian_update(0, 2, 2, 0)

    def test_contradiction(self):
        for a, b in [([0, 1], [1, 0]), ([1], [1, 1]), ([-1, 2], [1, 1]), ([1], [math.nan])]:
            with self.assertRaises(ValueError):
                posterior(a, b)
        self.assertEqual(normalize([1e308, 1e308]), (0.5, 0.5))
        self.assertEqual(posterior([1e-300, 1], [1e-300, 0]), (1.0, 0.0))

    def test_information_and_cost(self):
        p = (0.5, 0.5)
        clear = ((1, 0), (0, 1))
        self.assertAlmostEqual(information(p, clear), math.log(2))
        self.assertEqual(information(p, ((1, 0), (1, 0))), 0.0)
        self.assertGreater(epistemic_cost(p, clear, 0.8), 0)
        self.assertEqual(plan(p, clear, {"observe": (0.5, clear)}, 2), (0.5, "stop"))
        self.assertEqual(plan(p, clear, {"observe": (0.25, clear)}, 2), (0.25, "observe"))

    def test_adaptive_choice(self):
        loss = ((0, 1, 1), (1, 0, 1), (1, 1, 0))
        menu = {"is_a": (0.1, ((1, 0), (0, 1), (0, 1))), "is_b": (0.1, ((0, 1), (1, 0), (0, 1)))}
        risk, arm = plan((0.5, 0.25, 0.25), loss, menu, 2)
        self.assertEqual(arm, "is_a")
        self.assertAlmostEqual(risk, 0.15)

    def test_delayed_emission(self):
        K = Kernel(((0.8, 0.2), (0.2, 0.8)), ((1, 0), (0, 1)))
        events = [dict(emitted_at=1, available_at=2, symbol=1)]
        self.assertEqual(replay((1, 1), [K, K], events, 1)[-1], (0.5, 0.5))
        self.assertEqual(replay((1, 1), [K, K], events, 2)[-1], (0.2, 0.8))
        with self.assertRaises(ValueError):
            replay((1, 1), [K], [dict(emitted_at=2, available_at=1, symbol=0)], 1)

    def test_impossible_log(self):
        self.assertEqual(binary_loss(0, 1), (math.inf, 1))
        self.assertIsNone(describe([2, 1], exhaustive=True)["se"])
        self.assertAlmostEqual(describe([1, 3])["se"], 1)

    def test_design_integrity(self):
        from scripts import generative

        quick(generative, project_root())

    def test_draw_identity(self):
        self.assertEqual(rng(15, "x").random(), rng(15, "x").random())
        self.assertNotEqual(rng(15, "x").random(), rng(15, "y").random())
        self.assertFalse(released([{"available_at": 2}], 1))
