"""Unit tests for multi-condition robust MOBO, Pareto diversity, and Sim-to-Real calibration."""

from __future__ import annotations

import os
import sys
import unittest

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BACKEND_DIR = os.path.join(_REPO_ROOT, "Backend")
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from bo_client import ObjectiveSpec, ParameterSpec, StudyResult, TrialRecord  # noqa: E402
from sim_study import (  # noqa: E402
    EvaluationCondition,
    MultiConditionEvaluator,
    SimToRealCalibrator,
    aggregate_condition_values,
    select_diverse_pareto_designs,
    summarize_parameter_tradeoffs,
)


class SimStudyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.params = (
            ParameterSpec("distance", 0.30, 0.80),
            ParameterSpec("target_scale", 0.50, 2.00),
        )
        self.objs = (
            ObjectiveSpec("throughput", 0.0, 12.0, minimize=False),
            ObjectiveSpec("strain", 0.0, 1.0, minimize=True),
        )

    def test_multi_condition_aggregations_respect_objective_sense(self) -> None:
        vals = [1.0, 2.0, 6.0]
        weights = [1.0, 1.0, 1.0]
        # Minimizing: worst_case = 6.0, cvar_0.5 > mean
        mean_min = aggregate_condition_values(vals, weights, minimize=True, mode="mean")
        worst_min = aggregate_condition_values(vals, weights, minimize=True, mode="worst_case")
        cvar_min = aggregate_condition_values(
            vals, weights, minimize=True, mode="cvar", cvar_alpha=0.5
        )
        self.assertAlmostEqual(mean_min, 3.0)
        self.assertAlmostEqual(worst_min, 6.0)
        self.assertGreater(cvar_min, mean_min)

        # Maximizing: worst_case = 1.0, cvar_0.5 < mean
        worst_max = aggregate_condition_values(vals, weights, minimize=False, mode="worst_case")
        cvar_max = aggregate_condition_values(
            vals, weights, minimize=False, mode="cvar", cvar_alpha=0.5
        )
        self.assertAlmostEqual(worst_max, 1.0)
        self.assertLess(cvar_max, 3.0)

        conditions = (
            EvaluationCondition("static", weight=1.0),
            EvaluationCondition("perturbed", weight=1.0),
        )

        def _sim_cb(p: dict[str, float], cond: EvaluationCondition) -> dict[str, float]:
            penalty = 2.0 if cond.condition_id == "perturbed" else 0.0
            tp = 6.0 * p["target_scale"] - 3.0 * p["distance"] - penalty
            strain = 0.8 * p["distance"] + (0.15 if cond.condition_id == "perturbed" else 0.0)
            return {"throughput": tp, "strain": strain}

        robust = MultiConditionEvaluator(
            _sim_cb,
            conditions,
            self.objs,
            aggregation="mean_std",
            risk_beta=0.5,
        )
        out = robust({"distance": 0.5, "target_scale": 1.2})
        self.assertIn("throughput", out)
        self.assertIn("strain", out)
        self.assertEqual(len(robust.history), 1)
        self.assertEqual(set(robust.history[0]["per_condition"]), {"static", "perturbed"})

    def test_diverse_pareto_selection_and_tradeoff_summary(self) -> None:
        trials = tuple(
            TrialRecord(
                iteration=i,
                parameters={"distance": 0.30 + 0.08 * i, "target_scale": 0.6 + 0.2 * i},
                objectives={
                    "throughput": 3.0 + 1.4 * i,
                    "strain": 0.15 + 0.12 * i,
                },
            )
            for i in range(6)
        )
        res = StudyResult(trials=trials, coverages=(), finished=True, stopped_early=False)
        selected = select_diverse_pareto_designs(res, self.objs, k=3)
        self.assertEqual(len(selected), 3)
        iters = {t.iteration for t in selected}
        # Extreme endpoints (0 and 5) plus interior midpoint must be chosen
        self.assertIn(0, iters)
        self.assertIn(5, iters)

        tradeoffs = summarize_parameter_tradeoffs(res, self.params, self.objs)
        self.assertGreater(tradeoffs["target_scale"]["throughput"]["spearman_r"], 0.99)
        self.assertGreater(tradeoffs["distance"]["strain"]["normalized_slope"], 0.5)

    def test_sim_to_real_gap_detection_and_recalibration(self) -> None:
        # True physical surface has systematic bias + scale + distance-dependent discrepancy
        def _sim_eval(p: dict[str, float]) -> dict[str, float]:
            return {
                "throughput": 4.0 + 3.0 * p["target_scale"] - 2.0 * p["distance"],
                "strain": 0.2 + 0.5 * p["distance"],
            }

        def _real_eval(p: dict[str, float]) -> dict[str, float]:
            s = _sim_eval(p)
            return {
                "throughput": 0.85 * s["throughput"] - 1.4,
                "strain": min(1.0, s["strain"] + 0.22 + 0.15 * p["distance"]),
            }

        grid = [
            {"distance": 0.35, "target_scale": 0.7},
            {"distance": 0.45, "target_scale": 1.1},
            {"distance": 0.60, "target_scale": 1.5},
            {"distance": 0.75, "target_scale": 1.9},
        ]
        paired = [(p, _sim_eval(p), _real_eval(p)) for p in grid]

        calibrator = SimToRealCalibrator(self.params, self.objs, ridge_lambda=1e-3)
        before = calibrator.evaluate_gap(paired, max_normalized_mae=0.10)
        self.assertTrue(before.needs_recalibration)

        calibrator.fit(paired)
        recal_fn = calibrator.wrap_evaluator(_sim_eval)

        held_out = {"distance": 0.52, "target_scale": 1.3}
        pred = recal_fn(held_out)
        truth = _real_eval(held_out)
        self.assertAlmostEqual(pred["throughput"], truth["throughput"], delta=0.08)
        self.assertAlmostEqual(pred["strain"], truth["strain"], delta=0.03)


if __name__ == "__main__":
    unittest.main()
