"""Multi-condition robust simulation evaluators, Pareto selection, and Sim-to-Real calibration."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import math
import os
import sys
from typing import Any

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from bo_client import (  # noqa: E402
    EvaluatorFn,
    ObjectiveSpec,
    ParameterSpec,
    StudyResult,
    TrialRecord,
    _finite_number,
)

AggregationKind = str
_VALID_AGGREGATIONS = frozenset({"mean", "worst_case", "mean_std", "cvar"})


@dataclass(frozen=True)
class EvaluationCondition:
    """One operating regime, disturbance profile, or participant configuration."""

    condition_id: str
    weight: float = 1.0
    seed: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.condition_id, str) or not self.condition_id.strip():
            raise ValueError("EvaluationCondition.condition_id must be non-empty")
        w = _finite_number(self.weight, f"condition '{self.condition_id}' weight")
        if w <= 0.0:
            raise ValueError("EvaluationCondition.weight must be positive")
        object.__setattr__(self, "weight", w)


ConditionEvaluatorFn = Callable[
    [dict[str, float], EvaluationCondition], Mapping[str, float]
]


def _weighted_cvar_upper(
    values: np.ndarray,
    weights: np.ndarray,
    alpha: float,
) -> float:
    """Weighted CVaR of the upper ``(1 - alpha)`` tail (worst tail when minimizing)."""
    tail_mass = 1.0 - alpha
    if tail_mass <= 1e-12:
        return float(np.max(values))
    order = np.argsort(values)[::-1]
    v_sorted = values[order]
    w_sorted = weights[order]
    remaining = tail_mass
    accum = 0.0
    for val, w in zip(v_sorted, w_sorted):
        take = min(remaining, float(w))
        accum += take * float(val)
        remaining -= take
        if remaining <= 1e-12:
            break
    return accum / tail_mass


def aggregate_condition_values(
    values: Sequence[float],
    weights: Sequence[float],
    *,
    minimize: bool,
    mode: AggregationKind = "mean",
    risk_beta: float = 1.0,
    cvar_alpha: float = 0.5,
) -> float:
    """Aggregate per-condition scalar outcomes respecting objective optimization sense."""
    if mode not in _VALID_AGGREGATIONS:
        raise ValueError(
            f"Unknown aggregation mode {mode!r}; expected {sorted(_VALID_AGGREGATIONS)}"
        )
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.ndim != 1 or len(v) == 0 or v.shape != w.shape:
        raise ValueError("values and weights must be non-empty 1D sequences of equal length")
    if not (np.isfinite(v).all() and np.isfinite(w).all()) or np.any(w <= 0.0):
        raise ValueError("values must be finite and weights must be positive")
    w_norm = w / np.sum(w)

    if mode == "mean":
        return float(np.dot(w_norm, v))
    if mode == "worst_case":
        return float(np.max(v) if minimize else np.min(v))
    if mode == "mean_std":
        beta = _finite_number(risk_beta, "risk_beta")
        if beta < 0.0:
            raise ValueError("risk_beta must be non-negative")
        mean = float(np.dot(w_norm, v))
        std = float(np.sqrt(np.dot(w_norm, (v - mean) ** 2)))
        return mean + beta * std if minimize else mean - beta * std

    alpha = _finite_number(cvar_alpha, "cvar_alpha")
    if not 0.0 <= alpha < 1.0:
        raise ValueError("cvar_alpha must lie in [0, 1)")
    if minimize:
        return _weighted_cvar_upper(v, w_norm, alpha)
    return -_weighted_cvar_upper(-v, w_norm, alpha)


class MultiConditionEvaluator:
    """Wrap a condition-aware simulation callback as a robust ``bo_client`` evaluator."""

    def __init__(
        self,
        fn: ConditionEvaluatorFn,
        conditions: Sequence[EvaluationCondition],
        objectives: Sequence[ObjectiveSpec],
        *,
        aggregation: AggregationKind = "mean",
        risk_beta: float = 1.0,
        cvar_alpha: float = 0.5,
        clamp_to_bounds: bool = True,
    ) -> None:
        if not conditions:
            raise ValueError("MultiConditionEvaluator requires at least one condition")
        if not objectives:
            raise ValueError("MultiConditionEvaluator requires at least one ObjectiveSpec")
        ids = [c.condition_id for c in conditions]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate condition_id in conditions")
        if aggregation not in _VALID_AGGREGATIONS:
            raise ValueError(f"Unknown aggregation {aggregation!r}")

        self.fn = fn
        self.conditions = tuple(conditions)
        self.objectives = tuple(objectives)
        self.aggregation = aggregation
        self.risk_beta = _finite_number(risk_beta, "risk_beta")
        self.cvar_alpha = _finite_number(cvar_alpha, "cvar_alpha")
        self.clamp_to_bounds = bool(clamp_to_bounds)
        self.history: list[dict[str, Any]] = []

    def __call__(self, parameters: dict[str, float]) -> dict[str, float]:
        per_cond: dict[str, dict[str, float]] = {}
        weights = [c.weight for c in self.conditions]
        by_obj: dict[str, list[float]] = {o.key: [] for o in self.objectives}

        for cond in self.conditions:
            raw = self.fn(dict(parameters), cond)
            clean_cond: dict[str, float] = {}
            for obj in self.objectives:
                if obj.key not in raw:
                    raise KeyError(
                        f"Condition {cond.condition_id!r} omitted objective {obj.key!r}"
                    )
                val = _finite_number(raw[obj.key], f"{cond.condition_id}.{obj.key}")
                clean_cond[obj.key] = val
                by_obj[obj.key].append(val)
            per_cond[cond.condition_id] = clean_cond

        aggregated: dict[str, float] = {}
        for obj in self.objectives:
            agg = aggregate_condition_values(
                by_obj[obj.key],
                weights,
                minimize=obj.minimize,
                mode=self.aggregation,
                risk_beta=self.risk_beta,
                cvar_alpha=self.cvar_alpha,
            )
            if self.clamp_to_bounds:
                agg = min(obj.high, max(obj.low, agg))
            aggregated[obj.key] = agg

        self.history.append(
            {
                "parameters": dict(parameters),
                "per_condition": per_cond,
                "aggregated": dict(aggregated),
            }
        )
        return aggregated


def select_diverse_pareto_designs(
    result: StudyResult,
    objectives: Sequence[ObjectiveSpec],
    *,
    k: int = 3,
) -> tuple[TrialRecord, ...]:
    """Select up to ``k`` well-spread non-dominated designs in normalized objective space."""
    if isinstance(k, bool) or k < 1:
        raise ValueError("k must be an integer >= 1")
    front = result.pareto_trials(objectives)
    if len(front) <= k:
        return front

    # Normalize oriented objectives to [0, 1]^M
    coords = np.zeros((len(front), len(objectives)), dtype=np.float64)
    for m, obj in enumerate(objectives):
        span = max(obj.high - obj.low, 1e-12)
        for i, tr in enumerate(front):
            norm = (tr.objectives[obj.key] - obj.low) / span
            coords[i, m] = 1.0 - norm if obj.minimize else norm

    selected: list[int] = []
    # Seed with the single best design on each objective axis while budget allows
    for m in range(len(objectives)):
        if len(selected) >= k:
            break
        best_idx = int(np.argmax(coords[:, m]))
        if best_idx not in selected:
            selected.append(best_idx)

    if not selected:
        selected.append(0)

    # Greedy farthest-first traversal for remaining slots
    while len(selected) < k:
        best_cand = -1
        best_min_dist = -1.0
        for idx in range(len(front)):
            if idx in selected:
                continue
            dists = [float(np.linalg.norm(coords[idx] - coords[s])) for s in selected]
            min_d = min(dists)
            if min_d > best_min_dist:
                best_min_dist = min_d
                best_cand = idx
        if best_cand < 0:
            break
        selected.append(best_cand)

    return tuple(front[i] for i in selected)


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return 0.0
    rx = _rankdata(x) - np.mean(_rankdata(x))
    ry = _rankdata(y) - np.mean(_rankdata(y))
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return 0.0 if denom <= 1e-12 else float(np.dot(rx, ry) / denom)


def _kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 1.0
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if abs(dx) <= 1e-12 and abs(dy) <= 1e-12:
                continue
            if abs(dx) <= 1e-12:
                ties_x += 1
            elif abs(dy) <= 1e-12:
                ties_y += 1
            elif dx * dy > 0.0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return 1.0 if denom <= 1e-12 else float((concordant - discordant) / denom)


def summarize_parameter_tradeoffs(
    result: StudyResult,
    parameters: Sequence[ParameterSpec],
    objectives: Sequence[ObjectiveSpec],
) -> dict[str, dict[str, dict[str, float]]]:
    """Compute Spearman rank correlation and normalized linear slope for each parameter-objective pair."""
    if len(result.trials) < 2:
        raise ValueError("At least two trials are required to summarize parameter trade-offs")

    summary: dict[str, dict[str, dict[str, float]]] = {}
    for p in parameters:
        p_span = max(p.high - p.low, 1e-12)
        px = np.array(
            [(t.parameters[p.key] - p.low) / p_span for t in result.trials],
            dtype=np.float64,
        )
        px_centered = px - np.mean(px)
        p_var = float(np.dot(px_centered, px_centered))
        per_obj: dict[str, dict[str, float]] = {}

        for o in objectives:
            o_span = max(o.high - o.low, 1e-12)
            oy = np.array(
                [(t.objectives[o.key] - o.low) / o_span for t in result.trials],
                dtype=np.float64,
            )
            oy_centered = oy - np.mean(oy)
            slope = 0.0 if p_var <= 1e-12 else float(np.dot(px_centered, oy_centered) / p_var)
            per_obj[o.key] = {
                "spearman_r": _spearman_corr(px, oy),
                "normalized_slope": slope,
            }
        summary[p.key] = per_obj
    return summary


@dataclass(frozen=True)
class ObjectiveTransferMetrics:
    """Simulation-to-physical discrepancy statistics for one scalar objective."""

    mae: float
    rmse: float
    normalized_mae: float
    bias: float
    kendall_tau: float


@dataclass(frozen=True)
class SimToRealReport:
    """Validation report comparing in-silico predictions against physical measurements."""

    per_objective: dict[str, ObjectiveTransferMetrics]
    pareto_preservation_rate: float
    needs_recalibration: bool


class SimToRealCalibrator:
    """Quantify Sim-to-Real transfer gaps and fit a regularized affine + parameter residual calibrator."""

    def __init__(
        self,
        parameters: Sequence[ParameterSpec],
        objectives: Sequence[ObjectiveSpec],
        *,
        ridge_lambda: float = 0.25,
    ) -> None:
        if not parameters or not objectives:
            raise ValueError("parameters and objectives must be non-empty")
        lam = _finite_number(ridge_lambda, "ridge_lambda")
        if lam <= 0.0:
            raise ValueError("ridge_lambda must be positive")
        self.parameters = tuple(parameters)
        self.objectives = tuple(objectives)
        self.ridge_lambda = lam
        self._weights: dict[str, np.ndarray] = {}

    def _normalize_params(self, params: Mapping[str, float]) -> np.ndarray:
        return np.array(
            [
                (float(params[p.key]) - p.low) / max(p.high - p.low, 1e-12)
                for p in self.parameters
            ],
            dtype=np.float64,
        )

    def evaluate_gap(
        self,
        paired_observations: Sequence[
            tuple[Mapping[str, float], Mapping[str, float], Mapping[str, float]]
        ],
        *,
        max_normalized_mae: float = 0.15,
        min_kendall_tau: float = 0.50,
    ) -> SimToRealReport:
        """Compare paired ``(parameters, sim_objectives, real_objectives)`` observations."""
        if not paired_observations:
            raise ValueError("paired_observations must be non-empty")

        per_obj: dict[str, ObjectiveTransferMetrics] = {}
        recalibrate = False

        for obj in self.objectives:
            span = max(obj.high - obj.low, 1e-12)
            y_sim = np.array([float(s[obj.key]) for _, s, _ in paired_observations], dtype=np.float64)
            y_real = np.array([float(r[obj.key]) for _, _, r in paired_observations], dtype=np.float64)
            diff = y_real - y_sim
            mae = float(np.mean(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff**2)))
            nmae = mae / span
            bias = float(np.mean(diff))
            tau = _kendall_tau(y_sim, y_real)
            per_obj[obj.key] = ObjectiveTransferMetrics(
                mae=mae,
                rmse=rmse,
                normalized_mae=nmae,
                bias=bias,
                kendall_tau=tau,
            )
            if nmae > max_normalized_mae or (len(paired_observations) >= 3 and tau < min_kendall_tau):
                recalibrate = True

        # Check fraction of simulated non-dominated designs that remain non-dominated in real outcomes
        sim_trials = tuple(
            TrialRecord(i, dict(p), {o.key: float(s[o.key]) for o in self.objectives})
            for i, (p, s, _) in enumerate(paired_observations)
        )
        real_trials = tuple(
            TrialRecord(i, dict(p), {o.key: float(r[o.key]) for o in self.objectives})
            for i, (p, _, r) in enumerate(paired_observations)
        )
        sim_front_ids = {
            t.iteration
            for t in StudyResult(sim_trials, (), True, False).pareto_trials(self.objectives)
        }
        real_front_ids = {
            t.iteration
            for t in StudyResult(real_trials, (), True, False).pareto_trials(self.objectives)
        }
        preserved = (
            1.0
            if not sim_front_ids
            else len(sim_front_ids.intersection(real_front_ids)) / float(len(sim_front_ids))
        )

        return SimToRealReport(
            per_objective=per_obj,
            pareto_preservation_rate=preserved,
            needs_recalibration=recalibrate,
        )

    def fit(
        self,
        paired_observations: Sequence[
            tuple[Mapping[str, float], Mapping[str, float], Mapping[str, float]]
        ],
    ) -> SimToRealCalibrator:
        """Fit ridge-regularized discrepancy correction ``y_real ~= y_sim + delta_alpha * y_sim + beta + w . x``."""
        if not paired_observations:
            raise ValueError("paired_observations must be non-empty")

        n = len(paired_observations)
        d = len(self.parameters)
        x_norm = np.vstack([self._normalize_params(p) for p, _, _ in paired_observations])

        self._weights.clear()
        for obj in self.objectives:
            y_sim = np.array([float(s[obj.key]) for _, s, _ in paired_observations], dtype=np.float64)
            y_real = np.array([float(r[obj.key]) for _, _, r in paired_observations], dtype=np.float64)
            residual = y_real - y_sim
            # Features: [1.0 (intercept bias), y_sim_norm (gain offset), x_norm (parameter discrepancy)]
            span = max(obj.high - obj.low, 1e-12)
            y_sim_norm = (y_sim - obj.low) / span
            phi = np.column_stack((np.ones(n), y_sim_norm, x_norm))
            reg = np.diag([1e-6, self.ridge_lambda, *([self.ridge_lambda] * d)])
            theta = np.linalg.solve(phi.T @ phi + reg, phi.T @ residual)
            self._weights[obj.key] = theta
        return self

    def predict(
        self,
        parameters: Mapping[str, float],
        sim_objectives: Mapping[str, float],
        *,
        clamp_to_bounds: bool = True,
    ) -> dict[str, float]:
        """Apply fitted Sim-to-Real correction to raw simulated objectives."""
        if not self._weights:
            raise RuntimeError("Call fit() before predict()")
        x_norm = self._normalize_params(parameters)
        corrected: dict[str, float] = {}
        for obj in self.objectives:
            y_s = _finite_number(sim_objectives[obj.key], obj.key)
            span = max(obj.high - obj.low, 1e-12)
            y_s_norm = (y_s - obj.low) / span
            feat = np.concatenate(([1.0, y_s_norm], x_norm))
            y_hat = y_s + float(np.dot(self._weights[obj.key], feat))
            if clamp_to_bounds:
                y_hat = min(obj.high, max(obj.low, y_hat))
            corrected[obj.key] = y_hat
        return corrected

    def wrap_evaluator(
        self,
        sim_evaluator: EvaluatorFn,
        *,
        clamp_to_bounds: bool = True,
    ) -> EvaluatorFn:
        """Return a recalibrated ``EvaluatorFn`` wrapping ``sim_evaluator``."""
        if not self._weights:
            raise RuntimeError("Call fit() before wrap_evaluator()")

        def _calibrated(params: dict[str, float]) -> Mapping[str, float]:
            raw_sim = sim_evaluator(params)
            return self.predict(params, raw_sim, clamp_to_bounds=clamp_to_bounds)

        return _calibrated
