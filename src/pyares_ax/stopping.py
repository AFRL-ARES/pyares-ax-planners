"""Planner-led campaign stopping criteria evaluator for ARES OS."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PyAres import ObjectiveStatus

from .implicit import evaluate_outcome_constraints
from .math_utils import compute_hypervolume_history
from .models import ObjectiveSpec, PlanningContext, TrialRecord


def _completed_feasible_trials(
    trials: Sequence[TrialRecord],
    objectives: Sequence[ObjectiveSpec],
    outcome_constraints: Sequence[str],
) -> list[TrialRecord]:
    obj_names = [o.name for o in objectives]
    feasible: list[TrialRecord] = []
    for trial in trials:
        if trial.status != "COMPLETED":
            continue
        if not all(name in trial.outcomes for name in obj_names):
            continue
        if outcome_constraints and not evaluate_outcome_constraints(outcome_constraints, trial.outcomes):
            continue
        feasible.append(trial)
    return feasible


def evaluate_stopping_criteria(
    ctx: PlanningContext,
    init_budget_completed: int = 0,
) -> tuple[ObjectiveStatus, str | None]:
    """Evaluate target objective thresholds and stagnation window stopping criteria.

    Returns:
        (ObjectiveStatus, optional human-readable reason string)
    """
    has_targets = any(o.target_threshold is not None for o in ctx.objectives)
    raw_window = ctx.settings.get("Stagnation Window")
    stagnation_window = int(raw_window) if raw_window not in (None, "") else 0
    has_stagnation = stagnation_window > 0

    if not has_targets and not has_stagnation:
        return ObjectiveStatus.OBJECTIVE_STATUS_UNSPECIFIED, None

    raw_tol = ctx.settings.get("Stagnation Tolerance")
    stagnation_tol = float(raw_tol) if raw_tol not in (None, "") else 1e-4

    feasible = _completed_feasible_trials(ctx.trials, ctx.objectives, ctx.outcome_constraints)
    n_completed = sum(1 for t in ctx.trials if t.status == "COMPLETED")

    # Never stop before initialization completes
    if n_completed <= init_budget_completed or len(feasible) == 0:
        return ObjectiveStatus.OBJECTIVE_UNACHIEVED, None

    # 1. Target threshold check (must simultaneously satisfy ALL configured targets on a single feasible trial)
    if has_targets:
        targeted = [o for o in ctx.objectives if o.target_threshold is not None]
        for trial in feasible:
            if all(
                (trial.outcomes[o.name] <= float(o.target_threshold))
                if o.minimize
                else (trial.outcomes[o.name] >= float(o.target_threshold))
                for o in targeted
                if o.target_threshold is not None
            ):
                summary = ", ".join(
                    f"{o.name}={trial.outcomes[o.name]:.4g} "
                    f"({'<=' if o.minimize else '>='} {float(o.target_threshold):.4g})"
                    for o in targeted
                )
                return ObjectiveStatus.OBJECTIVE_ACHIEVED, f"Target threshold(s) met: {summary}"

    # 2. Stagnation / convergence window check
    if has_stagnation and len(feasible) >= stagnation_window + 1:
        if len(ctx.objectives) == 1:
            obj = ctx.objectives[0]
            vals = np.array([t.outcomes[obj.name] for t in feasible], dtype=float)
            best_curve = np.minimum.accumulate(vals) if obj.minimize else np.maximum.accumulate(vals)
            prev_best = float(best_curve[-(stagnation_window + 1)])
            curr_best = float(best_curve[-1])
            raw_improvement = (prev_best - curr_best) if obj.minimize else (curr_best - prev_best)
            scale = max(abs(prev_best), 1.0)
            rel_improvement = raw_improvement / scale
            if rel_improvement <= stagnation_tol:
                return (
                    ObjectiveStatus.OBJECTIVE_ACHIEVED,
                    f"Stagnation detected for '{obj.name}': relative improvement {rel_improvement:.3e} "
                    f"<= {stagnation_tol:.3e} over last {stagnation_window} feasible trials.",
                )
        else:
            hv_history = compute_hypervolume_history([t.outcomes for t in feasible], ctx.objectives)
            prev_hv = hv_history[-(stagnation_window + 1)]
            curr_hv = hv_history[-1]
            improvement = curr_hv - prev_hv
            scale = max(abs(prev_hv), 1.0)
            rel_improvement = improvement / scale
            if rel_improvement <= stagnation_tol:
                return (
                    ObjectiveStatus.OBJECTIVE_ACHIEVED,
                    f"Multi-objective hypervolume stagnation detected: relative improvement "
                    f"{rel_improvement:.3e} <= {stagnation_tol:.3e} over last {stagnation_window} feasible trials.",
                )

    return ObjectiveStatus.OBJECTIVE_UNACHIEVED, None
