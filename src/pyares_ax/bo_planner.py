"""Unified single- and multi-objective Bayesian Optimization planner built on Ax 1.4+."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from typing import Any

from ax.api.client import Client
from PyAres import AresDataType, PlanRequest
from PyAres.Models import AresSchemaEntry

from .base_planner import AxPlannerBase
from .models import ObjectiveSpec, PlanningContext


def _has_fully_bayesian_deps() -> bool:
    """Return True if optional JAX/NumPyro dependencies for SAASBO ('quality') are installed."""
    return (
        importlib.util.find_spec("jax") is not None
        and importlib.util.find_spec("numpyro") is not None
    )


def _split_objective_expression(expr: str) -> list[tuple[str, bool]]:
    """Parse a comma-separated Ax objective expression into (metric_name, minimize) pairs."""
    parsed: list[tuple[str, bool]] = []
    for part in expr.split(","):
        token = part.strip()
        if not token:
            continue
        minimize = False
        if token.startswith("-"):
            minimize = True
            token = token[1:].strip()
        elif token.startswith("+"):
            token = token[1:].strip()
        # Strip simple numeric scalar multipliers like "2.0 * metric"
        if "*" in token:
            factors = [f.strip() for f in token.split("*")]
            metric_candidates = [f for f in factors if not _is_float_literal(f)]
            token = metric_candidates[0] if metric_candidates else factors[-1]
        parsed.append((token, minimize))
    return parsed


def _is_float_literal(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


class AxBOPlanner(AxPlannerBase):
    """Unified Bayesian Optimization planner (SOBO & MOBO, mixed search spaces) using `ax.api.Client`."""

    def __init__(self) -> None:
        super().__init__()
        self.name = "Ax BO Planner"
        self.version_number = "1.0.0"
        self.description = (
            "Single- and multi-objective Bayesian optimization planner for mixed parameter spaces "
            "powered by Meta's Ax platform (ax.api.Client)."
        )

        minimize_schema = AresSchemaEntry(
            type=AresDataType.STRUCT,
            struct_schema={
                "objective_name": AresSchemaEntry(
                    type=AresDataType.STRING,
                    description="Exact name of the objective returned by the analyzer.",
                ),
                "minimize": AresSchemaEntry(
                    type=AresDataType.BOOLEAN,
                    description="Set True to minimize this objective, False to maximize.",
                ),
            },
        )
        self.add_setting(
            setting_name="Minimize",
            setting_type=AresDataType.LIST,
            default_value=[],
            optional=True,
            list_element_schema=minimize_schema,
            description="Per-objective optimization direction. Objectives default to maximize.",
        )
        self.add_setting(
            setting_name="Objective Expression",
            setting_type=AresDataType.STRING,
            default_value="",
            optional=True,
            description=(
                "Optional custom Ax objective expression (overrides Minimize when set), "
                "e.g. '-cost, score' for MOBO or '2*score - 0.5*cost' for scalarization."
            ),
        )
        self.add_setting(
            setting_name="Outcome Constraints",
            setting_type=AresDataType.STRING_ARRAY,
            default_value=[],
            optional=True,
            description="Outcome constraints in Ax expression syntax, e.g. ['pressure <= 50.0', 'purity >= 0.9'].",
        )
        self.add_setting(
            setting_name="Generation Method",
            setting_type=AresDataType.STRING,
            default_value="fast",
            optional=False,
            constraints=["fast", "quality", "random_search"],
            description=(
                "Ax 1.4 generation strategy method: 'fast' (default BoTorch GP), "
                "'quality' (fully Bayesian SAASBO; requires pyares-ax[fully_bayesian]), or 'random_search'."
            ),
        )
        self.add_setting(
            setting_name="Initialization Budget",
            setting_type=AresDataType.INT,
            default_value=0,
            optional=True,
            description="Number of Sobol initialization trials before BO starts (0 = Ax automatic budget).",
        )
        self.add_setting(
            setting_name="Count Seed Data Toward Initialization",
            setting_type=AresDataType.BOOLEAN,
            default_value=True,
            optional=True,
            description="If True, attached seed trials count toward Ax's initialization budget.",
        )
        self.add_setting(
            setting_name="RNG Seed",
            setting_type=AresDataType.INT,
            default_value=None,
            optional=True,
            description="Optional integer seed for reproducible Sobol initialization.",
        )

        threshold_schema = AresSchemaEntry(
            type=AresDataType.STRUCT,
            struct_schema={
                "objective_name": AresSchemaEntry(
                    type=AresDataType.STRING,
                    description="Exact name of the objective.",
                ),
                "target_value": AresSchemaEntry(
                    type=AresDataType.NUMBER,
                    description="Target threshold value that signals OBJECTIVE_ACHIEVED.",
                ),
            },
        )
        self.add_setting(
            setting_name="Target Thresholds",
            setting_type=AresDataType.LIST,
            default_value=[],
            optional=True,
            list_element_schema=threshold_schema,
            description="Optional target thresholds; reports OBJECTIVE_ACHIEVED when a feasible trial meets all targets.",
        )
        self.add_setting(
            setting_name="Stagnation Window",
            setting_type=AresDataType.INT,
            default_value=0,
            optional=True,
            description="Optional window of consecutive feasible trials without improvement before stopping (0 = disabled).",
        )
        self.add_setting(
            setting_name="Stagnation Tolerance",
            setting_type=AresDataType.NUMBER,
            default_value=1e-4,
            optional=True,
            description="Minimum relative improvement required inside Stagnation Window to continue optimizing.",
        )

    def build_objectives(
        self,
        request: PlanRequest,
        settings: Mapping[str, Any],
        seed_objective_names: Sequence[str],
    ) -> tuple[list[ObjectiveSpec], str, list[str]]:
        outcome_constraints = [
            str(c).strip()
            for c in (settings.get("Outcome Constraints") or [])
            if c is not None and str(c).strip()
        ]

        minimize_map: dict[str, bool] = {}
        for item in settings.get("Minimize") or []:
            if isinstance(item, Mapping) and item.get("objective_name"):
                minimize_map[str(item["objective_name"])] = bool(item.get("minimize", False))

        threshold_map: dict[str, float] = {}
        for item in settings.get("Target Thresholds") or []:
            if isinstance(item, Mapping) and item.get("objective_name") and item.get("target_value") is not None:
                threshold_map[str(item["objective_name"])] = float(item["target_value"])

        custom_expr = str(settings.get("Objective Expression") or "").strip()
        if custom_expr:
            parsed = _split_objective_expression(custom_expr)
            objectives = [
                ObjectiveSpec(
                    name=name,
                    minimize=minimize_map.get(name, is_min),
                    target_threshold=threshold_map.get(name),
                )
                for name, is_min in parsed
            ]
            return objectives, custom_expr, outcome_constraints

        # Infer objective names from latest experimental objectives, then seed file, then Minimize setting
        obj_names: list[str] = []
        if request.analysis_objectives:
            for entry in request.analysis_objectives:
                for obj in entry:
                    if obj.objective_name not in obj_names:
                        obj_names.append(obj.objective_name)
        if not obj_names and seed_objective_names:
            # Exclude outcome-constraint-only columns from objectives when possible
            constraint_tokens = {
                tok
                for con in outcome_constraints
                for tok in con.replace("<=", " ").replace(">=", " ").replace("==", " ").split()
            }
            filtered = [n for n in seed_objective_names if n not in constraint_tokens]
            obj_names = filtered or list(seed_objective_names)
        if not obj_names and minimize_map:
            obj_names = list(minimize_map.keys())
        if not obj_names:
            # Trial-0 bootstrap placeholder so Sobol initialization can run before analyzer feedback
            obj_names = ["objective"]

        objectives = [
            ObjectiveSpec(
                name=name,
                minimize=minimize_map.get(name, False),
                target_threshold=threshold_map.get(name),
            )
            for name in obj_names
        ]
        expression = ", ".join(
            f"-{o.name}" if o.minimize else o.name for o in objectives
        )
        return objectives, expression, outcome_constraints

    def configure_generation_strategy(self, client: Client, ctx: PlanningContext) -> None:
        method = str(ctx.settings.get("Generation Method") or "fast").strip()
        if method == "quality" and not _has_fully_bayesian_deps():
            raise RuntimeError(
                "Generation Method 'quality' (fully Bayesian SAASBO) requires JAX and NumPyro. "
                "Install optional dependencies with: pip install 'pyares-ax[fully_bayesian]'"
            )
        if method not in ("fast", "quality", "random_search"):
            raise ValueError(
                f"Invalid Generation Method '{method}'. Expected 'fast', 'quality', or 'random_search'."
            )

        raw_budget = ctx.settings.get("Initialization Budget")
        init_budget = int(raw_budget) if raw_budget not in (None, "", 0) else None
        raw_seed = ctx.settings.get("RNG Seed")
        init_seed = int(raw_seed) if raw_seed not in (None, "") else None
        use_existing = bool(ctx.settings.get("Count Seed Data Toward Initialization", True))

        # Disable CenterGenerationNode when historical trials are already attached:
        # in Ax 1.4 stateless reconstruction, Center->Sobol does not re-evaluate
        # Sobol's MinTrials transition in the same get_next_trials() call.
        client.configure_generation_strategy(
            method=method,  # type: ignore[arg-type]
            initialization_budget=init_budget,
            initialization_random_seed=init_seed,
            initialize_with_center=(len(ctx.trials) == 0),
            use_existing_trials_for_initialization=use_existing,
            fit_tracking_metrics=False,
        )

    def estimate_init_budget(self, ctx: PlanningContext) -> int:
        raw_budget = ctx.settings.get("Initialization Budget")
        if raw_budget not in (None, "", 0):
            return int(raw_budget)
        # Match Ax's typical heuristic when auto-budget is active
        return max(5, 2 * len(ctx.planner_params))
