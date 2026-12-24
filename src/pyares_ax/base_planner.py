"""Base OOP compatibility layer bridging PyAres PlanRequest/Plan with Meta's ax.api.Client."""

from __future__ import annotations

import io
import logging
import re
import traceback
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from ax.api.client import Client
from PyAres import (
    AresDataType,
    AresPlannerService,
    ObjectiveStatus,
    Outcome,
    Plan,
    PlannedParameter,
    PlanRequest,
)
from PyAres.Models import AresSchemaEntry, Limits

from .data_io import (
    discover_seed_objective_columns,
    extract_experimental_trials,
    load_seed_trials,
)
from .implicit import ImplicitConstraintEngine, extract_metric_names_from_constraints
from .models import (
    ObjectiveSpec,
    ParameterSpec,
    PlanningContext,
    ScalingType,
    TrialRecord,
    sanitize_metric_name,
)
from .stopping import evaluate_stopping_criteria

PostPlanObserver = Callable[
    [PlanningContext, list[dict[str, Any]], dict[str, Any]], None
]

_ACCEPTED_ARES_TYPES: tuple[AresDataType, ...] = (
    AresDataType.NUMBER,
    AresDataType.FLOAT,
    AresDataType.INT,
    AresDataType.BOOLEAN,
    AresDataType.STRING,
)


def _rewrite_expression_identifiers(expr: str, rename_map: Mapping[str, str]) -> str:
    """Replace whole-word identifier occurrences in a single pass using `rename_map`."""
    if not expr or not rename_map:
        return expr
    # Sort longest-first to avoid partial prefix overlap
    changed = {k: v for k, v in rename_map.items() if k != v}
    if not changed:
        return expr
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(changed, key=len, reverse=True)) + r")\b"
    )
    return pattern.sub(lambda m: changed[m.group(0)], expr)


def _parse_choices_csv(raw: Any, ares_type: AresDataType) -> list[Any] | None:
    if raw is None or not str(raw).strip():
        return None
    items = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not items:
        return None
    if ares_type in (AresDataType.NUMBER, AresDataType.FLOAT):
        return [float(x) for x in items]
    if ares_type == AresDataType.INT:
        return [int(round(float(x))) for x in items]
    if ares_type == AresDataType.BOOLEAN:
        return [x.lower() in ("true", "1", "yes") for x in items]
    return items


class AxPlannerBase:
    """Stateless-per-request base class for Ax 1.4+ (`ax.api.Client`) PyAres planners.

    Subclasses customize optimization behavior by overriding:
      - `build_objectives`
      - `create_client`
      - `configure_experiment`
      - `configure_optimization`
      - `configure_generation_strategy`
      - `attach_historical_trials`
      - `generate_trials`
    """

    def __init__(self) -> None:
        self.name: str = "Ax Planner Base"
        self.version_number: str = "1.0.0"
        self.description: str = (
            "Base class for PyAres-compatible planners built on Meta's Ax Client API (ax.api.Client)."
        )
        self.accepted_types: list[AresDataType] = list(_ACCEPTED_ARES_TYPES)
        self._settings_definitions: list[dict[str, Any]] = []
        self._default_settings: dict[str, Any] = {}
        self._post_plan_observers: list[PostPlanObserver] = []

        self.add_setting(
            setting_name="Seed Data",
            setting_type=AresDataType.STRING,
            default_value="",
            optional=True,
            description="Optional path to a .csv, .xlsx, or .xls file containing seed trials.",
        )
        self.add_setting(
            setting_name="Constraints",
            setting_type=AresDataType.STRING_ARRAY,
            default_value=[],
            optional=True,
            description="Linear parameter constraints for Ax (supports {constant} placeholders from Implicit Values).",
        )
        self.add_setting(
            setting_name="Implicit Values",
            setting_type=AresDataType.STRING_ARRAY,
            default_value=[],
            optional=True,
            description="SymPy-compatible '<name> = <expr>' rules for reusable constants and dependent ARES parameters.",
        )
        self.add_setting(
            setting_name="Parameter Value Type",
            setting_type=AresDataType.STRING,
            default_value="Planned",
            optional=False,
            constraints=["Planned", "Achieved"],
            description="Whether historical parameter values are taken from 'Planned' or 'Achieved' entries.",
        )

        param_override_schema = AresSchemaEntry(
            type=AresDataType.STRUCT,
            struct_schema={
                "parameter_name": AresSchemaEntry(
                    type=AresDataType.STRING,
                    description="Exact parameter name matching ARES OS.",
                ),
                "scaling": AresSchemaEntry(
                    type=AresDataType.STRING,
                    optional=True,
                    choices=["linear", "log"],
                    description="Search scaling for numeric parameters ('linear' or 'log').",
                ),
                "step_size": AresSchemaEntry(
                    type=AresDataType.NUMBER,
                    optional=True,
                    description="Optional discrete step size for range parameters.",
                ),
                "choices_csv": AresSchemaEntry(
                    type=AresDataType.STRING,
                    optional=True,
                    description="Comma-separated discrete/categorical choices (required for STRING parameters).",
                ),
                "is_ordered": AresSchemaEntry(
                    type=AresDataType.BOOLEAN,
                    optional=True,
                    description="Whether discrete choice values are ordered.",
                ),
            },
        )
        self.add_setting(
            setting_name="Parameter Overrides",
            setting_type=AresDataType.LIST,
            default_value=[],
            optional=True,
            list_element_schema=param_override_schema,
            description="Optional per-parameter overrides for log scaling, step_size, or discrete/categorical choices.",
        )
        self.add_setting(
            setting_name="Output Folder",
            setting_type=AresDataType.STRING,
            default_value="",
            optional=True,
            description="Optional folder for saving Ax JSON snapshots, trial CSV/XLSX summaries, and diagnostic HTML.",
        )
        self.add_setting(
            setting_name="Save Ax Diagnostics",
            setting_type=AresDataType.BOOLEAN,
            default_value=False,
            optional=True,
            description="Export Ax compute_analyses() Plotly HTML diagnostic cards when Output Folder is set.",
        )
        self.add_setting(
            setting_name="Verbose Output",
            setting_type=AresDataType.BOOLEAN,
            default_value=True,
            optional=True,
            description="Print detailed planning logs (including captured Ax messages) to stdout.",
        )

    # ------------------------------------------------------------------
    # Service registration & observer API
    # ------------------------------------------------------------------
    def info(self) -> dict[str, str]:
        return {
            "name": self.name,
            "version": self.version_number,
            "description": self.description,
        }

    def add_setting(
        self,
        setting_name: str,
        setting_type: AresDataType,
        default_value: Any = None,
        optional: bool = True,
        constraints: list[Any] | None = None,
        struct_schema: dict[str, AresSchemaEntry] | None = None,
        list_element_schema: AresSchemaEntry | None = None,
        limits: Limits | None = None,
        description: str | None = None,
    ) -> None:
        self._settings_definitions.append(
            {
                "setting_name": setting_name,
                "setting_type": setting_type,
                "default_value": default_value,
                "optional": optional,
                "constraints": constraints,
                "struct_schema": struct_schema,
                "list_element_schema": list_element_schema,
                "limits": limits,
                "description": description,
            }
        )
        self._default_settings[setting_name] = default_value

    def register_post_plan_observer(self, observer: PostPlanObserver) -> None:
        """Register a callback invoked after each successful planning call."""
        self._post_plan_observers.append(observer)

    def configure_service(self, service: AresPlannerService) -> AresPlannerService:
        """Register accepted types and settings onto an existing AresPlannerService."""
        for ares_type in self.accepted_types:
            service.add_supported_type(ares_type)
        for spec in self._settings_definitions:
            params = dict(spec)
            name = params.pop("setting_name")
            s_type = params.pop("setting_type")
            service.add_setting(name, s_type, **params)
        return service

    def create_planner_service(
        self,
        port: int = 7082,
        use_localhost: bool = True,
        multi_objective_capable: bool = True,
        timeout: int = 120,
    ) -> AresPlannerService:
        """Instantiate and configure an AresPlannerService wrapping this planner."""
        service = AresPlannerService(
            custom_plan_logic=self.call_planner,
            service_name=self.name,
            service_description=self.description,
            service_version=self.version_number,
            timeout=timeout,
            use_localhost=use_localhost,
            port=port,
            multi_objective_capable=multi_objective_capable,
        )
        return self.configure_service(service)

    # ------------------------------------------------------------------
    # Template-method hooks for subclasses (override to customize Ax)
    # ------------------------------------------------------------------
    def create_client(self, ctx: PlanningContext) -> Client:
        return Client()

    def configure_experiment(self, client: Client, ctx: PlanningContext) -> None:
        client.configure_experiment(
            name=ctx.campaign_name or "ares_campaign",
            parameters=[spec.to_ax_config() for spec in ctx.planner_params],
            parameter_constraints=ctx.parameter_constraints or None,
        )

    def configure_optimization(self, client: Client, ctx: PlanningContext) -> None:
        ax_objective = _rewrite_expression_identifiers(ctx.objective_expression, ctx.metric_name_map)
        ax_outcome_cons = [
            _rewrite_expression_identifiers(con, ctx.metric_name_map)
            for con in ctx.outcome_constraints
        ] or None
        client.configure_optimization(
            objective=ax_objective,
            outcome_constraints=ax_outcome_cons,
        )

    def configure_generation_strategy(self, client: Client, ctx: PlanningContext) -> None:
        pass

    def attach_historical_trials(self, client: Client, ctx: PlanningContext) -> None:
        for trial in ctx.trials:
            trial_index = client.attach_trial(parameters=trial.parameters)
            if trial.status == "COMPLETED":
                mapped_outcomes = {
                    ctx.to_ax_metric_name(k): v for k, v in trial.outcomes.items()
                }
                client.complete_trial(trial_index=trial_index, raw_data=mapped_outcomes)
            elif trial.status == "ABANDONED":
                client.mark_trial_abandoned(trial_index=trial_index)
            else:
                client.mark_trial_failed(trial_index=trial_index)

    def generate_trials(self, client: Client, ctx: PlanningContext) -> list[dict[str, Any]]:
        next_trials = client.get_next_trials(max_trials=ctx.batch_size)
        return [dict(params) for params in next_trials.values()]

    def build_objectives(
        self,
        request: PlanRequest,
        settings: Mapping[str, Any],
        seed_objective_names: Sequence[str],
    ) -> tuple[list[ObjectiveSpec], str, list[str]]:
        """Return (objectives, objective_expression, outcome_constraints)."""
        obj = ObjectiveSpec(name="objective", minimize=False)
        return [obj], "objective", []

    def estimate_init_budget(self, ctx: PlanningContext) -> int:
        """Estimate initialization trial count before stopping checks may trigger."""
        return 0

    # ------------------------------------------------------------------
    # Per-request orchestration
    # ------------------------------------------------------------------
    def _merge_settings(self, request_settings: Mapping[str, Any] | None) -> dict[str, Any]:
        merged = dict(self._default_settings)
        if request_settings:
            for key, val in request_settings.items():
                if val is not None:
                    merged[key] = val
                elif key not in merged:
                    merged[key] = val
        return merged

    def _build_parameter_specs(
        self,
        request: PlanRequest,
        settings: Mapping[str, Any],
        implicit_param_names: set[str],
    ) -> list[ParameterSpec]:
        overrides_raw = settings.get("Parameter Overrides") or []
        overrides_map: dict[str, dict[str, Any]] = {}
        for item in overrides_raw:
            if isinstance(item, Mapping) and item.get("parameter_name"):
                overrides_map[str(item["parameter_name"])] = dict(item)

        specs: list[ParameterSpec] = []
        for param in request.parameters:
            ov = overrides_map.get(param.name, {})
            scaling_raw = ov.get("scaling") or "linear"
            scaling: ScalingType = "log" if str(scaling_raw).lower() == "log" else "linear"
            step_raw = ov.get("step_size")
            step_size = float(step_raw) if step_raw not in (None, "") else None
            choices = _parse_choices_csv(ov.get("choices_csv"), param.data_type)
            is_ordered_raw = ov.get("is_ordered")
            is_ordered = None if is_ordered_raw is None else bool(is_ordered_raw)
            bounds = None
            if param.minimum_value is not None and param.maximum_value is not None:
                bounds = (float(param.minimum_value), float(param.maximum_value))

            specs.append(
                ParameterSpec(
                    name=param.name,
                    ares_type=param.data_type,
                    bounds=bounds,
                    initial_value=param.initial_value,
                    scaling=scaling,
                    step_size=step_size,
                    choices=choices,
                    is_ordered=is_ordered,
                    is_implicit=param.name in implicit_param_names,
                )
            )
        return specs

    def _resolve_output_dir(self, request: PlanRequest, settings: Mapping[str, Any]) -> Path | None:
        raw_folder = settings.get("Output Folder")
        if not raw_folder or not str(raw_folder).strip():
            return None
        base = Path(str(raw_folder).strip()).expanduser()
        meta = request.request_metadata
        campaign_name = re.sub(r"[^0-9A-Za-z._-]+", "_", (meta.campaign_name or "campaign").strip())
        try:
            exp_dt = datetime.strptime(meta.experiment_start_time, "%Y-%m-%d %H:%M:%S")
        except (ValueError, TypeError):
            exp_dt = datetime.now()
        exp_date = exp_dt.strftime("%Y-%m-%d")
        exp_time = exp_dt.strftime("%Y-%m-%dT%H-%M-%S")
        n_iter = len(request.analysis_data or [])
        out_dir = base / f"{exp_date}_{campaign_name}" / f"{exp_time}_iter_{n_iter}"
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    def _build_context(self, request: PlanRequest) -> PlanningContext:
        settings = self._merge_settings(request.settings)
        ares_names = [p.name for p in request.parameters]
        implicit_engine = ImplicitConstraintEngine(
            definitions=settings.get("Implicit Values") or [],
            ares_param_names=ares_names,
        )
        implicit_set = set(implicit_engine.implicit_parameter_names)
        ares_params = self._build_parameter_specs(request, settings, implicit_set)
        planner_params = [p for p in ares_params if not p.is_implicit]
        if not planner_params:
            raise ValueError(
                "All parameters are marked as implicit; at least one explicit planner parameter is required."
            )

        user_constraints = implicit_engine.interpolate_constraints(settings.get("Constraints") or [])
        bound_constraints, warning_msgs = implicit_engine.build_implicit_bound_constraints(
            ares_params, [p.name for p in planner_params]
        )
        seen_keys = {re.sub(r"\s+", "", c) for c in user_constraints}
        all_constraints = list(user_constraints)
        for con in bound_constraints:
            key = re.sub(r"\s+", "", con)
            if key not in seen_keys:
                seen_keys.add(key)
                all_constraints.append(con)

        seed_path = settings.get("Seed Data")
        seed_obj_cols = discover_seed_objective_columns(seed_path, ares_names)
        objectives, obj_expr, outcome_constraints = self.build_objectives(
            request, settings, seed_obj_cols
        )
        outcome_constraint_metrics = extract_metric_names_from_constraints(outcome_constraints)

        # Build deterministic mapping for metrics whose names are Python keywords or non-identifiers
        metric_name_map: dict[str, str] = {}
        all_metric_names = list(
            dict.fromkeys([*(o.name for o in objectives), *outcome_constraint_metrics])
        )
        for name in all_metric_names:
            metric_name_map[name] = sanitize_metric_name(name, metric_name_map)

        # Load seed & experimental trials
        value_type = str(settings.get("Parameter Value Type") or "Planned")
        seed_obj_names = [o.name for o in objectives if o.name in seed_obj_cols]
        seed_trials = (
            load_seed_trials(
                seed_path,
                planner_params=planner_params,
                ares_params=ares_params,
                objective_names=seed_obj_names or [o.name for o in objectives],
                outcome_constraint_metrics=outcome_constraint_metrics,
                implicit_engine=implicit_engine,
            )
            if seed_path and str(seed_path).strip()
            else []
        )
        exp_trials = extract_experimental_trials(
            request,
            ares_params=ares_params,
            planner_params=planner_params,
            value_type=value_type,
            required_outcome_names=[o.name for o in objectives] if (request.analysis_data or []) else None,
        )

        # Include any extra tracking metrics found in experimental trials in metric_name_map
        for trial in exp_trials:
            for k in trial.outcomes:
                if k not in metric_name_map:
                    metric_name_map[k] = sanitize_metric_name(k, metric_name_map)

        meta = request.request_metadata
        batch_size = max(1, int(request.batch_size or 1))
        output_dir = self._resolve_output_dir(request, settings)

        return PlanningContext(
            request=request,
            settings=settings,
            campaign_name=meta.campaign_name or "ares_campaign",
            campaign_id=meta.campaign_id or meta.campaign_start_time or "default",
            ares_params=ares_params,
            planner_params=planner_params,
            implicit_engine=implicit_engine,
            parameter_constraints=all_constraints,
            objectives=objectives,
            objective_expression=obj_expr,
            outcome_constraints=outcome_constraints,
            trials=[*seed_trials, *exp_trials],
            n_experimental_trials=len(request.analysis_data or []),
            batch_size=batch_size,
            output_dir=output_dir,
            metric_name_map=metric_name_map,
            warnings=warning_msgs,
        )

    def _apply_initial_values(
        self,
        ctx: PlanningContext,
        proposed_ares_arms: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        if ctx.n_experimental_trials != 0 or not proposed_ares_arms:
            return proposed_ares_arms
        explicit_inits = {
            spec.name: spec.cast_value(spec.initial_value)
            for spec in ctx.ares_params
            if spec.initial_value is not None
        }
        if not explicit_inits:
            return proposed_ares_arms

        first_arm = dict(proposed_ares_arms[0])
        planner_names = set(ctx.planner_param_names)
        # Override explicit planner parameters first
        for name, val in explicit_inits.items():
            if name in planner_names:
                first_arm[name] = val
        # Recompute implicit parameters from updated planner parameters
        recomputed, warnings_list = ctx.implicit_engine.expand_to_ares(
            {n: first_arm[n] for n in ctx.planner_param_names}, ctx.ares_params
        )
        first_arm.update(recomputed)
        ctx.warnings.extend(warnings_list)
        # Finally apply explicit initial overrides targeting implicit parameters directly
        for name, val in explicit_inits.items():
            if name not in planner_names:
                first_arm[name] = val

        updated = list(proposed_ares_arms)
        updated[0] = first_arm
        return updated

    def _export_artifacts(
        self,
        client: Client,
        ctx: PlanningContext,
    ) -> dict[str, Any]:
        """Export JSON snapshot, tabular summaries, and optional Ax Plotly diagnostic cards."""
        diagnostic_figures: dict[str, Any] = {}
        save_diagnostics = bool(ctx.settings.get("Save Ax Diagnostics", False))
        need_diagnostics = save_diagnostics or bool(self._post_plan_observers)

        if ctx.output_dir is not None:
            client.save_to_json_file(str(ctx.output_dir / "ax_client_snapshot.json"))
            if ctx.trials:
                summary_df = client.summarize()
                summary_df.to_csv(ctx.output_dir / "trials_summary.csv", index=False)
                summary_df.to_excel(ctx.output_dir / "trials_summary.xlsx", index=False)

        if need_diagnostics and sum(1 for t in ctx.trials if t.status == "COMPLETED") >= 3:
            try:
                from ax.analysis.plotly.plotly_analysis import PlotlyAnalysisCard

                cards = client.compute_analyses(display=False)
                for idx, card in enumerate(cards):
                    for sub_card in getattr(card, "flatten", lambda: [card])():
                        if isinstance(sub_card, PlotlyAnalysisCard):
                            fig = sub_card.get_figure()
                            title = getattr(sub_card, "title", None) or f"analysis_{idx}"
                            key = str(title)
                            diagnostic_figures[key] = fig
                            if save_diagnostics and ctx.output_dir is not None:
                                safe_name = re.sub(r"[^0-9A-Za-z._-]+", "_", key).strip("_") or f"card_{idx}"
                                fig.write_html(str(ctx.output_dir / f"ax_diag_{safe_name}.html"))
            except Exception as exc:
                ctx.warnings.append(f"Ax diagnostic analysis generation skipped: {exc}")

        return diagnostic_figures

    def _capture_ax_logs(self) -> tuple[io.StringIO, logging.Handler, logging.Logger, list[logging.Handler], bool]:
        ax_logger = logging.getLogger("ax")
        orig_handlers = list(ax_logger.handlers)
        orig_propagate = ax_logger.propagate
        buf = io.StringIO()
        handler = logging.StreamHandler(buf)
        ax_logger.handlers = [handler]
        ax_logger.propagate = False
        ax_logger.setLevel(logging.INFO)
        return buf, handler, ax_logger, orig_handlers, orig_propagate

    def _restore_ax_logs(
        self,
        buf: io.StringIO,
        handler: logging.Handler,
        ax_logger: logging.Logger,
        orig_handlers: list[logging.Handler],
        orig_propagate: bool,
        verbose: bool,
    ) -> None:
        captured = buf.getvalue().strip()
        if verbose and captured:
            print("\n~~~ Begin Ax Logs ~~~")
            print("\t" + captured.replace("\n", "\n\t"))
            print("~~~ End Ax Logs ~~~\n")
        ax_logger.removeHandler(handler)
        ax_logger.handlers = orig_handlers
        ax_logger.propagate = orig_propagate
        buf.close()

    def call_planner(self, request: PlanRequest) -> list[Plan]:
        """Execute a single stateless PyAres planning request and return a list of Plans."""
        start = datetime.now()
        try:
            ctx = self._build_context(request)
        except Exception as exc:
            traceback.print_exc()
            return [
                Plan(
                    planned_parameters=[],
                    outcome=Outcome.FAILURE,
                    error_string=f"Failed to configure Ax planning request: {exc}",
                )
            ]

        verbose = bool(ctx.settings.get("Verbose Output", True))
        if verbose:
            if ctx.batch_size == 1:
                print(f"--- Planning Trial #{ctx.n_experimental_trials} ({self.name}) ---")
            else:
                end_idx = ctx.n_experimental_trials + ctx.batch_size - 1
                print(
                    f"--- Planning Trials #{ctx.n_experimental_trials}-#{end_idx} "
                    f"(batch_size={ctx.batch_size}, {self.name}) ---"
                )

        # Short-circuit Trial 0 when batch_size == 1 and ALL ARES parameters have initial_value
        all_initialized = (
            ctx.n_experimental_trials == 0
            and ctx.batch_size == 1
            and all(spec.initial_value is not None for spec in ctx.ares_params)
        )
        if all_initialized:
            arm = {spec.name: spec.cast_value(spec.initial_value) for spec in ctx.ares_params}
            proposed_ares_arms = [arm]
            diagnostic_figures: dict[str, Any] = {}
            obj_status = ObjectiveStatus.OBJECTIVE_STATUS_UNSPECIFIED
            stop_reason = None
        else:
            buf, handler, ax_logger, orig_handlers, orig_propagate = self._capture_ax_logs()
            try:
                client = self.create_client(ctx)
                self.configure_experiment(client, ctx)
                self.configure_optimization(client, ctx)
                self.configure_generation_strategy(client, ctx)
                self.attach_historical_trials(client, ctx)
                raw_arms = self.generate_trials(client, ctx)

                proposed_ares_arms = []
                for arm in raw_arms:
                    expanded, bound_warnings = ctx.implicit_engine.expand_to_ares(arm, ctx.ares_params)
                    proposed_ares_arms.append(expanded)
                    ctx.warnings.extend(bound_warnings)

                proposed_ares_arms = self._apply_initial_values(ctx, proposed_ares_arms)
                diagnostic_figures = self._export_artifacts(client, ctx)
            except Exception as exc:
                traceback.print_exc()
                return [
                    Plan(
                        planned_parameters=[],
                        outcome=Outcome.FAILURE,
                        error_string=f"Ax planning failed: {exc}",
                    )
                ]
            finally:
                self._restore_ax_logs(buf, handler, ax_logger, orig_handlers, orig_propagate, verbose)

            init_budget = self.estimate_init_budget(ctx)
            obj_status, stop_reason = evaluate_stopping_criteria(ctx, init_budget_completed=init_budget)

        for msg in ctx.warnings:
            print(f"[WARNING] {msg}")

        if verbose:
            if stop_reason:
                print(f"[STOPPING] {stop_reason}")
            print("Proposed test condition(s):")
            for offset, arm in enumerate(proposed_ares_arms):
                label = ctx.n_experimental_trials + offset
                print(f"  Trial #{label}: {arm}")
            elapsed = (datetime.now() - start).total_seconds()
            print(f"--- Finished planning in {elapsed:.3f}s ---")

        for observer in self._post_plan_observers:
            try:
                observer(ctx, proposed_ares_arms, diagnostic_figures)
            except Exception as exc:
                print(f"[WARNING] Post-plan observer failed: {exc}")

        plans: list[Plan] = []
        for arm in proposed_ares_arms:
            param_list = [
                PlannedParameter(parameter_name=k, parameter_value=v)
                for k, v in arm.items()
            ]
            plans.append(
                Plan(
                    planned_parameters=param_list,
                    outcome=Outcome.SUCCESS,
                    objective_status=obj_status,
                )
            )
        return plans
