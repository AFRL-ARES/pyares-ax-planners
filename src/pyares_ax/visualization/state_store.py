"""Thread-safe shared campaign visualization state store for Bokeh and Plotly visualizers."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..math_utils import (
    build_minimization_matrix,
    calc_2d_pareto_indices,
    calc_nd_pareto_indices,
    compute_hypervolume_history,
    normalize_parameter_value,
)
from ..models import ObjectiveSpec, ParameterSpec, PlanningContext, TrialRecord


@dataclass(frozen=True)
class CampaignVisualizationSnapshot:
    """Immutable snapshot of a campaign's completed trials, pending planned arms, and metadata."""

    campaign_id: str
    campaign_name: str
    param_specs: tuple[ParameterSpec, ...] = ()
    objective_specs: tuple[ObjectiveSpec, ...] = ()
    completed_trials: tuple[TrialRecord, ...] = ()
    pending_arms: tuple[dict[str, Any], ...] = ()
    ax_diagnostic_figures: dict[str, Any] = field(default_factory=dict)


class CampaignVisualizationStore:
    """Thread-safe store bridging `AxPlannerBase` with Bokeh and PyAres `AresVisualizerService`.

    Caches the latest pending planned arms proposed by `Plan()` so ARES OS's
    `Plan -> Execute -> Analyze -> Visualize` loop can immediately render
    Iteration 0 and the final campaign iteration without a 1-trial lag.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = CampaignVisualizationSnapshot(campaign_id="", campaign_name="")

    def update_from_plan(
        self,
        ctx: PlanningContext,
        proposed_ares_arms: Sequence[Mapping[str, Any]],
        diagnostic_figures: Mapping[str, Any] | None = None,
    ) -> CampaignVisualizationSnapshot:
        """Record completed trials, newly proposed pending arms, and optional Ax figures."""
        completed = tuple(t for t in ctx.trials if t.status == "COMPLETED")
        pending = tuple(dict(arm) for arm in proposed_ares_arms)
        figs = dict(diagnostic_figures or {})
        snapshot = CampaignVisualizationSnapshot(
            campaign_id=ctx.campaign_id,
            campaign_name=ctx.campaign_name,
            param_specs=tuple(ctx.ares_params),
            objective_specs=tuple(ctx.objectives),
            completed_trials=completed,
            pending_arms=pending,
            ax_diagnostic_figures=figs,
        )
        with self._lock:
            self._snapshot = snapshot
        return snapshot

    def get_snapshot(self) -> CampaignVisualizationSnapshot:
        with self._lock:
            return self._snapshot

    def resolve_dataframe(
        self,
        incoming_points: Sequence[Any] | None = None,
    ) -> tuple[pd.DataFrame, list[ParameterSpec], list[ObjectiveSpec]]:
        """Build a unified dataframe combining completed trials, pending arms, and optional incoming points.

        `incoming_points` accepts `PyAres.Visualizers.VisualizationDataPoint` objects (or any object
        with `.index` and `.values` attributes) sent by ARES OS during the `Visualize` phase.
        """
        snap = self.get_snapshot()
        param_specs = list(snap.param_specs)
        param_names = [p.name for p in param_specs]
        obj_specs = list(snap.objective_specs)
        obj_names = [o.name for o in obj_specs]

        rows: list[dict[str, Any]] = []
        # 1. Completed trials already observed by the planner
        for idx, trial in enumerate(snap.completed_trials):
            row: dict[str, Any] = {"iteration": idx + 1, "is_pending": False}
            for p_name in param_names:
                row[p_name] = trial.parameters.get(p_name)
            for o_name in obj_names:
                row[o_name] = trial.outcomes.get(o_name, np.nan)
            rows.append(row)

        # 2. Pending planned arms proposed for the current/next batch
        base_idx = len(snap.completed_trials)
        for offset, arm in enumerate(snap.pending_arms):
            row = {"iteration": base_idx + offset + 1, "is_pending": True}
            for p_name in param_names:
                row[p_name] = arm.get(p_name)
            for o_name in obj_names:
                row[o_name] = np.nan
            rows.append(row)

        # 3. Merge optional incoming VisualizationDataPoint values from ARES OS Visualize phase
        if incoming_points:
            # Map positional optional keys like objective_1 -> first objective name if not directly matched
            positional_map = {
                f"objective_{i + 1}": o_name for i, o_name in enumerate(obj_names)
            }
            for pt in incoming_points:
                pt_idx = int(getattr(pt, "index", -1))
                pt_vals = dict(getattr(pt, "values", {}) or {})
                if pt_idx < 0:
                    continue
                while len(rows) <= pt_idx:
                    rows.append({"iteration": len(rows) + 1, "is_pending": False})
                target = rows[pt_idx]
                for key, val in pt_vals.items():
                    if val is None:
                        continue
                    mapped_key = key
                    if key not in obj_names and key in positional_map:
                        mapped_key = positional_map[key]
                    elif key == "x_objective" and len(obj_names) >= 1:
                        mapped_key = obj_names[0]
                    elif key == "y_objective" and len(obj_names) >= 2:
                        mapped_key = obj_names[1]
                    if mapped_key in obj_names:
                        target[mapped_key] = float(val)
                        target["is_pending"] = False
                    elif mapped_key in param_names:
                        target[mapped_key] = val

        # Filter out pending rows that still have no outcomes only when explicitly computing metrics
        df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=["iteration", "is_pending", *param_names, *obj_names])
        return df, param_specs, obj_specs

    def compute_normalized_table(
        self,
        incoming_points: Sequence[Any] | None = None,
    ) -> dict[str, list[Any]]:
        """Transform resolved campaign data into normalized plot columns (mixed-type safe)."""
        df, param_specs, obj_specs = self.resolve_dataframe(incoming_points)
        completed_df = df[~df["is_pending"]].copy() if "is_pending" in df.columns and len(df) > 0 else df.copy()
        if len(completed_df) == 0:
            return {"iteration": []}

        iterations = [int(v) for v in completed_df["iteration"].tolist()]
        data: dict[str, list[Any]] = {"iteration": iterations}

        for spec in param_specs:
            raw_vals = completed_df[spec.name].tolist() if spec.name in completed_df.columns else [None] * len(completed_df)
            data[f"{spec.name}_raw"] = raw_vals
            data[f"{spec.name}_norm"] = [normalize_parameter_value(spec, v) for v in raw_vals]

        for obj in obj_specs:
            series = pd.to_numeric(completed_df[obj.name], errors="coerce") if obj.name in completed_df.columns else pd.Series([np.nan] * len(completed_df))
            data[f"{obj.name}_raw"] = series.tolist()
            finite = series.dropna()
            if len(finite) == 0:
                data[f"{obj.name}_norm"] = [np.nan] * len(series)
                data[f"{obj.name}_best_raw"] = [np.nan] * len(series)
                data[f"{obj.name}_best_norm"] = [np.nan] * len(series)
                continue
            r_min, r_max = float(finite.min()), float(finite.max())
            denom = r_max - r_min
            if denom == 0.0:
                data[f"{obj.name}_norm"] = [0.5 if pd.notna(v) else np.nan for v in series]
            else:
                data[f"{obj.name}_norm"] = [
                    float((v - r_min) / denom) if pd.notna(v) else np.nan for v in series
                ]
            best_series = series.cummin() if obj.minimize else series.cummax()
            data[f"{obj.name}_best_raw"] = best_series.tolist()
            if denom == 0.0:
                data[f"{obj.name}_best_norm"] = [0.5 if pd.notna(v) else np.nan for v in best_series]
            else:
                data[f"{obj.name}_best_norm"] = [
                    float((v - r_min) / denom) if pd.notna(v) else np.nan for v in best_series
                ]

        return data

    def compute_pareto_and_hv(
        self,
        data: Mapping[str, Sequence[Any]],
        obj_specs: Sequence[ObjectiveSpec],
        x_resp: str,
        y_resp: str,
    ) -> tuple[list[int], list[int], list[float]]:
        """Compute 2D Pareto indices, N-D Pareto indices, and cumulative hypervolume history."""
        if not data or not data.get("iteration") or not obj_specs:
            return [], [], []
        n_rows = len(data["iteration"])
        obj_map = {o.name: o for o in obj_specs}
        x_vals = np.array(data.get(f"{x_resp}_raw", [np.nan] * n_rows), dtype=float)
        y_vals = np.array(data.get(f"{y_resp}_raw", [np.nan] * n_rows), dtype=float)
        p2d_idx = calc_2d_pareto_indices(
            x_vals,
            y_vals,
            x_minimize=obj_map[x_resp].minimize if x_resp in obj_map else False,
            y_minimize=obj_map[y_resp].minimize if y_resp in obj_map else False,
        )

        outcome_rows = [
            {o.name: float(data[f"{o.name}_raw"][i]) for o in obj_specs if f"{o.name}_raw" in data}
            for i in range(n_rows)
        ]
        m_min = build_minimization_matrix(outcome_rows, obj_specs, normalize=False)
        pnd_idx = calc_nd_pareto_indices(m_min)
        hv_history = compute_hypervolume_history(outcome_rows, obj_specs)
        return p2d_idx, pnd_idx, hv_history
