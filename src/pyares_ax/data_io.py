"""Seed file loading and PyAres PlanRequest trial history extraction."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PyAres import PlanRequest, PlanStatusCode

from .implicit import ImplicitConstraintEngine
from .models import ParameterSpec, TrialRecord, TrialStatus, to_python_scalar


def _is_finite_number(val: Any) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        return math.isfinite(float(to_python_scalar(val)))
    except (TypeError, ValueError):
        return False


def _pick_history_value(
    planned: Any,
    achieved: Any,
    value_type: str,
    param_name: str,
    trial_idx: int,
) -> Any:
    """Select planned or achieved value from a ParameterHistoryItem, with safe fallback."""
    if value_type == "Achieved":
        if achieved is not None and not (isinstance(achieved, list) and len(achieved) == 0):
            return achieved
        warnings.warn(
            f"Trial {trial_idx} parameter '{param_name}' missing 'Achieved' value; "
            "falling back to 'Planned' value.",
            stacklevel=2,
        )
    return planned


def extract_experimental_trials(
    request: PlanRequest,
    ares_params: Sequence[ParameterSpec],
    planner_params: Sequence[ParameterSpec],
    value_type: str = "Planned",
    required_outcome_names: Sequence[str] | None = None,
) -> list[TrialRecord]:
    """Extract normalized TrialRecords from `request.analysis_data` and parameter histories.

    Never accesses the deprecated `request.analysis_results` property.
    """
    if value_type not in ("Planned", "Achieved"):
        raise ValueError(f"Parameter Value Type must be 'Planned' or 'Achieved', got '{value_type}'.")

    analysis_entries = request.analysis_data or []
    n_trials = len(analysis_entries)
    if n_trials == 0:
        return []

    req_param_map = {p.name: p for p in request.parameters}
    planner_names = [p.name for p in planner_params]
    spec_map = {p.name: p for p in ares_params}
    status_codes = list(request.previous_plan_status_codes or [])
    required_set = set(required_outcome_names or [])

    trials: list[TrialRecord] = []
    for idx in range(n_trials):
        params_dict: dict[str, Any] = {}
        missing_param = False
        for p_name in planner_names:
            req_param = req_param_map.get(p_name)
            if req_param is None or idx >= len(req_param.param_history):
                missing_param = True
                break
            hist = req_param.param_history[idx]
            raw_val = _pick_history_value(hist.planned_value, hist.achieved_value, value_type, p_name, idx)
            if raw_val is None or (isinstance(raw_val, list) and len(raw_val) == 0):
                missing_param = True
                break
            params_dict[p_name] = spec_map[p_name].cast_value(raw_val)

        if missing_param:
            continue

        # Determine trial status from ARES status codes + objective values
        status: TrialStatus = "COMPLETED"
        if idx < len(status_codes):
            code = status_codes[idx]
            if code == PlanStatusCode.PLAN_UNACHIEVABLE:
                status = "ABANDONED"
            elif code == PlanStatusCode.PLAN_FAILED:
                status = "FAILED"

        outcomes: dict[str, float] = {}
        entry = analysis_entries[idx]
        for obj in entry.analysis_objectives or []:
            if _is_finite_number(obj.objective_value):
                outcomes[obj.objective_name] = float(to_python_scalar(obj.objective_value))

        if status == "COMPLETED":
            if len(outcomes) == 0:
                status = "FAILED"
            elif required_set and not required_set.issubset(outcomes.keys()):
                status = "FAILED"

        trials.append(
            TrialRecord(
                parameters=params_dict,
                outcomes=outcomes if status == "COMPLETED" else {},
                status=status,
                is_seed=False,
            )
        )

    return trials


def _read_seed_dataframe(seed_path: Path) -> pd.DataFrame:
    ext = seed_path.suffix.lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(seed_path)
    if ext == ".csv":
        return pd.read_csv(seed_path)
    raise ValueError(
        f"Unsupported seed data file extension '{seed_path.suffix}'. "
        "Supported formats are .csv, .xlsx, and .xls."
    )


def discover_seed_objective_columns(
    seed_path_str: str | None,
    ares_param_names: Sequence[str],
) -> list[str]:
    """Peek at a seed data file's columns to discover non-parameter numeric outcome columns."""
    if not seed_path_str or not str(seed_path_str).strip():
        return []
    path = Path(str(seed_path_str).strip()).expanduser()
    if not path.is_file():
        return []
    df = _read_seed_dataframe(path)
    ignored = set(ares_param_names) | {"index", "Index", "iteration", "Iteration", "status", "Status"}
    discovered: list[str] = []
    for col in df.columns:
        if col in ignored:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            discovered.append(str(col))
    return discovered


def load_seed_trials(
    seed_path_str: str | None,
    planner_params: Sequence[ParameterSpec],
    ares_params: Sequence[ParameterSpec],
    objective_names: Sequence[str],
    outcome_constraint_metrics: Sequence[str] = (),
    implicit_engine: ImplicitConstraintEngine | None = None,
) -> list[TrialRecord]:
    """Load historical seed trials from a .csv, .xlsx, or .xls file."""
    if not seed_path_str or not str(seed_path_str).strip():
        return []

    path = Path(str(seed_path_str).strip()).expanduser()
    if not path.is_file():
        warnings.warn(
            f"Seed data path '{seed_path_str}' does not exist or is not a file. Seed data ignored.",
            stacklevel=2,
        )
        return []

    df = _read_seed_dataframe(path)
    planner_names = [p.name for p in planner_params]
    missing_params = [name for name in planner_names if name not in df.columns]
    if missing_params:
        raise ValueError(
            f"Seed data file '{path.name}' is missing required planner parameter columns: {missing_params}. "
            f"Available columns: {list(df.columns)}"
        )

    target_metrics = list(dict.fromkeys([*objective_names, *outcome_constraint_metrics]))
    missing_objs = [name for name in objective_names if name not in df.columns]
    if missing_objs:
        raise ValueError(
            f"Seed data file '{path.name}' is missing required objective columns: {missing_objs}. "
            f"Available columns: {list(df.columns)}"
        )

    known_cols = set(planner_names) | set(target_metrics) | {p.name for p in ares_params} | {
        "index",
        "Index",
        "iteration",
        "Iteration",
        "status",
        "Status",
    }
    extra_cols = [c for c in df.columns if c not in known_cols]
    if extra_cols:
        warnings.warn(
            f"Extra columns in seed data file '{path.name}' will be ignored: {extra_cols}",
            stacklevel=2,
        )

    spec_map = {p.name: p for p in planner_params}
    trials: list[TrialRecord] = []

    for _, row in df.iterrows():
        params_dict: dict[str, Any] = {}
        invalid_param = False
        for p_name in planner_names:
            val = row[p_name]
            if pd.isna(val):
                invalid_param = True
                break
            params_dict[p_name] = spec_map[p_name].cast_value(val)
        if invalid_param:
            continue

        raw_status = str(row["status"]).strip().upper() if "status" in df.columns and not pd.isna(row["status"]) else (
            str(row["Status"]).strip().upper() if "Status" in df.columns and not pd.isna(row["Status"]) else "COMPLETED"
        )
        status: TrialStatus = raw_status if raw_status in ("COMPLETED", "FAILED", "ABANDONED") else "COMPLETED"

        outcomes: dict[str, float] = {}
        for col in target_metrics:
            if col not in df.columns:
                continue
            val = row[col]
            if _is_finite_number(val):
                outcomes[col] = float(to_python_scalar(val))

        if status == "COMPLETED" and not all(name in outcomes for name in objective_names):
            status = "FAILED"

        trials.append(
            TrialRecord(
                parameters=params_dict,
                outcomes=outcomes if status == "COMPLETED" else {},
                status=status,
                is_seed=True,
            )
        )

    return trials
