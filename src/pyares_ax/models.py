"""Typed per-request data models for pyares_ax planners."""

from __future__ import annotations

import keyword
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping

import numpy as np
from ax.api.configs import ChoiceParameterConfig, RangeParameterConfig
from PyAres import AresDataType, PlanRequest

if TYPE_CHECKING:
    from .implicit import ImplicitConstraintEngine

TrialStatus = Literal["COMPLETED", "FAILED", "ABANDONED"]
ScalingType = Literal["linear", "log"]

_NUMERIC_TYPES = frozenset({AresDataType.NUMBER, AresDataType.FLOAT, AresDataType.INT})
_INVALID_IDENT_RE = re.compile(r"[^0-9a-zA-Z_]+")


def is_numeric_ares_type(ares_type: AresDataType) -> bool:
    """Return True if the ARES data type represents a numeric value."""
    return ares_type in _NUMERIC_TYPES


def to_python_scalar(value: Any) -> Any:
    """Convert NumPy scalar types to native Python primitives."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def sanitize_metric_name(name: str, existing: Mapping[str, str] | None = None) -> str:
    """Map an arbitrary ARES metric name to a valid, non-keyword Ax identifier."""
    candidate = _INVALID_IDENT_RE.sub("_", name.strip()).strip("_")
    if not candidate:
        candidate = "metric"
    if candidate[0].isdigit():
        candidate = f"m_{candidate}"
    if keyword.iskeyword(candidate):
        candidate = f"{candidate}_metric"

    taken = set(existing.values()) if existing else set()
    if candidate not in taken:
        return candidate

    idx = 2
    while f"{candidate}_{idx}" in taken:
        idx += 1
    return f"{candidate}_{idx}"


@dataclass(frozen=True)
class ParameterSpec:
    """Normalized parameter specification bridging PyAres and Ax 1.4+."""

    name: str
    ares_type: AresDataType
    bounds: tuple[float, float] | None = None
    initial_value: Any = None
    scaling: ScalingType = "linear"
    step_size: float | int | None = None
    choices: list[Any] | None = None
    is_ordered: bool | None = None
    is_implicit: bool = False

    def __post_init__(self) -> None:
        if self.scaling not in ("linear", "log"):
            raise ValueError(
                f"Parameter '{self.name}' has invalid scaling '{self.scaling}'. "
                "Expected 'linear' or 'log'."
            )
        if self.step_size is not None and self.step_size <= 0:
            raise ValueError(
                f"Parameter '{self.name}' step_size must be positive, got {self.step_size}."
            )

    @property
    def is_numeric(self) -> bool:
        return is_numeric_ares_type(self.ares_type)

    def to_ax_config(self) -> RangeParameterConfig | ChoiceParameterConfig:
        """Convert this specification into an Ax 1.4+ parameter config."""
        if self.ares_type in (AresDataType.NUMBER, AresDataType.FLOAT):
            if self.choices is not None:
                if len(self.choices) == 0:
                    raise ValueError(f"Parameter '{self.name}' choices list cannot be empty.")
                return ChoiceParameterConfig(
                    name=self.name,
                    parameter_type="float",
                    values=[float(v) for v in self.choices],
                    is_ordered=True if self.is_ordered is None else bool(self.is_ordered),
                    log_scale=True if self.scaling == "log" else None,
                )
            self._require_valid_bounds()
            assert self.bounds is not None
            return RangeParameterConfig(
                name=self.name,
                parameter_type="float",
                bounds=(float(self.bounds[0]), float(self.bounds[1])),
                step_size=float(self.step_size) if self.step_size is not None else None,
                scaling=self.scaling,
            )

        if self.ares_type == AresDataType.INT:
            if self.choices is not None:
                if len(self.choices) == 0:
                    raise ValueError(f"Parameter '{self.name}' choices list cannot be empty.")
                return ChoiceParameterConfig(
                    name=self.name,
                    parameter_type="int",
                    values=[int(round(float(v))) for v in self.choices],
                    is_ordered=True if self.is_ordered is None else bool(self.is_ordered),
                    log_scale=True if self.scaling == "log" else None,
                )
            self._require_valid_bounds()
            assert self.bounds is not None
            lo = int(round(float(self.bounds[0])))
            hi = int(round(float(self.bounds[1])))
            if lo >= hi:
                raise ValueError(
                    f"INT parameter '{self.name}' must have lower bound < upper bound, got ({lo}, {hi})."
                )
            step = float(int(round(self.step_size))) if self.step_size is not None else None
            return RangeParameterConfig(
                name=self.name,
                parameter_type="int",
                bounds=(lo, hi),
                step_size=step,
                scaling=self.scaling,
            )

        if self.ares_type == AresDataType.BOOLEAN:
            return ChoiceParameterConfig(
                name=self.name,
                parameter_type="bool",
                values=[False, True],
                is_ordered=True,
            )

        if self.ares_type == AresDataType.STRING:
            if not self.choices:
                raise ValueError(
                    f"STRING parameter '{self.name}' requires explicit choices in 'Parameter Overrides'."
                )
            return ChoiceParameterConfig(
                name=self.name,
                parameter_type="str",
                values=[str(v) for v in self.choices],
                is_ordered=bool(self.is_ordered) if self.is_ordered is not None else False,
            )

        raise ValueError(
            f"Unsupported ARES parameter type '{self.ares_type}' for parameter '{self.name}'."
        )

    def cast_value(self, value: Any) -> Any:
        """Cast an Ax/NumPy value to a native Python value matching `ares_type`."""
        raw = to_python_scalar(value)
        if self.ares_type in (AresDataType.NUMBER, AresDataType.FLOAT):
            return float(raw)
        if self.ares_type == AresDataType.INT:
            return int(round(float(raw)))
        if self.ares_type == AresDataType.BOOLEAN:
            if isinstance(raw, str):
                lowered = raw.strip().lower()
                if lowered in ("true", "1", "yes"):
                    return True
                if lowered in ("false", "0", "no"):
                    return False
                raise ValueError(f"Cannot convert string '{raw}' to bool for parameter '{self.name}'.")
            return bool(raw)
        if self.ares_type == AresDataType.STRING:
            return str(raw)
        return raw

    def _require_valid_bounds(self) -> None:
        if self.bounds is None or len(self.bounds) != 2:
            raise ValueError(f"Numeric parameter '{self.name}' requires finite (min, max) bounds.")
        lo, hi = float(self.bounds[0]), float(self.bounds[1])
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(
                f"Numeric parameter '{self.name}' bounds must be finite, got ({lo}, {hi})."
            )
        if lo >= hi:
            raise ValueError(
                f"Numeric parameter '{self.name}' must have min < max, got ({lo}, {hi})."
            )
        if self.scaling == "log" and lo <= 0:
            raise ValueError(
                f"Log-scaled parameter '{self.name}' must have strictly positive lower bound, got {lo}."
            )


@dataclass(frozen=True)
class ObjectiveSpec:
    """Normalized optimization objective definition."""

    name: str
    minimize: bool = False
    target_threshold: float | None = None


@dataclass(frozen=True)
class TrialRecord:
    """Normalized historical or seed trial record."""

    parameters: dict[str, Any]
    outcomes: dict[str, float] = field(default_factory=dict)
    status: TrialStatus = "COMPLETED"
    is_seed: bool = False


@dataclass
class PlanningContext:
    """Immutable per-request state passed through AxPlannerBase hooks."""

    request: PlanRequest
    settings: dict[str, Any]
    campaign_name: str
    campaign_id: str
    ares_params: list[ParameterSpec]
    planner_params: list[ParameterSpec]
    implicit_engine: ImplicitConstraintEngine
    parameter_constraints: list[str]
    objectives: list[ObjectiveSpec]
    objective_expression: str
    outcome_constraints: list[str]
    trials: list[TrialRecord]
    n_experimental_trials: int
    batch_size: int
    output_dir: Path | None = None
    metric_name_map: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    @property
    def ares_param_names(self) -> list[str]:
        return [p.name for p in self.ares_params]

    @property
    def planner_param_names(self) -> list[str]:
        return [p.name for p in self.planner_params]

    @property
    def objective_names(self) -> list[str]:
        return [o.name for o in self.objectives]

    def to_ax_metric_name(self, raw_name: str) -> str:
        return self.metric_name_map.get(raw_name, raw_name)

    def from_ax_metric_name(self, ax_name: str) -> str:
        for raw, mapped in self.metric_name_map.items():
            if mapped == ax_name:
                return raw
        return ax_name
