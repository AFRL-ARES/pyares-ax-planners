"""Shared Pareto, hypervolume, and mixed-type normalization utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .models import ObjectiveSpec, ParameterSpec


def normalize_parameter_value(spec: ParameterSpec, value: Any) -> float:
    """Map a numeric, boolean, or categorical parameter value into [0, 1]."""
    if value is None:
        return 0.5
    if spec.ares_type.name == "BOOLEAN":
        return 1.0 if bool(value) else 0.0
    if spec.choices is not None and (not spec.is_numeric or spec.bounds is None):
        choices = list(spec.choices)
        if len(choices) <= 1:
            return 0.5
        try:
            idx = choices.index(value)
        except ValueError:
            str_choices = [str(c) for c in choices]
            idx = str_choices.index(str(value)) if str(value) in str_choices else 0
        return float(idx) / float(len(choices) - 1)
    if spec.bounds is not None:
        lo, hi = float(spec.bounds[0]), float(spec.bounds[1])
        denom = hi - lo
        if denom == 0.0:
            return 0.5
        if spec.scaling == "log" and lo > 0 and float(value) > 0:
            return float((np.log10(float(value)) - np.log10(lo)) / (np.log10(hi) - np.log10(lo)))
        return float((float(value) - lo) / denom)
    return 0.5


def calc_2d_pareto_indices(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    x_minimize: bool,
    y_minimize: bool,
) -> list[int]:
    """Return sorted indices of non-dominated points for a 2D objective projection."""
    if len(x_vals) == 0:
        return []
    valid = np.isfinite(x_vals) & np.isfinite(y_vals)
    valid_idx = np.where(valid)[0]
    if len(valid_idx) == 0:
        return []

    x_m = x_vals[valid_idx] if x_minimize else -x_vals[valid_idx]
    y_m = y_vals[valid_idx] if y_minimize else -y_vals[valid_idx]

    nd_local: list[int] = []
    for i in range(len(valid_idx)):
        dominated = any(
            (x_m[j] <= x_m[i] and y_m[j] <= y_m[i])
            and (x_m[j] < x_m[i] or y_m[j] < y_m[i])
            for j in range(len(valid_idx))
            if j != i
        )
        if not dominated:
            nd_local.append(i)

    order = np.argsort(x_m[nd_local])
    return [int(valid_idx[nd_local[k]]) for k in order]


def calc_nd_pareto_indices(
    matrix_min: np.ndarray,
) -> list[int]:
    """Return non-dominated row indices in standard minimization space (shape N x D)."""
    if matrix_min.size == 0 or len(matrix_min) == 0:
        return []
    valid_mask = np.all(np.isfinite(matrix_min), axis=1)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) == 0:
        return []

    m = matrix_min[valid_idx]
    nd_local: list[int] = []
    for i in range(len(m)):
        dominated = any(
            np.all(m[j] <= m[i]) and np.any(m[j] < m[i])
            for j in range(len(m))
            if j != i
        )
        if not dominated:
            nd_local.append(i)
    return [int(valid_idx[k]) for k in nd_local]


def calc_hypervolume(points_min: np.ndarray, ref_point: np.ndarray) -> float:
    """Compute exact N-dimensional dominated hypervolume in minimization space."""
    if points_min.size == 0 or len(points_min) == 0:
        return 0.0

    # Keep only points strictly dominating the reference point
    mask = np.all(points_min < ref_point, axis=1)
    pts = points_min[mask]
    if len(pts) == 0:
        return 0.0

    dim = pts.shape[1]
    if dim == 1:
        return max(0.0, float(ref_point[0] - np.min(pts[:, 0])))

    if dim == 2:
        pts_sorted = pts[np.argsort(pts[:, 0])]
        hv = 0.0
        last_y = float(ref_point[1])
        for p in pts_sorted:
            if p[1] < last_y:
                hv += (float(ref_point[0]) - float(p[0])) * (last_y - float(p[1]))
                last_y = float(p[1])
        return hv

    pts_sorted = pts[np.argsort(pts[:, 0])]
    hv = 0.0
    n = len(pts_sorted)
    for i in range(n):
        width = (
            float(ref_point[0] - pts_sorted[i, 0])
            if i == n - 1
            else float(pts_sorted[i + 1, 0] - pts_sorted[i, 0])
        )
        if width > 0.0:
            hv += width * calc_hypervolume(pts_sorted[: i + 1, 1:], ref_point[1:])
    return hv


def build_minimization_matrix(
    rows: Sequence[dict[str, float]],
    objectives: Sequence[ObjectiveSpec],
    normalize: bool = True,
) -> np.ndarray:
    """Convert outcome dicts to an (N, D) array in minimization space (optionally [0, 1] normalized)."""
    if not rows or not objectives:
        return np.empty((0, len(objectives)), dtype=float)

    cols: list[np.ndarray] = []
    for obj in objectives:
        raw = np.array([float(r.get(obj.name, np.nan)) for r in rows], dtype=float)
        if normalize:
            finite = raw[np.isfinite(raw)]
            if len(finite) == 0:
                norm = np.full_like(raw, np.nan)
            else:
                lo, hi = float(np.min(finite)), float(np.max(finite))
                denom = hi - lo
                norm = (raw - lo) / denom if denom > 0.0 else np.full_like(raw, 0.5)
            cols.append(norm if obj.minimize else (1.0 - norm))
        else:
            cols.append(raw if obj.minimize else -raw)

    return np.column_stack(cols)


def compute_hypervolume_history(
    rows: Sequence[dict[str, float]],
    objectives: Sequence[ObjectiveSpec],
    ref_margin: float = 0.1,
) -> list[float]:
    """Compute cumulative normalized hypervolume history for a sequence of outcome dicts."""
    if not rows or not objectives:
        return []
    m = build_minimization_matrix(rows, objectives, normalize=True)
    ref_point = np.full(len(objectives), 1.0 + ref_margin, dtype=float)

    history: list[float] = []
    for k in range(1, len(m) + 1):
        sub = m[:k]
        nd_idx = calc_nd_pareto_indices(sub)
        pareto_pts = sub[nd_idx] if nd_idx else np.empty((0, len(objectives)), dtype=float)
        history.append(calc_hypervolume(pareto_pts, ref_point))
    return history
