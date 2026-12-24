"""Hardened SymPy implicit parameter, derived constant, and constraint engine."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr, standard_transformations

from .models import ParameterSpec, to_python_scalar

_SAFE_MATH_NAMESPACE: dict[str, Any] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "exp": sp.exp,
    "log": sp.log,
    "sqrt": sp.sqrt,
    "Abs": sp.Abs,
    "abs": sp.Abs,
    "Min": sp.Min,
    "Max": sp.Max,
    "pi": sp.pi,
    "E": sp.E,
}

_NUMPY_EVAL_MODULES = [
    {
        "sin": np.sin,
        "cos": np.cos,
        "tan": np.tan,
        "asin": np.arcsin,
        "acos": np.arccos,
        "atan": np.arctan,
        "exp": np.exp,
        "log": np.log,
        "sqrt": np.sqrt,
        "Abs": np.abs,
        "Min": np.minimum,
        "Max": np.maximum,
        "pi": math.pi,
        "E": math.e,
    },
    "numpy",
]

_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_TEMPLATE_VAR_RE = re.compile(r"\{([^{}]+)\}")
_INEQUALITY_OPS = ("<=", ">=", "==", "<", ">")
_DISALLOWED_TOKEN_RE = re.compile(r"(__|lambda\b|import\b|eval\b|exec\b|open\b)")


def safe_parse_expression(expr_str: str, allowed_symbols: set[str] | None = None) -> sp.Expr:
    """Safely parse a mathematical expression string using SymPy without arbitrary eval.

    Rejects dunder tokens, lambdas, imports, and attribute lookups.
    """
    cleaned = expr_str.strip()
    if not cleaned:
        raise ValueError("Expression cannot be empty.")
    if _DISALLOWED_TOKEN_RE.search(cleaned):
        raise ValueError(f"Unsafe or disallowed syntax in expression: '{expr_str}'")
    if "." in re.sub(r"\d+\.\d*", "", cleaned):
        raise ValueError(f"Attribute access is not allowed in expression: '{expr_str}'")

    local_dict: dict[str, Any] = dict(_SAFE_MATH_NAMESPACE)
    tokens = set(_IDENT_RE.findall(cleaned))
    for tok in tokens:
        if tok in local_dict:
            continue
        if allowed_symbols is not None and tok not in allowed_symbols:
            raise ValueError(f"Unknown symbol '{tok}' in expression: '{expr_str}'")
        local_dict[tok] = sp.Symbol(tok)

    try:
        expr = parse_expr(
            cleaned,
            local_dict=local_dict,
            global_dict={
                "__builtins__": {},
                "Integer": sp.Integer,
                "Float": sp.Float,
                "Rational": sp.Rational,
                "Symbol": sp.Symbol,
            },
            transformations=standard_transformations,
            evaluate=True,
        )
    except Exception as exc:
        raise ValueError(f"Failed to parse expression '{expr_str}': {exc}") from exc

    if not isinstance(expr, sp.Basic):
        raise ValueError(f"Expression '{expr_str}' did not evaluate to a SymPy expression.")
    return expr


def extract_metric_names_from_constraints(constraints: Sequence[str]) -> list[str]:
    """Extract candidate metric names referenced in outcome constraint strings."""
    names: list[str] = []
    seen: set[str] = set()
    for con in constraints:
        if not con or not con.strip():
            continue
        expr = _split_inequality_sides(con)[0] - _split_inequality_sides(con)[1]
        for sym in expr.free_symbols:
            sym_name = str(sym)
            if sym_name != "baseline" and sym_name not in seen:
                seen.add(sym_name)
                names.append(sym_name)
    return names


def _split_inequality_sides(constraint_str: str) -> tuple[sp.Expr, sp.Expr, str]:
    """Parse an inequality/equality string into (lhs_expr, rhs_expr, operator)."""
    for op in _INEQUALITY_OPS:
        if op in constraint_str:
            parts = constraint_str.split(op)
            if len(parts) != 2:
                raise ValueError(f"Invalid constraint syntax: '{constraint_str}'")
            lhs = safe_parse_expression(parts[0])
            rhs = safe_parse_expression(parts[1])
            return lhs, rhs, op
    raise ValueError(
        f"Constraint '{constraint_str}' must contain one of {', '.join(_INEQUALITY_OPS)}."
    )


def evaluate_outcome_constraints(
    constraints: Sequence[str],
    outcomes: Mapping[str, float],
    atol: float = 1e-9,
) -> bool:
    """Return True if a trial's outcomes satisfy all provided outcome constraints."""
    for con in constraints:
        if not con or not con.strip():
            continue
        lhs_expr, rhs_expr, op = _split_inequality_sides(con)
        diff_expr = lhs_expr - rhs_expr
        missing = [str(s) for s in diff_expr.free_symbols if str(s) not in outcomes]
        if missing:
            return False
        subs = {sp.Symbol(k): float(v) for k, v in outcomes.items() if k in {str(s) for s in diff_expr.free_symbols}}
        val = float(diff_expr.subs(subs).evalf())
        if not math.isfinite(val):
            return False
        if op == "<=" and val > atol:
            return False
        if op == ">=" and val < -atol:
            return False
        if op == "<" and val >= 0.0:
            return False
        if op == ">" and val <= 0.0:
            return False
        if op == "==" and abs(val) > atol:
            return False
    return True


def _format_linear_term_expr(coeffs: list[tuple[str, float]]) -> str:
    """Format a linear combination of variable terms as an Ax constraint LHS string."""
    parts: list[str] = []
    for idx, (name, coeff) in enumerate(coeffs):
        if abs(coeff) < 1e-12:
            continue
        mag = abs(coeff)
        mag_str = f"{mag:.12g}"
        if not parts:
            parts.append(f"-{mag_str}*{name}" if coeff < 0 else f"{mag_str}*{name}")
        else:
            sign = " - " if coeff < 0 else " + "
            parts.append(f"{sign}{mag_str}*{name}")
    return "".join(parts) if parts else "0"


def _normalize_constraint_key(constraint_str: str) -> str:
    """Create a whitespace-insensitive deduplication key for constraint strings."""
    return re.sub(r"\s+", "", constraint_str)


class ImplicitConstraintEngine:
    """Manages SymPy implicit constants, derived values, implicit ARES parameters, and linear bound propagation."""

    def __init__(
        self,
        definitions: Sequence[str] | None,
        ares_param_names: Sequence[str],
    ) -> None:
        self._ares_param_names = set(ares_param_names)
        self._rules: dict[str, sp.Expr] = {}
        self._raw_expressions: dict[str, str] = {}
        self._implicit_param_names: list[str] = []
        self._derived_names: list[str] = []

        for raw in definitions or []:
            if raw is None or not str(raw).strip():
                continue
            self._register_rule(str(raw))

        self._validate_acyclic()

    def _register_rule(self, rule_str: str) -> None:
        if "=" not in rule_str or "==" in rule_str:
            raise ValueError(
                f"Implicit value definition must use '<name> = <expression>', got: '{rule_str}'"
            )
        lhs_raw, rhs_raw = rule_str.split("=", 1)
        lhs = lhs_raw.strip()
        rhs = rhs_raw.strip()
        if not lhs or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs):
            raise ValueError(f"Invalid implicit variable name '{lhs}' in '{rule_str}'")
        if _DISALLOWED_TOKEN_RE.search(lhs):
            raise ValueError(f"Unsafe implicit variable name '{lhs}' in '{rule_str}'")

        expr = safe_parse_expression(rhs)
        if lhs in self._rules:
            raise ValueError(f"Duplicate implicit value definition for '{lhs}'.")
        self._rules[lhs] = expr
        self._raw_expressions[lhs] = rule_str.strip()

        if lhs in self._ares_param_names:
            self._implicit_param_names.append(lhs)
        else:
            self._derived_names.append(lhs)

    def _validate_acyclic(self) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(name: str) -> None:
            if name in visited:
                return
            if name in visiting:
                raise ValueError(f"Circular dependency detected involving implicit variable '{name}'.")
            visiting.add(name)
            for sym in self._rules[name].free_symbols:
                dep = str(sym)
                if dep in self._rules:
                    dfs(dep)
            visiting.remove(name)
            visited.add(name)

        for rule_name in self._rules:
            dfs(rule_name)

    @property
    def implicit_parameter_names(self) -> list[str]:
        return list(self._implicit_param_names)

    @property
    def derived_names(self) -> list[str]:
        return list(self._derived_names)

    def evaluate(self, inputs: Mapping[str, Any], target_name: str) -> float:
        """Recursively evaluate `target_name` given explicit `inputs`."""
        cache: dict[str, Any] = {k: to_python_scalar(v) for k, v in inputs.items()}
        visiting: set[str] = set()

        def resolve(name: str) -> Any:
            if name in cache:
                return cache[name]
            if name in visiting:
                raise ValueError(f"Circular dependency detected involving: '{name}'")
            if name not in self._rules:
                raise KeyError(f"Missing definition or input for variable: '{name}'")
            visiting.add(name)
            expr = self._rules[name]
            symbols = sorted(expr.free_symbols, key=str)
            if not symbols:
                val = float(expr.evalf())
            else:
                args = [resolve(str(s)) for s in symbols]
                func = sp.lambdify(symbols, expr, modules=_NUMPY_EVAL_MODULES)
                val = to_python_scalar(func(*args))
            cache[name] = val
            visiting.remove(name)
            return val

        result = resolve(target_name)
        return float(result) if isinstance(result, (int, float, np.number)) else result

    def _fully_substitute_derived(self, expr: sp.Expr, planner_param_names: set[str]) -> sp.Expr:
        """Expand intermediate implicit/derived rules until expressed in planner parameters."""
        current = expr
        for _ in range(len(self._rules) + 2):
            replacements: dict[sp.Symbol, sp.Expr] = {}
            for sym in current.free_symbols:
                name = str(sym)
                if name in self._rules and name not in planner_param_names:
                    replacements[sym] = self._rules[name]
            if not replacements:
                break
            current = current.subs(replacements)
        return sp.expand(current)

    def interpolate_constraints(self, raw_constraints: Sequence[str] | None) -> list[str]:
        """Substitute `{var}` placeholders in constraint strings without mutating inputs."""
        resolved: list[str] = []
        for con in raw_constraints or []:
            if con is None or not str(con).strip():
                continue
            con_str = str(con).strip()
            placeholders = _TEMPLATE_VAR_RE.findall(con_str)
            if placeholders:
                computed: dict[str, Any] = {}
                for var in placeholders:
                    key = var.strip()
                    if key not in computed:
                        computed[key] = self.evaluate({}, key)
                # Normalize any whitespace inside `{ var }` before formatting
                normalized_template = _TEMPLATE_VAR_RE.sub(lambda m: "{" + m.group(1).strip() + "}", con_str)
                con_str = normalized_template.format(**computed)
            resolved.append(con_str)
        return resolved

    def build_implicit_bound_constraints(
        self,
        ares_params: Sequence[ParameterSpec],
        planner_param_names: Sequence[str],
    ) -> tuple[list[str], list[str]]:
        """Propagate finite ARES [min, max] bounds of linear implicit parameters into Ax constraints.

        Returns:
            (generated_constraints, warning_messages)
        """
        planner_set = set(planner_param_names)
        planner_map = {p.name: p for p in ares_params if p.name in planner_set}
        generated: list[str] = []
        warnings_list: list[str] = []
        seen_keys: set[str] = set()

        for spec in ares_params:
            if spec.name not in self._implicit_param_names:
                continue
            if spec.bounds is None or not spec.is_numeric:
                continue
            lo, hi = float(spec.bounds[0]), float(spec.bounds[1])
            if not (math.isfinite(lo) and math.isfinite(hi)):
                continue

            expanded = self._fully_substitute_derived(self._rules[spec.name], planner_set)
            free_names = sorted(str(s) for s in expanded.free_symbols)

            unknown = [n for n in free_names if n not in planner_map]
            if unknown:
                warnings_list.append(
                    f"Implicit parameter '{spec.name}' depends on unknown variables {unknown}; "
                    "cannot propagate bounds to Ax constraints."
                )
                continue

            non_numeric = [n for n in free_names if not planner_map[n].is_numeric]
            if non_numeric:
                warnings_list.append(
                    f"Implicit parameter '{spec.name}' depends on non-numeric parameters {non_numeric}; "
                    "cannot propagate bounds to Ax linear constraints."
                )
                continue

            if not free_names:
                const_val = float(expanded.evalf())
                if const_val < lo - 1e-9 or const_val > hi + 1e-9:
                    warnings_list.append(
                        f"Constant implicit parameter '{spec.name}' evaluates to {const_val:.6g}, "
                        f"outside ARES bounds [{lo:.6g}, {hi:.6g}]."
                    )
                continue

            symbols = [sp.Symbol(n) for n in free_names]
            try:
                poly = sp.Poly(expanded, *symbols, domain="RR")
            except Exception:
                warnings_list.append(
                    f"Implicit parameter '{spec.name}' is nonlinear ('{self._raw_expressions[spec.name]}'); "
                    "Ax cannot enforce nonlinear input bounds during candidate generation. "
                    "Computed values will be validated post-planning."
                )
                continue

            if poly.total_degree() > 1:
                warnings_list.append(
                    f"Implicit parameter '{spec.name}' is nonlinear (degree {poly.total_degree()}); "
                    "Ax cannot enforce nonlinear input bounds during candidate generation. "
                    "Computed values will be validated post-planning."
                )
                continue

            if poly.total_degree() == 0:
                continue

            constant_term = float(expanded.subs({s: 0 for s in symbols}).evalf())
            coeffs: list[tuple[str, float]] = []
            for sym in symbols:
                c = float(poly.coeff_monomial(sym))
                if abs(c) > 1e-12:
                    coeffs.append((str(sym), c))

            if not coeffs:
                continue

            lhs_str = _format_linear_term_expr(coeffs)
            upper_rhs = hi - constant_term
            lower_rhs = lo - constant_term

            for con in (f"{lhs_str} <= {upper_rhs:.12g}", f"{lhs_str} >= {lower_rhs:.12g}"):
                key = _normalize_constraint_key(con)
                if key not in seen_keys:
                    seen_keys.add(key)
                    generated.append(con)

        return generated, warnings_list

    def expand_to_ares(
        self,
        planner_arm: Mapping[str, Any],
        ares_params: Sequence[ParameterSpec],
    ) -> tuple[dict[str, Any], list[str]]:
        """Expand a planner arm dict to full ARES parameter dict and check implicit bounds."""
        full_arm: dict[str, Any] = {}
        bound_warnings: list[str] = []

        for spec in ares_params:
            if spec.name in planner_arm:
                val = spec.cast_value(planner_arm[spec.name])
            elif spec.name in self._implicit_param_names:
                raw_val = self.evaluate(planner_arm, spec.name)
                val = spec.cast_value(raw_val)
                if spec.is_numeric and spec.bounds is not None:
                    lo, hi = float(spec.bounds[0]), float(spec.bounds[1])
                    if float(val) < lo - 1e-6 or float(val) > hi + 1e-6:
                        bound_warnings.append(
                            f"Computed implicit parameter '{spec.name}'={val} is outside "
                            f"ARES bounds [{lo}, {hi}]."
                        )
            else:
                raise KeyError(
                    f"Parameter '{spec.name}' missing from planner arm and not defined as implicit."
                )
            full_arm[spec.name] = val

        return full_arm, bound_warnings
