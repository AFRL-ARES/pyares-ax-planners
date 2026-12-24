"""Unit tests for safe SymPy parsing, implicit variables, and linear bound propagation."""

import math
import pytest
from PyAres import AresDataType

from pyares_ax.implicit import (
    ImplicitConstraintEngine,
    evaluate_outcome_constraints,
    extract_metric_names_from_constraints,
    safe_parse_expression,
)
from pyares_ax.models import ParameterSpec, sanitize_metric_name


def test_safe_parse_expression_allows_math_and_rejects_unsafe():
    expr = safe_parse_expression("sin(x) + 2*y + sqrt(4)")
    assert math.isclose(float(expr.subs({"x": 0, "y": 3}).evalf()), 8.0)

    for bad in ("__import__('os').system('ls')", "x.__class__", "lambda x: x", "eval('1+1')", ""):
        with pytest.raises(ValueError):
            safe_parse_expression(bad)


def test_implicit_constant_interpolation_and_non_mutation():
    raw_constraints = ["flow_1 + flow_2 <= {total_flow}", "flow_1 >= {min_flow}"]
    engine = ImplicitConstraintEngine(
        definitions=["total_flow = 100", "min_flow = 0.1 * total_flow"],
        ares_param_names=["flow_1", "flow_2"],
    )
    resolved = engine.interpolate_constraints(raw_constraints)
    assert resolved == ["flow_1 + flow_2 <= 100.0", "flow_1 >= 10.0"]
    # Input list must remain untouched
    assert raw_constraints[0] == "flow_1 + flow_2 <= {total_flow}"


def test_cycle_detection_and_duplicate_rules():
    with pytest.raises(ValueError, match="Circular dependency"):
        ImplicitConstraintEngine(["a = b + 1", "b = a + 1"], ares_param_names=["x"])

    with pytest.raises(ValueError, match="Duplicate"):
        ImplicitConstraintEngine(["a = 1", "a = 2"], ares_param_names=["x"])


def test_linear_bound_propagation_generates_ax_constraints():
    ares_params = [
        ParameterSpec(name="flow_1", ares_type=AresDataType.NUMBER, bounds=(0.0, 100.0)),
        ParameterSpec(name="flow_2", ares_type=AresDataType.NUMBER, bounds=(0.0, 100.0)),
        ParameterSpec(name="flow_3", ares_type=AresDataType.NUMBER, bounds=(0.0, 100.0)),
        ParameterSpec(name="flow_4", ares_type=AresDataType.NUMBER, bounds=(5.0, 80.0), is_implicit=True),
    ]
    engine = ImplicitConstraintEngine(
        definitions=["total_flow = 100", "flow_4 = total_flow - (flow_1 + flow_2 + flow_3)"],
        ares_param_names=[p.name for p in ares_params],
    )
    constraints, warnings_list = engine.build_implicit_bound_constraints(
        ares_params, ["flow_1", "flow_2", "flow_3"]
    )
    assert warnings_list == []
    assert len(constraints) == 2
    # Check semantic equivalence at boundary points
    # flow_4 = 100 - sum <= 80  => -sum <= -20  (sum >= 20)
    # flow_4 = 100 - sum >= 5   => -sum >= -95  (sum <= 95)
    assert any(evaluate_outcome_constraints([c], {"flow_1": 10, "flow_2": 10, "flow_3": 10}) for c in constraints)
    assert not evaluate_outcome_constraints(constraints, {"flow_1": 0, "flow_2": 0, "flow_3": 5})
    assert not evaluate_outcome_constraints(constraints, {"flow_1": 50, "flow_2": 50, "flow_3": 0})
    assert evaluate_outcome_constraints(constraints, {"flow_1": 20, "flow_2": 20, "flow_3": 10})


def test_nonlinear_implicit_emits_warning_and_checks_post_planning():
    ares_params = [
        ParameterSpec(name="x", ares_type=AresDataType.FLOAT, bounds=(0.0, 10.0)),
        ParameterSpec(name="y", ares_type=AresDataType.FLOAT, bounds=(0.0, 10.0), is_implicit=True),
    ]
    engine = ImplicitConstraintEngine(["y = x**2"], ares_param_names=["x", "y"])
    constraints, warnings_list = engine.build_implicit_bound_constraints(ares_params, ["x"])
    assert constraints == []
    assert len(warnings_list) == 1
    assert "nonlinear" in warnings_list[0].lower()

    full_arm, bound_warnings = engine.expand_to_ares({"x": 4.0}, ares_params)
    assert full_arm == {"x": 4.0, "y": 16.0}
    assert len(bound_warnings) == 1
    assert "outside ARES bounds" in bound_warnings[0]


def test_extract_metric_names_and_evaluate_outcome_constraints():
    cons = ["pressure <= 50.0", "purity >= 0.9", "cost <= 1.05 * baseline"]
    assert extract_metric_names_from_constraints(cons) == ["pressure", "purity", "cost"]

    assert evaluate_outcome_constraints(["pressure <= 50.0", "purity >= 0.9"], {"pressure": 40.0, "purity": 0.95})
    assert not evaluate_outcome_constraints(["pressure <= 50.0", "purity >= 0.9"], {"pressure": 55.0, "purity": 0.95})
    assert not evaluate_outcome_constraints(["pressure <= 50.0"], {})


def test_sanitize_metric_name_handles_python_keywords():
    assert sanitize_metric_name("yield") == "yield_metric"
    assert sanitize_metric_name("Reaction Yield (%)") == "Reaction_Yield"
    assert sanitize_metric_name("123_score") == "m_123_score"
    existing = {"yield": "yield_metric"}
    assert sanitize_metric_name("yield_metric", existing) == "yield_metric_2"


def test_parameter_spec_mixed_types_and_validation():
    f_spec = ParameterSpec("temp", AresDataType.FLOAT, bounds=(20.0, 100.0), scaling="log", step_size=0.5)
    ax_f = f_spec.to_ax_config()
    assert ax_f.parameter_type == "float" and ax_f.scaling == "log" and ax_f.step_size == 0.5

    i_spec = ParameterSpec("steps", AresDataType.INT, bounds=(1, 10), step_size=1)
    ax_i = i_spec.to_ax_config()
    assert ax_i.parameter_type == "int" and ax_i.bounds == (1, 10)

    b_spec = ParameterSpec("mix", AresDataType.BOOLEAN)
    ax_b = b_spec.to_ax_config()
    assert ax_b.parameter_type == "bool" and ax_b.values == [False, True]

    s_spec = ParameterSpec("solvent", AresDataType.STRING, choices=["water", "ethanol"], is_ordered=False)
    ax_s = s_spec.to_ax_config()
    assert ax_s.parameter_type == "str" and ax_s.values == ["water", "ethanol"]

    with pytest.raises(ValueError, match="requires explicit choices"):
        ParameterSpec("missing_choices", AresDataType.STRING).to_ax_config()

    with pytest.raises(ValueError, match="strictly positive"):
        ParameterSpec("bad_log", AresDataType.FLOAT, bounds=(0.0, 10.0), scaling="log").to_ax_config()
