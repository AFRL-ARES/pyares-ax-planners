"""End-to-end tests for AxPlannerBase and AxBOPlanner using Ax 1.4 Client."""

from pathlib import Path

import pandas as pd
import pytest
from PyAres import (
    AresDataType,
    Objective,
    ObjectiveStatus,
    Outcome,
    ParameterHistoryItem,
    PlanRequest,
    PlanStatusCode,
    PlanningParameter,
)
from PyAres.Planning.planner_models import AnalysisDataEntry

from pyares_ax import AxBOPlanner


def _build_numeric_request(
    param_defs: list[tuple[str, float, float, float | None]],
    history_rows: list[dict[str, float]] | None = None,
    outcomes_rows: list[dict[str, float | None]] | None = None,
    settings: dict | None = None,
    batch_size: int = 1,
    status_codes: list[PlanStatusCode] | None = None,
) -> PlanRequest:
    history_rows = history_rows or []
    outcomes_rows = outcomes_rows or []
    params = []
    for name, lo, hi, init_val in param_defs:
        p_hist = [
            ParameterHistoryItem(planned_value=r[name], achieved_value=r[name])
            for r in history_rows
        ]
        params.append(
            PlanningParameter(
                name=name,
                data_type=AresDataType.NUMBER,
                minimum_value=lo,
                maximum_value=hi,
                param_history=p_hist,
                is_planned=True,
                initial_value=init_val,
            )
        )
    analysis_data = [
        AnalysisDataEntry(
            analysis_objectives=[Objective(k, v) for k, v in row.items()]
        )
        for row in outcomes_rows
    ]
    return PlanRequest(
        parameters=params,
        settings=settings or {},
        analysis_results=[],
        batch_size=batch_size,
        previous_plan_status_codes=status_codes or [],
        analysis_data=analysis_data,
    )


def _plan_to_dict(plan) -> dict:
    return {pp.parameter_name: pp.parameter_value for pp in plan.planned_parameters}


def test_trial_zero_full_and_partial_initial_values():
    planner = AxBOPlanner()

    # Full initial values short-circuit Ax and return exact initial values
    req_full = _build_numeric_request(
        [("x1", 0.0, 10.0, 2.5), ("x2", -5.0, 5.0, -1.0)],
        settings={"Verbose Output": False},
    )
    plans = planner.call_planner(req_full)
    assert len(plans) == 1
    assert plans[0].outcome == Outcome.SUCCESS
    assert _plan_to_dict(plans[0]) == {"x1": 2.5, "x2": -1.0}

    # Partial initial values override x1 while Ax proposes x2
    req_partial = _build_numeric_request(
        [("x1", 0.0, 10.0, 3.0), ("x2", -5.0, 5.0, None)],
        settings={"Verbose Output": False, "RNG Seed": 123},
    )
    plans_p = planner.call_planner(req_partial)
    assert len(plans_p) == 1
    assert plans_p[0].outcome == Outcome.SUCCESS
    arm = _plan_to_dict(plans_p[0])
    assert arm["x1"] == 3.0
    assert -5.0 <= arm["x2"] <= 5.0


def test_batch_planning_with_seed_data_no_keyerror(tmp_path: Path):
    """Regression test: old AxClient wrapper raised KeyError when seed data + batch_size > 1."""
    seed_csv = tmp_path / "seed.csv"
    pd.DataFrame(
        {
            "x1": [1.0, 5.0, 8.0, 2.0],
            "x2": [0.0, 1.0, 3.0, 4.0],
            "yield": [12.0, 45.0, 31.0, 19.0],
        }
    ).to_csv(seed_csv, index=False)

    planner = AxBOPlanner()
    req = _build_numeric_request(
        [("x1", 0.0, 10.0, None), ("x2", 0.0, 5.0, None)],
        history_rows=[{"x1": 6.0, "x2": 2.5}],
        outcomes_rows=[{"yield": 52.0}],  # Python keyword 'yield' tests metric sanitization!
        settings={
            "Seed Data": str(seed_csv),
            "Initialization Budget": 3,
            "RNG Seed": 7,
            "Verbose Output": False,
        },
        batch_size=3,
    )
    plans = planner.call_planner(req)
    assert len(plans) == 3
    for p in plans:
        assert p.outcome == Outcome.SUCCESS
        arm = _plan_to_dict(p)
        assert set(arm.keys()) == {"x1", "x2"}
        assert isinstance(arm["x1"], float)
        assert 0.0 <= arm["x1"] <= 10.0
        assert 0.0 <= arm["x2"] <= 5.0


def test_mobo_outcome_constraints_and_stopping_status(tmp_path: Path):
    planner = AxBOPlanner()
    history = [
        {"x1": 1.0, "x2": 1.0},
        {"x1": 2.0, "x2": 3.0},
        {"x1": 5.0, "x2": 2.0},
        {"x1": 8.0, "x2": 4.0},
    ]
    outcomes = [
        {"score": 0.4, "cost": 12.0},
        {"score": 0.7, "cost": 8.0},
        {"score": 0.92, "cost": 4.5},
        {"score": 0.85, "cost": 6.0},
    ]
    req = _build_numeric_request(
        [("x1", 0.0, 10.0, None), ("x2", 0.0, 5.0, None)],
        history_rows=history,
        outcomes_rows=outcomes,
        settings={
            "Minimize": [{"objective_name": "cost", "minimize": True}],
            "Outcome Constraints": ["cost <= 10.0"],  # Ax 1.4 MOBO constraint on objective metric!
            "Target Thresholds": [
                {"objective_name": "score", "target_value": 0.9},
                {"objective_name": "cost", "target_value": 5.0},
            ],
            "Initialization Budget": 2,
            "RNG Seed": 99,
            "Output Folder": str(tmp_path),
            "Verbose Output": False,
        },
        batch_size=1,
    )
    plans = planner.call_planner(req)
    assert len(plans) == 1
    assert plans[0].outcome == Outcome.SUCCESS
    assert plans[0].objective_status == ObjectiveStatus.OBJECTIVE_ACHIEVED

    # Confirm snapshots were written
    assert list(tmp_path.rglob("ax_client_snapshot.json"))
    assert list(tmp_path.rglob("trials_summary.csv"))
    assert list(tmp_path.rglob("trials_summary.xlsx"))


def test_mixed_parameter_types_and_overrides():
    planner = AxBOPlanner()
    params = [
        PlanningParameter("lr", AresDataType.FLOAT, 1e-4, 1e-1, [ParameterHistoryItem(1e-3, 1e-3)], is_planned=True),
        PlanningParameter("layers", AresDataType.INT, 1, 5, [ParameterHistoryItem(2, 2)], is_planned=True),
        PlanningParameter("use_norm", AresDataType.BOOLEAN, param_history=[ParameterHistoryItem(True, True)], is_planned=True),
        PlanningParameter("solvent", AresDataType.STRING, param_history=[ParameterHistoryItem("water", "water")], is_planned=True),
    ]
    req = PlanRequest(
        parameters=params,
        settings={
            "Parameter Overrides": [
                {"parameter_name": "lr", "scaling": "log"},
                {"parameter_name": "solvent", "choices_csv": "water, ethanol, dmso", "is_ordered": False},
            ],
            "Initialization Budget": 4,
            "RNG Seed": 11,
            "Verbose Output": False,
        },
        analysis_results=[],
        analysis_data=[AnalysisDataEntry([Objective("acc", 0.78)])],
    )
    plans = planner.call_planner(req)
    assert len(plans) == 1
    assert plans[0].outcome == Outcome.SUCCESS
    arm = _plan_to_dict(plans[0])
    assert type(arm["lr"]) is float and 1e-4 <= arm["lr"] <= 1e-1
    assert type(arm["layers"]) is int and 1 <= arm["layers"] <= 5
    assert type(arm["use_norm"]) is bool
    assert type(arm["solvent"]) is str and arm["solvent"] in ("water", "ethanol", "dmso")


def test_linear_implicit_bounds_enforced_by_ax():
    planner = AxBOPlanner()
    req = _build_numeric_request(
        [
            ("flow_1", 0.0, 100.0, None),
            ("flow_2", 0.0, 100.0, None),
            ("flow_3", 0.0, 100.0, None),
            ("flow_4", 10.0, 80.0, None),
        ],
        settings={
            "Implicit Values": [
                "total_flow = 100",
                "flow_4 = total_flow - (flow_1 + flow_2 + flow_3)",
            ],
            "Initialization Budget": 6,
            "RNG Seed": 42,
            "Verbose Output": False,
        },
        batch_size=5,
    )
    plans = planner.call_planner(req)
    assert len(plans) == 5
    for p in plans:
        assert p.outcome == Outcome.SUCCESS
        arm = _plan_to_dict(p)
        total = arm["flow_1"] + arm["flow_2"] + arm["flow_3"] + arm["flow_4"]
        assert abs(total - 100.0) < 1e-5
        assert 10.0 - 1e-5 <= arm["flow_4"] <= 80.0 + 1e-5


def test_failed_and_abandoned_trials_and_stateless_isolation():
    planner = AxBOPlanner()

    # Campaign A with failed and abandoned trials
    req_a = _build_numeric_request(
        [("a", 0.0, 10.0, None)],
        history_rows=[{"a": 1.0}, {"a": 2.0}, {"a": 3.0}],
        outcomes_rows=[{"obj": 10.0}, {"obj": None}, {"obj": 15.0}],
        status_codes=[
            PlanStatusCode.PLAN_ACCEPTED,
            PlanStatusCode.PLAN_FAILED,
            PlanStatusCode.PLAN_UNACHIEVABLE,
        ],
        settings={"RNG Seed": 1, "Verbose Output": False},
    )
    plans_a = planner.call_planner(req_a)
    assert len(plans_a) == 1 and plans_a[0].outcome == Outcome.SUCCESS
    assert set(_plan_to_dict(plans_a[0]).keys()) == {"a"}

    # Interleaved Campaign B with completely different schema
    req_b = _build_numeric_request(
        [("temp", 20.0, 80.0, None), ("time", 1.0, 30.0, None)],
        history_rows=[{"temp": 40.0, "time": 10.0}],
        outcomes_rows=[{"purity": 0.65}],
        settings={"RNG Seed": 2, "Verbose Output": False},
    )
    plans_b = planner.call_planner(req_b)
    assert len(plans_b) == 1 and plans_b[0].outcome == Outcome.SUCCESS
    assert set(_plan_to_dict(plans_b[0]).keys()) == {"temp", "time"}


def test_quality_method_fails_cleanly_without_optional_deps(monkeypatch):
    import pyares_ax.bo_planner as bo_mod

    monkeypatch.setattr(bo_mod, "_has_fully_bayesian_deps", lambda: False)
    planner = AxBOPlanner()
    req = _build_numeric_request(
        [("x", 0.0, 10.0, None)],
        settings={"Generation Method": "quality", "Verbose Output": False},
    )
    plans = planner.call_planner(req)
    assert len(plans) == 1
    assert plans[0].outcome == Outcome.FAILURE
    assert "fully_bayesian" in plans[0].error_string


def test_stateless_planner_transitions_to_botorch_mbm():
    """Regression test: stateless reconstruction must transition Sobol -> MBM after init budget."""
    observed_nodes: list[str] = []

    class _InspectingPlanner(AxBOPlanner):
        def generate_trials(self, client, ctx):
            arms = super().generate_trials(client, ctx)
            observed_nodes.append(client._generation_strategy.current_node_name)
            return arms

    planner = _InspectingPlanner()
    req = _build_numeric_request(
        [("x1", 0.0, 10.0, None), ("x2", 0.0, 10.0, None)],
        history_rows=[
            {"x1": 1.0, "x2": 2.0},
            {"x1": 4.0, "x2": 5.0},
            {"x1": 7.0, "x2": 8.0},
            {"x1": 2.0, "x2": 9.0},
            {"x1": 8.0, "x2": 1.0},
        ],
        outcomes_rows=[
            {"err": 20.0},
            {"err": 5.0},
            {"err": 15.0},
            {"err": 12.0},
            {"err": 30.0},
        ],
        settings={
            "Minimize": [{"objective_name": "err", "minimize": True}],
            "Initialization Budget": 4,
            "RNG Seed": 42,
            "Verbose Output": False,
        },
        batch_size=1,
    )
    plans = planner.call_planner(req)
    assert len(plans) == 1 and plans[0].outcome == Outcome.SUCCESS
    assert observed_nodes == ["MBM"]
