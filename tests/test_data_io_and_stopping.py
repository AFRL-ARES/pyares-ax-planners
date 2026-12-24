"""Unit tests for PlanRequest data extraction, seed loading, and stopping criteria."""

import warnings
from pathlib import Path

import pandas as pd
import pytest
from PyAres import (
    AresDataType,
    Objective,
    ObjectiveStatus,
    ParameterHistoryItem,
    PlanRequest,
    PlanStatusCode,
    PlanningParameter,
)
from PyAres.Planning.planner_models import AnalysisDataEntry

from pyares_ax.data_io import (
    discover_seed_objective_columns,
    extract_experimental_trials,
    load_seed_trials,
)
from pyares_ax.implicit import ImplicitConstraintEngine
from pyares_ax.models import ObjectiveSpec, ParameterSpec, PlanningContext, TrialRecord
from pyares_ax.stopping import evaluate_stopping_criteria


def _make_request(
    x_planned: list[float],
    x_achieved: list[float | None],
    objectives_per_trial: list[list[Objective]],
    status_codes: list[PlanStatusCode] | None = None,
) -> PlanRequest:
    history = [
        ParameterHistoryItem(planned_value=p, achieved_value=a)
        for p, a in zip(x_planned, x_achieved)
    ]
    param = PlanningParameter(
        name="x",
        data_type=AresDataType.NUMBER,
        minimum_value=0.0,
        maximum_value=10.0,
        param_history=history,
        is_planned=True,
    )
    entries = [AnalysisDataEntry(analysis_objectives=objs) for objs in objectives_per_trial]
    return PlanRequest(
        parameters=[param],
        settings={},
        analysis_results=[],
        previous_plan_status_codes=status_codes or [],
        analysis_data=entries,
    )


def test_extract_experimental_trials_no_deprecation_warning_and_status_mapping():
    req = _make_request(
        x_planned=[1.0, 2.0, 3.0, 4.0],
        x_achieved=[1.1, None, 3.2, 4.0],
        objectives_per_trial=[
            [Objective("score", 0.5), Objective("cost", 10.0)],
            [Objective("score", 0.8), Objective("cost", 20.0)],
            [Objective("score", None), Objective("cost", 30.0)],
            [Objective("score", float("nan")), Objective("cost", float("inf"))],
        ],
        status_codes=[
            PlanStatusCode.PLAN_ACCEPTED,
            PlanStatusCode.PLAN_ACCEPTED,
            PlanStatusCode.PLAN_UNACHIEVABLE,
            PlanStatusCode.PLAN_ACCEPTED,
        ],
    )
    specs = [ParameterSpec("x", AresDataType.NUMBER, bounds=(0.0, 10.0))]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trials = extract_experimental_trials(
            req,
            ares_params=specs,
            planner_params=specs,
            value_type="Achieved",
            required_outcome_names=["score"],
        )

    assert not any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert len(trials) == 4
    assert trials[0].parameters["x"] == 1.1 and trials[0].status == "COMPLETED"
    assert trials[0].outcomes == {"score": 0.5, "cost": 10.0}
    # Missing achieved value falls back to planned value
    assert trials[1].parameters["x"] == 2.0 and trials[1].status == "COMPLETED"
    # PLAN_UNACHIEVABLE maps to ABANDONED
    assert trials[2].status == "ABANDONED" and trials[2].outcomes == {}
    # Non-finite objectives map to FAILED
    assert trials[3].status == "FAILED" and trials[3].outcomes == {}


def test_load_seed_trials_csv_and_xlsx_multi_objective(tmp_path: Path):
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0],
            "flag": [True, False, True],
            "yield_val": [10.0, 25.0, float("nan")],
            "cost": [5.0, 2.0, 1.0],
            "pressure": [30.0, 40.0, 45.0],
        }
    )
    csv_path = tmp_path / "seed.csv"
    xlsx_path = tmp_path / "seed.xlsx"
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)

    specs = [
        ParameterSpec("x", AresDataType.FLOAT, bounds=(0.0, 10.0)),
        ParameterSpec("flag", AresDataType.BOOLEAN),
    ]

    discovered = discover_seed_objective_columns(str(csv_path), ["x", "flag"])
    assert discovered == ["yield_val", "cost", "pressure"]

    for file_path in (csv_path, xlsx_path):
        trials = load_seed_trials(
            str(file_path),
            planner_params=specs,
            ares_params=specs,
            objective_names=["yield_val", "cost"],
            outcome_constraint_metrics=["pressure"],
        )
        assert len(trials) == 3
        assert trials[0].status == "COMPLETED"
        assert trials[0].is_seed is True
        assert trials[0].parameters == {"x": 1.0, "flag": True}
        assert trials[0].outcomes == {"yield_val": 10.0, "cost": 5.0, "pressure": 30.0}
        # NaN objective marks seed trial FAILED
        assert trials[2].status == "FAILED"

    # None or empty path returns [] safely without crashing
    assert load_seed_trials(None, specs, specs, ["yield_val"]) == []
    assert load_seed_trials("", specs, specs, ["yield_val"]) == []


def _make_ctx(trials, objectives, settings, outcome_constraints=()):
    specs = [ParameterSpec("x", AresDataType.FLOAT, bounds=(0.0, 10.0))]
    dummy_req = PlanRequest(parameters=[], settings=settings, analysis_results=[])
    return PlanningContext(
        request=dummy_req,
        settings=settings,
        campaign_name="test",
        campaign_id="cid",
        ares_params=specs,
        planner_params=specs,
        implicit_engine=ImplicitConstraintEngine([], ["x"]),
        parameter_constraints=[],
        objectives=objectives,
        objective_expression="",
        outcome_constraints=list(outcome_constraints),
        trials=trials,
        n_experimental_trials=len(trials),
        batch_size=1,
    )


def test_stopping_criteria_target_thresholds_and_outcome_constraints():
    objs = [
        ObjectiveSpec("score", minimize=False, target_threshold=0.9),
        ObjectiveSpec("cost", minimize=True, target_threshold=5.0),
    ]
    # Trial 0 meets targets but violates outcome constraint; Trial 1 meets both
    trials = [
        TrialRecord({"x": 1.0}, {"score": 0.95, "cost": 4.0, "pressure": 60.0}, status="COMPLETED"),
    ]
    ctx = _make_ctx(trials, objs, {}, outcome_constraints=["pressure <= 50.0"])
    status, _ = evaluate_stopping_criteria(ctx, init_budget_completed=0)
    assert status == ObjectiveStatus.OBJECTIVE_UNACHIEVED

    trials.append(
        TrialRecord({"x": 2.0}, {"score": 0.92, "cost": 4.5, "pressure": 40.0}, status="COMPLETED")
    )
    status, reason = evaluate_stopping_criteria(ctx, init_budget_completed=0)
    assert status == ObjectiveStatus.OBJECTIVE_ACHIEVED
    assert reason and "Target threshold" in reason

    # Respects initialization budget gate
    status, _ = evaluate_stopping_criteria(ctx, init_budget_completed=5)
    assert status == ObjectiveStatus.OBJECTIVE_UNACHIEVED


def test_stopping_criteria_stagnation_sobo_and_mobo():
    sobo_objs = [ObjectiveSpec("score", minimize=False)]
    sobo_trials = [
        TrialRecord({"x": float(i)}, {"score": v}, status="COMPLETED")
        for i, v in enumerate([1.0, 2.0, 2.0, 2.0, 2.0])
    ]
    ctx = _make_ctx(sobo_trials, sobo_objs, {"Stagnation Window": 3, "Stagnation Tolerance": 1e-4})
    status, reason = evaluate_stopping_criteria(ctx, init_budget_completed=1)
    assert status == ObjectiveStatus.OBJECTIVE_ACHIEVED
    assert reason and "Stagnation" in reason

    # MOBO stagnation via normalized hypervolume
    mobo_objs = [ObjectiveSpec("score", minimize=False), ObjectiveSpec("cost", minimize=True)]
    mobo_trials = [
        TrialRecord({"x": 0.0}, {"score": 1.0, "cost": 10.0}, status="COMPLETED"),
        TrialRecord({"x": 1.0}, {"score": 5.0, "cost": 2.0}, status="COMPLETED"),
        TrialRecord({"x": 2.0}, {"score": 4.0, "cost": 5.0}, status="COMPLETED"),
        TrialRecord({"x": 3.0}, {"score": 3.0, "cost": 6.0}, status="COMPLETED"),
        TrialRecord({"x": 4.0}, {"score": 2.0, "cost": 7.0}, status="COMPLETED"),
    ]
    mobo_ctx = _make_ctx(mobo_trials, mobo_objs, {"Stagnation Window": 3, "Stagnation Tolerance": 1e-4})
    status, reason = evaluate_stopping_criteria(mobo_ctx, init_budget_completed=1)
    assert status == ObjectiveStatus.OBJECTIVE_ACHIEVED
    assert reason and "hypervolume" in reason.lower()

    # Unspecified when neither targets nor stagnation enabled
    plain_ctx = _make_ctx(sobo_trials, sobo_objs, {"Stagnation Window": 0})
    status, reason = evaluate_stopping_criteria(plain_ctx)
    assert status == ObjectiveStatus.OBJECTIVE_STATUS_UNSPECIFIED
    assert reason is None
