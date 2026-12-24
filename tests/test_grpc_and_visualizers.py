"""Tests for PyAres gRPC planner wrapper, CampaignVisualizationStore, Bokeh, and Plotly visualizer."""

import json
from pathlib import Path

import pandas as pd
import pytest
from ares_datamodel import ares_data_type_pb2
from ares_datamodel.planning import plan_pb2
from ares_datamodel.visualizing.remote import (
    ares_remote_visualizer_service_pb2 as visualizer_pb2,
)
from PyAres import (
    AresDataType,
    Objective,
    ParameterHistoryItem,
    PlanRequest,
    PlanningParameter,
)
from PyAres.Planning.planner_models import AnalysisDataEntry
from PyAres.Utils import ares_value_utils
from PyAres.Visualizers import VisualizationDataPoint, VisualizationRequest

from pyares_ax import AxBOPlanner
from pyares_ax.models import ObjectiveSpec, ParameterSpec, TrialRecord
from pyares_ax.visualization import (
    AxPlotlyVisualizerService,
    BokehIterativeVisualizer,
    CampaignVisualizationStore,
    VisualizerServerManager,
)


class _MockContext:
    def __init__(self):
        self.code = None
        self.details = None

    def set_code(self, code):
        self.code = code

    def set_details(self, details):
        self.details = details


def test_planner_service_capabilities_and_plan_rpc():
    planner = AxBOPlanner()
    service = planner.create_planner_service(port=0, multi_objective_capable=True)
    try:
        wrapper = service._service_wrapper
        caps = wrapper.GetPlannerServiceCapabilities(None, _MockContext())
        assert caps.service_name == "Ax BO Planner"
        assert caps.multi_objective_capable is True
        for expected_type in (
            ares_data_type_pb2.AresDataType.NUMBER,
            ares_data_type_pb2.AresDataType.FLOAT,
            ares_data_type_pb2.AresDataType.INT,
            ares_data_type_pb2.AresDataType.BOOLEAN,
            ares_data_type_pb2.AresDataType.STRING,
        ):
            assert expected_type in caps.accepted_types

        # Verify expected settings exist and typo 'Acheived' is fixed to 'Achieved'
        assert "Parameter Value Type" in caps.settings_schema.fields
        choices = list(caps.settings_schema.fields["Parameter Value Type"].string_choices.strings)
        assert choices == ["Planned", "Achieved"]
        assert "Generation Method" in caps.settings_schema.fields
        assert list(caps.settings_schema.fields["Generation Method"].string_choices.strings) == [
            "fast",
            "quality",
            "random_search",
        ]

        # Round-trip Plan RPC
        proto_req = plan_pb2.PlanningRequest(batch_size=1)
        p = proto_req.planning_parameters.add(
            parameter_name="x",
            minimum_value=0.0,
            maximum_value=10.0,
            data_type=ares_data_type_pb2.AresDataType.NUMBER,
            is_planned=True,
        )
        p.initial_value.CopyFrom(ares_value_utils.create_ares_value(4.5))
        ctx = _MockContext()
        proto_resp = wrapper.Plan(proto_req, ctx)
        assert ctx.code is None
        assert len(proto_resp.plans) == 1
        assert proto_resp.plans[0].planned_parameters[0].parameter_name == "x"
        assert ares_value_utils.ares_value_to_py(
            proto_resp.plans[0].planned_parameters[0].parameter_value
        ) == 4.5
    finally:
        service.stop()


def test_visualization_store_resolves_iteration_zero_and_final_iteration_without_lag():
    store = CampaignVisualizationStore()
    planner = AxBOPlanner()
    planner.register_post_plan_observer(store.update_from_plan)

    req = PlanRequest(
        parameters=[
            PlanningParameter(
                name="x",
                data_type=AresDataType.FLOAT,
                minimum_value=0.0,
                maximum_value=10.0,
                param_history=[],
                is_planned=True,
                initial_value=2.0,
            )
        ],
        settings={"Verbose Output": False},
        analysis_results=[],
    )
    planner.call_planner(req)

    # Immediately after Plan(0) and Analyze(0), ARES OS calls Visualize(0) with objective_1
    incoming = [VisualizationDataPoint(index=0, values={"objective_1": 42.0})]
    df, p_specs, o_specs = store.resolve_dataframe(incoming)
    assert len(df) == 1
    assert df.iloc[0]["x"] == 2.0
    assert df.iloc[0][o_specs[0].name] == 42.0
    assert bool(df.iloc[0]["is_pending"]) is False

    # Same contract for final iteration after prior completed trials
    req2 = PlanRequest(
        parameters=[
            PlanningParameter(
                name="x",
                data_type=AresDataType.FLOAT,
                minimum_value=0.0,
                maximum_value=10.0,
                param_history=[ParameterHistoryItem(2.0, 2.0)],
                is_planned=True,
            )
        ],
        settings={"Verbose Output": False, "RNG Seed": 3},
        analysis_results=[],
        analysis_data=[AnalysisDataEntry([Objective("score", 42.0)])],
    )
    planner.call_planner(req2)
    incoming2 = [
        VisualizationDataPoint(index=0, values={"objective_1": 42.0}),
        VisualizationDataPoint(index=1, values={"objective_1": 77.5}),
    ]
    df2, _, _ = store.resolve_dataframe(incoming2)
    assert len(df2) == 2
    assert df2.iloc[1]["score"] == 77.5
    assert bool(df2.iloc[1]["is_pending"]) is False


def test_bokeh_visualizer_mixed_types_snapshot_and_deprecation_warning(tmp_path: Path):
    specs = [
        ParameterSpec("temp", AresDataType.FLOAT, bounds=(20.0, 100.0)),
        ParameterSpec("mix", AresDataType.BOOLEAN),
        ParameterSpec("solvent", AresDataType.STRING, choices=["water", "ethanol", "dmso"]),
    ]
    with pytest.warns(FutureWarning, match="deprecated"):
        vis = BokehIterativeVisualizer(
            param_cols=["temp", "mix", "solvent"],
            resp_cols=["score", "cost"],
            resp_opt_dict={"score": False, "cost": True},
            param_bounds={"temp": (20.0, 100.0), "mix": None, "solvent": None},
            param_specs=specs,
        )

    df = pd.DataFrame(
        {
            "iteration": [1, 2, 3],
            "temp": [20.0, 60.0, 100.0],
            "mix": [False, True, True],
            "solvent": ["water", "ethanol", "dmso"],
            "score": [10.0, 50.0, 40.0],
            "cost": [5.0, 2.0, 1.0],
        }
    )
    vis.push_update(df)
    data = vis.store.get_copy()
    assert data["mix_norm"] == [0.0, 1.0, 1.0]
    assert data["solvent_norm"] == [0.0, 0.5, 1.0]
    assert data["solvent_raw"] == ["water", "ethanol", "dmso"]

    vis.save_snapshot(str(tmp_path))
    assert (tmp_path / "visualizer.html").is_file()
    assert (tmp_path / "visualizer_full_data.csv").is_file()
    assert (tmp_path / "visualizer_nd_pareto.csv").is_file()


def test_bokeh_manager_emits_deprecation_message_on_start(capsys):
    mgr = VisualizerServerManager(port=0, warn_on_start=True)
    try:
        with pytest.warns(FutureWarning, match="removed in a future release"):
            mgr.sync_instance(
                instance_id="test_campaign",
                param_cols=["x"],
                resp_cols=["score"],
                resp_opt_dict={"score": False},
                param_bounds={"x": (0.0, 10.0)},
            )
        out = capsys.readouterr().out
        assert "DEPRECATION NOTICE" in out
    finally:
        mgr.stop()


def test_plotly_visualizer_service_options_requests_and_stream():
    store = CampaignVisualizationStore()
    planner = AxBOPlanner()
    planner.register_post_plan_observer(store.update_from_plan)

    req = PlanRequest(
        parameters=[
            PlanningParameter("x", AresDataType.FLOAT, 0.0, 10.0, [ParameterHistoryItem(1.0, 1.0), ParameterHistoryItem(5.0, 5.0), ParameterHistoryItem(8.0, 8.0)], is_planned=True),
            PlanningParameter("solvent", AresDataType.STRING, param_history=[ParameterHistoryItem("water", "water"), ParameterHistoryItem("ethanol", "ethanol"), ParameterHistoryItem("water", "water")], is_planned=True),
        ],
        settings={
            "Parameter Overrides": [{"parameter_name": "solvent", "choices_csv": "water, ethanol"}],
            "Minimize": [{"objective_name": "cost", "minimize": True}],
            "Verbose Output": False,
            "RNG Seed": 5,
        },
        analysis_results=[],
        analysis_data=[
            AnalysisDataEntry([Objective("score", 10.0), Objective("cost", 5.0)]),
            AnalysisDataEntry([Objective("score", 30.0), Objective("cost", 3.0)]),
            AnalysisDataEntry([Objective("score", 25.0), Objective("cost", 1.5)]),
        ],
    )
    planner.call_planner(req)

    vis_svc = AxPlotlyVisualizerService(store=store, port=0)
    try:
        wrapper = vis_svc.service._service_wrapper
        opts_resp = wrapper.GetVisualizationOptions(None, _MockContext())
        opt_map = {o.visualization_name: o for o in opts_resp.visualization_options}
        assert set(opt_map.keys()) == {
            AxPlotlyVisualizerService.VIS_HISTORY,
            AxPlotlyVisualizerService.VIS_PARETO,
            AxPlotlyVisualizerService.VIS_HYPERVOLUME,
            AxPlotlyVisualizerService.VIS_DIAGNOSTICS,
            AxPlotlyVisualizerService.VIS_SCATTER_2D,
        }
        # Planner-coupled visualizers must keep all input schema fields optional for ARES OS
        for v_name in (AxPlotlyVisualizerService.VIS_HISTORY, AxPlotlyVisualizerService.VIS_PARETO):
            for field_schema in opt_map[v_name].visualization_input_schema.fields.values():
                assert field_schema.optional is True

        # Request JSON payloads for History, Pareto, Hypervolume
        for v_name in (
            AxPlotlyVisualizerService.VIS_HISTORY,
            AxPlotlyVisualizerService.VIS_PARETO,
            AxPlotlyVisualizerService.VIS_HYPERVOLUME,
        ):
            r = visualizer_pb2.GetUpdatedVisualRequest(visualization_name=v_name)
            resp = wrapper.RequestUpdatedVisualization(r, _MockContext())
            payload = json.loads(resp.chart_json_data)
            assert "data" in payload and "layout" in payload
            assert len(payload["data"]) >= 1

        # Stream diagnostics returns valid Plotly JSON frames
        diag_req = visualizer_pb2.GetUpdatedVisualRequest(
            visualization_name=AxPlotlyVisualizerService.VIS_DIAGNOSTICS
        )
        frames = list(wrapper.StreamPlotlyVisualization(diag_req, _MockContext()))
        assert len(frames) >= 1
        for frame in frames:
            payload = json.loads(frame.chart_json_data)
            assert "data" in payload and "layout" in payload

        # Mapped 2D Scatter consumes incoming VisualizationDataPoint values directly
        scatter_req = visualizer_pb2.GetUpdatedVisualRequest(
            visualization_name=AxPlotlyVisualizerService.VIS_SCATTER_2D
        )
        for idx, (xv, yv) in enumerate([(1.0, 2.0), (2.0, 5.0)]):
            pt = scatter_req.visualization_data.add(index=idx)
            pt.values.fields["x"].CopyFrom(ares_value_utils.create_ares_value(xv))
            pt.values.fields["y"].CopyFrom(ares_value_utils.create_ares_value(yv))
        scatter_resp = wrapper.RequestUpdatedVisualization(scatter_req, _MockContext())
        scatter_payload = json.loads(scatter_resp.chart_json_data)
        assert scatter_payload["data"][0]["x"] == [1.0, 2.0]
        assert scatter_payload["data"][0]["y"] == [2.0, 5.0]
    finally:
        vis_svc.stop()
