"""PyAres AresVisualizerService (Plotly gRPC) integration for ARES OS v2.8+."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PyAres.Models import AresDataType, AresSchemaEntry
from PyAres.Visualizers import AresVisualizerService, VisualizationRequest

from .state_store import CampaignVisualizationStore


def _empty_figure(title: str, message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14},
    )
    fig.update_layout(
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        template="plotly_white",
    )
    return fig


class AxPlotlyVisualizerService:
    """Hosts Ax campaign Plotly visualizations over PyAres `AresVisualizerService` gRPC.

    Designed for ARES OS `v2.8.0-beta.3+` (`RemoteVisualizer` + `PlotlyViewer.razor`).
    Planner-coupled visualizations expose only `optional=True` input schemas so users can
    attach them in ARES OS without failing validation on un-echoed planned parameters.
    """

    VIS_HISTORY = "Parameter & Objective History"
    VIS_PARETO = "Pareto Front"
    VIS_HYPERVOLUME = "Hypervolume Progress"
    VIS_DIAGNOSTICS = "Ax Surrogate Diagnostics"
    VIS_SCATTER_2D = "Mapped 2D Scatter"

    def __init__(
        self,
        store: CampaignVisualizationStore,
        port: int = 7084,
        use_localhost: bool = True,
        name: str = "Ax Plotly Visualizer",
        version: str = "1.0.0",
        description: str = "Interactive Plotly visualizations for Ax Bayesian optimization campaigns.",
        timeout: int = 30,
    ) -> None:
        self.store = store
        self.port = port
        self.service = AresVisualizerService(
            name=name,
            version=version,
            description=description,
            timeout=timeout,
            use_localhost=use_localhost,
            port=port,
        )
        self._register_visualizations()

    def _register_visualizations(self) -> None:
        optional_num = lambda desc: AresSchemaEntry(  # noqa: E731
            type=AresDataType.NUMBER,
            optional=True,
            description=desc,
        )
        self.service.add_visualization(
            visualization_name=self.VIS_HISTORY,
            custom_visualization_logic=self.render_history,
            visualization_input_schema={
                "objective_1": optional_num("Optional live binding for primary objective."),
                "objective_2": optional_num("Optional live binding for secondary objective."),
                "objective_3": optional_num("Optional live binding for tertiary objective."),
            },
            chart_type="line",
        )
        self.service.add_visualization(
            visualization_name=self.VIS_PARETO,
            custom_visualization_logic=self.render_pareto,
            visualization_input_schema={
                "x_objective": optional_num("Optional live binding for X-axis objective."),
                "y_objective": optional_num("Optional live binding for Y-axis objective."),
            },
            chart_type="scatter",
        )
        self.service.add_visualization(
            visualization_name=self.VIS_HYPERVOLUME,
            custom_visualization_logic=self.render_hypervolume,
            visualization_input_schema=None,
            chart_type="line",
        )
        self.service.add_visualization(
            visualization_name=self.VIS_DIAGNOSTICS,
            custom_visualization_logic=self.render_diagnostics,
            visualization_input_schema=None,
            chart_type="diagnostic",
        )
        self.service.add_visualization(
            visualization_name=self.VIS_SCATTER_2D,
            custom_visualization_logic=self.render_mapped_scatter,
            visualization_input_schema={
                "x": AresSchemaEntry(
                    type=AresDataType.NUMBER,
                    optional=False,
                    description="X-axis numeric output or objective.",
                ),
                "y": AresSchemaEntry(
                    type=AresDataType.NUMBER,
                    optional=False,
                    description="Y-axis numeric output or objective.",
                ),
            },
            chart_type="scatter",
        )

    def start(self, wait_for_termination: bool = False) -> None:
        self.service.start(wait_for_termination=wait_for_termination)

    def stop(self) -> None:
        self.service.stop()

    def render_history(self, request: VisualizationRequest) -> go.Figure:
        data = self.store.compute_normalized_table(request.visualization_data)
        _, param_specs, obj_specs = self.store.resolve_dataframe(request.visualization_data)
        iterations = data.get("iteration", [])
        if not iterations:
            return _empty_figure(self.VIS_HISTORY, "No completed trials yet.")

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("Parameters (Normalized [0, 1])", "Objectives & Best So Far (Normalized [0, 1])"),
            vertical_spacing=0.12,
        )
        for spec in param_specs:
            fig.add_trace(
                go.Scatter(
                    x=iterations,
                    y=data[f"{spec.name}_norm"],
                    customdata=data[f"{spec.name}_raw"],
                    mode="lines+markers",
                    name=f"Param: {spec.name}",
                    hovertemplate="Iter %{x}<br>" + spec.name + ": %{customdata}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        for obj in obj_specs:
            goal = "Min" if obj.minimize else "Max"
            fig.add_trace(
                go.Scatter(
                    x=iterations,
                    y=data[f"{obj.name}_norm"],
                    customdata=data[f"{obj.name}_raw"],
                    mode="markers",
                    name=f"{obj.name} (val)",
                    hovertemplate="Iter %{x}<br>" + obj.name + ": %{customdata:.4g}<extra></extra>",
                ),
                row=2,
                col=1,
            )
            fig.add_trace(
                go.Scatter(
                    x=iterations,
                    y=data[f"{obj.name}_best_norm"],
                    customdata=data[f"{obj.name}_best_raw"],
                    mode="lines+markers",
                    line={"dash": "dash"},
                    name=f"{obj.name} (best {goal})",
                    hovertemplate="Iter %{x}<br>Best " + obj.name + ": %{customdata:.4g}<extra></extra>",
                ),
                row=2,
                col=1,
            )

        fig.update_layout(
            title=self.VIS_HISTORY,
            xaxis2_title="Iteration",
            yaxis_title="Normalized [0, 1]",
            yaxis2_title="Normalized [0, 1]",
            template="plotly_white",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        )
        return fig

    def render_pareto(self, request: VisualizationRequest) -> go.Figure:
        data = self.store.compute_normalized_table(request.visualization_data)
        _, _, obj_specs = self.store.resolve_dataframe(request.visualization_data)
        iterations = data.get("iteration", [])
        if not iterations or not obj_specs:
            return _empty_figure(self.VIS_PARETO, "No completed trials yet.")

        x_name = obj_specs[0].name
        y_name = obj_specs[1].name if len(obj_specs) > 1 else obj_specs[0].name
        p2d_idx, pnd_idx, _ = self.store.compute_pareto_and_hv(data, obj_specs, x_name, y_name)

        xs = data[f"{x_name}_raw"]
        ys = data[f"{y_name}_raw"]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                customdata=iterations,
                mode="markers",
                name="All Trials",
                marker={"color": "lightgray", "size": 8},
                hovertemplate=f"Iter %{{customdata}}<br>{x_name}: %{{x:.4g}}<br>{y_name}: %{{y:.4g}}<extra></extra>",
            )
        )
        if p2d_idx:
            fig.add_trace(
                go.Scatter(
                    x=[xs[i] for i in p2d_idx],
                    y=[ys[i] for i in p2d_idx],
                    customdata=[iterations[i] for i in p2d_idx],
                    mode="lines+markers",
                    name="2D Pareto Front",
                    line={"color": "deepskyblue", "dash": "dash", "width": 2},
                    marker={"color": "deepskyblue", "size": 9},
                )
            )
        if pnd_idx:
            fig.add_trace(
                go.Scatter(
                    x=[xs[i] for i in pnd_idx],
                    y=[ys[i] for i in pnd_idx],
                    customdata=[iterations[i] for i in pnd_idx],
                    mode="markers",
                    name="N-D Pareto Optimal",
                    marker={"color": "gold", "symbol": "star", "size": 14, "line": {"color": "darkorange", "width": 1}},
                )
            )

        fig.update_layout(
            title=self.VIS_PARETO,
            xaxis_title=x_name,
            yaxis_title=y_name,
            template="plotly_white",
        )
        return fig

    def render_hypervolume(self, request: VisualizationRequest) -> go.Figure:
        data = self.store.compute_normalized_table(request.visualization_data)
        _, _, obj_specs = self.store.resolve_dataframe(request.visualization_data)
        iterations = data.get("iteration", [])
        if not iterations or not obj_specs:
            return _empty_figure(self.VIS_HYPERVOLUME, "No completed trials yet.")

        x_name = obj_specs[0].name
        y_name = obj_specs[1].name if len(obj_specs) > 1 else obj_specs[0].name
        _, _, hv_history = self.store.compute_pareto_and_hv(data, obj_specs, x_name, y_name)

        fig = go.Figure(
            data=[
                go.Scatter(
                    x=iterations,
                    y=hv_history,
                    mode="lines+markers",
                    name="Hypervolume",
                    line={"color": "purple", "width": 2},
                )
            ]
        )
        fig.update_layout(
            title=self.VIS_HYPERVOLUME,
            xaxis_title="Iteration",
            yaxis_title="Normalized Hypervolume Indicator",
            template="plotly_white",
        )
        return fig

    def render_diagnostics(self, request: VisualizationRequest) -> list[go.Figure]:
        snap = self.store.get_snapshot()
        if not snap.ax_diagnostic_figures:
            return [
                _empty_figure(
                    self.VIS_DIAGNOSTICS,
                    "Ax surrogate diagnostics appear after at least 3 completed trials.",
                )
            ]
        return list(snap.ax_diagnostic_figures.values())

    def render_mapped_scatter(self, request: VisualizationRequest) -> go.Figure:
        points = request.visualization_data or []
        if not points:
            return _empty_figure(self.VIS_SCATTER_2D, "Waiting for mapped data points from ARES OS.")
        iters = [pt.index + 1 for pt in points]
        xs = [pt.values.get("x") for pt in points]
        ys = [pt.values.get("y") for pt in points]
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=xs,
                    y=ys,
                    customdata=iters,
                    mode="lines+markers",
                    marker={"size": 9, "color": iters, "colorscale": "Viridis", "showscale": True},
                    hovertemplate="Iter %{customdata}<br>x: %{x}<br>y: %{y}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            title=self.VIS_SCATTER_2D,
            xaxis_title="x",
            yaxis_title="y",
            template="plotly_white",
        )
        return fig
