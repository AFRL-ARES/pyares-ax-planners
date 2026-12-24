"""Deprecated Bokeh live web visualizer (scheduled for removal in a future release)."""

from __future__ import annotations

import threading
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bokeh.layouts import column, row
from bokeh.models import (
    ColumnDataSource,
    DataTable,
    HoverTool,
    NumberFormatter,
    Select,
    TableColumn,
    TabPanel,
    Tabs,
)
from bokeh.palettes import Category10, Category20, Viridis256
from bokeh.plotting import figure, output_file, save
from bokeh.server.server import Server

from ..math_utils import (
    build_minimization_matrix,
    calc_2d_pareto_indices,
    calc_nd_pareto_indices,
    compute_hypervolume_history,
    normalize_parameter_value,
)
from ..models import ObjectiveSpec, ParameterSpec

BOKEH_DEPRECATION_MESSAGE = (
    "The built-in Bokeh visualizer is deprecated and will be removed in a future release. "
    "Please transition to the PyAres AresVisualizerService."
)


class _ThreadSafeDataStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, list[Any]] = {}

    def update(self, new_data: dict[str, list[Any]]) -> None:
        with self._lock:
            self._data = new_data

    def get_copy(self) -> dict[str, list[Any]]:
        with self._lock:
            return {k: list(v) for k, v in self._data.items()}


class BokehIterativeVisualizer:
    """Interactive Bokeh dashboard supporting mixed numeric, boolean, and categorical parameters."""

    def __init__(
        self,
        param_cols: Sequence[str],
        resp_cols: Sequence[str],
        resp_opt_dict: dict[str, bool],
        param_bounds: dict[str, tuple[float, float] | None] | None = None,
        param_specs: Sequence[ParameterSpec] | None = None,
        emit_deprecation_warning: bool = True,
    ) -> None:
        if emit_deprecation_warning:
            warnings.warn(BOKEH_DEPRECATION_MESSAGE, FutureWarning, stacklevel=2)

        self.param_cols = list(param_cols)
        self.resp_cols = list(resp_cols)
        self.resp_opt_dict = dict(resp_opt_dict)
        self.param_bounds = dict(param_bounds or {})
        self.param_spec_map = {s.name: s for s in (param_specs or [])}
        self._obj_specs = [
            ObjectiveSpec(name=r, minimize=bool(self.resp_opt_dict.get(r, False)))
            for r in self.resp_cols
        ]

        self.store = _ThreadSafeDataStore()
        self.active_docs: set[Any] = set()
        self.active_docs_lock = threading.Lock()

        self.param_colors = self._get_color_map(self.param_cols)
        self.resp_colors = self._get_color_map(self.resp_cols)

    @staticmethod
    def _get_color_map(items: Sequence[str]) -> dict[str, str]:
        n = len(items)
        if n <= 10:
            palette = Category10[10]
        elif n <= 20:
            palette = Category20[20]
        else:
            step = max(1, len(Viridis256) // n)
            palette = [Viridis256[i * step] for i in range(n)]
        return {item: palette[i % len(palette)] for i, item in enumerate(items)}

    def _calc_2d_pareto_data(
        self, data: dict[str, list[Any]], x_resp: str, y_resp: str
    ) -> dict[str, list[Any]]:
        if not data or not data.get("iteration"):
            return {"x": [], "y": [], "iteration": []}
        xs = np.array(data[f"{x_resp}_raw"], dtype=float)
        ys = np.array(data[f"{y_resp}_raw"], dtype=float)
        iters = np.array(data["iteration"])
        idx = calc_2d_pareto_indices(
            xs,
            ys,
            x_minimize=self.resp_opt_dict.get(x_resp, False),
            y_minimize=self.resp_opt_dict.get(y_resp, False),
        )
        return {
            "x": xs[idx].tolist(),
            "y": ys[idx].tolist(),
            "iteration": iters[idx].tolist(),
        }

    def _calc_nd_pareto_indices(self, data: dict[str, list[Any]]) -> list[int]:
        if not data or not data.get("iteration") or not self._obj_specs:
            return []
        n_rows = len(data["iteration"])
        rows = [
            {r: float(data[f"{r}_raw"][i]) for r in self.resp_cols}
            for i in range(n_rows)
        ]
        m_min = build_minimization_matrix(rows, self._obj_specs, normalize=False)
        return calc_nd_pareto_indices(m_min)

    def _calc_nd_pareto_data(
        self, data: dict[str, list[Any]], x_resp: str, y_resp: str
    ) -> dict[str, list[Any]]:
        idx = self._calc_nd_pareto_indices(data)
        res: dict[str, list[Any]] = {"x": [], "y": [], "iteration": []}
        for p in self.param_cols:
            res[f"{p}_raw"] = []
        for r in self.resp_cols:
            res[f"{r}_raw"] = []
        if not idx:
            return res

        res["x"] = [data[f"{x_resp}_raw"][i] for i in idx]
        res["y"] = [data[f"{y_resp}_raw"][i] for i in idx]
        res["iteration"] = [data["iteration"][i] for i in idx]
        for p in self.param_cols:
            res[f"{p}_raw"] = [data[f"{p}_raw"][i] for i in idx]
        for r in self.resp_cols:
            res[f"{r}_raw"] = [data[f"{r}_raw"][i] for i in idx]
        return res

    def _calc_hv_data(self, data: dict[str, list[Any]]) -> dict[str, list[Any]]:
        if not data or not data.get("iteration") or not self._obj_specs:
            return {"iteration": [], "hypervolume": []}
        n_rows = len(data["iteration"])
        rows = [
            {r: float(data[f"{r}_raw"][i]) for r in self.resp_cols}
            for i in range(n_rows)
        ]
        hv_history = compute_hypervolume_history(rows, self._obj_specs)
        return {"iteration": list(data["iteration"]), "hypervolume": hv_history}

    @staticmethod
    def style_figure(fig: Any, title_size: str = "14pt", label_size: str = "12pt", tick_size: str = "10pt") -> None:
        fig.title.text_font_size = title_size
        fig.title.text_font_style = "bold"
        for axis in (fig.xaxis, fig.yaxis):
            axis.axis_label_text_font_size = label_size
            axis.axis_label_text_font_style = "bold"
            axis.major_label_text_font_size = tick_size
            axis.major_label_text_font_style = "normal"

    def _build_ui(self, initial_data: dict[str, list[Any]] | None = None):
        data = initial_data or {"iteration": []}
        source = ColumnDataSource(data=data)
        x_resp = self.resp_cols[0]
        y_resp = self.resp_cols[1] if len(self.resp_cols) > 1 else self.resp_cols[0]

        pareto_2d_source = ColumnDataSource(data=self._calc_2d_pareto_data(data, x_resp, y_resp))
        pareto_nd_source = ColumnDataSource(data=self._calc_nd_pareto_data(data, x_resp, y_resp))
        hv_source = ColumnDataSource(data=self._calc_hv_data(data))

        p1, p2 = self._build_ts_plots(source)
        (
            x_select,
            y_select,
            p_pareto,
            pareto_bg,
            pareto_hover,
            pareto_nd_scatter,
            pareto_table,
        ) = self._build_pareto(x_resp, y_resp, source, pareto_2d_source, pareto_nd_source)
        p_hv = self._build_hv_plot(hv_source, x_range=p1.x_range)

        ts_layout = column(p1, p2, sizing_mode="stretch_width")
        pareto_layout = column(
            row(x_select, y_select, sizing_mode="stretch_width"),
            p_pareto,
            p_hv,
            pareto_table,
            sizing_mode="stretch_width",
        )
        layout = Tabs(
            tabs=[
                TabPanel(child=ts_layout, title="Time Series"),
                TabPanel(child=pareto_layout, title="Pareto Front"),
            ],
            sizing_mode="stretch_width",
        )
        return (
            layout,
            source,
            pareto_2d_source,
            pareto_nd_source,
            hv_source,
            x_select,
            y_select,
            p_pareto,
            pareto_bg,
            pareto_hover,
            pareto_nd_scatter,
        )

    def _build_ts_plots(self, source: ColumnDataSource):
        p1 = figure(
            title="Parameters vs. Iteration",
            x_axis_label="Iteration",
            y_axis_label="Normalized Range [0, 1]",
            height=350,
            sizing_mode="stretch_width",
        )
        self.style_figure(p1)
        for p in self.param_cols:
            c = self.param_colors[p]
            p1.line(x="iteration", y=f"{p}_norm", source=source, color=c, line_width=2)
            r = p1.scatter(
                x="iteration",
                y=f"{p}_norm",
                source=source,
                size=8,
                fill_color=c,
                line_color="black",
                hover_fill_color="#FF007F",
                legend_label=p,
            )
            p1.add_tools(
                HoverTool(
                    renderers=[r],
                    mode="vline",
                    tooltips=[
                        ("Iteration", "@iteration"),
                        ("Parameter", p),
                        ("Actual Value", f"@{p}_raw"),
                    ],
                )
            )

        p2 = figure(
            title="Responses & Best Achieved vs. Iteration",
            x_axis_label="Iteration",
            y_axis_label="Normalized Range [0, 1]",
            x_range=p1.x_range,
            height=350,
            sizing_mode="stretch_width",
        )
        self.style_figure(p2)
        for resp in self.resp_cols:
            c = self.resp_colors[resp]
            goal = "Min" if self.resp_opt_dict.get(resp, False) else "Max"
            r_scat = p2.scatter(
                x="iteration",
                y=f"{resp}_norm",
                source=source,
                size=9,
                fill_color=c,
                line_color="darkgray",
                hover_fill_color="#FF007F",
                legend_label=f"{resp} (val)",
            )
            p2.line(
                x="iteration",
                y=f"{resp}_best_norm",
                source=source,
                color=c,
                line_width=2,
                line_dash="dashed",
            )
            r_best = p2.scatter(
                x="iteration",
                y=f"{resp}_best_norm",
                source=source,
                size=7,
                fill_color="white",
                line_color=c,
                hover_fill_color="#FF007F",
                legend_label=f"{resp} (best {goal})",
            )
            p2.add_tools(
                HoverTool(
                    renderers=[r_scat, r_best],
                    mode="vline",
                    tooltips=[
                        ("Iteration", "@iteration"),
                        ("Response", resp),
                        ("Actual Value", f"@{resp}_raw"),
                        ("Best So Far", f"@{resp}_best_raw"),
                    ],
                )
            )

        for p in (p1, p2):
            if p.legend:
                leg = p.legend[0]
                p.add_layout(leg, "right")
                leg.click_policy = "hide"
        return p1, p2

    def _build_pareto(
        self,
        x_resp: str,
        y_resp: str,
        source: ColumnDataSource,
        pareto_2d_source: ColumnDataSource,
        pareto_nd_source: ColumnDataSource,
    ):
        x_select = Select(title="X-Axis Response:", value=x_resp, options=self.resp_cols)
        y_select = Select(title="Y-Axis Response:", value=y_resp, options=self.resp_cols)
        if len(self.resp_cols) <= 2:
            x_select.visible = False
            y_select.visible = False

        p_pareto = figure(
            title="Pareto Front Analysis",
            x_axis_label=x_resp,
            y_axis_label=y_resp,
            height=400,
            sizing_mode="stretch_width",
        )
        self.style_figure(p_pareto)

        pareto_bg = p_pareto.scatter(
            x=f"{x_resp}_raw",
            y=f"{y_resp}_raw",
            source=source,
            color="lightgray",
            size=7,
            hover_fill_color="#FF007F",
            legend_label="All Iterations",
        )
        p_pareto.line(
            x="x",
            y="y",
            source=pareto_2d_source,
            color="deepskyblue",
            line_width=2,
            line_dash="dashed",
            legend_label="2D Pareto Front",
        )
        p_pareto.scatter(
            x="x",
            y="y",
            source=pareto_2d_source,
            color="deepskyblue",
            size=8,
            line_color="blue",
            legend_label="2D Optimal",
        )
        pareto_nd_scatter = p_pareto.scatter(
            x="x",
            y="y",
            source=pareto_nd_source,
            marker="star",
            size=12,
            fill_color="gold",
            line_color="darkorange",
            legend_label="N-D Pareto Optimal",
        )
        pareto_hover = HoverTool(
            renderers=[pareto_bg, pareto_nd_scatter],
            tooltips=[
                ("Iteration", "@iteration"),
                (x_resp, f"@{x_resp}_raw"),
                (y_resp, f"@{y_resp}_raw"),
            ],
        )
        p_pareto.add_tools(pareto_hover)
        if p_pareto.legend:
            leg = p_pareto.legend[0]
            p_pareto.add_layout(leg, "right")
            leg.click_policy = "hide"

        table_columns = [TableColumn(field="iteration", title="Iteration", width=60)]
        for p in self.param_cols:
            spec = self.param_spec_map.get(p)
            is_numeric = spec.is_numeric if spec is not None else (p in self.param_bounds and self.param_bounds[p] is not None)
            if is_numeric:
                table_columns.append(
                    TableColumn(
                        field=f"{p}_raw",
                        title=f"Param: {p}",
                        formatter=NumberFormatter(format="0.0000"),
                    )
                )
            else:
                table_columns.append(TableColumn(field=f"{p}_raw", title=f"Param: {p}"))

        for r in self.resp_cols:
            goal = "Min" if self.resp_opt_dict.get(r, False) else "Max"
            table_columns.append(
                TableColumn(
                    field=f"{r}_raw",
                    title=f"Resp: {r} ({goal})",
                    formatter=NumberFormatter(format="0.0000"),
                )
            )

        pareto_table = DataTable(
            source=pareto_nd_source,
            columns=table_columns,
            height=200,
            sizing_mode="stretch_width",
            index_position=None,
        )
        return (
            x_select,
            y_select,
            p_pareto,
            pareto_bg,
            pareto_hover,
            pareto_nd_scatter,
            pareto_table,
        )

    def _build_hv_plot(self, hv_source: ColumnDataSource, x_range=None):
        p_hv = figure(
            title="Hypervolume Indicator Progress",
            x_axis_label="Iteration",
            y_axis_label="Hypervolume Indicator",
            x_range=x_range,
            height=300,
            sizing_mode="stretch_width",
        )
        self.style_figure(p_hv)
        p_hv.line(x="iteration", y="hypervolume", source=hv_source, color="purple", line_width=2, legend_label="Hypervolume")
        r_scat = p_hv.scatter(
            x="iteration",
            y="hypervolume",
            source=hv_source,
            size=7,
            fill_color="purple",
            line_color="black",
            hover_fill_color="#FF007F",
            legend_label="Hypervolume",
        )
        p_hv.add_tools(
            HoverTool(
                renderers=[r_scat],
                mode="vline",
                tooltips=[("Iteration", "@iteration"), ("Hypervolume", "@hypervolume{0.0000}")],
            )
        )
        if p_hv.legend:
            leg = p_hv.legend[0]
            p_hv.add_layout(leg, "right")
            leg.click_policy = "hide"
        return p_hv

    def bkapp(self, doc: Any) -> None:
        with self.active_docs_lock:
            self.active_docs.add(doc)
        doc.on_session_destroyed(lambda _ctx: self.active_docs.discard(doc))

        (
            layout,
            source,
            pareto_2d_source,
            pareto_nd_source,
            hv_source,
            x_select,
            y_select,
            p_pareto,
            pareto_bg,
            pareto_hover,
            _pareto_nd_scatter,
        ) = self._build_ui(self.store.get_copy())

        def update_pareto() -> None:
            data = self.store.get_copy()
            pareto_2d_source.data = self._calc_2d_pareto_data(data, x_select.value, y_select.value)
            pareto_nd_source.data = self._calc_nd_pareto_data(data, x_select.value, y_select.value)
            hv_source.data = self._calc_hv_data(data)

        def on_dropdown_change(_attr, _old, _new) -> None:
            pareto_bg.glyph.x = f"{x_select.value}_raw"
            pareto_bg.glyph.y = f"{y_select.value}_raw"
            p_pareto.xaxis.axis_label = x_select.value
            p_pareto.yaxis.axis_label = y_select.value
            pareto_hover.tooltips = [
                ("Iteration", "@iteration"),
                (x_select.value, f"@{x_select.value}_raw"),
                (y_select.value, f"@{y_select.value}_raw"),
            ]
            update_pareto()

        x_select.on_change("value", on_dropdown_change)
        y_select.on_change("value", on_dropdown_change)

        def refresh_session_data() -> None:
            latest = self.store.get_copy()
            if latest:
                source.data = latest
                update_pareto()

        doc.user_refresh = refresh_session_data
        doc.add_root(layout)

    def _transform_dataframe(self, df: pd.DataFrame) -> dict[str, list[Any]]:
        """Convert dataframe into Bokeh plot columns with mixed-type parameter support."""
        if len(df) == 0:
            return {"iteration": []}
        data: dict[str, list[Any]] = {
            "iteration": (
                df["iteration"].tolist()
                if "iteration" in df.columns
                else list(range(1, len(df) + 1))
            )
        }
        for p in self.param_cols:
            raw_vals = df[p].tolist() if p in df.columns else [None] * len(df)
            data[f"{p}_raw"] = raw_vals
            spec = self.param_spec_map.get(p)
            if spec is not None:
                data[f"{p}_norm"] = [normalize_parameter_value(spec, v) for v in raw_vals]
            else:
                bounds = self.param_bounds.get(p)
                if bounds is not None and bounds[1] != bounds[0]:
                    lo, hi = float(bounds[0]), float(bounds[1])
                    data[f"{p}_norm"] = [
                        float((float(v) - lo) / (hi - lo)) if pd.notna(v) else 0.5
                        for v in raw_vals
                    ]
                else:
                    # Fallback for un-typed boolean or string parameters
                    unique_vals = list(dict.fromkeys(str(v) for v in raw_vals))
                    if len(unique_vals) <= 1:
                        data[f"{p}_norm"] = [0.5] * len(raw_vals)
                    else:
                        idx_map = {k: i / (len(unique_vals) - 1) for i, k in enumerate(unique_vals)}
                        data[f"{p}_norm"] = [idx_map[str(v)] for v in raw_vals]

        for r in self.resp_cols:
            r_raw = pd.to_numeric(df[r], errors="coerce") if r in df.columns else pd.Series([np.nan] * len(df))
            data[f"{r}_raw"] = r_raw.tolist()
            finite = r_raw.dropna()
            if len(finite) == 0:
                data[f"{r}_norm"] = [np.nan] * len(r_raw)
                data[f"{r}_best_raw"] = [np.nan] * len(r_raw)
                data[f"{r}_best_norm"] = [np.nan] * len(r_raw)
                continue
            r_min, r_max = float(finite.min()), float(finite.max())
            denom = r_max - r_min
            is_min = self.resp_opt_dict.get(r, False)
            best_raw = r_raw.cummin() if is_min else r_raw.cummax()
            data[f"{r}_best_raw"] = best_raw.tolist()
            if denom != 0.0:
                data[f"{r}_norm"] = ((r_raw - r_min) / denom).tolist()
                data[f"{r}_best_norm"] = ((best_raw - r_min) / denom).tolist()
            else:
                data[f"{r}_norm"] = [0.5] * len(r_raw)
                data[f"{r}_best_norm"] = [0.5] * len(r_raw)
        return data

    def push_update(self, df: pd.DataFrame) -> None:
        data = self._transform_dataframe(df)
        self.store.update(data)

        with self.active_docs_lock:
            docs = list(self.active_docs)
        for d in docs:
            def cb(doc_ref=d) -> None:
                try:
                    if hasattr(doc_ref, "user_refresh"):
                        doc_ref.user_refresh()
                except Exception:
                    pass

            d.add_next_tick_callback(cb)

    def save_snapshot(self, filepath: str) -> None:
        current_data = self.store.get_copy()
        snapshot_layout, *_ = self._build_ui(current_data)
        out_dir = Path(filepath)
        out_dir.mkdir(parents=True, exist_ok=True)
        output_file(
            str(out_dir / "visualizer.html"),
            mode="inline",
            title="Iteration Archive (Deprecated Bokeh Visualizer)",
        )
        save(snapshot_layout)

        if current_data and current_data.get("iteration"):
            full_df = pd.DataFrame(current_data)
            full_df.to_csv(out_dir / "visualizer_full_data.csv", index=False)
            nd_indices = self._calc_nd_pareto_indices(current_data)
            full_df.iloc[nd_indices].copy().to_csv(out_dir / "visualizer_nd_pareto.csv", index=False)


class VisualizerServerManager:
    """Manages lifecycle of the deprecated Bokeh web dashboard server."""

    def __init__(self, port: int = 5006, warn_on_start: bool = True) -> None:
        self.port = port
        self.warn_on_start = warn_on_start
        self.current_instance_id: str | None = None
        self.server: Server | None = None
        self.io_thread: threading.Thread | None = None
        self.visualizer: BokehIterativeVisualizer | None = None
        self._lock = threading.Lock()
        self._warned = False

    def _emit_deprecation_notice(self) -> None:
        if self.warn_on_start and not self._warned:
            self._warned = True
            print(f"[DEPRECATION NOTICE] {BOKEH_DEPRECATION_MESSAGE}")
            warnings.warn(BOKEH_DEPRECATION_MESSAGE, FutureWarning, stacklevel=3)

    def sync_instance(self, instance_id: str, visualizer_cls=BokehIterativeVisualizer, **visualizer_kwargs):
        with self._lock:
            if self.current_instance_id == instance_id and self.server is not None:
                return self.visualizer

            self._emit_deprecation_notice()
            if self.server is not None:
                self._stop_server_unlocked()

            visualizer_kwargs.setdefault("emit_deprecation_warning", False)
            self.visualizer = visualizer_cls(**visualizer_kwargs)
            self.server = Server(
                {"/": self.visualizer.bkapp},
                port=self.port,
                allow_websocket_origin=["*"],
            )
            self.server.start()
            self.io_thread = threading.Thread(target=self.server.io_loop.start, daemon=True)
            self.io_thread.start()
            self.current_instance_id = instance_id
            return self.visualizer

    def _stop_server_unlocked(self) -> None:
        if self.server is not None:
            try:
                self.server.stop()
                if self.server.io_loop is not None:
                    self.server.io_loop.add_callback(self.server.io_loop.stop)
                if self.io_thread is not None and self.io_thread.is_alive():
                    self.io_thread.join(timeout=3.0)
            finally:
                self.server = None
                self.io_thread = None
                self.visualizer = None
                self.current_instance_id = None

    def stop(self) -> None:
        with self._lock:
            self._stop_server_unlocked()

    def push_update(self, df: pd.DataFrame) -> None:
        with self._lock:
            if self.visualizer is not None:
                self.visualizer.push_update(df)

    def save_snapshot(self, filepath: str) -> None:
        with self._lock:
            if self.visualizer is not None:
                self.visualizer.save_snapshot(filepath)
