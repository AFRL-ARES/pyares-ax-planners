"""Unified CLI entrypoint for launching the PyAres Ax BO Planner and visualizer services."""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence
from typing import Any

import pandas as pd

from .bo_planner import AxBOPlanner
from .models import PlanningContext
from .visualization import (
    BOKEH_DEPRECATION_MESSAGE,
    AxPlotlyVisualizerService,
    BokehIterativeVisualizer,
    CampaignVisualizationStore,
    VisualizerServerManager,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyares-ax-planner",
        description=(
            "Start the unified PyAres Ax Bayesian Optimization planner service "
            "(single- & multi-objective, mixed search spaces, Ax 1.4+ Client API)."
        ),
    )
    parser.add_argument(
        "-p",
        "--port",
        type=int,
        default=7082,
        help="gRPC port for the AresPlannerService (default: 7082).",
    )
    parser.add_argument(
        "-vp",
        "--visualizer-port",
        type=int,
        default=7084,
        help="gRPC port for the PyAres AresVisualizerService Plotly endpoint (default: 7084).",
    )
    parser.add_argument(
        "-bp",
        "--bokeh-port",
        type=int,
        default=5006,
        help="HTTP port for the deprecated built-in Bokeh web dashboard (default: 5006).",
    )
    parser.add_argument(
        "--local",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bind services to localhost only (use --no-local to expose on LAN).",
    )
    parser.add_argument(
        "--multi-objective",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Advertise multi-objective capability to ARES OS (default: True).",
    )
    parser.add_argument(
        "--visualizer-service",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start the PyAres AresVisualizerService Plotly gRPC endpoint (default: True).",
    )
    parser.add_argument(
        "--bokeh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start the deprecated built-in Bokeh web dashboard (default: True).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Planner RPC timeout reported to ARES OS in seconds (default: 120).",
    )
    return parser


def print_startup_banner(args: argparse.Namespace) -> None:
    """Print startup summary and Bokeh deprecation notice when applicable."""
    host = "localhost" if args.local else "0.0.0.0"
    print("=" * 72)
    print("PyAres Ax BO Planner (v1.0.0)")
    print(f"  Planner gRPC Service : {host}:{args.port} (multi_objective={args.multi_objective})")
    if args.visualizer_service:
        print(f"  Plotly Visualizer    : {host}:{args.visualizer_port} (AresVisualizerService)")
    else:
        print("  Plotly Visualizer    : disabled (--no-visualizer-service)")
    if args.bokeh:
        print(f"  Bokeh Dashboard      : http://{host}:{args.bokeh_port} (DEPRECATED)")
    else:
        print("  Bokeh Dashboard      : disabled (--no-bokeh)")
    print("=" * 72)

    if args.bokeh:
        notice = (
            f"[DEPRECATION NOTICE] The built-in Bokeh web visualizer (http://{host}:{args.bokeh_port}) "
            f"is deprecated and will be removed in a future release. Please transition to the "
            f"PyAres AresVisualizerService endpoint (port {args.visualizer_port})."
        )
        print(notice)
        warnings.warn(BOKEH_DEPRECATION_MESSAGE, FutureWarning, stacklevel=2)


def _attach_bokeh_observer(
    planner: AxBOPlanner,
    store: CampaignVisualizationStore,
    bokeh_manager: VisualizerServerManager,
) -> None:
    def on_plan(
        ctx: PlanningContext,
        proposed_arms: list[dict[str, Any]],
        diagnostic_figures: dict[str, Any],
    ) -> None:
        del proposed_arms, diagnostic_figures
        completed = [t for t in ctx.trials if t.status == "COMPLETED"]
        if not completed:
            return
        rows = [
            {"iteration": idx + 1, **t.parameters, **t.outcomes}
            for idx, t in enumerate(completed)
        ]
        df = pd.DataFrame(rows)
        bokeh_manager.sync_instance(
            instance_id=ctx.campaign_id,
            visualizer_cls=BokehIterativeVisualizer,
            param_cols=ctx.planner_param_names,
            resp_cols=ctx.objective_names,
            resp_opt_dict={o.name: o.minimize for o in ctx.objectives},
            param_bounds={p.name: p.bounds for p in ctx.planner_params},
            param_specs=ctx.planner_params,
        )
        bokeh_manager.push_update(df)
        if ctx.output_dir is not None:
            bokeh_manager.save_snapshot(str(ctx.output_dir))

    planner.register_post_plan_observer(on_plan)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    print_startup_banner(args)

    store = CampaignVisualizationStore()
    planner = AxBOPlanner()
    planner.register_post_plan_observer(store.update_from_plan)

    bokeh_manager: VisualizerServerManager | None = None
    if args.bokeh:
        bokeh_manager = VisualizerServerManager(port=args.bokeh_port, warn_on_start=False)
        _attach_bokeh_observer(planner, store, bokeh_manager)

    plotly_service: AxPlotlyVisualizerService | None = None
    if args.visualizer_service:
        plotly_service = AxPlotlyVisualizerService(
            store=store,
            port=args.visualizer_port,
            use_localhost=args.local,
        )

    planner_service = planner.create_planner_service(
        port=args.port,
        use_localhost=args.local,
        multi_objective_capable=args.multi_objective,
        timeout=args.timeout,
    )

    try:
        if plotly_service is not None:
            plotly_service.start(wait_for_termination=False)
        planner_service.start(wait_for_termination=True)
    except KeyboardInterrupt:
        print("\nShutting down PyAres Ax services...")
    finally:
        planner_service.stop()
        if plotly_service is not None:
            plotly_service.stop()
        if bokeh_manager is not None:
            bokeh_manager.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
