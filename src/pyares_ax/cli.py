"""Unified CLI entrypoint for launching the PyAres Ax BO Planner and Plotly visualizer services."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .bo_planner import AxBOPlanner
from .visualization import AxPlotlyVisualizerService, CampaignVisualizationStore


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
        default=7582,
        help="gRPC port for the AresPlannerService (default: 7582).",
    )
    parser.add_argument(
        "-vp",
        "--visualizer-port",
        type=int,
        default=7584,
        help="gRPC port for the PyAres AresVisualizerService Plotly endpoint (default: 7584).",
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
        "--timeout",
        type=int,
        default=120,
        help="Planner RPC timeout reported to ARES OS in seconds (default: 120).",
    )
    return parser


def print_startup_banner(args: argparse.Namespace) -> None:
    """Print startup summary for the planner and Plotly visualizer services."""
    host = "localhost" if args.local else "0.0.0.0"
    print("=" * 72)
    print("PyAres Ax BO Planner (v1.0.0)")
    print(f"  Planner gRPC Service : {host}:{args.port} (multi_objective={args.multi_objective})")
    if args.visualizer_service:
        print(f"  Plotly Visualizer    : {host}:{args.visualizer_port} (AresVisualizerService)")
    else:
        print("  Plotly Visualizer    : disabled (--no-visualizer-service)")
    print("=" * 72)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    print_startup_banner(args)

    store = CampaignVisualizationStore()
    planner = AxBOPlanner()
    planner.register_post_plan_observer(store.update_from_plan)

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

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
