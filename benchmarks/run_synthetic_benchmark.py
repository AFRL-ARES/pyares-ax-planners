#!/usr/bin/env python3
"""Benchmark runner for AxBOPlanner using pure-NumPy synthetic SOBO/MOBO landscapes."""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np
from PyAres import (
    AresDataType,
    Objective,
    Outcome,
    ParameterHistoryItem,
    PlanRequest,
    PlanningParameter,
)
from PyAres.Planning.planner_models import AnalysisDataEntry
from PyAres.test_tools import PlannerTestClient

from pyares_ax import AxBOPlanner
from synthetic_process_space import MultiObjectiveSyntheticResponse, SyntheticProcessResponse


def _build_request(
    param_bounds: dict[str, tuple[float, float]],
    history_params: list[dict[str, float]],
    history_outcomes: list[dict[str, float]],
    settings: dict[str, Any],
    batch_size: int,
) -> PlanRequest:
    planning_params: list[PlanningParameter] = []
    for name, (lo, hi) in param_bounds.items():
        hist = [
            ParameterHistoryItem(planned_value=row[name], achieved_value=row[name])
            for row in history_params
        ]
        planning_params.append(
            PlanningParameter(
                name=name,
                data_type=AresDataType.FLOAT,
                minimum_value=lo,
                maximum_value=hi,
                param_history=hist,
                is_planned=True,
                planner_name="Ax BO Planner",
            )
        )
    analysis_data = [
        AnalysisDataEntry(
            analysis_objectives=[Objective(k, v) for k, v in outcome.items()]
        )
        for outcome in history_outcomes
    ]
    return PlanRequest(
        parameters=planning_params,
        settings=settings,
        analysis_results=[],
        batch_size=batch_size,
        analysis_data=analysis_data,
    )


def run_benchmark(
    mode: str,
    iterations: int,
    batch_size: int,
    n_params: int,
    seed: int,
    grpc_port: int | None = None,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    all_names = [f"x{i + 1}" for i in range(n_params)]
    default_bounds = [(0.0, 100.0), (120.0, 300.0), (-5.0, 5.0), (0.0, 1.0), (-10.0, 10.0)]
    param_bounds = {
        all_names[i]: default_bounds[i] if i < len(default_bounds) else (0.0, 1.0)
        for i in range(n_params)
    }

    if mode == "sobo":
        surface = SyntheticProcessResponse(param_bounds, seed=seed)
        settings = {
            "Minimize": [{"objective_name": "score", "minimize": True}],
            "RNG Seed": seed,
            "Initialization Budget": max(4, n_params + 1),
            "Verbose Output": False,
        }
        eval_fn = lambda arm: {"score": surface.evaluate(arm)}  # noqa: E731
    else:
        mo_surface = MultiObjectiveSyntheticResponse(param_bounds, ("score", "cost"), seed=seed)
        settings = {
            "Minimize": [{"objective_name": "cost", "minimize": True}],
            "RNG Seed": seed,
            "Initialization Budget": max(4, n_params + 1),
            "Verbose Output": False,
        }
        eval_fn = mo_surface.evaluate

    planner = AxBOPlanner()
    client = PlannerTestClient(port=grpc_port, host="localhost") if grpc_port is not None else None
    if client is not None:
        client.check_status()
        client.get_info()

    history_params: list[dict[str, float]] = []
    history_outcomes: list[dict[str, float]] = []

    step = 0
    while step < iterations:
        cur_batch = min(batch_size, iterations - step)
        req = _build_request(param_bounds, history_params, history_outcomes, settings, cur_batch)
        if client is not None:
            resp = client.run_planning(req)
            if resp.outcome != Outcome.SUCCESS:
                raise RuntimeError(f"gRPC planning failed: {resp.error_string}")
            arms = [dict(zip(resp.parameter_names, [v for v in resp.parameter_values]))]
        else:
            plans = planner.call_planner(req)
            for p in plans:
                if p.outcome != Outcome.SUCCESS:
                    raise RuntimeError(f"Planning failed: {p.error_string}")
            arms = [
                {pp.parameter_name: pp.parameter_value for pp in p.planned_parameters}
                for p in plans
            ]

        for arm in arms:
            outcomes = eval_fn(arm)
            history_params.append(arm)
            history_outcomes.append(outcomes)
            step += 1

    return history_params, history_outcomes


def _plot_results(mode: str, outcomes: list[dict[str, float]]) -> None:
    import matplotlib.pyplot as plt

    iters = np.arange(1, len(outcomes) + 1)
    if mode == "sobo":
        vals = np.array([o["score"] for o in outcomes])
        best = np.minimum.accumulate(vals)
        fig, ax = plt.subplots()
        ax.plot(iters, vals, "o-", label="Observed score")
        ax.plot(iters, best, "D--", label="Best score (min)")
        ax.set_xlabel("Trial")
        ax.set_ylabel("Score")
        ax.legend()
    else:
        scores = np.array([o["score"] for o in outcomes])
        costs = np.array([o["cost"] for o in outcomes])
        fig, ax = plt.subplots()
        sc = ax.scatter(costs, scores, c=iters, cmap="viridis")
        ax.set_xlabel("Cost (min)")
        ax.set_ylabel("Score (max)")
        fig.colorbar(sc, label="Trial")
    fig.tight_layout()
    plt.show()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a synthetic AxBOPlanner benchmark.")
    parser.add_argument("--mode", choices=["sobo", "mobo"], default="sobo")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--params", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grpc-port", type=int, default=None)
    parser.add_argument("--no-plot", action="store_true", default=False)
    args = parser.parse_args()

    params, outcomes = run_benchmark(
        mode=args.mode,
        iterations=args.iterations,
        batch_size=args.batch_size,
        n_params=args.params,
        seed=args.seed,
        grpc_port=args.grpc_port,
    )
    print(f"Completed {len(outcomes)} {args.mode.upper()} trials (batch_size={args.batch_size}, dims={args.params}).")
    if args.mode == "sobo":
        best_idx = int(np.argmin([o["score"] for o in outcomes]))
        print(f"Best trial #{best_idx + 1}: score={outcomes[best_idx]['score']:.4f}, params={params[best_idx]}")
    else:
        best_s = max(o["score"] for o in outcomes)
        best_c = min(o["cost"] for o in outcomes)
        print(f"Best observed score (max)={best_s:.4f}, best observed cost (min)={best_c:.4f}")

    if not args.no_plot:
        _plot_results(args.mode, outcomes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
