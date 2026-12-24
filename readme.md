# PyAres Ax Planners (`v1.0.0`)

`pyares-ax` wraps Meta's Adaptive Experimentation (**Ax**, `ax-platform >= 1.4.0`, `ax.api.Client`) framework as **PyAres** (`>= 1.4.0b3`) gRPC planning and visualization services for **ARES OS** (`v2.8.0-beta.3+`, `ares-datamodel >= 0.43.0`).

> **Note (`v1.0.0` Breaking Modernization)**
> `v1.0.0` replaces the deprecated `AxClient` service API, the legacy `pyares_Ax` package name, and the split `start_pyares_sobo_planner.py` / `start_pyares_mobo_planner.py` launchers with the PEP 8 `pyares_ax` package (`AxPlannerBase`, `AxBOPlanner`) and unified `start_pyares_ax_planner.py` / `pyares-ax-planner` CLI.

## Features

- **Unified SOBO & MOBO Optimization**: Single `AxBOPlanner` built on `ax.api.Client` supporting single-objective, scalarized, and multi-objective campaigns with batch planning (`batch_size >= 1`).
- **Mixed Search Spaces**: Supports `NUMBER`, `FLOAT`, `INT`, `BOOLEAN`, and `STRING` (with explicit choices via `Parameter Overrides`), plus per-parameter `linear`/`log` scaling and exact decimal `step_size`.
- **Safe SymPy Implicit Parameters & Linear Bound Propagation**: Supports `"<name> = <expr>"` constants, derived values, and dependent ARES parameters using a restricted SymPy parser. For linear implicit parameters (e.g., `flow_4 = total_flow - (flow_1 + flow_2 + flow_3)`), finite ARES `[min, max]` bounds are automatically propagated into Ax linear parameter constraints.
- **Outcome Constraints & Failed Trial Resilience**: Supports Ax 1.4 outcome constraints (including constraints on objective metrics in MOBO) and maps `PLAN_FAILED`, `PLAN_UNACHIEVABLE`, and non-finite analyzer outputs cleanly to `mark_trial_failed` / `mark_trial_abandoned`.
- **Planner-Led Stopping Criteria**: Optional `Target Thresholds` and `Stagnation Window` / `Stagnation Tolerance` settings emit `ObjectiveStatus.OBJECTIVE_ACHIEVED`.
- **Dual Visualization**:
  - **Primary (Recommended)**: `AxPlotlyVisualizerService` (`PyAres.Visualizers.AresVisualizerService`, default port `7084`) serving interactive Plotly charts directly to **ARES OS v2.8+** (`PlotlyViewer.razor`).
  - **Deprecated**: Built-in Bokeh web dashboard (default port `5006`) — emits a deprecation notice on startup and **will be removed in a future release**.
- **Stateless Per-Request Design**: Reconstructs an isolated `ax.api.Client` on every request (safe for interleaved multi-campaign requests) and optionally writes `ax_client_snapshot.json`, `trials_summary.csv`/`.xlsx`, and Ax Plotly diagnostic HTML reports to `Output Folder`.

## Installation (Python >= 3.11)

A dedicated Python 3.11+ environment is recommended.

### Option A: `uv` (Recommended)

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Option B: `conda` / `mamba`

```bash
conda create -n pyares_ax python=3.12 pip
conda activate pyares_ax
pip install .
```

### Optional Fully-Bayesian (SAASBO) Support

To use `Generation Method = "quality"` (fully Bayesian NUTS via JAX/NumPyro), install the optional extra:

```bash
pip install ".[fully_bayesian]"
```

## Quick Start

Launch the unified planner and visualizer services:

```bash
python start_pyares_ax_planner.py
# or via the installed console script:
pyares-ax-planner
```

### CLI Options & Default Ports

Ports align with standard PyAres conventions:

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-p`, `--port` | `7082` | gRPC port for `AresPlannerService` |
| `-vp`, `--visualizer-port` | `7084` | gRPC port for `AresVisualizerService` (Plotly) |
| `-bp`, `--bokeh-port` | `5006` | HTTP port for deprecated Bokeh dashboard |
| `--local` / `--no-local` | `--local` | Bind to localhost only or expose on LAN |
| `--multi-objective` / `--no-multi-objective` | `--multi-objective` | Advertise `multi_objective_capable` to ARES OS |
| `--visualizer-service` / `--no-visualizer-service` | `--visualizer-service` | Enable/disable `AxPlotlyVisualizerService` |
| `--bokeh` / `--no-bokeh` | `--bokeh` | Enable/disable deprecated Bokeh dashboard |
| `--timeout` | `120` | RPC timeout advertised to ARES OS (seconds) |

> **Bokeh Deprecation Notice**
> When `--bokeh` is enabled, startup prints a `[DEPRECATION NOTICE]` and emits a `FutureWarning`. Pass `--no-bokeh` to disable it and connect ARES OS to the `AresVisualizerService` endpoint on port `7084` instead.

### Connecting in ARES OS (`v2.8.0-beta.3+`)

1. **Planner**: Add a remote planner pointing to `http://localhost:7082` (`Ax BO Planner`, `multi_objective_capable = True`).
2. **Visualizer (Recommended)**: Add a remote visualizer pointing to `http://localhost:7084` (`Ax Plotly Visualizer`). Planner-coupled charts (`Parameter & Objective History`, `Pareto Front`, `Hypervolume Progress`, `Ax Surrogate Diagnostics`) mark all input schema fields as optional so they can be added without echoing planned parameters back from devices. `Mapped 2D Scatter` requires `x` and `y` numeric bindings from any device output or analyzer objective.

## ARES OS Planner Settings Reference

| Setting | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `Seed Data` | `STRING` | `""` | Path to a `.csv`, `.xlsx`, or `.xls` seed dataset |
| `Constraints` | `STRING_ARRAY` | `[]` | Linear parameter constraints (supports `{constant}` placeholders) |
| `Implicit Values` | `STRING_ARRAY` | `[]` | SymPy rules `"<name> = <expr>"` for constants and implicit ARES parameters |
| `Parameter Value Type` | `STRING` | `"Planned"` | `"Planned"` or `"Achieved"` (fixed from legacy `"Acheived"` typo) |
| `Parameter Overrides` | `LIST<STRUCT>` | `[]` | `{parameter_name, scaling, step_size, choices_csv, is_ordered}` |
| `Minimize` | `LIST<STRUCT>` | `[]` | `{objective_name, minimize}` (objectives default to maximize) |
| `Objective Expression` | `STRING` | `""` | Optional Ax expression override (e.g., `"-cost, score"` or `"2*score - cost"`) |
| `Outcome Constraints` | `STRING_ARRAY` | `[]` | Ax outcome constraints (e.g., `["pressure <= 50.0"]`) |
| `Generation Method` | `STRING` | `"fast"` | `"fast"` (default BoTorch GP), `"quality"` (SAASBO), or `"random_search"` |
| `Initialization Budget` | `INT` | `0` | Sobol trials before BO starts (`0` = Ax automatic budget) |
| `Count Seed Data Toward Initialization` | `BOOLEAN` | `True` | Maps to `use_existing_trials_for_initialization` |
| `RNG Seed` | `INT` | `None` | Optional seed for reproducible Sobol initialization |
| `Target Thresholds` | `LIST<STRUCT>` | `[]` | `{objective_name, target_value}` to report `OBJECTIVE_ACHIEVED` |
| `Stagnation Window` | `INT` | `0` | Consecutive feasible trials without improvement before stopping (`0` = off) |
| `Stagnation Tolerance` | `NUMBER` | `1e-4` | Minimum relative improvement inside `Stagnation Window` |
| `Output Folder` | `STRING` | `""` | Optional directory for JSON snapshots, CSV/XLSX tables, and HTML reports |
| `Save Ax Diagnostics` | `BOOLEAN` | `False` | Export Ax `compute_analyses()` Plotly HTML cards into `Output Folder` |
| `Verbose Output` | `BOOLEAN` | `True` | Log captured Ax messages and proposed arms to stdout |

*Metric names that are Python keywords (such as `yield`) or contain spaces/symbols are automatically sanitized internally for Ax's expression parser.*

## Implementing a Custom Planner

Subclass `AxPlannerBase` and override the typed `ax.api.Client` hooks instead of implementing a raw-dict callback:

```python
from ax.api.client import Client
from PyAres import AresDataType

from pyares_ax import AxPlannerBase, ObjectiveSpec, PlanningContext


class MyCustomAxPlanner(AxPlannerBase):
    def __init__(self) -> None:
        super().__init__()
        self.name = "My Custom Ax Planner"
        self.version_number = "1.0.0"
        self.description = "Custom Ax 1.4 Client-based ARES planner."
        self.add_setting("Initialization Budget", AresDataType.INT, default_value=5)

    def build_objectives(self, request, settings, seed_objective_names):
        return [ObjectiveSpec(name="score", minimize=False)], "score", []

    def configure_generation_strategy(self, client: Client, ctx: PlanningContext) -> None:
        client.configure_generation_strategy(
            method="fast",
            initialization_budget=ctx.settings.get("Initialization Budget") or None,
        )


if __name__ == "__main__":
    service = MyCustomAxPlanner().create_planner_service(port=7082)
    service.start()
```

`AxPlannerBase` automatically handles parameter schema translation, SymPy implicit rules and linear bound propagation, seed/trial ingestion, metric name sanitization, failed/abandoned trial attachment, stopping evaluation, and snapshot export.

## Testing & Benchmarks

Run the automated test suite:

```bash
pytest -v tests/
```

Run the pure-NumPy synthetic SOBO or MOBO benchmark (no C `noise` extension required):

```bash
python benchmarks/run_synthetic_benchmark.py --mode sobo --iterations 20 --batch-size 1 --no-plot
python benchmarks/run_synthetic_benchmark.py --mode mobo --iterations 20 --batch-size 2 --no-plot
```

## License

This project is licensed under the MIT License. Copyright (c) 2026 AFRL-ARES.

## Distribution

**Distribution Statement A**. Approved for public release: distribution is unlimited. AFRL-2026-2820
