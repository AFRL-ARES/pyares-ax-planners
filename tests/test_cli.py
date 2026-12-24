"""Unit tests for the unified pyares_ax CLI and Bokeh startup deprecation notice."""

import warnings

import pytest

from pyares_ax.cli import build_parser, print_startup_banner


def test_cli_defaults_align_with_pyares_conventions():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.port == 7082
    assert args.visualizer_port == 7084
    assert args.bokeh_port == 5006
    assert args.local is True
    assert args.multi_objective is True
    assert args.visualizer_service is True
    assert args.bokeh is True
    assert args.timeout == 120


def test_cli_boolean_optional_action_flags_parse_false_correctly():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--no-local",
            "--no-multi-objective",
            "--no-visualizer-service",
            "--no-bokeh",
            "-p",
            "8080",
            "-vp",
            "8084",
            "-bp",
            "5010",
            "--timeout",
            "60",
        ]
    )
    assert args.local is False
    assert args.multi_objective is False
    assert args.visualizer_service is False
    assert args.bokeh is False
    assert args.port == 8080
    assert args.visualizer_port == 8084
    assert args.bokeh_port == 5010
    assert args.timeout == 60


def test_startup_banner_emits_bokeh_deprecation_notice_only_when_enabled(capsys):
    parser = build_parser()

    args_on = parser.parse_args([])
    with pytest.warns(FutureWarning, match="removed in a future release"):
        print_startup_banner(args_on)
    out_on = capsys.readouterr().out
    assert "[DEPRECATION NOTICE]" in out_on
    assert "Bokeh" in out_on
    assert "5006" in out_on
    assert "7084" in out_on

    args_off = parser.parse_args(["--no-bokeh"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        print_startup_banner(args_off)
    out_off = capsys.readouterr().out
    assert "[DEPRECATION NOTICE]" not in out_off
    assert not any(issubclass(w.category, FutureWarning) for w in caught)
