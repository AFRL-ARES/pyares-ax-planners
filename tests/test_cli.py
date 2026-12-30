"""Unit tests for the unified pyares_ax CLI and startup banner."""

import warnings

from pyares_ax.cli import build_parser, print_startup_banner


def test_cli_defaults_align_with_pyares_conventions():
    parser = build_parser()
    args = parser.parse_args([])
    assert args.port == 7582
    assert args.visualizer_port == 7584
    assert args.local is True
    assert args.multi_objective is True
    assert args.visualizer_service is True
    assert args.timeout == 120
    assert not hasattr(args, "bokeh")
    assert not hasattr(args, "bokeh_port")


def test_cli_boolean_optional_action_flags_parse_false_correctly():
    parser = build_parser()
    args = parser.parse_args(
        [
            "--no-local",
            "--no-multi-objective",
            "--no-visualizer-service",
            "-p",
            "8080",
            "-vp",
            "8084",
            "--timeout",
            "60",
        ]
    )
    assert args.local is False
    assert args.multi_objective is False
    assert args.visualizer_service is False
    assert args.port == 8080
    assert args.visualizer_port == 8084
    assert args.timeout == 60


def test_startup_banner_prints_ports_without_warnings(capsys):
    parser = build_parser()

    args_on = parser.parse_args([])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        print_startup_banner(args_on)
    out_on = capsys.readouterr().out
    assert "7582" in out_on
    assert "7584" in out_on
    assert "[DEPRECATION NOTICE]" not in out_on
    assert not any(issubclass(w.category, FutureWarning) for w in caught)

    args_off = parser.parse_args(["--no-visualizer-service"])
    print_startup_banner(args_off)
    out_off = capsys.readouterr().out
    assert "disabled (--no-visualizer-service)" in out_off
