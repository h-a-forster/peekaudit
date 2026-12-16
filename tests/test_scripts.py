"""Standalone scripts: wrapper logging and the upstream reproductions."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_study_logs_no_absolute_interpreter_path() -> None:
    mod = _load("run_study")
    cmd = [str(Path("/home/someone/project/.venv/bin/python")), "-m", "peekaudit", "run"]
    assert mod.loggable_command(cmd) == "python -m peekaudit run"


def test_published_progress_logs_hold_no_local_paths() -> None:
    for log in (ROOT / "docs" / "results").rglob("progress.log"):
        text = log.read_text(encoding="utf-8")
        assert ":\\" not in text and "/home/" not in text and "/Users/" not in text, log


def test_spotify_overrun_repro_values() -> None:
    mod = _load("spotify_overrun_repro")
    full = mod.adjusted_alpha(12)
    within = mod.adjusted_alpha(8)
    at10 = mod.adjusted_alpha(10).loc[10]
    assert abs(at10 - 0.0297) < 5e-4
    assert abs(full.loc[10] - 0.0198) < 5e-4
    assert abs(within.loc[8] - 0.0311) < 5e-4
    assert abs(full.loc[8] - 0.0128) < 5e-4


def test_gbstats_rare_conversion_repro_runs(capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _load("gbstats_rare_conversion_repro")
    mod.main(["--reps", "3", "--looks", "5", "--n", "2000"])
    out = capsys.readouterr().out
    assert "relative" in out and "absolute" in out


def test_gbstats_rare_conversion_repro_clopper_pearson_guards() -> None:
    import pytest

    mod = _load("gbstats_rare_conversion_repro")
    lo, hi = mod.clopper_pearson(0, 10)
    assert lo == 0.0 and 0.0 < hi < 1.0
    lo, hi = mod.clopper_pearson(10, 10)
    assert 0.0 < lo < 1.0 and hi == 1.0
    for k, n in ((-1, 10), (11, 10), (0, 0), (0, -5), (True, 10), (1, False)):
        with pytest.raises(ValueError):
            mod.clopper_pearson(k, n)


def test_gbstats_rare_conversion_repro_routes_through_adapter(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    from peekaudit.methods.gbstats_adapter import GbstatsSequential

    mod = _load("gbstats_rare_conversion_repro")
    seen: list[bool] = []
    orig = GbstatsSequential.evaluate_engine

    def spy(self: GbstatsSequential, stats: Any, ctx: Any) -> Any:
        seen.append(self.relative)
        return orig(self, stats, ctx)

    monkeypatch.setattr(GbstatsSequential, "evaluate_engine", spy)
    mod.main(["--reps", "2", "--looks", "3", "--n", "1000"])
    assert seen == [True, False]
    assert "relative" in capsys.readouterr().out


def _main_style(real: Any) -> type:
    """A test class with GrowthBook main's API (``([(a, b)], config)``, camelCase fields)
    around the real 0.8.0 one."""

    class MainStyle:
        def __init__(self, stats: list[tuple[Any, Any]], config: Any = None) -> None:
            ((a, b),) = stats
            self.res = (real(a, b, config) if config is not None else real(a, b)).compute_result()

        def compute_result(self) -> SimpleNamespace:
            r = self.res
            return SimpleNamespace(errorMessage=r.error_message, ci=r.ci, expected=r.expected,
                                   pValue=r.p_value, chanceToWin=None)  # fmt: skip

    return MainStyle


def test_gbstats_scripts_give_the_same_output_on_growthbook_main_api(monkeypatch, capsys) -> None:  # type: ignore[no-untyped-def]
    import gbstats.frequentist.tests as gt

    def run() -> str:
        _load("zero_count_example").gbstats()
        _load("gbstats_rare_conversion_repro").main(["--reps", "40", "--looks", "5", "--n", "2000"])
        return capsys.readouterr().out

    pypi = run()
    for name in ("TwoSidedTTest", "SequentialTwoSidedTTest"):
        monkeypatch.setattr(gt, name, _main_style(getattr(gt, name)))
    assert run() == pypi
    assert "error = 'ZERO_NEGATIVE_VARIANCE'" in pypi and "relative" in pypi


def test_spotify_single_unit_repro_reports_significance(capsys) -> None:  # type: ignore[no-untyped-def]
    mod = _load("spotify_single_unit_repro")
    mod.main()
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4 and all("is_significant True" in ln for ln in lines)
    assert "CI [1.0000, 1.0000]" in lines[0]


def test_product_rule_script_flags_any_count_that_differs_from_the_study() -> None:
    mod = _load("product_rule_sensitivity")
    summary = {
        "cells": [{"method": "m", "unit": "u", "schedule": "s", "rejections": 5}],
        "sensitivity_min_arm": [
            {"method": "m", "unit": "u", "schedule": "s", "rejections_guarded": 3}
        ],
    }

    def result(rejections: int, guarded: int) -> dict:  # type: ignore[type-arg]
        cell = {"rejections": rejections, "rejections_guarded": guarded}
        return {"unit": "u", "cells": {"m": {"s": cell}}}

    ok = result(5, 3)
    assert mod.check(ok, summary) == [] and ok["matches_run"]
    assert mod.check(result(4, 3), summary) == ["u m s"]
    assert mod.check(result(5, 2), summary) == ["u m s"]
    missing = {"unit": "u", "cells": {"m": {"other": {"rejections": 5}}}}
    assert mod.check(missing, summary) == ["u m other"] and not missing["matches_run"]
