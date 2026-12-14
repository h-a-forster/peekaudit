"""Report: families, Holm verdicts, gates and output files on a tiny run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from peekaudit.report import build_rows, classify, report
from peekaudit.runner import StudyConfig, run_study

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

TINY = StudyConfig(
    "tiny-report",
    r_aa=400,
    r_ab=200,
    k_verify=1,
    k_verify_slow=0,
    chunk=200,
    methods=("ref.naive_z", "ref.acs", "ref.gst_obf", "gbstats.seq.rel"),
    schedules=("fixed1", "daily14", "overrun21"),
    units=("normal-n1000-b50-aa", "normal-n1000-b50-ab", "pareto_a15-n1000-b50-aa"),
)


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    d = tmp_path_factory.mktemp("run")
    run_study(TINY, d, workers=1, echo=lambda _: None)
    return d


def test_families_and_verdicts(run_dir: Path) -> None:
    from peekaudit.report import load_units

    _, units = load_units(run_dir)
    rows = build_rows(units)
    classify(rows)

    def row(method: str, unit: str, sched: str) -> dict:  # type: ignore[type-arg]
        return next(
            r for r in rows if (r["method"], r["unit"], r["schedule"]) == (method, unit, sched)
        )

    peeked = row("ref.naive_z", "normal-n1000-b50-aa", "daily14")
    assert peeked["family"] == "informational" and peeked["verdict"] == "informational"
    assert peeked["rate"] > 0.15
    fixed = row("ref.naive_z", "normal-n1000-b50-aa", "fixed1")
    assert fixed["family"] == "fpr_primary" and fixed["holm_m"] == 1
    assert row("ref.acs", "pareto_a15-n1000-b50-aa", "daily14")["family"] == "fpr_stress"
    assert row("ref.gst_obf", "normal-n1000-b50-aa", "overrun21")["family"] == "informational"
    assert row("ref.acs", "normal-n1000-b50-aa", "daily14")["holm_m"] == 3
    ab = row("ref.acs", "normal-n1000-b50-ab", "daily14")
    assert ab["family"] == "coverage" and 0 <= ab["power"] <= 1 and "type_s_ci95" in ab
    assert row("ref.acs", "normal-n1000-b50-aa", "daily14")["verdict"] in (
        "consistent",
        "conservative",
    )


def test_report_outputs(run_dir: Path, tmp_path: Path) -> None:
    summary = report(run_dir, publish=tmp_path / "pub")
    assert (tmp_path / "pub" / "REPORT.md").exists()
    assert (tmp_path / "pub" / "summary.json").exists()
    data = json.loads((tmp_path / "pub" / "summary.json").read_text(encoding="utf-8"))
    assert len(data["cells"]) == len(summary["cells"]) > 0
    gates = {g["gate"]: g["pass"] for g in summary["gates"]}
    assert gates["engine in-loop agreement"] is True
    # Zero cells here: trivially no mismatch.
    assert gates["mirror self-consistency: bayes_vs_z10"] is True
    assert gates["positive control: naive z daily14"] is None  # N_max 20,000 cell not run
    text = (tmp_path / "pub" / "REPORT.md").read_text(encoding="utf-8")
    assert "## Sanity gates" in text and "ref.acs" in text


def test_report_states_limits_findings_and_deviations(run_dir: Path) -> None:
    from peekaudit.report import detection_limits, findings

    summary = report(run_dir)
    text = (run_dir / "report" / "REPORT.md").read_text(encoding="utf-8")
    for heading in (
        "## Monte Carlo detection limit",
        "## Findings (every violation)",
        "## Limitations",
        "## Deviations from the design",
        "## Sensitivity: minimum-size guards (arms >= 150 units; product rule)",
    ):
        assert heading in text
    assert "PyPI" in text and "stream140 understates continuous monitoring" in text
    assert "Units: 3 of 3 completed" in text
    assert "**Lognormal variance:**" in text  # DESIGN section 13 is copied in
    rows = summary["cells"]
    lim = detection_limits(rows)
    assert lim and all(0.05 < d["critical_rate"] < 0.2 for d in lim)
    fs = findings(rows)
    for f in fs:
        assert f["kind"] in ("sequential", "single look", "coverage")
        assert (f["kind"] == "single look") == (
            f["schedule"] == "fixed1" and f["kind"] != "coverage"
        )
    # The peeked naive z is claimed at fixed1 only, so its FPR findings are single-look ones.
    assert all(f["kind"] != "sequential" for f in fs if f["method"] == "ref.naive_z")
    aa = [r for r in rows if r["hypothesis"] == "aa"]
    assert aa and all(0 <= r["rejections_small_arm"] <= r["rejections"] for r in aa)
    assert all(r["rejections_first_look"] <= r["rejections"] for r in aa)


def test_interval_disagreement_in_old_units_fails_the_gate() -> None:
    """Units written when verified_ok covered decisions only are re-checked from the cells."""
    from peekaudit.report import unit_verified

    cell = {"verification": {"decision_mismatches": 0, "interval_mismatches": 2, "ok": False}}
    u = {"unit": "u", "verified_ok": True, "cells": {"m": {"daily14": cell, "fixed1": {}}}}
    assert not unit_verified(u)
    cell["verification"] = {"decision_mismatches": 0, "interval_mismatches": 0, "ok": True}
    assert unit_verified(u)
    assert not unit_verified({**u, "verified_ok": False})


def test_make_figures_skips_empty_power_plot_without_warning(run_dir: Path, tmp_path: Path) -> None:
    """Runs without N_max=20,000 A/B cells skip power_vs_stopping_n.png cleanly (no warning)."""
    import warnings

    from peekaudit.report import load_units, make_figures

    _, units = load_units(run_dir)
    rows = build_rows(units)
    classify(rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        files = make_figures(rows, tmp_path)
    assert files == ["fpr_n1000_b50.png"]
    assert not (tmp_path / "power_vs_stopping_n.png").exists()
    assert not [w for w in caught if issubclass(w.category, UserWarning)]


def test_make_headline_figure_from_published_full_study(tmp_path: Path) -> None:
    from peekaudit.report import make_headline_figure

    pub = Path(__file__).resolve().parents[1] / "docs" / "results" / "full"
    summary = json.loads((pub / "summary.json").read_text(encoding="utf-8"))
    prod = json.loads((pub / "product_rule.json").read_text(encoding="utf-8"))
    gref = json.loads((pub / "gst_reference.json").read_text(encoding="utf-8"))
    out = make_headline_figure(summary, prod, gref, tmp_path)
    assert out is not None and out.exists() and out.stat().st_size > 10_000
