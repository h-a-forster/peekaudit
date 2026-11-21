"""Minimum-size guards (units per arm, product rule): counts, regeneration, report section."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from peekaudit.methods.base import MethodOutput
from peekaudit.runner import StudyConfig, run_study
from peekaudit.sensitivity import (
    guarded_counts,
    guarded_looks,
    load_sensitivity,
    product_looks,
    run_sensitivity,
    sensitivity_dir,
)
from peekaudit.simulate import LookStats

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

TINY = StudyConfig(
    "tiny-sens",
    r_aa=300,
    r_ab=150,
    k_verify=0,
    k_verify_slow=0,
    chunk=100,
    methods=("ref.naive_z", "ref.msprt", "gbstats.seq.rel"),
    schedules=("fixed1", "stream140"),
    units=("bern_p10-n1000-b20-aa", "normal-n1000-b50-ab"),
)


def test_guarded_looks_uses_the_smaller_arm() -> None:
    # 20% to B: n_B = round(0.2 N); both arms >= 150 needs N >= 748.
    mask = guarded_looks(np.array([7, 700, 748, 1000]), 0.2, 150)
    assert mask.tolist() == [False, False, True, True]


def test_guarded_counts_ignore_early_rejections_only() -> None:
    reject = np.array([[1, 0, 0], [0, 0, -1], [1, 0, 1], [0, 0, 0]], dtype=np.int8)
    nan = np.full(reject.shape, np.nan)
    out = MethodOutput(reject, nan, nan, np.zeros(reject.shape, bool), nan)
    product = np.array([[1, 1, 1], [0, 0, 0], [0, 1, 0], [1, 1, 1]], dtype=bool)
    got = guarded_counts(out, np.array([False, True, True]), product)
    assert got == {"rejections": 3, "rejections_guarded": 2, "rejections_product": 1}


def _stream(totals: list[int], sum_a: list[float], sum_b: list[float], reject: list[int]):
    """One replicate, 50/50: its two guard masks and the counts for the given rejections."""
    n = np.array(totals) // 2
    a, b = np.array([sum_a], dtype=float), np.array([sum_b], dtype=float)
    stats = LookStats(n, a, a.copy(), n, b, b.copy())
    nan = np.full(a.shape, np.nan)
    out = MethodOutput(np.array([reject], dtype=np.int8), nan, nan, np.zeros(a.shape, bool), nan)
    units, product = guarded_looks(np.array(totals), 0.5, 150), product_looks(stats)
    return units, product, guarded_counts(out, units, product)


def test_units_guard_passes_where_the_product_rule_blocks() -> None:
    # 1% conversions: 200 and 500 users per arm, but at most 14 conversions in an arm.
    units, product, got = _stream([400, 1000], [2, 5], [9, 14], [1, 0])
    assert units.tolist() == [True, True] and product.tolist() == [[False, False]]
    assert got == {"rejections": 1, "rejections_guarded": 1, "rejections_product": 0}


def test_product_rule_passes_where_the_units_guard_blocks() -> None:
    # Revenue: 20 and 50 users per arm; the larger arm's total reaches 150 at the second look.
    units, product, got = _stream([40, 100], [60.0, 149.0], [90.0, 150.0], [0, -1])
    assert units.tolist() == [False, False] and product.tolist() == [[False, True]]
    assert got == {"rejections": 1, "rejections_guarded": 0, "rejections_product": 1}


def test_product_rule_needs_both_totals_non_zero_and_uses_the_larger_arm() -> None:
    _, product, _ = _stream([600, 800, 1000], [0, 1, 149], [400, 400, 149], [0, 0, 0])
    assert product.tolist() == [[False, True, False]]


def test_sensitivity_regenerates_the_run_and_feeds_the_report(tmp_path: Path) -> None:
    from peekaudit.report import report

    run_study(TINY, tmp_path, workers=1, echo=lambda _: None)
    done = run_sensitivity(tmp_path, workers=1, echo=lambda _: None)
    assert done == ["bern_p10-n1000-b20-aa"]  # A/A units only
    (res,) = load_sensitivity(tmp_path)
    assert res["matches_run"]
    cell = res["cells"]["ref.msprt"]["stream140"]
    assert cell["guarded_looks"] == 36 and cell["looks"] == 140
    for by_schedule in res["cells"].values():
        for c in by_schedule.values():
            assert c["rejections_guarded"] <= c["rejections"]
            assert c["rejections_product"] <= c["rejections"]
    # 10% conversions, 800 users in the larger arm: 150 conversions are out of reach.
    assert cell["rejections"] > 0
    assert cell["rejections_product"] == 0 and cell["product_reps_shown"] == 0
    assert "ref.naive_z" not in res["cells"]  # not a sequential method
    # Resume skips finished units.
    assert run_sensitivity(tmp_path, workers=1, echo=lambda _: None) == []
    summary = report(tmp_path)
    assert summary["sensitivity_min_arm"]
    text = (tmp_path / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert "## Sensitivity: minimum-size guards (arms >= 150 units; product rule)" in text
    assert "Not computed" not in text
    (row,) = [
        r
        for r in summary["sensitivity_min_arm"]
        if r["method"] == "gbstats.seq.rel" and r["schedule"] == "stream140"
    ]
    assert row["rate_product"] == 0.0 and row["verdict_product"] == "not flagged"
    assert "| gbstats.seq.rel | 2 |" in text and "| ref.msprt | 2 |" in text
    # A checkpoint from before the product guard is not used and is recomputed.
    path = sensitivity_dir(tmp_path) / "bern_p10-n1000-b20-aa.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    del old["product_min_total"]
    path.write_text(json.dumps(old), encoding="utf-8")
    assert load_sensitivity(tmp_path) == []
    assert run_sensitivity(tmp_path, workers=1, echo=lambda _: None) == ["bern_p10-n1000-b20-aa"]
    assert load_sensitivity(tmp_path) == [res]
    # A --force rerun with another config leaves the checkpoints of the old one behind.
    other = StudyConfig.from_dict({**TINY.to_dict(), "r_aa": 200})
    run_study(other, tmp_path, workers=1, force=True, echo=lambda _: None)
    assert load_sensitivity(tmp_path) == []
    assert report(tmp_path)["sensitivity_min_arm"] == []
