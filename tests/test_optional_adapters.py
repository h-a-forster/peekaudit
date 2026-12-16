"""Optional first-class adapters: tea-tasting and expectation (registry, mocks, conformance)."""

from __future__ import annotations

import builtins
import sys
import types
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from scipy.stats import norm

from peekaudit.conformance import Battery, check_conformance
from peekaudit.methods import METHOD_NAMES, OPTIONAL_METHOD_NAMES, EvalContext, get_method
from peekaudit.methods.expectation_adapter import (
    ExpectationKSample,
    ExpectationOneSample,
    _binary_increment,
)
from peekaudit.methods.tea_tasting_adapter import TeaTastingMean, TeaTastingProportion
from peekaudit.scenarios import METRICS
from peekaudit.simulate import LookStats


def _ctx(metric_id: str = "normal", k: int = 1, alpha: float = 0.05) -> EvalContext:
    return EvalContext(METRICS[metric_id], 1000, "fixed1", np.arange(k), 0.1, alpha=alpha)


def _single(
    n_a: int, s_a: float, q_a: float, n_b: int, s_b: float, q_b: float, binary: bool = False
) -> LookStats:
    def arr(x: float) -> np.ndarray:
        return np.array([[float(x)]])

    return LookStats(
        np.array([n_a]), arr(s_a), arr(q_a), np.array([n_b]), arr(s_b), arr(q_b), binary
    )


def _block_import(monkeypatch: pytest.MonkeyPatch, top_level: str) -> None:
    real_import = builtins.__import__

    def guarded(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == top_level or name.startswith(f"{top_level}."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    for key in list(sys.modules):
        if key == top_level or key.startswith(f"{top_level}."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    monkeypatch.setattr(builtins, "__import__", guarded)


def _install_fake_tea_tasting(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Install a minimal fake ``tea_tasting`` module tree into ``sys.modules``."""
    calls: list[dict[str, Any]] = []

    @dataclass
    class FakeAggregates:
        count_: int
        mean_: dict[str, float]
        var_: dict[str, float]

    @dataclass
    class FakeResult:
        effect_size: float
        pvalue: float
        effect_size_ci_lower: float
        effect_size_ci_upper: float
        rel_effect_size_ci_lower: float
        rel_effect_size_ci_upper: float

    def _analyze(
        kind: str, cfg: dict[str, Any], a: FakeAggregates, b: FakeAggregates
    ) -> FakeResult:
        calls.append({"kind": kind, "cfg": cfg, "a": a, "b": b})
        ma, mb = a.mean_["x"], b.mean_["x"]
        va, vb = a.var_["x"], b.var_["x"]
        d = mb - ma
        se = float(np.sqrt(va / a.count_ + vb / b.count_))
        if se == 0.0:
            return FakeResult(
                d, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")
            )
        z = abs(d) / se
        p = float(2.0 * norm.sf(z))
        zc = float(norm.ppf(1.0 - cfg["alpha"] / 2.0))
        lo, hi = d - zc * se, d + zc * se
        rel = d / ma if ma != 0.0 else float("nan")
        rse = se / abs(ma) if ma != 0.0 else float("nan")
        return FakeResult(d, p, lo, hi, rel - zc * rse, rel + zc * rse)

    class FakeMean:
        def __init__(
            self, col: str, *, use_t: bool = True, equal_var: bool = False, alpha: float = 0.05
        ) -> None:
            self.cfg = {"col": col, "use_t": use_t, "equal_var": equal_var, "alpha": alpha}

        def analyze_aggregates(self, a: FakeAggregates, b: FakeAggregates) -> FakeResult:
            return _analyze("mean", self.cfg, a, b)

    class FakeProportion:
        def __init__(
            self, col: str, *, method: str = "norm", equal_var: bool = True, alpha: float = 0.05
        ) -> None:
            self.cfg = {"col": col, "method": method, "equal_var": equal_var, "alpha": alpha}

        def analyze_aggregates(self, a: FakeAggregates, b: FakeAggregates) -> FakeResult:
            return _analyze("proportion", self.cfg, a, b)

    pkg = types.ModuleType("tea_tasting")
    aggr_mod = types.ModuleType("tea_tasting.aggr")
    metrics_pkg = types.ModuleType("tea_tasting.metrics")
    mean_mod = types.ModuleType("tea_tasting.metrics.mean")
    prop_mod = types.ModuleType("tea_tasting.metrics.proportion")
    aggr_mod.Aggregates = FakeAggregates  # type: ignore[attr-defined]
    mean_mod.Mean = FakeMean  # type: ignore[attr-defined]
    prop_mod.Proportion = FakeProportion  # type: ignore[attr-defined]

    for name, mod in (
        ("tea_tasting", pkg),
        ("tea_tasting.aggr", aggr_mod),
        ("tea_tasting.metrics", metrics_pkg),
        ("tea_tasting.metrics.mean", mean_mod),
        ("tea_tasting.metrics.proportion", prop_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def _install_fake_expectation(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reject_when_diff_exceeds: float = 0.25,
    raise_on_all_zero: bool = False,
) -> list[dict[str, Any]]:
    """Install a minimal fake ``expectation`` module tree into ``sys.modules``."""
    updates: list[dict[str, Any]] = []

    @dataclass
    class FakeKSampleConfig:
        k: int = 2
        alpha: float = 0.05

    @dataclass
    class FakeResult:
        reject_null: bool
        confidence_bounds: tuple[float, float] | None = None

    class FakeKSampleSequentialTest:
        def __init__(self, config: FakeKSampleConfig) -> None:
            self.config = config
            self.counts = [0, 0]
            self.sums = [0, 0]

        def update(self, batch: dict[int, np.ndarray]) -> FakeResult:
            updates.append({"kind": "ksample", "batch": {k: v.tolist() for k, v in batch.items()}})
            for arm in (0, 1):
                arr = np.asarray(batch[arm], dtype=int)
                self.counts[arm] += int(arr.size)
                self.sums[arm] += int(arr.sum())
            if raise_on_all_zero and self.sums[0] == 0 and self.sums[1] == 0:
                raise ValueError("f(a) and f(b) must have different signs")
            p0 = self.sums[0] / self.counts[0] if self.counts[0] else 0.0
            p1 = self.sums[1] / self.counts[1] if self.counts[1] else 0.0
            return FakeResult(reject_null=abs(p1 - p0) > reject_when_diff_exceeds)

    class FakeSequentialTesting:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.obs: list[float] = []

        def update(self, chunk: np.ndarray) -> FakeResult:
            vals = np.asarray(chunk, dtype=float)
            updates.append({"kind": "one_sample", "kwargs": self.kwargs, "n": int(vals.size)})
            self.obs.extend(vals.tolist())
            if raise_on_all_zero and all(v == 0.0 for v in self.obs):
                raise ValueError("f(a) and f(b) must have different signs")
            mean = float(np.mean(self.obs))
            null_val = float(self.kwargs["null_value"])
            half = 1.0 / np.sqrt(len(self.obs))
            rej = abs(mean - null_val) > reject_when_diff_exceeds
            return FakeResult(reject_null=rej, confidence_bounds=(mean - half, mean + half))

    pkg = types.ModuleType("expectation")
    ks_pkg = types.ModuleType("expectation.ksample")
    ks_cfg = types.ModuleType("expectation.ksample.config")
    ks_test = types.ModuleType("expectation.ksample.ksample_test")
    st_pkg = types.ModuleType("expectation.seqtest")
    st_mod = types.ModuleType("expectation.seqtest.sequential_e_testing")
    ks_cfg.KSampleConfig = FakeKSampleConfig  # type: ignore[attr-defined]
    ks_test.KSampleSequentialTest = FakeKSampleSequentialTest  # type: ignore[attr-defined]
    st_mod.SequentialTesting = FakeSequentialTesting  # type: ignore[attr-defined]

    for name, mod in (
        ("expectation", pkg),
        ("expectation.ksample", ks_pkg),
        ("expectation.ksample.config", ks_cfg),
        ("expectation.ksample.ksample_test", ks_test),
        ("expectation.seqtest", st_pkg),
        ("expectation.seqtest.sequential_e_testing", st_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return updates


def test_registry_keeps_study_methods_unchanged_and_exposes_optional_adapters() -> None:
    assert len(METHOD_NAMES) == 11
    for name in OPTIONAL_METHOD_NAMES:
        assert name not in METHOD_NAMES
        m = get_method(name)
        assert m.name == name
    with pytest.raises(KeyError, match="tea.welch_t"):
        get_method("nope.method")


def test_tea_tasting_supports_and_claims() -> None:
    mean_m = TeaTastingMean("welch_t")
    prop_m = TeaTastingProportion(equal_var=False)
    assert mean_m.claim == "fixed" and mean_m.claims("fixed1") and not mean_m.claims("daily14")
    assert mean_m.supports(METRICS["normal"]) and mean_m.supports(METRICS["bern_p10"])
    assert not mean_m.supports(METRICS["ratio"])
    assert prop_m.supports(METRICS["bern_p10"]) and not prop_m.supports(METRICS["normal"])
    assert not prop_m.supports(METRICS["ratio"])
    with pytest.raises(ValueError, match="unknown tea-tasting Mean variant"):
        TeaTastingMean("bad")  # type: ignore[arg-type]


def test_tea_tasting_adapter_mock_evaluation_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _install_fake_tea_tasting(monkeypatch)

    # Clear positive signal on continuous data
    st = _single(100, 100.0, 200.0, 100, 200.0, 500.0, binary=False)
    out = get_method("tea.welch_t").evaluate(st, _ctx("normal"))
    assert out.reject[0, 0] == 1
    assert not out.no_result[0, 0]
    assert out.lower[0, 0] < 1.0 < out.upper[0, 0]
    assert calls[-1]["cfg"] == {"col": "x", "use_t": True, "equal_var": False, "alpha": 0.05}
    assert calls[-1]["a"].var_["x"] == pytest.approx((200.0 - 100.0) / 99.0)

    # Relative proportion CI extraction
    st_bin = _single(200, 20.0, 20.0, 200, 60.0, 60.0, binary=True)
    out_rel = get_method("tea.prop_unpooled.rel").evaluate(st_bin, _ctx("bern_p10"))
    assert out_rel.reject[0, 0] == 1
    assert out_rel.lower[0, 0] < 2.0 < out_rel.upper[0, 0]
    assert calls[-1]["cfg"]["equal_var"] is False

    # Degenerate n <= 1 and zero-variance (NaN p-value) -> no_result
    out_small = get_method("tea.z").evaluate(_single(1, 1.0, 1.0, 50, 25.0, 25.0), _ctx("normal"))
    assert out_small.no_result[0, 0] and out_small.reject[0, 0] == 0
    out_zero_var = get_method("tea.student_t").evaluate(
        _single(50, 0.0, 0.0, 50, 0.0, 0.0), _ctx("normal")
    )
    assert out_zero_var.no_result[0, 0] and out_zero_var.reject[0, 0] == 0


def test_tea_tasting_missing_dependency_raises_clear_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _block_import(monkeypatch, "tea_tasting")
    m = get_method("tea.welch_t")
    with pytest.raises(ImportError, match="tea-tasting"):
        m.evaluate(_single(10, 5.0, 5.0, 10, 6.0, 6.0), _ctx("normal"))


def test_tea_tasting_conformance_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_tea_tasting(monkeypatch)
    bat = Battery("tiny-fixed", ("normal",), (1000,), (0.5,), ("fixed1",), 120)
    rep = check_conformance(get_method("tea.z"), bat)
    assert len(rep.cells) == 1
    assert rep.passed


def test_expectation_ksample_increment_reconstruction_and_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    updates = _install_fake_expectation(monkeypatch, reject_when_diff_exceeds=0.3)
    m = ExpectationKSample()
    assert m.claim == "anytime" and m.claims("stream140")
    assert m.supports(METRICS["bern_p10"]) and not m.supports(METRICS["normal"])

    # Two looks: look 0 has (n_a=10, s_a=1) vs (n_b=10, s_b=2); look 1 adds (10, 0) vs (10, 8)
    st = LookStats(
        n_a=np.array([10, 20]),
        sum_a=np.array([[1.0, 1.0]]),
        sumsq_a=np.array([[1.0, 1.0]]),
        n_b=np.array([10, 20]),
        sum_b=np.array([[2.0, 10.0]]),
        sumsq_b=np.array([[2.0, 10.0]]),
        binary=True,
    )
    out = m.evaluate(st, _ctx("bern_p10", k=2))
    assert list(out.reject[0]) == [0, 1]
    assert list(out.no_result[0]) == [False, False]
    assert len(updates) == 2
    assert sum(updates[0]["batch"][0]) == 1 and len(updates[0]["batch"][0]) == 10
    assert sum(updates[1]["batch"][1]) == 8 and len(updates[1]["batch"][1]) == 10

    # Non-binary stats rejected explicitly
    with pytest.raises(ValueError, match="binary metrics only"):
        m.evaluate(_single(10, 1.0, 2.0, 10, 2.0, 5.0, binary=False), _ctx("normal"))

    # Invalid binary increment guards
    with pytest.raises(ValueError, match="non-decreasing"):
        _binary_increment(10, 1.0, 8, 1.0)
    with pytest.raises(ValueError, match="0 <= ds <= dn"):
        _binary_increment(10, 1.0, 15, 8.0)
    with pytest.raises(ValueError, match="0 <= ds <= dn"):
        _binary_increment(10, 5.0, 15, 3.0)
    with pytest.raises(ValueError, match="integer-valued"):
        _binary_increment(10, 1.0, 15, 2.5)


def test_expectation_ksample_degenerate_value_error_maps_to_no_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_expectation(monkeypatch, raise_on_all_zero=True)
    st = _single(10, 0.0, 0.0, 10, 0.0, 0.0, binary=True)
    out = get_method("expectation.ksample").evaluate(st, _ctx("bern_p01"))
    assert out.no_result[0, 0] and out.reject[0, 0] == 0


def test_expectation_one_sample_stream_and_missing_dep(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_expectation(monkeypatch, reject_when_diff_exceeds=0.4)
    runner = ExpectationOneSample(test_type="mean", null_value=0.0, known_variance=1.0)
    res = runner.evaluate_stream(np.array([0.0, 0.0, 2.0, 2.0]), batch=2)
    assert res.rejected and res.stop_index == 4 and res.confidence_bounds is not None

    _install_fake_expectation(monkeypatch, raise_on_all_zero=True)
    err_res = ExpectationOneSample(test_type="proportion", null_value=0.1).evaluate_stream(
        np.zeros(5), batch=1
    )
    assert not err_res.rejected and err_res.error is not None and "ValueError" in err_res.error

    with pytest.raises(ValueError, match="batch"):
        runner.evaluate_stream(np.ones(4), batch=0)
    with pytest.raises(ValueError, match="non-empty 1D"):
        runner.evaluate_stream(np.empty(0), batch=1)

    _block_import(monkeypatch, "expectation")
    with pytest.raises(ImportError, match="expectation>=0.6.0"):
        get_method("expectation.ksample").evaluate(
            _single(10, 1.0, 1.0, 10, 2.0, 2.0, binary=True), _ctx("bern_p10")
        )
    with pytest.raises(ImportError, match="expectation>=0.6.0"):
        runner.evaluate_stream(np.ones(4), batch=2)


def test_expectation_ksample_conformance_integration(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_expectation(monkeypatch, reject_when_diff_exceeds=0.9)
    bat = Battery("tiny-bin", ("bern_p10",), (1000,), (0.5,), ("daily14",), 40)
    rep = check_conformance(get_method("expectation.ksample"), bat)
    assert len(rep.cells) == 1
    assert rep.passed
