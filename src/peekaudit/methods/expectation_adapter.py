"""Optional first-class adapter for ``expectation`` (anytime-valid sequential e-tests).

``expectation`` >= 0.6.0 requires Python 3.12+ (older versions have no binary wheels). The
library is imported lazily so core ``peekaudit`` on Python 3.11+ does not depend on it.

Two interfaces are provided:

* :class:`ExpectationKSample`: two-arm binary sequential test wrapping
  ``KSampleSequentialTest(KSampleConfig(k=2, alpha=...))``, implementing :class:`Method`
  directly over ``LookStats`` by reconstructing per-look binary increments.
* :class:`ExpectationOneSample`: one-sample streaming wrapper around
  ``expectation.seqtest.sequential_e_testing.SequentialTesting`` for raw 1D observation
  streams (mean, known-variance mean, proportion).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from peekaudit.methods.base import EvalContext, Method, MethodOutput
from peekaudit.scenarios import Metric
from peekaudit.simulate import LookStats


def _import_ksample() -> tuple[Any, Any]:
    try:
        from expectation.ksample.config import KSampleConfig
        from expectation.ksample.ksample_test import KSampleSequentialTest
    except ImportError as exc:
        raise ImportError(
            "expectation>=0.6.0 (Python 3.12+) is required for this adapter; "
            "install with `pip install expectation` on Python 3.12+."
        ) from exc
    return KSampleSequentialTest, KSampleConfig


def _import_sequential_testing() -> Any:
    try:
        from expectation.seqtest.sequential_e_testing import SequentialTesting
    except ImportError as exc:
        raise ImportError(
            "expectation>=0.6.0 (Python 3.12+) is required for this adapter; "
            "install with `pip install expectation` on Python 3.12+."
        ) from exc
    return SequentialTesting


def _binary_increment(n_prev: int, s_prev: float, n_cur: int, s_cur: float) -> np.ndarray:
    """Reconstruct a binary increment array of length ``n_cur - n_prev`` from cumulative sums."""
    dn = n_cur - n_prev
    if dn < 0:
        raise ValueError(f"arm sample size must be non-decreasing: {n_prev} -> {n_cur}")
    ds_float = s_cur - s_prev
    ds = round(ds_float)
    if abs(ds_float - ds) > 1e-6:
        raise ValueError(f"binary increment sum must be integer-valued, got {ds_float!r}")
    if ds < 0 or ds > dn:
        raise ValueError(f"binary successes must satisfy 0 <= ds <= dn, got ds={ds}, dn={dn}")
    if dn == 0:
        return np.empty(0, dtype=int)
    arr = np.zeros(dn, dtype=int)
    arr[:ds] = 1
    return arr


class ExpectationKSample(Method):
    """Two-arm binary anytime-valid sequential test via ``KSampleSequentialTest(k=2)``."""

    def __init__(self) -> None:
        super().__init__(
            "expectation.ksample",
            "absolute",
            "anytime",
            "expectation KSampleSequentialTest (k=2, binary)",
            "expectation",
        )

    def supports(self, metric: Metric) -> bool:
        return metric.binary and not metric.ratio

    def evaluate(self, stats: LookStats, ctx: EvalContext) -> MethodOutput:
        return self.evaluate_engine(stats, ctx)

    def evaluate_engine(self, stats: LookStats, ctx: EvalContext) -> MethodOutput:
        if not stats.binary:
            raise ValueError("expectation.ksample supports binary metrics only")
        test_cls, config_cls = _import_ksample()
        r, k = stats.n_reps, stats.n_looks
        out = MethodOutput.empty((r, k))
        for i in range(r):
            test = test_cls(config_cls(k=2, alpha=ctx.alpha))
            prev_na = prev_nb = 0
            prev_sa = prev_sb = 0.0
            for j in range(k):
                na = int(stats.n_a[j])
                nb = int(stats.n_b[j])
                sa = float(stats.sum_a[i, j])
                sb = float(stats.sum_b[i, j])
                inc_a = _binary_increment(prev_na, prev_sa, na, sa)
                inc_b = _binary_increment(prev_nb, prev_sb, nb, sb)
                prev_na, prev_nb, prev_sa, prev_sb = na, nb, sa, sb
                if inc_a.size == 0 and inc_b.size == 0:
                    continue
                try:
                    res = test.update({0: inc_a, 1: inc_b})
                except ValueError:
                    continue
                out.no_result[i, j] = False
                if res.reject_null:
                    pa = sa / na if na > 0 else 0.0
                    pb = sb / nb if nb > 0 else 0.0
                    out.reject[i, j] = 1 if pb >= pa else -1
                else:
                    out.reject[i, j] = 0
        return out


@dataclass(frozen=True)
class StreamOutcome:
    """Result of running a one-sample ``expectation`` sequential test on a 1D stream."""

    rejected: bool
    stop_index: int | None
    confidence_bounds: tuple[float, float] | None
    error: str | None = None


class ExpectationOneSample:
    """One-sample streaming wrapper around ``expectation``'s ``SequentialTesting``."""

    def __init__(
        self,
        test_type: Literal["mean", "proportion"] = "mean",
        null_value: float = 0.0,
        *,
        alpha: float = 0.05,
        alternative: Literal["two_sided", "greater", "less"] = "two_sided",
        known_variance: float | None = None,
    ) -> None:
        self.test_type = test_type
        self.null_value = null_value
        self.alpha = alpha
        self.alternative = alternative
        self.known_variance = known_variance

    def evaluate_stream(self, x: np.ndarray, *, batch: int = 1) -> StreamOutcome:
        """Feed ``x`` in chunks of ``batch`` until first rejection or exhaustion."""
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1:
            raise ValueError(f"batch must be a positive integer, got {batch!r}")
        arr = np.asarray(x, dtype=float)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("x must be a non-empty 1D array")
        st_cls = _import_sequential_testing()
        kwargs: dict[str, Any] = {
            "test_type": self.test_type,
            "null_value": self.null_value,
            "alpha": self.alpha,
            "alternative": self.alternative,
        }
        if self.known_variance is not None:
            kwargs["known_variance"] = self.known_variance
        test = st_cls(**kwargs)
        last_bounds: tuple[float, float] | None = None
        for start in range(0, arr.size, batch):
            stop = min(start + batch, arr.size)
            try:
                res = test.update(arr[start:stop])
            except Exception as exc:  # noqa: BLE001 - surface engine failures cleanly
                return StreamOutcome(
                    rejected=False,
                    stop_index=None,
                    confidence_bounds=last_bounds,
                    error=f"{type(exc).__name__}: {exc}",
                )
            cb = getattr(res, "confidence_bounds", None)
            if cb is not None:
                last_bounds = (float(cb[0]), float(cb[1]))
            if res.reject_null:
                return StreamOutcome(
                    rejected=True,
                    stop_index=stop,
                    confidence_bounds=last_bounds,
                )
        return StreamOutcome(rejected=False, stop_index=None, confidence_bounds=last_bounds)
