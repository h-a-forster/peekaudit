"""Optional first-class adapter for ``tea-tasting`` (``Mean`` and ``Proportion``).

Calls ``tea-tasting`` directly via ``analyze_aggregates`` (no vectorised mirror). The
library is imported lazily so core ``peekaudit`` does not depend on it.

``tea-tasting`` makes fixed-horizon claims only (``claim = "fixed"``). On Python 3.11
``tea-tasting`` 1.14.x wheels are available; 2.x requires Python 3.12+.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from peekaudit.methods.base import EvalContext, Method, MethodOutput, Scale
from peekaudit.scenarios import Metric
from peekaudit.simulate import LookStats

MeanVariant = Literal["welch_t", "z", "student_t"]


def _import_tea_tasting() -> tuple[Any, Any, Any]:
    try:
        from tea_tasting.aggr import Aggregates
        from tea_tasting.metrics.mean import Mean
        from tea_tasting.metrics.proportion import Proportion
    except ImportError as exc:
        raise ImportError(
            "tea-tasting is required for this adapter; install with "
            "`pip install tea-tasting` or `uv pip install tea-tasting`."
        ) from exc
    return Aggregates, Mean, Proportion


def _build_aggregates(
    aggregates_cls: Any, n: int, s: float, q: float, *, binary: bool
) -> Any | None:
    """Build a single-arm ``Aggregates`` object, or ``None`` when sample variance is undefined."""
    if n <= 1:
        return None
    mean = s / n
    if binary:
        var = max(mean * (1.0 - mean) * n / (n - 1), 0.0)
    else:
        var = max((q - n * mean * mean) / (n - 1), 0.0)
    return aggregates_cls(count_=n, mean_={"x": mean}, var_={"x": var})


def _extract_result(res: Any, scale: Scale, alpha: float) -> tuple[int, float, float, float] | None:
    pvalue = float(res.pvalue)
    if not np.isfinite(pvalue):
        return None
    effect = float(res.effect_size)
    sign = int(np.sign(effect)) if pvalue < alpha else 0
    if scale == "relative":
        lo = float(res.rel_effect_size_ci_lower)
        hi = float(res.rel_effect_size_ci_upper)
    else:
        lo = float(res.effect_size_ci_lower)
        hi = float(res.effect_size_ci_upper)
    margin = (alpha - pvalue) / alpha
    return sign, lo, hi, margin


class _TeaTastingMethod(Method):
    """Shared evaluation loop for ``tea-tasting`` aggregate-based tests."""

    _binary_only: bool = False

    def _make_metric(self, mean_cls: Any, proportion_cls: Any, alpha: float) -> Any:
        raise NotImplementedError

    def supports(self, metric: Metric) -> bool:
        if metric.ratio:
            return False
        return metric.binary if self._binary_only else True

    def evaluate(self, stats: LookStats, ctx: EvalContext) -> MethodOutput:
        return self.evaluate_engine(stats, ctx)

    def evaluate_engine(self, stats: LookStats, ctx: EvalContext) -> MethodOutput:
        aggregates_cls, mean_cls, proportion_cls = _import_tea_tasting()
        metric = self._make_metric(mean_cls, proportion_cls, ctx.alpha)
        r, k = stats.n_reps, stats.n_looks
        out = MethodOutput.empty((r, k))
        use_binary = self._binary_only or stats.binary
        for i in range(r):
            for j in range(k):
                agg_a = _build_aggregates(
                    aggregates_cls,
                    int(stats.n_a[j]),
                    float(stats.sum_a[i, j]),
                    float(stats.sumsq_a[i, j]),
                    binary=use_binary,
                )
                agg_b = _build_aggregates(
                    aggregates_cls,
                    int(stats.n_b[j]),
                    float(stats.sum_b[i, j]),
                    float(stats.sumsq_b[i, j]),
                    binary=use_binary,
                )
                if agg_a is None or agg_b is None:
                    continue
                res = metric.analyze_aggregates(agg_a, agg_b)
                parsed = _extract_result(res, self.scale, ctx.alpha)
                if parsed is None:
                    continue
                sign, lo, hi, margin = parsed
                out.reject[i, j] = sign
                out.lower[i, j] = lo
                out.upper[i, j] = hi
                out.no_result[i, j] = False
                out.margin[i, j] = margin
        return out


class TeaTastingMean(_TeaTastingMethod):
    """``tea_tasting.metrics.mean.Mean`` (Welch t, z, or Student t) via ``analyze_aggregates``."""

    def __init__(self, variant: MeanVariant = "welch_t", scale: Scale = "absolute") -> None:
        if variant not in ("welch_t", "z", "student_t"):
            raise ValueError(f"unknown tea-tasting Mean variant {variant!r}")
        suffix = ".rel" if scale == "relative" else ""
        labels = {
            "welch_t": "tea-tasting Mean (Welch t)",
            "z": "tea-tasting Mean (z)",
            "student_t": "tea-tasting Mean (Student t)",
        }
        super().__init__(
            f"tea.{variant}{suffix}",
            scale,
            "fixed",
            f"{labels[variant]}, {scale}",
            "tea-tasting",
        )
        self.variant: MeanVariant = variant

    def _make_metric(self, mean_cls: Any, proportion_cls: Any, alpha: float) -> Any:  # noqa: ARG002
        return mean_cls(
            "x",
            use_t=(self.variant != "z"),
            equal_var=(self.variant == "student_t"),
            alpha=alpha,
        )


class TeaTastingProportion(_TeaTastingMethod):
    """``tea_tasting.metrics.proportion.Proportion`` (pooled or unpooled normal approximation)."""

    _binary_only = True

    def __init__(
        self,
        equal_var: bool = True,
        scale: Scale = "absolute",
        method: str = "norm",
    ) -> None:
        tag = "prop_pooled" if equal_var else "prop_unpooled"
        suffix = ".rel" if scale == "relative" else ""
        super().__init__(
            f"tea.{tag}{suffix}",
            scale,
            "fixed",
            f"tea-tasting Proportion ({'pooled' if equal_var else 'unpooled'}, {method}), {scale}",
            "tea-tasting",
        )
        self.equal_var = equal_var
        self.prop_method = method

    def _make_metric(self, mean_cls: Any, proportion_cls: Any, alpha: float) -> Any:  # noqa: ARG002
        return proportion_cls(
            "x",
            method=self.prop_method,
            equal_var=self.equal_var,
            alpha=alpha,
        )
