"""Monte Carlo reproduction of gbstats rare-conversion sequential FPR (via peekaudit adapter).

A/A test, 1% conversion rate in both arms, 20,000 users split 50/50, results checked at 140
equally spaced looks with ``SequentialTwoSidedTTest`` (default tuning 5,000, alpha 0.05). A
replicate is a false positive if any look has p < alpha. The anytime-valid design target is
an FPR of at most 5%.

Observed with gbstats 0.8.0 (1,000 replicates, seed 1, about 35 s): relative effect 15.2%
[13.0, 17.6] false positives; absolute effect 1.5% [0.8, 2.5] on the same data. The
peekaudit study (20,000 replicates, mirror checked against the engine) measured 14.1%
[13.7, 14.6] (relative) and 2.1% [1.9, 2.3] (absolute) in this cell. The script also prints
the median number of control conversions at the first false rejection (8 for the relative
effect), consistent with the relative interval's delta-method variance being unreliable while
the control rate rests on few events.

Engine calls route through :mod:`peekaudit.methods.gbstats_adapter`, which bridges the call
signature and field names of gbstats 0.8.0 (PyPI) and GrowthBook main.

Usage: uv run python scripts/gbstats_rare_conversion_repro.py [--reps 1000] [--seed 1]
"""

from __future__ import annotations

import argparse
import warnings
from typing import Any

import numpy as np

from peekaudit.methods.base import EvalContext, stopping_outcome
from peekaudit.methods.gbstats_adapter import GbstatsSequential, compute_gbstats_test
from peekaudit.scenarios import METRICS
from peekaudit.simulate import LookStats
from peekaudit.stats import clopper_pearson as _clopper_pearson

warnings.filterwarnings("ignore")


def call_engine(
    test_cls: Any, stat_a: Any, stat_b: Any, config: Any
) -> tuple[str | None, float | None]:
    """One gbstats test result as ``(error_message, p_value)`` via the peekaudit adapter."""
    res = compute_gbstats_test(test_cls, stat_a, stat_b, config)
    return res.error_message, res.p_value


def clopper_pearson(k: int, n: int) -> tuple[float, float]:
    """Exact 95% Clopper-Pearson interval for ``k / n`` with explicit count validation."""
    if (
        isinstance(k, bool)
        or isinstance(n, bool)
        or not isinstance(k, int)
        or not isinstance(n, int)
    ):
        raise ValueError(f"k and n must be integers, got k={k!r}, n={n!r}")
    if n <= 0 or k < 0 or k > n:
        raise ValueError(f"counts must satisfy 0 <= k <= n and n > 0, got k={k}, n={n}")
    return _clopper_pearson(k, n, conf=0.95)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--looks", type=int, default=140)
    ap.add_argument("--n", type=int, default=20_000, help="total users at the last look")
    ap.add_argument("--p", type=float, default=0.01, help="conversion rate in both arms")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    totals = np.floor(np.arange(1, args.looks + 1) * args.n / args.looks + 0.5).astype(int)
    n_b = totals // 2
    n_a = totals - n_b
    # cumulative conversions per arm and look, from independent increments
    inc_a = rng.binomial(np.diff(n_a, prepend=0), args.p, size=(args.reps, args.looks))
    inc_b = rng.binomial(np.diff(n_b, prepend=0), args.p, size=(args.reps, args.looks))
    conv_a, conv_b = inc_a.cumsum(axis=1), inc_b.cumsum(axis=1)

    stats = LookStats(
        n_a=n_a,
        sum_a=conv_a.astype(float),
        sumsq_a=conv_a.astype(float),
        n_b=n_b,
        sum_b=conv_b.astype(float),
        sumsq_b=conv_b.astype(float),
        binary=True,
    )
    ctx = EvalContext(
        metric=METRICS["bern_p01"],
        n_max=args.n,
        schedule="custom",
        cols=np.arange(args.looks),
        tau=0.0,
        alpha=0.05,
    )

    for diff_type in ("relative", "absolute"):
        method = GbstatsSequential(relative=(diff_type == "relative"), tuned=False)
        outcome = stopping_outcome(method.evaluate_engine(stats, ctx))
        rejected = outcome["sign"] != 0
        false_pos = int(rejected.sum())
        control_events = conv_a[rejected, outcome["stop"][rejected]]
        lo, hi = clopper_pearson(false_pos, args.reps)
        med = f"{np.median(control_events):.0f}" if control_events.size else "-"
        print(
            f"{diff_type:<9} FPR {100 * false_pos / args.reps:5.1f}% "
            f"[{100 * lo:.1f}, {100 * hi:.1f}] ({false_pos}/{args.reps}); "
            f"median control conversions at first rejection: {med}"
        )


if __name__ == "__main__":
    main()
