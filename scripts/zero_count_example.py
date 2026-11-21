"""Standalone illustration (engines called directly).

``call_engine`` bridges the call signature and field names of gbstats 0.8.0 (PyPI) and
GrowthBook main. Checked on 0.8.0 and against a stand-in for main's API, not on main itself.

Why fixed-horizon z-tests reject far too often on rare conversions with a small arm: when
the treatment arm has zero conversions, its plug-in variance p(1 - p) is 0, the standard
error comes from the control arm alone, and a difference of one control rate looks
"significant". This is a property of the Wald z-test, not a software defect.

With the study's bern_p01, N_max = 1,000, 20% to B cell (800 vs 200 units, p = 1%), B has
zero conversions with probability 0.99^200 = 13.4%, which is essentially the whole false-positive
rate measured at the single final look (full study: 13.3% [12.9, 13.8]; quick: 14.2%).

Usage: uv run python scripts/zero_count_example.py
"""

from __future__ import annotations

import inspect
import warnings

import pandas as pd

warnings.filterwarnings("ignore")


def call_engine(test_cls, stat_a, stat_b, config):  # type: ignore[no-untyped-def]
    """One gbstats test result as (error_message, p_value).

    gbstats 0.8.0 (PyPI) takes ``(stat_a, stat_b, config)`` and returns snake_case fields;
    GrowthBook main takes ``([(stat_a, stat_b)], config)`` and returns camelCase ones.
    """
    params = list(inspect.signature(test_cls.__init__).parameters)
    if params[1] == "stats":
        res = test_cls([(stat_a, stat_b)], config).compute_result()
    else:
        res = test_cls(stat_a, stat_b, config).compute_result()
    err = getattr(res, "error_message", getattr(res, "errorMessage", None))
    return err, getattr(res, "p_value", getattr(res, "pValue", None))


def spotify() -> None:
    import spotify_confidence as sc

    df = pd.DataFrame(
        [
            {"group": "A", "sum": 8, "sum_squares": 8, "n": 800},
            {"group": "B", "sum": 0, "sum_squares": 0, "n": 200},
        ]
    )
    res = sc.ZTest(
        df,
        numerator_column="sum",
        numerator_sum_squares_column="sum_squares",
        denominator_column="n",
        categorical_group_columns="group",
    ).difference(level_1="A", level_2="B", verbose=True)
    row = res.iloc[0]
    print(
        f"spotify-confidence ZTest, A 8/800 vs B 0/200: difference {row['difference']:.4f}, "
        f"p = {row['p-value']:.4f}, significant = {bool(row['is_significant'])}"
    )


def gbstats() -> None:
    from gbstats.frequentist.tests import FrequentistConfig, TwoSidedTTest
    from gbstats.models.statistics import ProportionStatistic

    err, p = call_engine(
        TwoSidedTTest,
        ProportionStatistic(n=800, sum=8),
        ProportionStatistic(n=200, sum=0),
        FrequentistConfig(),
    )
    print(
        f"gbstats TwoSidedTTest, same data: p = {p}, "
        f"error = {err!r} (zero variance -> no result, so no rejection)"
    )


if __name__ == "__main__":
    print(f"P(B has zero conversions) = 0.99**200 = {0.99**200:.4f}")
    spotify()
    gbstats()
