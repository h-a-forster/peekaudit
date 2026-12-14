"""peekaudit: audit sequential-testing guarantees of A/B testing engines."""

from peekaudit.exact import (
    BernoulliSPRT,
    BetaMixtureEProcess,
    DiscreteMixtureEProcess,
    FloatDriftComparison,
    OvershootStats,
    PredictablePluginEProcess,
    StoppingTimeLaw,
    WaldComparison,
    brute_force_stopping_law,
    certified_decimal_bounds,
    certified_float_bounds,
    compare_float64_drift,
    compare_wald,
    exact_overshoot,
    exact_stopping_law,
    format_certified,
    make_exact_comparison_figure,
)

__version__ = "0.1.1"

__all__ = [
    "BernoulliSPRT",
    "BetaMixtureEProcess",
    "DiscreteMixtureEProcess",
    "FloatDriftComparison",
    "OvershootStats",
    "PredictablePluginEProcess",
    "StoppingTimeLaw",
    "WaldComparison",
    "__version__",
    "brute_force_stopping_law",
    "certified_decimal_bounds",
    "certified_float_bounds",
    "compare_float64_drift",
    "compare_wald",
    "exact_overshoot",
    "exact_stopping_law",
    "format_certified",
    "make_exact_comparison_figure",
]
