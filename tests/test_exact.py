"""Tests for exact rational stopping-time laws (peekaudit.exact)."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from peekaudit.cli import main as cli_main
from peekaudit.exact import (
    BernoulliSPRT,
    BetaMixtureEProcess,
    DiscreteMixtureEProcess,
    PredictablePluginEProcess,
    brute_force_stopping_law,
    certified_decimal_bounds,
    certified_float_bounds,
    compare_float64_drift,
    compare_wald,
    exact_overshoot,
    exact_stopping_law,
    format_certified,
    kl_bernoulli,
    make_exact_comparison_figure,
    to_fraction,
    wald_oc_asn,
)


def _assert_laws_identical(a, b) -> None:
    """Assert exact Fraction == Fraction equality on every field of two StoppingTimeLaws."""
    assert a.horizon == b.horizon
    assert a.p == b.p
    assert a.look_times == b.look_times
    assert a.pmf_reject == b.pmf_reject
    assert a.pmf_accept == b.pmf_accept
    assert a.pmf == b.pmf
    assert a.cdf == b.cdf
    assert a.prob_never_stops == b.prob_never_stops
    assert a.prob_reject == b.prob_reject
    assert a.prob_accept == b.prob_accept
    assert a.asn == b.asn
    assert a.variance_n == b.variance_n


# ---------------------------------------------------------------------------
# 1. Cross-verification: exact rational DP vs independent 2^N brute force
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sprt,p,horizon",
    [
        # Two-sided Wald SPRT, p1 > p0, up to N = 16 (65,536 trajectories)
        (
            BernoulliSPRT.from_error_rates(Fraction(1, 3), Fraction(2, 3), "0.05", "0.20"),
            Fraction(1, 3),
            16,
        ),
        (
            BernoulliSPRT.from_error_rates(Fraction(1, 3), Fraction(2, 3), "0.05", "0.20"),
            Fraction(2, 3),
            16,
        ),
        # Asymmetric two-sided SPRT with p1 < p0 (decreasing likelihood ratio in s)
        (
            BernoulliSPRT.from_error_rates(Fraction(3, 5), Fraction(1, 5), "0.05", "0.20"),
            Fraction(3, 5),
            14,
        ),
        (
            BernoulliSPRT.from_error_rates(Fraction(3, 5), Fraction(1, 5), "0.05", "0.20"),
            Fraction(1, 5),
            14,
        ),
        # Open-ended SPRT (no lower futility boundary)
        (
            BernoulliSPRT.from_error_rates(
                Fraction(1, 5), Fraction(3, 5), "0.05", None, two_sided_boundaries=False
            ),
            Fraction(2, 5),
            14,
        ),
        # Exact boundary-tie case: (0.6/0.2)^2 == 9
        (
            BernoulliSPRT.from_error_rates("0.2", "0.6", "0.1", "0.1"),
            Fraction(1, 5),
            14,
        ),
        # Degenerate horizon N = 1 and degenerate p in {0, 1}
        (
            BernoulliSPRT(Fraction(1, 4), Fraction(3, 4), Fraction(2), Fraction(1, 2)),
            Fraction(1, 4),
            1,
        ),
        (
            BernoulliSPRT.from_error_rates("0.2", "0.6", "0.1", "0.1"),
            Fraction(0),
            10,
        ),
        (
            BernoulliSPRT.from_error_rates("0.2", "0.6", "0.1", "0.1"),
            Fraction(1),
            10,
        ),
    ],
)
def test_sprt_matches_brute_force_exact(sprt: BernoulliSPRT, p: Fraction, horizon: int) -> None:
    dp_law = exact_stopping_law(sprt, p, horizon)
    bf_law = brute_force_stopping_law(sprt, p, horizon)
    _assert_laws_identical(dp_law, bf_law)


@pytest.mark.parametrize(
    "a,b,p0,p,lower,horizon",
    [
        # Uniform Laplace Beta(1, 1) at N = 16
        (Fraction(1), Fraction(1), Fraction(1, 5), Fraction(1, 5), None, 16),
        (Fraction(1), Fraction(1), Fraction(1, 5), Fraction(3, 5), None, 16),
        # Jeffreys half-integer rational Beta(1/2, 1/2)
        (Fraction(1, 2), Fraction(1, 2), Fraction(1, 4), Fraction(1, 2), None, 14),
        # Asymmetric rational Beta(3/2, 5/2) with optional lower bound
        (Fraction(3, 2), Fraction(5, 2), Fraction(1, 3), Fraction(1, 3), Fraction(1, 4), 12),
    ],
)
def test_beta_mixture_matches_brute_force_exact(
    a: Fraction,
    b: Fraction,
    p0: Fraction,
    p: Fraction,
    lower: Fraction | None,
    horizon: int,
) -> None:
    test = BetaMixtureEProcess(p0=p0, a=a, b=b, alpha=Fraction(1, 10), lower=lower)
    dp_law = exact_stopping_law(test, p, horizon)
    bf_law = brute_force_stopping_law(test, p, horizon)
    _assert_laws_identical(dp_law, bf_law)


def test_discrete_mixture_matches_brute_force_exact() -> None:
    test = DiscreteMixtureEProcess(
        p0=Fraction(1, 4),
        alternatives=(Fraction(1, 10), Fraction(1, 2), Fraction(4, 5)),
        weights=(Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)),
        alpha=Fraction(1, 10),
        lower=Fraction(1, 5),
    )
    for p in (Fraction(1, 4), Fraction(3, 5)):
        dp_law = exact_stopping_law(test, p, 14)
        bf_law = brute_force_stopping_law(test, p, 14)
        _assert_laws_identical(dp_law, bf_law)


@pytest.mark.parametrize("one_sided", [True, False])
def test_predictable_plugin_clamped_matches_brute_force_exact(one_sided: bool) -> None:
    # Clamped betting is genuinely path-dependent (E_t depends on observation order).
    test = PredictablePluginEProcess.clamped_plugin(
        p0=Fraction(1, 3),
        a=Fraction(1),
        b=Fraction(1),
        alpha=Fraction(1, 5),
        one_sided=one_sided,
        max_bet_fraction=Fraction(1, 2),
        lower=Fraction(1, 3),
    )
    for p in (Fraction(1, 3), Fraction(2, 3)):
        dp_law = exact_stopping_law(test, p, 12)
        bf_law = brute_force_stopping_law(test, p, 12)
        _assert_laws_identical(dp_law, bf_law)


def test_custom_look_times_matches_brute_force_exact() -> None:
    sprt = BernoulliSPRT.from_error_rates(Fraction(1, 5), Fraction(3, 5), "0.05", "0.20")
    looks = (4, 8, 12, 16)
    dp_law = exact_stopping_law(sprt, Fraction(2, 5), 16, look_times=looks)
    bf_law = brute_force_stopping_law(sprt, Fraction(2, 5), 16, look_times=looks)
    _assert_laws_identical(dp_law, bf_law)
    # Non-look steps must have exact zero stopping mass.
    for t in range(1, 17):
        if t not in looks:
            assert dp_law.pmf[t - 1] == 0


# ---------------------------------------------------------------------------
# 2. Exact mathematical & binomial boundary identities
# ---------------------------------------------------------------------------


def test_fixed_horizon_matches_exact_binomial_tail() -> None:
    """With look_times=[N], rejection probability equals exact binomial tail sum."""
    n = 25
    k_crit = 10
    p = Fraction(1, 5)
    rule = lambda t, s: 1 if s >= k_crit else 0  # noqa: E731
    law = exact_stopping_law(rule, p, n, look_times=[n])

    expected_reject = sum(
        (math.comb(n, s) * (p**s) * ((1 - p) ** (n - s)) for s in range(k_crit, n + 1)),
        Fraction(0),
    )
    assert law.prob_reject == expected_reject
    assert law.prob_accept == 0
    assert law.prob_never_stops == 1 - expected_reject
    assert law.asn == Fraction(n)
    assert law.variance_n == Fraction(0)


def test_gamblers_ruin_exact_closed_form_and_zero_overshoot() -> None:
    """Symmetric SPRT p0=1/3, p1=2/3 with A=4, B=1/4 is an exact +-1 walk hitting +-2.

    Every stopping state hits A=4 or B=1/4 with zero overshoot. Under H0 (p=1/3):
    - Only even steps t = 2k can stop.
    - P(tau = 2, reject) = (1/3)^2 = 1/9, P(tau = 2, accept) = (2/3)^2 = 4/9.
    - Survival at t=2 is 4/9; each subsequent 2 steps multiplies survival by 4/9.
    - Unbounded limit: P(reject | H0) = (1/9)/(5/9) = 1/5 = Wald alpha exactly!
    - Unbounded ASN = 2 / (5/9) = 18/5 = 3.6 = Wald ASN exactly!
    """
    sprt = BernoulliSPRT(Fraction(1, 3), Fraction(2, 3), Fraction(4), Fraction(1, 4))
    law = exact_stopping_law(sprt, Fraction(1, 3), 20)
    for k in range(1, 11):
        t = 2 * k
        assert law.pmf[t - 2] == 0  # odd times impossible
        assert law.pmf_reject[t - 1] == Fraction(1, 9) * (Fraction(4, 9) ** (k - 1))
        assert law.pmf_accept[t - 1] == Fraction(4, 9) * (Fraction(4, 9) ** (k - 1))

    # Zero overshoot at both boundaries!
    ov = exact_overshoot(sprt, Fraction(1, 3), 20)
    assert ov.upper_mult_mean == Fraction(1)
    assert ov.lower_mult_mean == Fraction(1)

    # At N = 80, exact law matches Wald's exact closed form to < 1e-12.
    wc = compare_wald(sprt, 80)
    assert wc.wald_alpha == Fraction(1, 5)
    assert wc.wald_power == Fraction(4, 5)
    assert abs(float(wc.exact_alpha) - 0.2) < 1e-12
    assert abs(float(wc.exact_power) - 0.8) < 1e-12
    assert abs(wc.wald_asn_h0 - 3.6) < 1e-12
    assert abs(float(wc.null_law.asn) - 3.6) < 1e-12


@pytest.mark.parametrize("a,b", [(Fraction(1), Fraction(1)), (Fraction(1, 2), Fraction(1, 2))])
def test_beta_mixture_equals_beta_predictable_plugin_identically(a: Fraction, b: Fraction) -> None:
    """Beta(a, b) mixture e-process is algebraically identical to Beta(a, b) predictable plugin."""
    p0 = Fraction(1, 4)
    alpha = Fraction(1, 10)
    mix = BetaMixtureEProcess(p0=p0, a=a, b=b, alpha=alpha)
    plug = PredictablePluginEProcess.beta_plugin(p0=p0, a=a, b=b, alpha=alpha)

    for p in (p0, Fraction(3, 5)):
        law_mix = exact_stopping_law(mix, p, 24)
        law_plug = exact_stopping_law(plug, p, 24)
        _assert_laws_identical(law_mix, law_plug)


def test_martingale_expectation_equals_one_and_ville_inequality() -> None:
    """E_{p0}[E_t] == 1 identically and P_{p0}(exists t <= N: E_t >= 1/alpha) <= alpha."""
    p0 = Fraction(1, 5)
    beta_test = BetaMixtureEProcess(
        p0=p0, a=Fraction(1, 2), b=Fraction(3, 2), alpha=Fraction(1, 20)
    )
    disc_test = DiscreteMixtureEProcess(
        p0=p0, alternatives=(Fraction(2, 5), Fraction(3, 5)), alpha=Fraction(1, 20)
    )
    for test in (beta_test, disc_test):
        for t in range(1, 15):
            expected_e = sum(
                (
                    math.comb(t, s) * (p0**s) * ((1 - p0) ** (t - s)) * test.e_value(t, s)
                    for s in range(t + 1)
                ),
                Fraction(0),
            )
            assert expected_e == Fraction(1)
        law = exact_stopping_law(test, p0, 60)
        assert law.prob_reject <= Fraction(1, 20)

    # Open-ended SPRT and clamped plugin also obey Ville's inequality strictly.
    open_sprt = BernoulliSPRT.from_error_rates(
        p0, Fraction(2, 5), alpha=Fraction(1, 20), beta=None, two_sided_boundaries=False
    )
    assert exact_stopping_law(open_sprt, p0, 80).prob_reject <= Fraction(1, 20)
    clamped = PredictablePluginEProcess.clamped_plugin(p0=p0, alpha=Fraction(1, 20))
    assert exact_stopping_law(clamped, p0, 14).prob_reject <= Fraction(1, 20)


def test_asn_tail_sum_identity_and_quantiles() -> None:
    sprt = BernoulliSPRT.from_error_rates(Fraction(1, 5), Fraction(2, 5), "0.05", "0.20")
    law = exact_stopping_law(sprt, Fraction(2, 5), 40)

    # E[min(tau, N)] == sum_{t=0}^{N-1} P(tau > t) == 1 + sum_{t=1}^{N-1} (1 - cdf[t-1])
    tail_sum = Fraction(1) + sum((1 - law.cdf[t - 1] for t in range(1, law.horizon)), Fraction(0))
    assert law.asn == tail_sum
    assert law.variance_n >= 0

    for q_str in ("0.1", "0.25", "0.5", "0.75"):
        qf = Fraction(q_str)
        qt = law.quantile(qf, truncated=False)
        assert qt is not None
        assert law.cdf[qt - 1] >= qf
        if qt > 1:
            assert law.cdf[qt - 2] < qf

    # If prob_stop < q, truncated=False returns None and truncated=True returns horizon.
    law_short = exact_stopping_law(sprt, Fraction(2, 5), 5)
    assert law_short.prob_stop < Fraction(99, 100)
    assert law_short.quantile("0.99", truncated=False) is None
    assert law_short.quantile("0.99", truncated=True) == 5


def test_fast_deciders_match_naive_decide_exhaustively() -> None:
    """Fast integer-table deciders match exact Fraction decide(t, s) on every lattice cell."""
    tests = [
        BernoulliSPRT.from_error_rates(Fraction(1, 5), Fraction(2, 5), "0.05", "0.20"),
        BernoulliSPRT.from_error_rates(Fraction(3, 5), Fraction(1, 5), "0.05", "0.20"),
        BernoulliSPRT.from_error_rates(
            Fraction(1, 3), Fraction(2, 3), "0.05", None, two_sided_boundaries=False
        ),
        BetaMixtureEProcess(Fraction(1, 5), Fraction(1), Fraction(1), Fraction(1, 20)),
        BetaMixtureEProcess(
            Fraction(1, 3), Fraction(1, 2), Fraction(3, 2), Fraction(1, 10), lower=Fraction(1, 5)
        ),
    ]
    n = 40
    for test in tests:
        fast = test._build_fast_decider(n)
        for t in range(1, n + 1):
            for s in range(t + 1):
                assert fast(t, s) == test.decide(t, s)


# ---------------------------------------------------------------------------
# 3. Certified float64 & Decimal bounds
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "val",
    [
        Fraction(0),
        Fraction(1, 8),
        Fraction(1, 3),
        Fraction(-7, 13),
        Fraction(1, 20),
        Fraction(355, 113),
        Fraction(1, 10**320),  # subnormal positive float64
        Fraction(10**40 + 1, 3 * 10**40),
    ],
)
def test_certified_float_and_decimal_bounds(val: Fraction) -> None:
    flo, fhi = certified_float_bounds(val)
    assert Fraction(flo) <= val <= Fraction(fhi)
    if flo != fhi:
        assert math.nextafter(flo, math.inf) == fhi

    for places in (0, 6, 15):
        dlo, dhi = certified_decimal_bounds(val, places=places)
        assert Fraction(dlo) <= val <= Fraction(dhi)
        assert dhi - dlo <= Decimal(10) ** (-places)

    s = format_certified(val, places=6)
    assert isinstance(s, str) and len(s) > 0


# ---------------------------------------------------------------------------
# 4. Wald approximations & overshoot
# ---------------------------------------------------------------------------


def test_wald_oc_asn_special_points() -> None:
    sprt = BernoulliSPRT.from_error_rates(Fraction(1, 5), Fraction(2, 5), "0.05", "0.20")
    p_rej_0, asn_0 = wald_oc_asn(sprt, Fraction(1, 5))
    p_rej_1, asn_1 = wald_oc_asn(sprt, Fraction(2, 5))
    assert math.isclose(p_rej_0, 0.05, rel_tol=1e-12)
    assert math.isclose(p_rej_1, 0.80, rel_tol=1e-12)
    assert asn_0 > 0 and asn_1 > 0
    assert math.isclose(
        asn_1,
        (0.8 * math.log(16.0) + 0.2 * math.log(4.0 / 19.0)) / kl_bernoulli(0.4, 0.2),
        rel_tol=1e-12,
    )

    # Zero-drift probability p* where E_{p*}[ell(X)] = 0:
    lu = math.log(2.0)
    lv = math.log(0.75)
    p_star = -lv / (lu - lv)
    p_rej_star, asn_star = wald_oc_asn(sprt, p_star)
    expected_p = -math.log(4.0 / 19.0) / (math.log(16.0) - math.log(4.0 / 19.0))
    assert math.isclose(p_rej_star, expected_p, rel_tol=1e-9)
    assert asn_star > max(asn_0, asn_1)

    # Open-ended SPRT: Wald ASN under H0 is inf, under H1 is log(A)/KL(p1||p0)
    open_sprt = BernoulliSPRT.from_error_rates(
        Fraction(1, 5), Fraction(2, 5), "0.05", None, two_sided_boundaries=False
    )
    pr0, a0 = wald_oc_asn(open_sprt, Fraction(1, 5))
    pr1, a1 = wald_oc_asn(open_sprt, Fraction(2, 5))
    assert math.isclose(pr0, 0.05, rel_tol=1e-12)
    assert math.isinf(a0)
    assert math.isclose(pr1, 1.0, rel_tol=1e-12)
    assert math.isclose(a1, math.log(20.0) / kl_bernoulli(0.4, 0.2), rel_tol=1e-12)


def test_compare_wald_reveals_discrete_overshoot_above_nominal_alpha() -> None:
    """Two-sided Wald SPRT can exceed nominal alpha (up to 1/A) due to lower overshoot."""
    sprt = BernoulliSPRT.from_error_rates(Fraction(1, 3), Fraction(2, 3), "0.05", "0.20")
    wc = compare_wald(sprt, 60)
    assert wc.wald_alpha == Fraction(1, 20)
    assert wc.exact_alpha > wc.wald_alpha  # ~5.51% > 5.00%
    assert wc.exact_alpha <= Fraction(1, 1) / sprt.upper  # <= 6.25%
    assert wc.overshoot_h0.upper_mult_mean is not None
    assert wc.overshoot_h0.upper_mult_mean >= 1
    assert wc.overshoot_h0.lower_mult_mean is not None
    assert wc.overshoot_h0.lower_mult_mean >= 1
    assert wc.asn_h0_error > 0
    assert wc.asn_h1_error > 0


# ---------------------------------------------------------------------------
# 5. Naive float64 accumulation drift
# ---------------------------------------------------------------------------


def test_float64_drift_detects_macroscopic_boundary_tie_flips() -> None:
    """On p0=0.2, p1=0.6, alpha=0.1, beta=0.1 (A=9), 0.6/0.2 < 3 in float64 flips (2, 2)."""
    sprt = BernoulliSPRT.from_error_rates("0.2", "0.6", "0.1", "0.1")
    assert sprt.likelihood_ratio(2, 2) == Fraction(9)
    assert sprt.decide(2, 2) == 1
    assert sprt.decide_float_mult(2, 2) == 0
    assert sprt.decide_float_log(2, 2) == 0

    for mode in ("log", "mult", "step_log", "step_mult"):
        drift = compare_float64_drift(sprt, Fraction(1, 5), 30, mode=mode)
        assert drift.n_flipped_states >= 1
        assert (2, 2, 1, 0) in drift.flipped_states
        # Missing (2, 2) removes more than 2 percentage points of Type I error!
        assert abs(float(drift.delta_prob_reject)) > 0.02
        assert drift.tv_distance > Fraction(1, 50)


def test_float64_drift_log_vs_exact_power_of_two_mult() -> None:
    """For p0=1/3, p1=2/3, A=16, B=4/19: mult is exact (u=2, v=1/2), but log drifts."""
    sprt = BernoulliSPRT.from_error_rates(Fraction(1, 3), Fraction(2, 3), "0.05", "0.20")
    d_mult = compare_float64_drift(sprt, Fraction(1, 3), 40, mode="mult")
    assert d_mult.n_flipped_states == 0
    assert d_mult.tv_distance == 0
    assert d_mult.delta_prob_reject == 0

    d_log = compare_float64_drift(sprt, Fraction(1, 3), 40, mode="log")
    assert d_log.n_flipped_states > 0
    assert d_log.tv_distance > 0
    assert d_log.delta_prob_reject != 0


# ---------------------------------------------------------------------------
# 6. Validation & error handling
# ---------------------------------------------------------------------------


def test_input_validation_errors() -> None:
    with pytest.raises(TypeError):
        to_fraction(True)
    with pytest.raises(ValueError):
        to_fraction(float("nan"))
    with pytest.raises(ValueError):
        to_fraction("not-a-fraction")
    with pytest.raises(ValueError):
        BernoulliSPRT.from_error_rates("0.5", "0.5")
    with pytest.raises(ValueError):
        BernoulliSPRT.from_error_rates("0.2", "0.4", alpha="0.6", beta="0.5")
    with pytest.raises(ValueError):
        exact_stopping_law(BernoulliSPRT.from_error_rates("0.2", "0.4"), "0.2", 0)
    with pytest.raises(ValueError):
        exact_stopping_law(
            BernoulliSPRT.from_error_rates("0.2", "0.4"), "0.2", 10, look_times=[5, 5]
        )
    with pytest.raises(ValueError):
        brute_force_stopping_law(
            BernoulliSPRT.from_error_rates("0.2", "0.4"), "0.2", 21, max_horizon=20
        )

    bad_plugin = PredictablePluginEProcess(
        p0=Fraction(1, 2),
        bet_fn=lambda t, s: Fraction(5),  # > 1/p0 = 2
    )
    with pytest.raises(ValueError, match="nonnegativity"):
        exact_stopping_law(bad_plugin, Fraction(1, 2), 3)


# ---------------------------------------------------------------------------
# 7. CLI & figure smoke tests
# ---------------------------------------------------------------------------


def test_cli_exact_subcommand(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = tmp_path / "sprt.json"
    rc = cli_main(
        [
            "exact",
            "--test",
            "sprt",
            "--p0",
            "1/3",
            "--p1",
            "2/3",
            "--alpha",
            "0.05",
            "--beta",
            "0.20",
            "-N",
            "30",
            "--include-pmf",
            "--json",
            str(out_json),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Exact rational stopping-time law" in stdout
    assert "Wald approx:" in stdout
    assert "float64 (log)" in stdout

    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["horizon"] == 30
    assert len(data["null_law"]["pmf"]) == 30
    assert "wald_comparison" in data
    assert data["float64_drift_h0"]["n_flipped_states"] > 0

    # Other test families via CLI
    assert (
        cli_main(["exact", "--test", "beta-mixture", "--p0", "0.2", "--p1", "0.4", "-N", "20"]) == 0
    )
    assert (
        cli_main(
            [
                "exact",
                "--test",
                "discrete-mixture",
                "--p0",
                "0.2",
                "--alternatives",
                "0.3,0.5",
                "-N",
                "20",
            ]
        )
        == 0
    )
    assert (
        cli_main(["exact", "--test", "clamped-plugin", "--p0", "0.3", "--p1", "0.6", "-N", "10"])
        == 0
    )

    # Usage error returns exit code 2
    assert cli_main(["exact", "--test", "discrete-mixture", "--p0", "0.2", "-N", "10"]) == 2
    assert (
        cli_main(
            [
                "exact",
                "--test",
                "beta-mixture",
                "--p0",
                "0.2",
                "--float-drift",
                "step_log",
                "-N",
                "10",
            ]
        )
        == 2
    )


def test_make_exact_comparison_figure(tmp_path: Path) -> None:
    dest = tmp_path / "exact_comparison.png"
    out = make_exact_comparison_figure(dest)
    assert out == dest
    assert dest.exists()
    assert dest.stat().st_size > 20_000
