"""Exact rational stopping-time laws for discrete Bernoulli/binomial sequential tests.

Provides an exact ``fractions.Fraction`` dynamic-programming lattice for bounded-horizon
discrete sequential tests:

- :class:`BernoulliSPRT`: Wald's Sequential Probability Ratio Test for ``H0: p = p0`` vs
  ``H1: p = p1`` (two-sided Wald boundaries ``(A, B)`` or open-ended upper boundary ``A``).
- :class:`BetaMixtureEProcess`: conjugate ``Beta(a, b)`` mixture martingale (identically the
  Laplace / Beta predictable-plugin likelihood-ratio e-process), rational for all positive
  rational ``a, b``.
- :class:`DiscreteMixtureEProcess`: finite rational mixture of point alternatives.
- :class:`PredictablePluginEProcess`: general predictable-plugin betting martingale
  ``E_t = prod_{m<=t} (1 + lambda_m (X_m - p0))``, solved by exact state-coalescing DP.

For any test and rational data-generating probability ``p`` on horizon ``N``,
:func:`exact_stopping_law` computes exact ``Fraction`` values (with certified IEEE-754
float64 and fixed-place ``Decimal`` enclosures) for:

- stopping-time PMF ``P(tau = t)`` and CDF ``P(tau <= t)`` for ``t = 1..N``,
- non-stopping mass ``P(tau > N)``,
- Type I error ``P(reject | p0)`` and power ``P(reject | p1)``,
- expected sample size ``ASN = E[min(tau, N)]``, variance, and exact stopping-time quantiles.

Also provides :func:`brute_force_stopping_law` (independent ``2^N`` path enumeration),
:func:`compare_wald` (overshoot bias and Wald approximation error), and
:func:`compare_float64_drift` (macroscopic stopping-law distortion from IEEE-754 boundary
ties and rounding).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from scipy import optimize

RationalLike = Fraction | int | str | Decimal | float


def to_fraction(value: RationalLike, *, name: str = "value") -> Fraction:
    """Convert a rational-like input to an exact :class:`fractions.Fraction`.

    ``float`` values are parsed via their decimal string ``Fraction(str(value))`` so that
    e.g. ``0.05`` maps to ``Fraction(1, 20)`` rather than a 53-bit binary denominator. Pass a
    :class:`Fraction` or string (e.g. ``"1/3"``) directly for non-decimal rationals.
    """
    if isinstance(value, bool):
        raise TypeError(f"{name} must be rational, not bool")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(value)
    if isinstance(value, str):
        try:
            return Fraction(value.strip())
        except ValueError as exc:
            raise ValueError(f"cannot parse {name}={value!r} as a Fraction") from exc
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return Fraction(str(value))
    raise TypeError(f"{name} must be Fraction, int, str, Decimal, or float; got {type(value)}")


def certified_float_bounds(value: Fraction) -> tuple[float, float]:
    """Return a mathematically certified IEEE-754 float64 bracket ``(lo, hi)`` for ``value``.

    Guarantees ``Fraction(lo) <= value <= Fraction(hi)`` with at most 1 ULP width (``lo == hi``
    when ``value`` is exactly representable in binary64).
    """
    if not isinstance(value, Fraction):
        raise TypeError(f"expected Fraction, got {type(value)}")
    f = float(value)
    if not math.isfinite(f):
        raise OverflowError(f"Fraction {value} overflows IEEE-754 float64")
    exact_f = Fraction(f)
    if exact_f == value:
        return (f, f)
    if exact_f < value:
        hi = math.nextafter(f, math.inf)
        return (f, hi)
    lo = math.nextafter(f, -math.inf)
    return (lo, f)


def certified_decimal_bounds(value: Fraction, places: int = 12) -> tuple[Decimal, Decimal]:
    """Return an exact decimal enclosure ``(lo, hi)`` at ``places`` decimal digits.

    Guarantees ``Fraction(lo) <= value <= Fraction(hi)`` and ``hi - lo <= 10**(-places)``
    using exact arbitrary-precision integer floor/ceiling division.
    """
    if not isinstance(value, Fraction):
        raise TypeError(f"expected Fraction, got {type(value)}")
    if isinstance(places, bool) or not isinstance(places, int) or places < 0:
        raise ValueError(f"places must be a non-negative int, got {places!r}")
    scale = 10**places
    num = value.numerator * scale
    den = value.denominator
    k_lo = num // den
    k_hi = -((-num) // den)
    return (Decimal(k_lo).scaleb(-places), Decimal(k_hi).scaleb(-places))


def format_certified(value: Fraction, places: int = 8) -> str:
    """Format a ``Fraction`` as an exact decimal or certified ``[lo, hi]`` interval."""
    lo, hi = certified_decimal_bounds(value, places=places)
    fmt = f"0.{places}f"
    if lo == hi:
        return format(lo, fmt)
    return f"[{format(lo, fmt)}, {format(hi, fmt)}]"


def _validate_prob(p: Fraction, *, name: str = "p", open_interval: bool = False) -> Fraction:
    if open_interval:
        if not (0 < p < 1):
            raise ValueError(f"{name} must lie in (0, 1), got {p}")
    elif not (0 <= p <= 1):
        raise ValueError(f"{name} must lie in [0, 1], got {p}")
    return p


def _validate_horizon(horizon: int) -> int:
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError(f"horizon must be an integer >= 1, got {horizon!r}")
    return horizon


def _validate_look_times(horizon: int, look_times: Sequence[int] | None) -> tuple[int, ...]:
    if look_times is None:
        return tuple(range(1, horizon + 1))
    times: list[int] = []
    for t in look_times:
        if isinstance(t, bool) or not isinstance(t, int):
            raise ValueError(f"look_times must contain ints, got {t!r}")
        if not (1 <= t <= horizon):
            raise ValueError(f"look time {t} out of range [1, {horizon}]")
        times.append(t)
    if not times:
        raise ValueError("look_times must be non-empty")
    if any(times[i] >= times[i + 1] for i in range(len(times) - 1)):
        raise ValueError("look_times must be strictly increasing")
    return tuple(times)


@runtime_checkable
class LatticeTest(Protocol):
    """Protocol for any path-independent sequential test on the ``(t, s)`` binomial lattice."""

    def decide(self, t: int, s: int) -> int:
        """Return ``+1`` (reject H0), ``-1`` (accept H0), or ``0`` (continue) at ``(t, s)``."""
        ...


@dataclass(frozen=True)
class BernoulliSPRT:
    """Exact Bernoulli Sequential Probability Ratio Test (Wald 1945).

    Tests ``H0: p = p0`` against ``H1: p = p1`` with likelihood ratio
    ``Lambda(t, s) = (p1 / p0)^s * ((1 - p1) / (1 - p0))^(t - s)``.

    Stops and rejects ``H0`` (``+1``) when ``Lambda(t, s) >= upper``; if ``lower`` is not
    ``None``, stops and accepts ``H0`` (``-1``) when ``Lambda(t, s) <= lower``.
    """

    p0: Fraction
    p1: Fraction
    upper: Fraction
    lower: Fraction | None = None
    alpha_nominal: Fraction | None = None
    beta_nominal: Fraction | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "p0",
            _validate_prob(to_fraction(self.p0, name="p0"), name="p0", open_interval=True),
        )
        object.__setattr__(
            self,
            "p1",
            _validate_prob(to_fraction(self.p1, name="p1"), name="p1", open_interval=True),
        )
        if self.p0 == self.p1:
            raise ValueError(f"p0 and p1 must differ, both are {self.p0}")
        upper = to_fraction(self.upper, name="upper")
        if upper <= 1:
            raise ValueError(f"upper boundary A must be > 1, got {upper}")
        object.__setattr__(self, "upper", upper)
        if self.lower is not None:
            lower = to_fraction(self.lower, name="lower")
            if not (0 < lower < 1):
                raise ValueError(f"lower boundary B must lie in (0, 1), got {lower}")
            object.__setattr__(self, "lower", lower)
        if self.alpha_nominal is not None:
            a = _validate_prob(
                to_fraction(self.alpha_nominal, name="alpha_nominal"),
                name="alpha_nominal",
                open_interval=True,
            )
            object.__setattr__(self, "alpha_nominal", a)
        if self.beta_nominal is not None:
            b = _validate_prob(
                to_fraction(self.beta_nominal, name="beta_nominal"),
                name="beta_nominal",
                open_interval=True,
            )
            object.__setattr__(self, "beta_nominal", b)

    @classmethod
    def from_error_rates(
        cls,
        p0: RationalLike,
        p1: RationalLike,
        alpha: RationalLike = Fraction(1, 20),
        beta: RationalLike | None = Fraction(1, 5),
        *,
        two_sided_boundaries: bool = True,
    ) -> BernoulliSPRT:
        """Construct an SPRT from nominal error rates ``(alpha, beta)``.

        When ``two_sided_boundaries=True`` (default), sets Wald's boundaries
        ``A = (1 - beta) / alpha`` and ``B = beta / (1 - alpha)``.
        When ``two_sided_boundaries=False`` (or ``beta is None``), sets the open-ended
        upper-only boundary ``A = 1 / alpha`` and ``lower = None``.
        """
        a = _validate_prob(to_fraction(alpha, name="alpha"), name="alpha", open_interval=True)
        if not two_sided_boundaries or beta is None:
            return cls(
                p0=to_fraction(p0, name="p0"),
                p1=to_fraction(p1, name="p1"),
                upper=Fraction(1, 1) / a,
                lower=None,
                alpha_nominal=a,
                beta_nominal=None,
            )
        b = _validate_prob(to_fraction(beta, name="beta"), name="beta", open_interval=True)
        if a + b >= 1:
            raise ValueError(f"alpha + beta must be < 1, got {a} + {b} = {a + b}")
        return cls(
            p0=to_fraction(p0, name="p0"),
            p1=to_fraction(p1, name="p1"),
            upper=(1 - b) / a,
            lower=b / (1 - a),
            alpha_nominal=a,
            beta_nominal=b,
        )

    @property
    def u_ratio(self) -> Fraction:
        """Likelihood ratio factor for a success (``X = 1``): ``p1 / p0``."""
        return self.p1 / self.p0

    @property
    def v_ratio(self) -> Fraction:
        """Likelihood ratio factor for a failure (``X = 0``): ``(1 - p1) / (1 - p0)``."""
        return (1 - self.p1) / (1 - self.p0)

    def likelihood_ratio(self, t: int, s: int) -> Fraction:
        """Exact likelihood ratio ``Lambda(t, s)`` as a :class:`Fraction`."""
        if t < 0 or not (0 <= s <= t):
            raise ValueError(f"invalid lattice state (t={t}, s={s})")
        return (self.u_ratio**s) * (self.v_ratio ** (t - s))

    def decide(self, t: int, s: int) -> int:
        """Exact rational decision at ``(t, s)``: ``+1`` reject, ``-1`` accept, ``0`` continue."""
        lr = self.likelihood_ratio(t, s)
        if lr >= self.upper:
            return 1
        if self.lower is not None and lr <= self.lower:
            return -1
        return 0

    def decide_float_mult(self, t: int, s: int) -> int:
        """Naive float64 multiplicative decision ``(p1/p0)**s * ((1-p1)/(1-p0))**(t-s)``."""
        uf = float(self.p1) / float(self.p0)
        vf = float(1 - self.p1) / float(1 - self.p0)
        lr = (uf**s) * (vf ** (t - s))
        if lr >= float(self.upper):
            return 1
        if self.lower is not None and lr <= float(self.lower):
            return -1
        return 0

    def decide_float_log(self, t: int, s: int) -> int:
        """Naive float64 log-likelihood-ratio decision."""
        lu = math.log(float(self.p1) / float(self.p0))
        lv = math.log(float(1 - self.p1) / float(1 - self.p0))
        llr = s * lu + (t - s) * lv
        if llr >= math.log(float(self.upper)):
            return 1
        if self.lower is not None and llr <= math.log(float(self.lower)):
            return -1
        return 0

    def _build_fast_decider(self, horizon: int) -> Callable[[int, int], int]:
        """O(1)-amortised exact integer decider using precomputed power tables and binary search."""
        u = self.u_ratio
        v = self.v_ratio
        nu, du = u.numerator, u.denominator
        nv, dv = v.numerator, v.denominator
        na, da = self.upper.numerator, self.upper.denominator
        nb = self.lower.numerator if self.lower is not None else 0
        db = self.lower.denominator if self.lower is not None else 1

        nu_pow = [1] * (horizon + 1)
        du_pow = [1] * (horizon + 1)
        nv_pow = [1] * (horizon + 1)
        dv_pow = [1] * (horizon + 1)
        for k in range(1, horizon + 1):
            nu_pow[k] = nu_pow[k - 1] * nu
            du_pow[k] = du_pow[k - 1] * du
            nv_pow[k] = nv_pow[k - 1] * nv
            dv_pow[k] = dv_pow[k - 1] * dv

        increasing = self.p1 > self.p0
        has_lower = self.lower is not None

        def is_ge_upper(t: int, s: int) -> bool:
            f = t - s
            return nu_pow[s] * nv_pow[f] * da >= na * du_pow[s] * dv_pow[f]

        def is_le_lower(t: int, s: int) -> bool:
            f = t - s
            return nu_pow[s] * nv_pow[f] * db <= nb * du_pow[s] * dv_pow[f]

        # Precompute exact monotone cutoffs per row t via binary search: O(N log N) total.
        # For p1 > p0: reject if s >= hi_cut[t], accept if s <= lo_cut[t].
        # For p1 < p0: reject if s <= hi_cut[t], accept if s >= lo_cut[t].
        hi_cut = [0] * (horizon + 1)
        lo_cut = [0] * (horizon + 1)
        for t in range(1, horizon + 1):
            if increasing:
                # Smallest s in [0, t] with is_ge_upper(t, s), else t + 1.
                lo, hi = 0, t + 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if is_ge_upper(t, mid):
                        hi = mid
                    else:
                        lo = mid + 1
                hi_cut[t] = lo
                if has_lower:
                    # Largest s in [0, t] with is_le_lower(t, s), else -1.
                    lo, hi = -1, t
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if is_le_lower(t, mid):
                            lo = mid
                        else:
                            hi = mid - 1
                    lo_cut[t] = lo
                else:
                    lo_cut[t] = -1
            else:
                # LR strictly decreasing in s.
                # Largest s in [0, t] with is_ge_upper(t, s), else -1.
                lo, hi = -1, t
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if is_ge_upper(t, mid):
                        lo = mid
                    else:
                        hi = mid - 1
                hi_cut[t] = lo
                if has_lower:
                    # Smallest s in [0, t] with is_le_lower(t, s), else t + 1.
                    lo, hi = 0, t + 1
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if is_le_lower(t, mid):
                            hi = mid
                        else:
                            lo = mid + 1
                    lo_cut[t] = lo
                else:
                    lo_cut[t] = t + 1

        if increasing:

            def decide_fast(t: int, s: int) -> int:
                if s >= hi_cut[t]:
                    return 1
                if s <= lo_cut[t]:
                    return -1
                return 0
        else:

            def decide_fast(t: int, s: int) -> int:
                if s <= hi_cut[t]:
                    return 1
                if s >= lo_cut[t]:
                    return -1
                return 0

        return decide_fast


@dataclass(frozen=True)
class BetaMixtureEProcess:
    """Exact conjugate ``Beta(a, b)`` mixture e-process (Laplace/Beta predictable-plugin).

    For any positive rational parameters ``a, b``, the mixture likelihood ratio against
    ``H0: p = p0`` is rational at every lattice state ``(t, s)``:

        E(t, s) = [prod_{i=0}^{s-1} (a + i) * prod_{j=0}^{t-s-1} (b + j)]
                  / [prod_{k=0}^{t-1} (a + b + k) * p0^s * (1 - p0)^(t - s)].

    This equals the sequential product of posterior-predictive plug-in ratios with
    ``p_hat_{m-1} = (a + S_{m-1}) / (a + b + m - 1)`` and is an exact nonnegative
    martingale under ``p0`` starting at ``E(0, 0) = 1``.
    """

    p0: Fraction
    a: Fraction = Fraction(1)
    b: Fraction = Fraction(1)
    alpha: Fraction = Fraction(1, 20)
    upper: Fraction | None = None
    lower: Fraction | None = None

    def __post_init__(self) -> None:
        p0 = _validate_prob(to_fraction(self.p0, name="p0"), name="p0", open_interval=True)
        a = to_fraction(self.a, name="a")
        b = to_fraction(self.b, name="b")
        alpha = _validate_prob(
            to_fraction(self.alpha, name="alpha"), name="alpha", open_interval=True
        )
        if a <= 0 or b <= 0:
            raise ValueError(f"Beta parameters a and b must be > 0, got a={a}, b={b}")
        upper = (
            Fraction(1, 1) / alpha if self.upper is None else to_fraction(self.upper, name="upper")
        )
        if upper <= 1:
            raise ValueError(f"upper boundary must be > 1, got {upper}")
        lower = None if self.lower is None else to_fraction(self.lower, name="lower")
        if lower is not None and not (0 < lower < 1):
            raise ValueError(f"lower boundary must lie in (0, 1), got {lower}")
        object.__setattr__(self, "p0", p0)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "lower", lower)

    @property
    def threshold(self) -> Fraction:
        """Exact rejection threshold ``A`` (defaults to ``1 / alpha``)."""
        assert self.upper is not None
        return self.upper

    def e_value(self, t: int, s: int) -> Fraction:
        """Exact mixture e-value ``E(t, s)`` as a :class:`Fraction`."""
        if t < 0 or not (0 <= s <= t):
            raise ValueError(f"invalid lattice state (t={t}, s={s})")
        f = t - s
        m = math.lcm(self.a.denominator, self.b.denominator)
        ai = self.a.numerator * (m // self.a.denominator)
        bi = self.b.numerator * (m // self.b.denominator)
        abi = ai + bi
        num = 1
        for i in range(s):
            num *= ai + i * m
        for j in range(f):
            num *= bi + j * m
        den = 1
        for k in range(t):
            den *= abi + k * m
        p0_num, p0_den = self.p0.numerator, self.p0.denominator
        q0_num = p0_den - p0_num
        num *= p0_den**t
        den *= (p0_num**s) * (q0_num**f)
        return Fraction(num, den)

    def decide(self, t: int, s: int) -> int:
        """Exact decision at ``(t, s)``."""
        ev = self.e_value(t, s)
        if ev >= self.threshold:
            return 1
        if self.lower is not None and ev <= self.lower:
            return -1
        return 0

    def decide_float_log(self, t: int, s: int) -> int:
        """Naive float64 ``math.lgamma`` log-e-value decision."""
        af, bf, p0f = float(self.a), float(self.b), float(self.p0)
        f = t - s
        log_e = (
            math.lgamma(af + s)
            + math.lgamma(bf + f)
            - math.lgamma(af + bf + t)
            - math.lgamma(af)
            - math.lgamma(bf)
            + math.lgamma(af + bf)
            - s * math.log(p0f)
            - f * math.log(1.0 - p0f)
        )
        if log_e >= math.log(float(self.threshold)):
            return 1
        if self.lower is not None and log_e <= math.log(float(self.lower)):
            return -1
        return 0

    def decide_float_mult(self, t: int, s: int) -> int:
        """Naive float64 multiplicative e-value decision (successes then failures)."""
        af, bf, p0f = float(self.a), float(self.b), float(self.p0)
        q0f = 1.0 - p0f
        ev = 1.0
        for i in range(s):
            ev *= (af + i) / ((af + bf + i) * p0f)
        for j in range(t - s):
            ev *= (bf + j) / ((af + bf + s + j) * q0f)
        if ev >= float(self.threshold):
            return 1
        if self.lower is not None and ev <= float(self.lower):
            return -1
        return 0

    def _build_fast_decider(self, horizon: int) -> Callable[[int, int], int]:
        """Exact integer Pochhammer table decider (zero Fraction gcd overhead)."""
        m = math.lcm(self.a.denominator, self.b.denominator)
        ai = self.a.numerator * (m // self.a.denominator)
        bi = self.b.numerator * (m // self.b.denominator)
        abi = ai + bi

        pa = [1] * (horizon + 1)
        pb = [1] * (horizon + 1)
        pab = [1] * (horizon + 1)
        for k in range(horizon):
            pa[k + 1] = pa[k] * (ai + k * m)
            pb[k + 1] = pb[k] * (bi + k * m)
            pab[k + 1] = pab[k] * (abi + k * m)

        r0 = self.p0.numerator
        d0 = self.p0.denominator
        q0 = d0 - r0
        r0_pow = [1] * (horizon + 1)
        q0_pow = [1] * (horizon + 1)
        d0_pow = [1] * (horizon + 1)
        for k in range(1, horizon + 1):
            r0_pow[k] = r0_pow[k - 1] * r0
            q0_pow[k] = q0_pow[k - 1] * q0
            d0_pow[k] = d0_pow[k - 1] * d0

        na, da = self.threshold.numerator, self.threshold.denominator
        has_lower = self.lower is not None
        nb = self.lower.numerator if self.lower is not None else 0
        db = self.lower.denominator if self.lower is not None else 1

        def decide_fast(t: int, s: int) -> int:
            f = t - s
            lhs = pa[s] * pb[f] * d0_pow[t]
            rhs_base = pab[t] * r0_pow[s] * q0_pow[f]
            if lhs * da >= na * rhs_base:
                return 1
            if has_lower and lhs * db <= nb * rhs_base:
                return -1
            return 0

        return decide_fast


@dataclass(frozen=True)
class DiscreteMixtureEProcess:
    """Exact finite rational mixture e-process over point alternatives ``p_1, ..., p_K``.

    E(t, s) = sum_{j=1}^K w_j * (p_j / p0)^s * ((1 - p_j) / (1 - p0))^(t - s).
    """

    p0: Fraction
    alternatives: tuple[Fraction, ...]
    weights: tuple[Fraction, ...] | None = None
    alpha: Fraction = Fraction(1, 20)
    upper: Fraction | None = None
    lower: Fraction | None = None

    def __post_init__(self) -> None:
        p0 = _validate_prob(to_fraction(self.p0, name="p0"), name="p0", open_interval=True)
        alts = tuple(
            _validate_prob(
                to_fraction(x, name="alternative"), name="alternative", open_interval=True
            )
            for x in self.alternatives
        )
        if not alts:
            raise ValueError("alternatives must be non-empty")
        if self.weights is None:
            weights = tuple(Fraction(1, len(alts)) for _ in alts)
        else:
            weights = tuple(to_fraction(w, name="weight") for w in self.weights)
            if len(weights) != len(alts):
                raise ValueError("weights and alternatives must have the same length")
            if any(w <= 0 for w in weights):
                raise ValueError("all mixture weights must be strictly positive")
            if sum(weights) != 1:
                raise ValueError(f"mixture weights must sum to 1, got {sum(weights)}")
        alpha = _validate_prob(
            to_fraction(self.alpha, name="alpha"), name="alpha", open_interval=True
        )
        upper = (
            Fraction(1, 1) / alpha if self.upper is None else to_fraction(self.upper, name="upper")
        )
        if upper <= 1:
            raise ValueError(f"upper boundary must be > 1, got {upper}")
        lower = None if self.lower is None else to_fraction(self.lower, name="lower")
        if lower is not None and not (0 < lower < 1):
            raise ValueError(f"lower boundary must lie in (0, 1), got {lower}")
        object.__setattr__(self, "p0", p0)
        object.__setattr__(self, "alternatives", alts)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "lower", lower)

    @property
    def threshold(self) -> Fraction:
        assert self.upper is not None
        return self.upper

    def e_value(self, t: int, s: int) -> Fraction:
        if t < 0 or not (0 <= s <= t):
            raise ValueError(f"invalid lattice state (t={t}, s={s})")
        assert self.weights is not None
        f = t - s
        total = Fraction(0)
        for pj, wj in zip(self.alternatives, self.weights, strict=True):
            u = pj / self.p0
            v = (1 - pj) / (1 - self.p0)
            total += wj * (u**s) * (v**f)
        return total

    def decide(self, t: int, s: int) -> int:
        ev = self.e_value(t, s)
        if ev >= self.threshold:
            return 1
        if self.lower is not None and ev <= self.lower:
            return -1
        return 0

    def decide_float_mult(self, t: int, s: int) -> int:
        assert self.weights is not None
        p0f = float(self.p0)
        q0f = 1.0 - p0f
        f = t - s
        ev = 0.0
        for pj, wj in zip(self.alternatives, self.weights, strict=True):
            pf = float(pj)
            ev += float(wj) * ((pf / p0f) ** s) * (((1.0 - pf) / q0f) ** f)
        if ev >= float(self.threshold):
            return 1
        if self.lower is not None and ev <= float(self.lower):
            return -1
        return 0

    def decide_float_log(self, t: int, s: int) -> int:
        assert self.weights is not None
        p0f = float(self.p0)
        q0f = 1.0 - p0f
        f = t - s
        log_terms = [
            math.log(float(wj))
            + s * math.log(float(pj) / p0f)
            + f * math.log((1.0 - float(pj)) / q0f)
            for pj, wj in zip(self.alternatives, self.weights, strict=True)
        ]
        m = max(log_terms)
        log_ev = m + math.log(sum(math.exp(x - m) for x in log_terms))
        if log_ev >= math.log(float(self.threshold)):
            return 1
        if self.lower is not None and log_ev <= math.log(float(self.lower)):
            return -1
        return 0


@dataclass(frozen=True)
class PredictablePluginEProcess:
    """Exact predictable-plugin betting martingale on Bernoulli observations.

    At step ``t`` (after observing ``s_prev`` successes in ``t_prev = t - 1`` trials), chooses
    a predictable rational bet ``lambda_t = bet_fn(t_prev, s_prev)`` satisfying
    ``-1 / (1 - p0) <= lambda_t <= 1 / p0`` and updates wealth via

        E_t = E_{t-1} * (1 + lambda_t * (X_t - p0)).

    Under ``p0``, ``E[1 + lambda_t (X_t - p0) | F_{t-1}] = 1`` identically.
    """

    p0: Fraction
    bet_fn: Callable[[int, int], Fraction]
    alpha: Fraction = Fraction(1, 20)
    upper: Fraction | None = None
    lower: Fraction | None = None
    name: str = "predictable_plugin"

    def __post_init__(self) -> None:
        p0 = _validate_prob(to_fraction(self.p0, name="p0"), name="p0", open_interval=True)
        alpha = _validate_prob(
            to_fraction(self.alpha, name="alpha"), name="alpha", open_interval=True
        )
        upper = (
            Fraction(1, 1) / alpha if self.upper is None else to_fraction(self.upper, name="upper")
        )
        if upper <= 1:
            raise ValueError(f"upper boundary must be > 1, got {upper}")
        lower = None if self.lower is None else to_fraction(self.lower, name="lower")
        if lower is not None and not (0 < lower < 1):
            raise ValueError(f"lower boundary must lie in (0, 1), got {lower}")
        object.__setattr__(self, "p0", p0)
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "lower", lower)

    @property
    def threshold(self) -> Fraction:
        assert self.upper is not None
        return self.upper

    def bet(self, t_prev: int, s_prev: int) -> Fraction:
        """Validate and return the predictable rational bet ``lambda_t``."""
        lam = to_fraction(self.bet_fn(t_prev, s_prev), name="lambda")
        lo_bound = Fraction(-1, 1) / (1 - self.p0)
        hi_bound = Fraction(1, 1) / self.p0
        if not (lo_bound <= lam <= hi_bound):
            raise ValueError(
                f"bet lambda={lam} at (t_prev={t_prev}, s_prev={s_prev}) violates nonnegativity "
                f"range [{lo_bound}, {hi_bound}] for p0={self.p0}"
            )
        return lam

    def step_multiplier(self, t_prev: int, s_prev: int, x: int) -> Fraction:
        """Exact wealth multiplier ``1 + lambda_t * (x - p0)`` for ``x in {0, 1}``."""
        if x not in (0, 1):
            raise ValueError(f"Bernoulli observation x must be 0 or 1, got {x!r}")
        lam = self.bet(t_prev, s_prev)
        return 1 + lam * (x - self.p0)

    @classmethod
    def beta_plugin(
        cls,
        p0: RationalLike,
        a: RationalLike = Fraction(1),
        b: RationalLike = Fraction(1),
        alpha: RationalLike = Fraction(1, 20),
        *,
        upper: RationalLike | None = None,
        lower: RationalLike | None = None,
    ) -> PredictablePluginEProcess:
        """Unclamped Beta(a, b) predictable plug-in betting (identical to BetaMixtureEProcess)."""
        p0_f = _validate_prob(to_fraction(p0, name="p0"), name="p0", open_interval=True)
        a_f = to_fraction(a, name="a")
        b_f = to_fraction(b, name="b")
        if a_f <= 0 or b_f <= 0:
            raise ValueError(f"a and b must be > 0, got a={a_f}, b={b_f}")
        denom_scale = p0_f * (1 - p0_f)

        def bet_fn(t_prev: int, s_prev: int) -> Fraction:
            p_hat = (a_f + s_prev) / (a_f + b_f + t_prev)
            return (p_hat - p0_f) / denom_scale

        return cls(
            p0=p0_f,
            bet_fn=bet_fn,
            alpha=to_fraction(alpha, name="alpha"),
            upper=None if upper is None else to_fraction(upper, name="upper"),
            lower=None if lower is None else to_fraction(lower, name="lower"),
            name=f"beta_plugin({a_f},{b_f})",
        )

    @classmethod
    def clamped_plugin(
        cls,
        p0: RationalLike,
        a: RationalLike = Fraction(1),
        b: RationalLike = Fraction(1),
        alpha: RationalLike = Fraction(1, 20),
        *,
        one_sided: bool = True,
        max_bet_fraction: RationalLike = Fraction(1, 2),
        upper: RationalLike | None = None,
        lower: RationalLike | None = None,
    ) -> PredictablePluginEProcess:
        """Clamped predictable plug-in betting martingale (Waudby-Smith & Ramdas style).

        Uses ``p_hat = (a + S_{t-1}) / (a + b + t - 1)`` and clamps
        ``lambda = (p_hat - p0) / (p0 * (1 - p0))`` to ``[0, c / p0]`` (``one_sided=True``)
        or ``[-c / (1 - p0), c / p0]`` (``one_sided=False``), where ``c = max_bet_fraction``
        in ``(0, 1)``.
        """
        p0_f = _validate_prob(to_fraction(p0, name="p0"), name="p0", open_interval=True)
        a_f = to_fraction(a, name="a")
        b_f = to_fraction(b, name="b")
        c_f = _validate_prob(
            to_fraction(max_bet_fraction, name="max_bet_fraction"),
            name="max_bet_fraction",
            open_interval=True,
        )
        if a_f <= 0 or b_f <= 0:
            raise ValueError(f"a and b must be > 0, got a={a_f}, b={b_f}")
        denom_scale = p0_f * (1 - p0_f)
        lam_hi = c_f / p0_f
        lam_lo = Fraction(0) if one_sided else -c_f / (1 - p0_f)

        def bet_fn(t_prev: int, s_prev: int) -> Fraction:
            p_hat = (a_f + s_prev) / (a_f + b_f + t_prev)
            raw = (p_hat - p0_f) / denom_scale
            if raw < lam_lo:
                return lam_lo
            if raw > lam_hi:
                return lam_hi
            return raw

        side = "1s" if one_sided else "2s"
        return cls(
            p0=p0_f,
            bet_fn=bet_fn,
            alpha=to_fraction(alpha, name="alpha"),
            upper=None if upper is None else to_fraction(upper, name="upper"),
            lower=None if lower is None else to_fraction(lower, name="lower"),
            name=f"clamped_plugin_{side}({a_f},{b_f},c={c_f})",
        )


@dataclass(frozen=True)
class StoppingTimeLaw:
    """Exact rational stopping-time distribution on a bounded horizon ``N``."""

    horizon: int
    p: Fraction
    pmf_reject: tuple[Fraction, ...]
    pmf_accept: tuple[Fraction, ...]
    prob_never_stops: Fraction
    look_times: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.pmf_reject) != self.horizon or len(self.pmf_accept) != self.horizon:
            raise ValueError("pmf_reject and pmf_accept must have length equal to horizon")
        total = (
            sum(self.pmf_reject, Fraction(0))
            + sum(self.pmf_accept, Fraction(0))
            + self.prob_never_stops
        )
        if total != 1:
            raise RuntimeError(f"probability conservation failed: total={total} != 1")

    @property
    def pmf(self) -> tuple[Fraction, ...]:
        """Exact stopping-time PMF ``P(tau = t)`` for ``t = 1..N``."""
        return tuple(r + a for r, a in zip(self.pmf_reject, self.pmf_accept, strict=True))

    @property
    def cdf_reject(self) -> tuple[Fraction, ...]:
        """Cumulative rejection probability ``P(tau <= t, reject)`` for ``t = 1..N``."""
        out: list[Fraction] = []
        acc = Fraction(0)
        for v in self.pmf_reject:
            acc += v
            out.append(acc)
        return tuple(out)

    @property
    def cdf_accept(self) -> tuple[Fraction, ...]:
        """Cumulative acceptance probability ``P(tau <= t, accept)`` for ``t = 1..N``."""
        out: list[Fraction] = []
        acc = Fraction(0)
        for v in self.pmf_accept:
            acc += v
            out.append(acc)
        return tuple(out)

    @property
    def cdf(self) -> tuple[Fraction, ...]:
        """Exact stopping-time CDF ``P(tau <= t)`` for ``t = 1..N``."""
        out: list[Fraction] = []
        acc = Fraction(0)
        for r, a in zip(self.pmf_reject, self.pmf_accept, strict=True):
            acc += r + a
            out.append(acc)
        return tuple(out)

    @property
    def prob_reject(self) -> Fraction:
        """Exact overall rejection probability ``P(reject by N)``."""
        return sum(self.pmf_reject, Fraction(0))

    @property
    def prob_accept(self) -> Fraction:
        """Exact overall acceptance probability ``P(accept by N)``."""
        return sum(self.pmf_accept, Fraction(0))

    @property
    def prob_stop(self) -> Fraction:
        """Exact probability of stopping at or before ``N``."""
        return 1 - self.prob_never_stops

    @property
    def asn(self) -> Fraction:
        """Exact expected sample size ``E[min(tau, N)]``."""
        total = self.horizon * self.prob_never_stops
        for t, (r, a) in enumerate(zip(self.pmf_reject, self.pmf_accept, strict=True), start=1):
            total += t * (r + a)
        return total

    @property
    def variance_n(self) -> Fraction:
        """Exact variance ``Var(min(tau, N))``."""
        second = (self.horizon**2) * self.prob_never_stops
        for t, (r, a) in enumerate(zip(self.pmf_reject, self.pmf_accept, strict=True), start=1):
            second += (t * t) * (r + a)
        mean = self.asn
        return second - mean * mean

    def quantile(self, q: RationalLike, *, truncated: bool = False) -> int | None:
        """Exact stopping-time quantile ``inf {t in 1..N : P(tau <= t) >= q}``.

        If ``P(tau <= N) < q``, returns ``None`` (uncensored ``tau > N``) when
        ``truncated=False``, or ``self.horizon`` (the quantile of ``min(tau, N)``) when
        ``truncated=True``.
        """
        qf = to_fraction(q, name="q")
        if not (0 < qf <= 1):
            raise ValueError(f"quantile q must lie in (0, 1], got {qf}")
        acc = Fraction(0)
        for t, (r, a) in enumerate(zip(self.pmf_reject, self.pmf_accept, strict=True), start=1):
            acc += r + a
            if acc >= qf:
                return t
        return self.horizon if truncated else None

    def quantiles(
        self,
        probs: Sequence[RationalLike] = (
            Fraction(1, 4),
            Fraction(1, 2),
            Fraction(3, 4),
            Fraction(9, 10),
        ),
        *,
        truncated: bool = False,
    ) -> dict[Fraction, int | None]:
        """Compute exact stopping-time quantiles for a sequence of probabilities."""
        return {to_fraction(q, name="q"): self.quantile(q, truncated=truncated) for q in probs}

    def to_dict(self, *, include_pmf: bool = False, decimal_places: int = 12) -> dict[str, Any]:
        """JSON-serializable summary with exact rational strings and certified bounds."""

        def pack(val: Fraction) -> dict[str, Any]:
            flo, fhi = certified_float_bounds(val)
            dlo, dhi = certified_decimal_bounds(val, places=decimal_places)
            return {
                "fraction": f"{val.numerator}/{val.denominator}",
                "float": float(val),
                "float_bounds": [flo, fhi],
                "decimal_bounds": [str(dlo), str(dhi)],
            }

        qs = self.quantiles(truncated=False)
        qs_trunc = self.quantiles(truncated=True)
        out: dict[str, Any] = {
            "horizon": self.horizon,
            "p": f"{self.p.numerator}/{self.p.denominator}",
            "prob_reject": pack(self.prob_reject),
            "prob_accept": pack(self.prob_accept),
            "prob_never_stops": pack(self.prob_never_stops),
            "asn": pack(self.asn),
            "variance_n": pack(self.variance_n),
            "quantiles": {str(k): v for k, v in qs.items()},
            "quantiles_truncated": {str(k): v for k, v in qs_trunc.items()},
        }
        if include_pmf:
            out["pmf"] = [f"{v.numerator}/{v.denominator}" for v in self.pmf]
            out["cdf"] = [f"{v.numerator}/{v.denominator}" for v in self.cdf]
            out["pmf_reject"] = [f"{v.numerator}/{v.denominator}" for v in self.pmf_reject]
            out["pmf_accept"] = [f"{v.numerator}/{v.denominator}" for v in self.pmf_accept]
        return out


def _solve_lattice_dp(
    decide_fn: Callable[[int, int], int],
    p: Fraction,
    horizon: int,
    look_times: tuple[int, ...],
) -> StoppingTimeLaw:
    """Exact O(N^2) integer-path lattice DP for path-independent sequential tests.

    Because every lattice path from (0, 0) to (t, s) has exact probability p^s * (1-p)^(t-s),
    the continuation table stores exact non-negative integer path counts c(t, s), performing
    zero Fraction GCD operations in the inner loop and converting once per step t.
    """
    r = p.numerator
    d = p.denominator
    q = d - r

    r_pow = [1] * (horizon + 1)
    q_pow = [1] * (horizon + 1)
    d_pow = [1] * (horizon + 1)
    for k in range(1, horizon + 1):
        r_pow[k] = r_pow[k - 1] * r
        q_pow[k] = q_pow[k - 1] * q
        d_pow[k] = d_pow[k - 1] * d

    look_set = set(look_times)
    # Active integer counts for the current row: s -> count of non-stopped paths reaching (t, s).
    counts: dict[int, int] = {0: 1}
    pmf_reject: list[Fraction] = []
    pmf_accept: list[Fraction] = []

    for t in range(1, horizon + 1):
        nxt: dict[int, int] = {}
        if r == 0:
            for s, c in counts.items():
                nxt[s] = nxt.get(s, 0) + c
        elif q == 0:
            for s, c in counts.items():
                nxt[s + 1] = nxt.get(s + 1, 0) + c
        else:
            for s, c in counts.items():
                nxt[s] = nxt.get(s, 0) + c
                nxt[s + 1] = nxt.get(s + 1, 0) + c

        if t not in look_set:
            counts = nxt
            pmf_reject.append(Fraction(0))
            pmf_accept.append(Fraction(0))
            continue

        rej_num = 0
        acc_num = 0
        surv: dict[int, int] = {}
        for s, c in nxt.items():
            dec = decide_fn(t, s)
            if dec == 1:
                rej_num += c * r_pow[s] * q_pow[t - s]
            elif dec == -1:
                acc_num += c * r_pow[s] * q_pow[t - s]
            elif dec == 0:
                surv[s] = c
            else:
                raise ValueError(f"decide({t}, {s}) must return -1, 0, or +1; got {dec!r}")

        dt = d_pow[t]
        pmf_reject.append(Fraction(rej_num, dt) if rej_num else Fraction(0))
        pmf_accept.append(Fraction(acc_num, dt) if acc_num else Fraction(0))
        counts = surv

    surv_num = sum(c * r_pow[s] * q_pow[horizon - s] for s, c in counts.items())
    prob_never = Fraction(surv_num, d_pow[horizon]) if surv_num else Fraction(0)
    return StoppingTimeLaw(
        horizon=horizon,
        p=p,
        pmf_reject=tuple(pmf_reject),
        pmf_accept=tuple(pmf_accept),
        prob_never_stops=prob_never,
        look_times=look_times,
    )


def _solve_plugin_dp(
    test: PredictablePluginEProcess,
    p: Fraction,
    horizon: int,
    look_times: tuple[int, ...],
    *,
    max_states: int = 100_000,
) -> StoppingTimeLaw:
    """Exact state-coalescing rational DP over ``(s, wealth)`` for predictable-plugin tests."""
    q = 1 - p
    look_set = set(look_times)
    upper = test.threshold
    lower = test.lower

    states: dict[tuple[int, Fraction], Fraction] = {(0, Fraction(1)): Fraction(1)}
    pmf_reject: list[Fraction] = []
    pmf_accept: list[Fraction] = []

    for t in range(1, horizon + 1):
        t_prev = t - 1
        is_look = t in look_set
        mult_cache: dict[int, tuple[Fraction, Fraction]] = {}
        nxt: dict[tuple[int, Fraction], Fraction] = {}
        rej_t = Fraction(0)
        acc_t = Fraction(0)

        for (s_prev, wealth), prob in states.items():
            if s_prev not in mult_cache:
                lam = test.bet(t_prev, s_prev)
                mult_cache[s_prev] = (1 - lam * test.p0, 1 + lam * (1 - test.p0))
            m0, m1 = mult_cache[s_prev]

            if q > 0:
                w0 = wealth * m0
                pr0 = prob * q
                if is_look and w0 >= upper:
                    rej_t += pr0
                elif is_look and lower is not None and w0 <= lower:
                    acc_t += pr0
                else:
                    key0 = (s_prev, w0)
                    nxt[key0] = nxt.get(key0, Fraction(0)) + pr0

            if p > 0:
                w1 = wealth * m1
                pr1 = prob * p
                if is_look and w1 >= upper:
                    rej_t += pr1
                elif is_look and lower is not None and w1 <= lower:
                    acc_t += pr1
                else:
                    key1 = (s_prev + 1, w1)
                    nxt[key1] = nxt.get(key1, Fraction(0)) + pr1

        if len(nxt) > max_states:
            raise RuntimeError(
                f"state-coalescing DP exceeded max_states={max_states} at t={t} "
                f"({len(nxt)} active states); use a smaller horizon or a lattice-compatible test"
            )
        pmf_reject.append(rej_t)
        pmf_accept.append(acc_t)
        states = nxt

    prob_never = sum(states.values(), Fraction(0))
    return StoppingTimeLaw(
        horizon=horizon,
        p=p,
        pmf_reject=tuple(pmf_reject),
        pmf_accept=tuple(pmf_accept),
        prob_never_stops=prob_never,
        look_times=look_times,
    )


def exact_stopping_law(
    test: BernoulliSPRT
    | BetaMixtureEProcess
    | DiscreteMixtureEProcess
    | PredictablePluginEProcess
    | LatticeTest
    | Callable[[int, int], int],
    p: RationalLike,
    horizon: int,
    *,
    look_times: Sequence[int] | None = None,
    max_states: int = 100_000,
) -> StoppingTimeLaw:
    """Compute the exact rational stopping-time law for a discrete Bernoulli sequential test.

    Parameters
    ----------
    test:
        A :class:`BernoulliSPRT`, :class:`BetaMixtureEProcess`,
        :class:`DiscreteMixtureEProcess`, :class:`PredictablePluginEProcess`, or any
        lattice stopping rule (an object with ``.decide(t, s)`` or a callable ``(t, s) -> int``).
    p:
        True Bernoulli success probability (exact rational in ``[0, 1]``).
    horizon:
        Maximum sample size ``N >= 1``.
    look_times:
        Optional strictly increasing sequence of inspection times in ``1..N``. Defaults to
        ``(1, 2, ..., N)`` (continuous unit-by-unit monitoring).
    max_states:
        Safety cap on active ``(s, wealth)`` states for path-dependent
        :class:`PredictablePluginEProcess` runs.
    """
    pf = _validate_prob(to_fraction(p, name="p"), name="p", open_interval=False)
    n = _validate_horizon(horizon)
    looks = _validate_look_times(n, look_times)

    if isinstance(test, PredictablePluginEProcess):
        return _solve_plugin_dp(test, pf, n, looks, max_states=max_states)
    if isinstance(test, (BernoulliSPRT, BetaMixtureEProcess)):
        return _solve_lattice_dp(test._build_fast_decider(n), pf, n, looks)
    if isinstance(test, LatticeTest):
        return _solve_lattice_dp(test.decide, pf, n, looks)
    if callable(test):
        return _solve_lattice_dp(test, pf, n, looks)
    raise TypeError(f"unsupported test object: {type(test)}")


def brute_force_stopping_law(
    test: BernoulliSPRT
    | BetaMixtureEProcess
    | DiscreteMixtureEProcess
    | PredictablePluginEProcess
    | LatticeTest
    | Callable[[int, int], int],
    p: RationalLike,
    horizon: int,
    *,
    look_times: Sequence[int] | None = None,
    max_horizon: int = 20,
) -> StoppingTimeLaw:
    """Independent brute-force ``2^N`` path-enumeration oracle for cross-verifying the DP.

    Iterates every binary trajectory ``(X_1, ..., X_N) in {0, 1}^N``, evaluates the test
    observation-by-observation from ``t = 1`` to ``N`` using exact rational arithmetic, and
    sums exact path probabilities without any dynamic programming or state merging.
    """
    pf = _validate_prob(to_fraction(p, name="p"), name="p", open_interval=False)
    n = _validate_horizon(horizon)
    if n > max_horizon:
        raise ValueError(
            f"brute_force_stopping_law enumerates 2^N paths; horizon={n} exceeds "
            f"max_horizon={max_horizon}"
        )
    looks = _validate_look_times(n, look_times)
    look_set = set(looks)

    r = pf.numerator
    d = pf.denominator
    q = d - r
    r_pow = [r**k for k in range(n + 1)]
    q_pow = [q**k for k in range(n + 1)]
    d_n = d**n

    rej_nums = [0] * n
    acc_nums = [0] * n
    surv_num = 0

    is_plugin = isinstance(test, PredictablePluginEProcess)
    decide_fn: Callable[[int, int], int] | None = None
    decide_cache: dict[tuple[int, int], int] = {}
    step_cache: dict[tuple[int, int, int], Fraction] = {}
    if not is_plugin:
        decide_fn = test.decide if isinstance(test, LatticeTest) else test

    for mask in range(1 << n):
        k_total = mask.bit_count()
        weight = r_pow[k_total] * q_pow[n - k_total]
        if weight == 0:
            continue
        s = 0
        wealth = Fraction(1)
        stopped = False
        for t in range(1, n + 1):
            x = (mask >> (t - 1)) & 1
            if is_plugin:
                assert isinstance(test, PredictablePluginEProcess)
                skey = (t - 1, s, x)
                mult = step_cache.get(skey)
                if mult is None:
                    mult = test.step_multiplier(t - 1, s, x)
                    step_cache[skey] = mult
                wealth *= mult
                s += x
                if t in look_set:
                    if wealth >= test.threshold:
                        rej_nums[t - 1] += weight
                        stopped = True
                        break
                    if test.lower is not None and wealth <= test.lower:
                        acc_nums[t - 1] += weight
                        stopped = True
                        break
            else:
                s += x
                if t in look_set:
                    assert decide_fn is not None
                    dkey = (t, s)
                    dec = decide_cache.get(dkey)
                    if dec is None:
                        dec = decide_fn(t, s)
                        decide_cache[dkey] = dec
                    if dec == 1:
                        rej_nums[t - 1] += weight
                        stopped = True
                        break
                    if dec == -1:
                        acc_nums[t - 1] += weight
                        stopped = True
                        break
                    if dec != 0:
                        raise ValueError(f"decide({t}, {s}) returned {dec!r}")
        if not stopped:
            surv_num += weight

    return StoppingTimeLaw(
        horizon=n,
        p=pf,
        pmf_reject=tuple(Fraction(x, d_n) if x else Fraction(0) for x in rej_nums),
        pmf_accept=tuple(Fraction(x, d_n) if x else Fraction(0) for x in acc_nums),
        prob_never_stops=Fraction(surv_num, d_n) if surv_num else Fraction(0),
        look_times=looks,
    )


def kl_bernoulli(p: float, q: float) -> float:
    """Kullback-Leibler divergence ``D_KL(Bernoulli(p) || Bernoulli(q))`` in nats."""
    if not (0.0 < p < 1.0 and 0.0 < q < 1.0):
        raise ValueError(f"p and q must lie in (0, 1), got p={p}, q={q}")
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def wald_oc_asn(sprt: BernoulliSPRT, p: RationalLike) -> tuple[float, float]:
    """Wald's no-overshoot, unbounded-horizon ``(P_Wald(reject | p), ASN_Wald(p))``.

    Uses Wald's fundamental identity root ``h(p)`` solving
    ``p * (p1/p0)^h + (1-p) * ((1-p1)/(1-p0))^h = 1``.
    """
    pf = float(to_fraction(p, name="p"))
    if not (0.0 < pf < 1.0):
        raise ValueError(f"p must lie in (0, 1), got {pf}")
    p0f, p1f = float(sprt.p0), float(sprt.p1)
    af = float(sprt.upper)
    log_a = math.log(af)
    u = p1f / p0f
    v = (1.0 - p1f) / (1.0 - p0f)
    lu, lv = math.log(u), math.log(v)
    mu = pf * lu + (1.0 - pf) * lv

    if sprt.lower is None:
        # Open-ended upper-only boundary (B = 0):
        # If drift mu > 0, test rejects a.s. with Wald ASN = log(A) / mu.
        # If drift mu <= 0, P_Wald(reject) = A^(-h_pos) where h_pos > 0 solves MGF(h) = 1
        # (at p = p0, h = 1 so P_Wald(reject) = 1/A), and ASN = inf.
        if mu > 1e-15:
            return (1.0, log_a / mu)
        if abs(pf - p0f) < 1e-15:
            return (1.0 / af, math.inf)
        if abs(mu) <= 1e-15:
            return (1.0, math.inf)

        # Solve f(h) = p*u^h + (1-p)*v^h - 1 = 0 for h > 0.
        def mgf_minus_1(h: float) -> float:
            return pf * math.exp(h * lu) + (1.0 - pf) * math.exp(h * lv) - 1.0

        hi = 1.0
        while mgf_minus_1(hi) <= 0.0:
            hi *= 2.0
        h_root = float(optimize.brentq(mgf_minus_1, 1e-12, hi, xtol=1e-13))
        return (math.exp(-h_root * log_a), math.inf)

    bf = float(sprt.lower)
    log_b = math.log(bf)
    if abs(mu) <= 1e-14:
        # Zero-drift limit h -> 0: P(reject) = -log(B)/(log(A)-log(B)), ASN = -log(A)*log(B)/Var.
        p_rej = -log_b / (log_a - log_b)
        var_l = pf * (1.0 - pf) * (lu - lv) ** 2
        return (p_rej, -log_a * log_b / var_l)

    if abs(pf - p0f) < 1e-15:
        h_root = 1.0
    elif abs(pf - p1f) < 1e-15:
        h_root = -1.0
    else:

        def mgf_minus_1(h: float) -> float:
            return pf * math.exp(h * lu) + (1.0 - pf) * math.exp(h * lv) - 1.0

        # Non-zero root has opposite sign to mu.
        if mu < 0:
            hi = 1.0
            while mgf_minus_1(hi) <= 0.0:
                hi *= 2.0
            h_root = float(optimize.brentq(mgf_minus_1, 1e-12, hi, xtol=1e-13))
        else:
            lo = -1.0
            while mgf_minus_1(lo) <= 0.0:
                lo *= 2.0
            h_root = float(optimize.brentq(mgf_minus_1, lo, -1e-12, xtol=1e-13))

    # P_Wald(reject) = 1 - (A^h - 1)/(A^h - B^h) = (1 - B^h) / (A^h - B^h)
    ah = math.exp(h_root * log_a)
    bh = math.exp(h_root * log_b)
    p_rej = (1.0 - bh) / (ah - bh)
    asn = (p_rej * log_a + (1.0 - p_rej) * log_b) / mu
    return (p_rej, asn)


@dataclass(frozen=True)
class OvershootStats:
    """Exact conditional overshoot statistics at stopping boundaries under a given ``p``."""

    upper_mult_mean: Fraction | None
    """Exact ``E[Lambda_tau / A | reject]`` (``>= 1``), or ``None`` if ``P(reject) == 0``."""
    lower_mult_mean: Fraction | None
    """Exact ``E[B / Lambda_tau | accept]`` (``>= 1``), or ``None`` if ``P(accept) == 0``."""
    upper_log_mean: float | None
    """``E[log(Lambda_tau) - log(A) | reject]`` in nats."""
    lower_log_mean: float | None
    """``E[log(B) - log(Lambda_tau) | accept]`` in nats."""


def exact_overshoot(
    test: BernoulliSPRT | BetaMixtureEProcess | DiscreteMixtureEProcess,
    p: RationalLike,
    horizon: int,
    *,
    look_times: Sequence[int] | None = None,
) -> OvershootStats:
    """Compute exact conditional boundary overshoot of ``test`` under ``p`` on horizon ``N``."""
    pf = _validate_prob(to_fraction(p, name="p"), name="p", open_interval=False)
    n = _validate_horizon(horizon)
    looks = _validate_look_times(n, look_times)
    look_set = set(looks)

    r, d = pf.numerator, pf.denominator
    q = d - r
    r_pow = [1] * (n + 1)
    q_pow = [1] * (n + 1)
    d_pow = [1] * (n + 1)
    for k in range(1, n + 1):
        r_pow[k] = r_pow[k - 1] * r
        q_pow[k] = q_pow[k - 1] * q
        d_pow[k] = d_pow[k - 1] * d

    decider = (
        test._build_fast_decider(n)
        if isinstance(test, (BernoulliSPRT, BetaMixtureEProcess))
        else test.decide
    )
    stat_fn = test.likelihood_ratio if isinstance(test, BernoulliSPRT) else test.e_value
    upper = test.upper if isinstance(test, BernoulliSPRT) else test.threshold
    lower = test.lower

    counts: dict[int, int] = {0: 1}
    p_rej = Fraction(0)
    p_acc = Fraction(0)
    up_mult_sum = Fraction(0)
    lo_mult_sum = Fraction(0)
    up_log_sum = 0.0
    lo_log_sum = 0.0

    for t in range(1, n + 1):
        nxt: dict[int, int] = {}
        for s, c in counts.items():
            if q > 0:
                nxt[s] = nxt.get(s, 0) + c
            if r > 0:
                nxt[s + 1] = nxt.get(s + 1, 0) + c
        if t not in look_set:
            counts = nxt
            continue
        surv: dict[int, int] = {}
        dt = d_pow[t]
        for s, c in nxt.items():
            dec = decider(t, s)
            if dec == 0:
                surv[s] = c
                continue
            pr = Fraction(c * r_pow[s] * q_pow[t - s], dt)
            stat = stat_fn(t, s)
            if dec == 1:
                p_rej += pr
                ratio = stat / upper
                up_mult_sum += pr * ratio
                up_log_sum += float(pr) * max(0.0, math.log(float(ratio)))
            else:
                assert lower is not None
                p_acc += pr
                ratio = lower / stat
                lo_mult_sum += pr * ratio
                lo_log_sum += float(pr) * max(0.0, math.log(float(ratio)))
        counts = surv

    return OvershootStats(
        upper_mult_mean=(up_mult_sum / p_rej) if p_rej > 0 else None,
        lower_mult_mean=(lo_mult_sum / p_acc) if p_acc > 0 else None,
        upper_log_mean=(up_log_sum / float(p_rej)) if p_rej > 0 else None,
        lower_log_mean=(lo_log_sum / float(p_acc)) if p_acc > 0 else None,
    )


@dataclass(frozen=True)
class WaldComparison:
    """Quantitative comparison of exact SPRT laws against Wald's no-overshoot approximations."""

    sprt: BernoulliSPRT
    horizon: int
    null_law: StoppingTimeLaw
    alt_law: StoppingTimeLaw
    overshoot_h0: OvershootStats
    overshoot_h1: OvershootStats
    wald_alpha: Fraction
    wald_power: Fraction
    wald_asn_h0: float
    wald_asn_h1: float

    @property
    def exact_alpha(self) -> Fraction:
        return self.null_law.prob_reject

    @property
    def exact_power(self) -> Fraction:
        return self.alt_law.prob_reject

    @property
    def alpha_bias(self) -> Fraction:
        """``exact_alpha - wald_alpha`` (negative means conservative due to upper overshoot)."""
        return self.exact_alpha - self.wald_alpha

    @property
    def power_bias(self) -> Fraction:
        """``exact_power - wald_power``."""
        return self.exact_power - self.wald_power

    @property
    def asn_h0_error(self) -> float:
        """``float(exact_asn_h0) - wald_asn_h0``."""
        return float(self.null_law.asn) - self.wald_asn_h0

    @property
    def asn_h1_error(self) -> float:
        """``float(exact_asn_h1) - wald_asn_h1``."""
        return float(self.alt_law.asn) - self.wald_asn_h1

    def to_dict(self) -> dict[str, Any]:
        return {
            "p0": str(self.sprt.p0),
            "p1": str(self.sprt.p1),
            "upper": str(self.sprt.upper),
            "lower": str(self.sprt.lower) if self.sprt.lower is not None else None,
            "horizon": self.horizon,
            "exact_alpha": float(self.exact_alpha),
            "exact_alpha_fraction": f"{self.exact_alpha.numerator}/{self.exact_alpha.denominator}",
            "wald_alpha": float(self.wald_alpha),
            "alpha_bias": float(self.alpha_bias),
            "exact_power": float(self.exact_power),
            "exact_power_fraction": f"{self.exact_power.numerator}/{self.exact_power.denominator}",
            "wald_power": float(self.wald_power),
            "power_bias": float(self.power_bias),
            "exact_asn_h0": float(self.null_law.asn),
            "wald_asn_h0": self.wald_asn_h0,
            "asn_h0_error": self.asn_h0_error,
            "exact_asn_h1": float(self.alt_law.asn),
            "wald_asn_h1": self.wald_asn_h1,
            "asn_h1_error": self.asn_h1_error,
            "prob_never_stops_h0": float(self.null_law.prob_never_stops),
            "prob_never_stops_h1": float(self.alt_law.prob_never_stops),
            "overshoot_h0_upper_mult": (
                float(self.overshoot_h0.upper_mult_mean)
                if self.overshoot_h0.upper_mult_mean is not None
                else None
            ),
            "overshoot_h1_upper_mult": (
                float(self.overshoot_h1.upper_mult_mean)
                if self.overshoot_h1.upper_mult_mean is not None
                else None
            ),
            "overshoot_h0_upper_log": self.overshoot_h0.upper_log_mean,
            "overshoot_h1_upper_log": self.overshoot_h1.upper_log_mean,
        }


def compare_wald(
    sprt: BernoulliSPRT,
    horizon: int,
    *,
    look_times: Sequence[int] | None = None,
) -> WaldComparison:
    """Compare exact rational SPRT operating characteristics against Wald's approximations."""
    null_law = exact_stopping_law(sprt, sprt.p0, horizon, look_times=look_times)
    alt_law = exact_stopping_law(sprt, sprt.p1, horizon, look_times=look_times)
    ov0 = exact_overshoot(sprt, sprt.p0, horizon, look_times=look_times)
    ov1 = exact_overshoot(sprt, sprt.p1, horizon, look_times=look_times)

    a = sprt.upper
    if sprt.lower is None:
        wald_alpha = Fraction(1, 1) / a
        wald_power = Fraction(1, 1)
    else:
        b = sprt.lower
        wald_alpha = (1 - b) / (a - b)
        wald_power = a * (1 - b) / (a - b)

    _, wald_asn_h0 = wald_oc_asn(sprt, sprt.p0)
    _, wald_asn_h1 = wald_oc_asn(sprt, sprt.p1)

    return WaldComparison(
        sprt=sprt,
        horizon=horizon,
        null_law=null_law,
        alt_law=alt_law,
        overshoot_h0=ov0,
        overshoot_h1=ov1,
        wald_alpha=wald_alpha,
        wald_power=wald_power,
        wald_asn_h0=wald_asn_h0,
        wald_asn_h1=wald_asn_h1,
    )


@dataclass(frozen=True)
class FloatDriftComparison:
    """Exact comparison between rational stopping decisions and naive IEEE-754 float64 rules."""

    mode: str
    exact_law: StoppingTimeLaw
    float_law: StoppingTimeLaw
    flipped_states: tuple[tuple[int, int, int, int], ...]
    """Reachable states ``(t, s, exact_dec, float_dec)`` where float64 flips the decision."""

    @property
    def n_flipped_states(self) -> int:
        return len(self.flipped_states)

    @property
    def delta_prob_reject(self) -> Fraction:
        return self.float_law.prob_reject - self.exact_law.prob_reject

    @property
    def delta_prob_accept(self) -> Fraction:
        return self.float_law.prob_accept - self.exact_law.prob_accept

    @property
    def delta_asn(self) -> Fraction:
        return self.float_law.asn - self.exact_law.asn

    @property
    def max_pmf_diff(self) -> Fraction:
        diffs = [abs(a - b) for a, b in zip(self.float_law.pmf, self.exact_law.pmf, strict=True)]
        diffs.append(abs(self.float_law.prob_never_stops - self.exact_law.prob_never_stops))
        return max(diffs)

    @property
    def tv_distance(self) -> Fraction:
        """Exact total variation distance between stopping-time laws over ``{1..N, >N}``."""
        l1 = sum(
            (abs(a - b) for a, b in zip(self.float_law.pmf, self.exact_law.pmf, strict=True)),
            Fraction(0),
        ) + abs(self.float_law.prob_never_stops - self.exact_law.prob_never_stops)
        return l1 / 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "horizon": self.exact_law.horizon,
            "p": str(self.exact_law.p),
            "n_flipped_states": self.n_flipped_states,
            "flipped_states_preview": [list(x) for x in self.flipped_states[:10]],
            "exact_prob_reject": float(self.exact_law.prob_reject),
            "float_prob_reject": float(self.float_law.prob_reject),
            "delta_prob_reject": float(self.delta_prob_reject),
            "exact_asn": float(self.exact_law.asn),
            "float_asn": float(self.float_law.asn),
            "delta_asn": float(self.delta_asn),
            "tv_distance": float(self.tv_distance),
            "max_pmf_diff": float(self.max_pmf_diff),
        }


def _solve_sprt_step_float_dp(
    sprt: BernoulliSPRT,
    p: Fraction,
    horizon: int,
    look_times: tuple[int, ...],
    *,
    log_space: bool,
    max_states: int = 100_000,
) -> tuple[StoppingTimeLaw, tuple[tuple[int, int, int, int], ...]]:
    """Exact rational probability law of a step-by-step float64 accumulator on an SPRT."""
    q = 1 - p
    look_set = set(look_times)
    uf = float(sprt.p1) / float(sprt.p0)
    vf = float(1 - sprt.p1) / float(1 - sprt.p0)
    lu, lv = math.log(uf), math.log(vf)
    af = float(sprt.upper)
    bf = float(sprt.lower) if sprt.lower is not None else None
    la = math.log(af)
    lb = math.log(bf) if bf is not None else None
    exact_decide = sprt._build_fast_decider(horizon)

    init_val = 0.0 if log_space else 1.0
    states: dict[tuple[int, float], Fraction] = {(0, init_val): Fraction(1)}
    pmf_reject: list[Fraction] = []
    pmf_accept: list[Fraction] = []
    flipped_set: set[tuple[int, int, int, int]] = set()

    def float_dec(val: float) -> int:
        if log_space:
            if val >= la:
                return 1
            if lb is not None and val <= lb:
                return -1
            return 0
        if val >= af:
            return 1
        if bf is not None and val <= bf:
            return -1
        return 0

    for t in range(1, horizon + 1):
        is_look = t in look_set
        nxt: dict[tuple[int, float], Fraction] = {}
        rej_t = Fraction(0)
        acc_t = Fraction(0)
        for (s_prev, val), prob in states.items():
            if q > 0:
                v0 = (val + lv) if log_space else (val * vf)
                pr0 = prob * q
                df0 = float_dec(v0) if is_look else 0
                if is_look:
                    de0 = exact_decide(t, s_prev)
                    if de0 != df0:
                        flipped_set.add((t, s_prev, de0, df0))
                if df0 == 1:
                    rej_t += pr0
                elif df0 == -1:
                    acc_t += pr0
                else:
                    k0 = (s_prev, v0)
                    nxt[k0] = nxt.get(k0, Fraction(0)) + pr0
            if p > 0:
                s1 = s_prev + 1
                v1 = (val + lu) if log_space else (val * uf)
                pr1 = prob * p
                df1 = float_dec(v1) if is_look else 0
                if is_look:
                    de1 = exact_decide(t, s1)
                    if de1 != df1:
                        flipped_set.add((t, s1, de1, df1))
                if df1 == 1:
                    rej_t += pr1
                elif df1 == -1:
                    acc_t += pr1
                else:
                    k1 = (s1, v1)
                    nxt[k1] = nxt.get(k1, Fraction(0)) + pr1
        if len(nxt) > max_states:
            raise RuntimeError(
                f"step float64 DP exceeded max_states={max_states} at t={t} ({len(nxt)} states)"
            )
        pmf_reject.append(rej_t)
        pmf_accept.append(acc_t)
        states = nxt

    law = StoppingTimeLaw(
        horizon=horizon,
        p=p,
        pmf_reject=tuple(pmf_reject),
        pmf_accept=tuple(pmf_accept),
        prob_never_stops=sum(states.values(), Fraction(0)),
        look_times=look_times,
    )
    return law, tuple(sorted(flipped_set))


def compare_float64_drift(
    test: BernoulliSPRT | BetaMixtureEProcess | DiscreteMixtureEProcess,
    p: RationalLike,
    horizon: int,
    *,
    mode: str = "log",
    look_times: Sequence[int] | None = None,
    max_states: int = 100_000,
) -> FloatDriftComparison:
    """Compare the exact rational stopping-time law against a naive IEEE-754 float64 rule.

    Parameters
    ----------
    mode:
        - ``"log"``: lattice float64 log-likelihood / ``lgamma`` evaluation.
        - ``"mult"``: lattice float64 multiplicative power / product evaluation.
        - ``"step_log"``: sequential step-by-step ``log_lr += log(u)`` accumulation (SPRT only).
        - ``"step_mult"``: sequential step-by-step ``lr *= u`` accumulation (SPRT only).
    """
    if mode not in {"log", "mult", "step_log", "step_mult"}:
        raise ValueError(
            f"mode must be one of 'log', 'mult', 'step_log', 'step_mult'; got {mode!r}"
        )
    pf = _validate_prob(to_fraction(p, name="p"), name="p", open_interval=False)
    n = _validate_horizon(horizon)
    looks = _validate_look_times(n, look_times)

    exact_law = exact_stopping_law(test, pf, n, look_times=looks)

    if mode in {"step_log", "step_mult"}:
        if not isinstance(test, BernoulliSPRT):
            raise ValueError(f"mode={mode!r} is supported for BernoulliSPRT only")
        float_law, flipped_step = _solve_sprt_step_float_dp(
            test, pf, n, looks, log_space=(mode == "step_log"), max_states=max_states
        )
        return FloatDriftComparison(
            mode=mode,
            exact_law=exact_law,
            float_law=float_law,
            flipped_states=flipped_step,
        )

    exact_decide = (
        test._build_fast_decider(n)
        if isinstance(test, (BernoulliSPRT, BetaMixtureEProcess))
        else test.decide
    )
    float_decide = test.decide_float_log if mode == "log" else test.decide_float_mult
    float_law = _solve_lattice_dp(float_decide, pf, n, looks)

    # Identify all reachable lattice states (under either rule) whose decision flipped.
    look_set = set(looks)
    exact_alive: set[int] = {0}
    float_alive: set[int] = {0}
    flipped: list[tuple[int, int, int, int]] = []
    for t in range(1, n + 1):
        ex_nxt: set[int] = set()
        fl_nxt: set[int] = set()
        for s in exact_alive:
            if pf < 1:
                ex_nxt.add(s)
            if pf > 0:
                ex_nxt.add(s + 1)
        for s in float_alive:
            if pf < 1:
                fl_nxt.add(s)
            if pf > 0:
                fl_nxt.add(s + 1)
        if t not in look_set:
            exact_alive, float_alive = ex_nxt, fl_nxt
            continue
        for s in sorted(ex_nxt | fl_nxt):
            de = exact_decide(t, s)
            df = float_decide(t, s)
            if de != df:
                flipped.append((t, s, de, df))
        exact_alive = {s for s in ex_nxt if exact_decide(t, s) == 0}
        float_alive = {s for s in fl_nxt if float_decide(t, s) == 0}

    return FloatDriftComparison(
        mode=mode,
        exact_law=exact_law,
        float_law=float_law,
        flipped_states=tuple(flipped),
    )


def make_exact_comparison_figure(dest: str | Path) -> Path:
    """Generate a reproducible 300 DPI Okabe-Ito 4-panel figure of exact stopping-time laws.

    Panels:
    A. Exact stopping-time PMF & CDF (Bernoulli SPRT vs Beta(1,1) mixture e-process under H1).
    B. Exact Type I error vs Wald nominal alpha across alternatives p1 (overshoot sawtooth).
    C. Exact truncated ASN vs Wald ASN across horizon N (truncation vs overshoot gap).
    D. Macroscopic naive float64 drift (Type I error & H1 ASN relative error from boundary ties).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    # Okabe-Ito colorblind-safe palette
    c_blue = "#0072B2"
    c_verm = "#D55E00"
    c_green = "#009E73"
    c_purple = "#CC79A7"
    c_orange = "#E69F00"
    c_ink = "#1f2937"
    c_muted = "#475569"
    c_grid = "#e2e8f0"

    def style_ax(ax: Any) -> None:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(labelsize=8.4, colors=c_ink)

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0))
    ax_a, ax_b, ax_c, ax_d = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]

    # --- Panel A: Exact stopping-time PMF & CDF (p0=0.20, p1=0.40, alpha=0.05, beta=0.20, N=80) ---
    n_a = 80
    sprt_a = BernoulliSPRT.from_error_rates("0.20", "0.40", alpha="0.05", beta="0.20")
    beta_a = BetaMixtureEProcess(
        p0=Fraction(1, 5), a=Fraction(1), b=Fraction(1), alpha=Fraction(1, 20)
    )
    law_sprt = exact_stopping_law(sprt_a, "0.40", n_a)
    law_beta = exact_stopping_law(beta_a, "0.40", n_a)
    _, wald_asn_a = wald_oc_asn(sprt_a, "0.40")
    ts_a = np.arange(1, n_a + 1)

    ax_a_r = ax_a.twinx()
    ax_a.bar(
        ts_a,
        [float(v) for v in law_sprt.pmf],
        width=0.75,
        color=c_blue,
        alpha=0.35,
        label="SPRT exact PMF $P(\\tau=t)$",
        zorder=2,
    )
    ax_a_r.step(
        ts_a,
        [float(v) for v in law_sprt.cdf],
        where="post",
        color=c_blue,
        lw=2.0,
        label="SPRT exact CDF $P(\\tau \\leq t)$",
        zorder=4,
    )
    ax_a_r.step(
        ts_a,
        [float(v) for v in law_beta.cdf],
        where="post",
        color=c_green,
        lw=2.0,
        ls="--",
        label="Beta(1,1) mixture exact CDF",
        zorder=4,
    )
    ex_asn_a = float(law_sprt.asn)
    ax_a.axvline(ex_asn_a, color=c_blue, lw=1.4, ls="-", zorder=3)
    ax_a.axvline(wald_asn_a, color=c_verm, lw=1.4, ls=":", zorder=3)
    ax_a.annotate(
        f"Exact ASN = {ex_asn_a:.2f}",
        xy=(ex_asn_a, 0.109),
        xytext=(ex_asn_a + 10.0, 0.111),
        fontsize=8.0,
        fontweight="bold",
        color=c_blue,
        va="center",
        arrowprops={"arrowstyle": "->", "color": c_blue, "lw": 0.9},
    )
    ax_a.annotate(
        f"Wald ASN = {wald_asn_a:.2f}",
        xy=(wald_asn_a, 0.098),
        xytext=(1.5, 0.102),
        fontsize=8.0,
        color=c_verm,
        va="center",
        arrowprops={"arrowstyle": "->", "color": c_verm, "lw": 0.9},
    )
    ax_a.set_xlim(0, n_a + 1)
    ax_a.set_ylim(0, 0.120)
    ax_a_r.set_ylim(0, 1.18)
    ax_a_r.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_a.set_xlabel(
        "Sample size $t$ ($p_0 = 0.20, p_1 = 0.40, \\alpha = 0.05, \\beta = 0.20$)",
        fontsize=8.8,
        color=c_ink,
    )
    ax_a.set_ylabel("Exact stopping PMF $P(\\tau = t)$", fontsize=8.8, color=c_blue)
    ax_a_r.set_ylabel("Exact cumulative CDF $P(\\tau \\leq t)$", fontsize=8.8, color=c_ink)
    ax_a.set_title(
        "A. Exact Stopping-Time Law under $H_1$ ($N = 80$)",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
        loc="left",
        pad=8,
    )
    ax_a.grid(axis="y", color=c_grid, lw=0.6, zorder=0)
    style_ax(ax_a)
    ax_a_r.spines["top"].set_visible(False)
    ax_a_r.spines["right"].set_color("#cbd5e1")
    ax_a_r.tick_params(labelsize=8.4, colors=c_ink)
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a_r.get_legend_handles_labels()
    ax_a_r.legend(
        h1 + h2,
        l1 + l2,
        loc="lower right",
        fontsize=7.6,
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        framealpha=0.95,
    )

    # --- Panel B: Exact Type I Error vs Wald Nominal Alpha Across Alternatives p1 ---
    p1_grid = [
        Fraction(3, 10),
        Fraction(7, 20),
        Fraction(2, 5),
        Fraction(9, 20),
        Fraction(1, 2),
        Fraction(11, 20),
        Fraction(3, 5),
        Fraction(7, 10),
        Fraction(4, 5),
    ]
    n_b = 140
    xs_b = [float(x) for x in p1_grid]
    two_sided_alpha: list[float] = []
    open_ended_alpha: list[float] = []
    for p1 in p1_grid:
        s2 = BernoulliSPRT.from_error_rates(
            Fraction(1, 5), p1, alpha=Fraction(1, 20), beta=Fraction(1, 5)
        )
        s1 = BernoulliSPRT.from_error_rates(
            Fraction(1, 5), p1, alpha=Fraction(1, 20), beta=None, two_sided_boundaries=False
        )
        two_sided_alpha.append(
            100.0 * float(exact_stopping_law(s2, Fraction(1, 5), n_b).prob_reject)
        )
        open_ended_alpha.append(
            100.0 * float(exact_stopping_law(s1, Fraction(1, 5), n_b).prob_reject)
        )

    beta_t1 = 100.0 * float(
        exact_stopping_law(
            BetaMixtureEProcess(Fraction(1, 5), Fraction(1), Fraction(1), alpha=Fraction(1, 20)),
            Fraction(1, 5),
            n_b,
        ).prob_reject
    )

    ax_b.axhline(
        5.0, color="#b91c1c", lw=1.2, ls="--", label="Wald nominal $\\alpha = 5.0\\%$", zorder=1
    )
    ax_b.axhline(
        6.25,
        color=c_muted,
        lw=1.0,
        ls=":",
        label="Wald upper bound $1/A = \\alpha/(1-\\beta) = 6.25\\%$",
        zorder=1,
    )
    ax_b.plot(
        xs_b,
        two_sided_alpha,
        "-o",
        color=c_verm,
        lw=1.8,
        ms=5.5,
        mec="white",
        mew=0.6,
        label="Two-sided Wald SPRT ($A=16, B=4/19$)",
        zorder=4,
    )
    ax_b.plot(
        xs_b,
        open_ended_alpha,
        "-s",
        color=c_blue,
        lw=1.8,
        ms=5.2,
        mec="white",
        mew=0.6,
        label="Open-ended SPRT ($A=20$, Ville $\\leq 5\\%$)",
        zorder=4,
    )
    ax_b.axhline(
        beta_t1,
        color=c_green,
        lw=1.6,
        ls="-.",
        label=f"Beta(1,1) mixture e-process ({beta_t1:.2f}%)",
        zorder=3,
    )
    ax_b.annotate(
        "5.88% (> 5%!)",
        xy=(0.80, two_sided_alpha[-1]),
        xytext=(0.60, 6.50),
        fontsize=7.9,
        fontweight="bold",
        color=c_verm,
        arrowprops={"arrowstyle": "->", "color": c_verm, "lw": 0.9},
    )
    ax_b.set_xlim(0.27, 0.83)
    ax_b.set_ylim(0.0, 7.2)
    ax_b.set_xlabel(
        "Alternative probability $p_1$ ($p_0 = 0.20$, horizon $N = 140$)", fontsize=8.8, color=c_ink
    )
    ax_b.set_ylabel(
        "Exact Type I Error $P(\\mathrm{reject} \\mid p_0)$ (%)", fontsize=8.8, color=c_ink
    )
    ax_b.set_title(
        "B. Discrete Overshoot: Exact vs. Nominal Type I Error",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
        loc="left",
        pad=8,
    )
    ax_b.grid(axis="y", color=c_grid, lw=0.6, zorder=0)
    style_ax(ax_b)
    ax_b.legend(
        loc="lower left",
        fontsize=7.4,
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        framealpha=0.95,
    )

    # --- Panel C: Exact Truncated ASN vs Wald ASN Across Horizon N ---
    horizons_c = [10, 20, 30, 40, 50, 60, 80, 100, 125, 150, 175, 200]
    sprt_c = BernoulliSPRT.from_error_rates("0.20", "0.40", alpha="0.05", beta="0.20")
    law_c0_full = exact_stopping_law(sprt_c, "0.20", max(horizons_c))
    law_c1_full = exact_stopping_law(sprt_c, "0.40", max(horizons_c))
    _, wald_asn_c0 = wald_oc_asn(sprt_c, "0.20")
    _, wald_asn_c1 = wald_oc_asn(sprt_c, "0.40")

    def truncated_asn_from_law(law: StoppingTimeLaw, n_cut: int) -> float:
        # Exact E[min(tau, n_cut)] = sum_{t=1}^{n_cut} t P(tau=t) + n_cut * P(tau > n_cut)
        pmf = law.pmf
        stop_prob = sum(pmf[:n_cut], Fraction(0))
        val = sum((t * pmf[t - 1] for t in range(1, n_cut + 1)), Fraction(0)) + n_cut * (
            1 - stop_prob
        )
        return float(val)

    asn_c0 = [truncated_asn_from_law(law_c0_full, h) for h in horizons_c]
    asn_c1 = [truncated_asn_from_law(law_c1_full, h) for h in horizons_c]

    ax_c.plot(
        horizons_c,
        asn_c1,
        "-o",
        color=c_blue,
        lw=1.9,
        ms=4.8,
        mec="white",
        mew=0.5,
        label=f"Exact $E_{{H_1}}[\\min(\\tau, N)]$ (at $N=200$: {asn_c1[-1]:.2f})",
        zorder=4,
    )
    ax_c.axhline(
        wald_asn_c1,
        color=c_blue,
        lw=1.3,
        ls="--",
        alpha=0.85,
        label=f"Wald $H_1$ ASN = {wald_asn_c1:.2f} (gap +{asn_c1[-1] - wald_asn_c1:.2f})",
        zorder=2,
    )
    ax_c.plot(
        horizons_c,
        asn_c0,
        "-s",
        color=c_purple,
        lw=1.9,
        ms=4.8,
        mec="white",
        mew=0.5,
        label=f"Exact $E_{{H_0}}[\\min(\\tau, N)]$ (at $N=200$: {asn_c0[-1]:.2f})",
        zorder=4,
    )
    ax_c.axhline(
        wald_asn_c0,
        color=c_purple,
        lw=1.3,
        ls="--",
        alpha=0.85,
        label=f"Wald $H_0$ ASN = {wald_asn_c0:.2f} (gap +{asn_c0[-1] - wald_asn_c0:.2f})",
        zorder=2,
    )
    ax_c.fill_between(
        [120, 200],
        wald_asn_c1,
        asn_c1[-1],
        color=c_blue,
        alpha=0.10,
        zorder=1,
    )
    ax_c.annotate(
        "Overshoot penalty\n(exact > Wald)",
        xy=(160, (wald_asn_c1 + asn_c1[-1]) / 2),
        xytext=(124, 24.4),
        fontsize=7.9,
        color=c_blue,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": c_blue, "lw": 0.9},
    )
    ax_c.set_xlim(5, 208)
    ax_c.set_ylim(6.0, 27.5)
    ax_c.set_xlabel(
        "Horizon $N$ ($p_0 = 0.20, p_1 = 0.40, \\alpha = 0.05, \\beta = 0.20$)",
        fontsize=8.8,
        color=c_ink,
    )
    ax_c.set_ylabel("Expected sample size $E[\\min(\\tau, N)]$", fontsize=8.8, color=c_ink)
    ax_c.set_title(
        "C. Truncation vs. Overshoot in Expected Sample Size (ASN)",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
        loc="left",
        pad=8,
    )
    ax_c.grid(axis="y", color=c_grid, lw=0.6, zorder=0)
    style_ax(ax_c)
    ax_c.legend(
        loc="lower right",
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        framealpha=0.95,
    )

    # --- Panel D: Macroscopic Naive float64 Accumulation Drift ---
    drift_specs: list[tuple[str, BernoulliSPRT, int, str]] = [
        (
            "p0=1/3, p1=2/3\nα=0.05, β=0.20 (log)",
            BernoulliSPRT.from_error_rates(Fraction(1, 3), Fraction(2, 3), "0.05", "0.20"),
            60,
            "log",
        ),
        (
            "p0=0.2, p1=0.8\nα=0.05, β=0.20 (log)",
            BernoulliSPRT.from_error_rates("0.2", "0.8", "0.05", "0.20"),
            40,
            "log",
        ),
        (
            "p0=0.2, p1=0.6\nα=0.10, β=0.10 (log/mult)",
            BernoulliSPRT.from_error_rates("0.2", "0.6", "0.10", "0.10"),
            40,
            "log",
        ),
        (
            "p0=0.3, p1=0.7\nA=(7/3)³, B=(3/7)³ (mult)",
            BernoulliSPRT(
                Fraction(3, 10), Fraction(7, 10), Fraction(7, 3) ** 3, Fraction(3, 7) ** 3
            ),
            50,
            "mult",
        ),
        (
            "p0=0.4, p1=0.6\nA=(3/2)⁷, B=(2/3)⁷ (log)",
            BernoulliSPRT(Fraction(2, 5), Fraction(3, 5), Fraction(3, 2) ** 7, Fraction(2, 3) ** 7),
            80,
            "log",
        ),
    ]

    labels_d: list[str] = []
    rel_t1_err: list[float] = []
    rel_asn_err: list[float] = []
    flips_d: list[int] = []
    for lbl, sp, h_n, mode in drift_specs:
        d0 = compare_float64_drift(sp, sp.p0, h_n, mode=mode)
        d1 = compare_float64_drift(sp, sp.p1, h_n, mode=mode)
        labels_d.append(lbl)
        rel_t1_err.append(
            100.0 * abs(float(d0.delta_prob_reject)) / float(d0.exact_law.prob_reject)
        )
        rel_asn_err.append(100.0 * abs(float(d1.delta_asn)) / float(d1.exact_law.asn))
        flips_d.append(d0.n_flipped_states)

    ys_d = np.arange(len(labels_d))[::-1].astype(float)
    bh = 0.34
    ax_d.barh(
        ys_d + bh / 2,
        rel_t1_err,
        height=bh * 0.92,
        color=c_verm,
        label="|Relative error| in Type I error (%)",
        zorder=3,
    )
    ax_d.barh(
        ys_d - bh / 2,
        rel_asn_err,
        height=bh * 0.92,
        color=c_orange,
        label="|Relative error| in $H_1$ ASN (%)",
        zorder=3,
    )
    for y, e1, e2, nfl in zip(ys_d, rel_t1_err, rel_asn_err, flips_d, strict=True):
        ax_d.text(
            e1 + 0.6,
            y + bh / 2,
            f"{e1:.1f}% ({nfl} flip{'s' if nfl != 1 else ''})",
            va="center",
            ha="left",
            fontsize=7.6,
            fontweight="bold",
            color="#9a3412",
        )
        ax_d.text(
            e2 + 0.6,
            y - bh / 2,
            f"{e2:.1f}%",
            va="center",
            ha="left",
            fontsize=7.6,
            color="#92400e",
        )

    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels(labels_d, fontsize=7.9, color=c_ink)
    ax_d.set_xlim(0, 50.0)
    ax_d.set_ylim(-0.6, len(labels_d) - 0.4)
    ax_d.set_xlabel(
        "Exact Relative Distortion from 1-ULP Boundary Flips (%)", fontsize=8.8, color=c_ink
    )
    ax_d.set_title(
        "D. Naive float64 Rounding Drift vs. Exact Rational Lattice",
        fontsize=10.2,
        fontweight="bold",
        color="#0f172a",
        loc="left",
        pad=8,
    )
    ax_d.grid(axis="x", color=c_grid, lw=0.6, zorder=0)
    style_ax(ax_d)
    ax_d.legend(
        loc="upper right",
        fontsize=7.5,
        frameon=True,
        facecolor="white",
        edgecolor="#e2e8f0",
        framealpha=0.95,
    )

    fig.suptitle(
        "Exact Rational Stopping-Time Laws for Discrete Sequential Tests "
        "(vs. Wald & float64 Approximations)",
        fontsize=12.4,
        fontweight="bold",
        color="#0f172a",
        y=0.978,
    )
    fig.text(
        0.5,
        0.010,
        "All exact curves computed in exact rational arithmetic (fractions.Fraction) "
        "via integer-path lattice DP; zero Monte Carlo error.\n"
        "Panel D evaluates the exact probability law induced by naive IEEE-754 float64 "
        "stopping boundaries (1-ULP ties flip reachable states and shift Type I error up to 34%).",
        ha="center",
        va="bottom",
        fontsize=7.7,
        color=c_muted,
    )
    fig.subplots_adjust(left=0.08, right=0.96, top=0.905, bottom=0.115, wspace=0.34, hspace=0.38)
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


__all__ = [
    "BernoulliSPRT",
    "BetaMixtureEProcess",
    "DiscreteMixtureEProcess",
    "FloatDriftComparison",
    "LatticeTest",
    "OvershootStats",
    "PredictablePluginEProcess",
    "RationalLike",
    "StoppingTimeLaw",
    "WaldComparison",
    "brute_force_stopping_law",
    "certified_decimal_bounds",
    "certified_float_bounds",
    "compare_float64_drift",
    "compare_wald",
    "exact_overshoot",
    "exact_stopping_law",
    "format_certified",
    "kl_bernoulli",
    "make_exact_comparison_figure",
    "to_fraction",
    "wald_oc_asn",
]
