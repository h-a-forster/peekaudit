# Exact Rational Stopping-Time Laws for Discrete Sequential Tests

`peekaudit.exact` computes exact rational (`fractions.Fraction`) stopping-time distributions for discrete Bernoulli/binomial sequential tests on bounded horizons $N$, without Monte Carlo noise or IEEE-754 floating-point boundary drift.

![Exact rational stopping-time laws vs. Wald and float64 approximations](results/exact/exact_stopping_laws.png)

## Supported Sequential Test Families

| Class | Stopping statistic | Lattice complexity |
|---|---|---|
| `BernoulliSPRT` | Likelihood ratio $\Lambda(t, s) = (p_1/p_0)^s ((1-p_1)/(1-p_0))^{t-s}$ with upper boundary $A > 1$ and optional lower boundary $B \in (0, 1)$ | $O(N^2)$ exact integer-path DP with $O(N \log N)$ integer binary-search cutoffs |
| `BetaMixtureEProcess` | Conjugate $\mathrm{Beta}(a, b)$ mixture martingale $E(t, s) = \frac{\prod_{i=0}^{s-1}(a+i)\prod_{j=0}^{t-s-1}(b+j)}{p_0^s(1-p_0)^{t-s}\prod_{k=0}^{t-1}(a+b+k)}$ for any rational $a, b > 0$ (identically the Laplace/Beta predictable plug-in ratio) | $O(N^2)$ exact integer-path DP with precomputed integer Pochhammer tables |
| `DiscreteMixtureEProcess` | Finite rational mixture $E(t, s) = \sum_{j=1}^K w_j (p_j/p_0)^s ((1-p_j)/(1-p_0))^{t-s}$ | $O(K N^2)$ exact integer-path DP |
| `PredictablePluginEProcess` | General predictable-plugin betting martingale $E_t = \prod_{m=1}^t (1 + \lambda_m (X_m - p_0))$ with rational $\lambda_m = \lambda(m-1, S_{m-1}) \in [-1/(1-p_0), 1/p_0]$ (including clamped Waudby-Smith & Ramdas style bets) | Exact state-coalescing DP over `(s, wealth)` |
| Any `LatticeTest` / callable `(t, s) -> {-1, 0, +1}` | Arbitrary path-independent stopping rule on `(t, s)` | $O(N^2)$ exact integer-path DP |

Every solver accepts an optional `look_times` schedule (default `1..N` continuous monitoring; pass `[N]` for exact fixed-horizon binomial tails or a subset for discrete group-sequential looks).

## Exact Outputs and Certified Bounds

For a rational Bernoulli parameter $p = r / d \in [0, 1]$, every lattice path from $(0, 0)$ to $(t, s)$ has exact probability $p^s (1-p)^{t-s}$, so the DP stores exact non-negative integer path counts $c(t, s)$ and performs one rational reduction per step $t$. `StoppingTimeLaw` exposes exact `Fraction` values for:

- Stopping-time PMF $P(\tau = t)$ (total, reject, accept) and CDF $P(\tau \le t)$ for $t = 1, \dots, N$,
- Non-stopping probability $P(\tau > N)$, with strict conservation $P(\text{reject}) + P(\text{accept}) + P(\tau > N) = 1$,
- Exact Type I error $P(\text{reject} \mid p_0)$ and exact power $P(\text{reject} \mid p_1)$,
- Exact truncated expected sample size $\mathrm{ASN} = \mathbb{E}[\min(\tau, N)]$, variance $\mathrm{Var}(\min(\tau, N))$, and exact quantiles $\inf\{t : P(\tau \le t) \ge q\}$.

Every `Fraction` can be converted with mathematically certified enclosures:
- `certified_float_bounds(q)` returns a 1-ULP IEEE-754 float64 bracket `(lo, hi)` guaranteed to satisfy `Fraction(lo) <= q <= Fraction(hi)`.
- `certified_decimal_bounds(q, places)` returns an exact decimal bracket `(lo, hi)` of width $\le 10^{-\text{places}}$ via exact arbitrary-precision integer floor/ceiling division.

## Quantitative Findings: Wald Overshoot and Naive `float64` Drift

| Test specification | Exact Type I (Wald) | Exact Power (Wald) | Exact $H_1$ ASN (Wald) | Naive `float64` (`log`) flips | `float64` $\Delta$Type I | `float64` $\Delta H_1$ ASN | `float64` $H_1$ TV distance |
|---|---:|---:|---:|---:|---:|---:|---:|
| SPRT $p_0=0.2, p_1=0.4$ ($\alpha=0.05, \beta=0.20, N=140$) | 3.99% (5.00%) | 82.37% (80.00%) | 21.12 (18.22) | 0 | 0.00 pp | 0.000 | 0.0000 |
| SPRT $p_0=\tfrac{1}{3}, p_1=\tfrac{2}{3}$ ($\alpha=0.05, \beta=0.20, N=60$) | **5.51%** (5.00%) | 88.18% (80.00%) | 9.52 (8.25) | 7 | -0.44 pp | +0.405 | 0.1909 |
| SPRT $p_0=0.2, p_1=0.8$ ($\alpha=0.05, \beta=0.20, N=40$) | **5.88%** (5.00%) | 94.12% (80.00%) | 2.94 (2.29) | 5 | -0.82 pp | +0.286 | 0.2135 |
| SPRT $p_0=0.2, p_1=0.6$ ($\alpha=0.10, \beta=0.10, N=40$) | 8.10% (10.00%) | 92.95% (90.00%) | 5.58 (4.60) | 1 | **-2.17 pp** | +0.767 | 0.3600 |
| SPRT $p_0=0.4, p_1=0.6$ ($A=(\tfrac{3}{2})^7, B=(\tfrac{2}{3})^7, N=80$) | 5.31% (5.53%) | 90.70% (94.47%) | 30.26 (31.13) | 55 | **-1.80 pp** | **+4.819** | **0.9428** |

Two mechanisms stand out:
1. **Discrete overshoot & truncation:** Two-sided Wald boundaries $A = (1-\beta)/\alpha, B = \beta/(1-\alpha)$ oscillate around nominal $\alpha$ as $p_1$ varies and can exceed nominal $\alpha$ (up to $1/A = 6.25\%$, e.g. $5.88\%$ at $p_1 = 0.80$), whereas open-ended SPRTs ($A = 1/\alpha$) and mixture e-processes strictly obey Ville's inequality ($\le 5\%$). On ASN, small horizons truncate the right tail below Wald's approximation, while large horizons converge strictly *above* Wald's approximation by the discrete overshoot penalty.
2. **Macroscopic `float64` rounding drift:** When exact likelihood ratios land on a stopping boundary (e.g. $(0.6/0.2)^2 = 9$ where IEEE-754 gives `0.6 / 0.2 = 2.9999999999999996`, or $2^4 = 16$ in log-space), a single 1-ULP rounding error flips a reachable boundary state from stop to continue. Rather than producing $10^{-16}$ noise, that flip shifts Type I error by up to **2.17 percentage points (34% relative error)** and distorts the stopping-time distribution by **0.19–0.94 in total variation distance**.

## Verification

`tests/test_exact.py` verifies `peekaudit.exact` with zero discrepancy (`Fraction == Fraction`):
- Independent brute-force $2^N$ trajectory enumeration (`brute_force_stopping_law`) up to $N = 16$ (65,536 trajectories) across two-sided ($p_1 > p_0$ and $p_1 < p_0$), open-ended, Beta-mixture (integer and half-integer Jeffreys), discrete-mixture, path-dependent clamped-plugin, and custom `look_times` schedules.
- Exact fixed-horizon binomial tails (`look_times=[N]`) and exact zero-overshoot gambler's ruin closed forms (`p0=1/3, p1=2/3, A=4, B=1/4`).
- Algebraic identity between `BetaMixtureEProcess(p0, a, b)` and `PredictablePluginEProcess.beta_plugin(p0, a, b)`.
- Martingale identity $\mathbb{E}_{p_0}[E_t] = 1$, Ville's inequality, exact ASN tail-sum identity, certified 1-ULP float64 and decimal enclosures, and exhaustive agreement between fast integer deciders and naive `Fraction` evaluation.

## Usage

### CLI

```sh
# Exact SPRT stopping-time law, Wald comparison, and float64 drift check
uv run peekaudit exact --p0 1/3 --p1 2/3 --alpha 0.05 --beta 0.20 -N 60

# Beta(1, 1) mixture e-process with JSON output including full exact PMF/CDF
uv run peekaudit exact --test beta-mixture --p0 0.2 --p1 0.4 -N 80 --include-pmf --json out.json

# Reproduce the 300 DPI Okabe-Ito comparison figure
uv run peekaudit exact --figure docs/results/exact/exact_stopping_laws.png --figure-only
```

### Python API

```python
from fractions import Fraction
from peekaudit import (
    BernoulliSPRT,
    BetaMixtureEProcess,
    compare_float64_drift,
    compare_wald,
    exact_stopping_law,
    format_certified,
)

sprt = BernoulliSPRT.from_error_rates(Fraction(1, 3), Fraction(2, 3), alpha="0.05", beta="0.20")
law = exact_stopping_law(sprt, p=Fraction(1, 3), horizon=60)
print("Exact Type I:", format_certified(law.prob_reject, places=8))
print("Exact ASN:", format_certified(law.asn, places=6))

wald = compare_wald(sprt, horizon=60)
drift = compare_float64_drift(sprt, p=Fraction(1, 3), horizon=60, mode="log")
print("Wald alpha bias:", float(wald.alpha_bias), "float64 flips:", drift.n_flipped_states)
```
