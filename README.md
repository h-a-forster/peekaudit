# peekaudit

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**In plain English:** In an online A/B test, checking a standard statistical test every day and stopping as soon as it looks significant is a classic trap called "peeking"—it can turn a promised 5% false-positive rate into 20%–40%. Modern experimentation platforms offer "sequential tests" designed to let teams check results continuously while keeping false positives under control. But those guarantees are usually derived under tidy assumptions, whereas real product metrics have skewed revenue, rare 1% conversions, unequal traffic splits, and small early sample sizes.

`peekaudit` stress-tests real open-source A/B testing engines (`gbstats` 0.8.0 and `spotify-confidence` 4.1.0) alongside exact mathematical reference methods across 2,224 test scenarios (20,000 A/A and 10,000 A/B runs per unit):
- **Real false-positive spikes under realistic data:** `gbstats` sequential relative tests violate the 5% false-positive cap in **14 of 96** primary cells (up to **16.7%**; **22 of 96** and up to **37.2%** when tuned to `N_max`), while `spotify-confidence` group sequential tests violate in **21 of 60** claimed cells (up to **20.5%**).
- **Scale choice matters:** Switching `gbstats` sequential testing from relative to absolute scale drops primary violations to **0 of 96**, pinpointing the delta-method relative variance as the main driver on rare conversions.
- **Power vs. peeking trade-off:** Group sequential tests keep ~75–88% power and stop at 64–78% of planned traffic, whereas anytime-valid confidence sequences trade substantial power (~40–64% on well-behaved metrics, 12–28% on heavy-tailed revenue) for unlimited peeking.

<details>
<summary>Key terms (plain English)</summary>

- **Peeking (optional stopping):** Repeatedly checking an A/B test as data arrives and stopping early when a result looks significant, which inflates false positives under standard fixed-horizon tests.
- **A/A test & False-Positive Rate (FPR):** Running an experiment where both groups are identical (no true effect) to measure how often a method falsely declares a winner (ideally at most 5%).
- **Group sequential test (GST):** A sequential method that spends its 5% false-positive budget across a planned maximum sample size `N_max`, allowing early stopping without exceeding the cap if you stop by `N_max`.
- **Anytime-valid confidence sequence:** A statistical boundary designed to remain valid at *any* stopping time, even if you monitor continuously or run past the originally planned sample size.
- **Statistical power:** The probability that a test detects a real improvement when one genuinely exists.
- **Heavy-tailed / skewed metric:** A metric like user revenue where most users spend zero and a tiny fraction spend huge amounts, causing normal-distribution approximations to break down at small sample sizes.

</details>

---

## Technical Overview

**Do open-source A/B testing engines keep their sequential-testing guarantees?**

Experimentation platforms promise that sequential tests let you peek at results as often as you like without inflating false positives. **peekaudit** puts that claim to the test against shipped open-source engine code under realistic conditions that vendor benchmarks often omit: skewed and heavy-tailed revenue, rare conversions, ratio metrics, unequal traffic splits, small sample sizes, dense look schedules, and runs past the planned sample size.

For every method, metric, and look schedule, peekaudit reports:
- **Realised false-positive rate (FPR)** under A/A (nominal 5%),
- **Coverage at the stopping time** under A/B (nominal 95%),
- **Power, Type S error, and expected stopping sample size**,

with exact Clopper-Pearson intervals, Holm family-wise error control (FWER 0.05), and zero-mismatch engine verification. It also ships a reusable conformance battery (`peekaudit conform`) that any sequential A/B method can run in CI.

---

## Headline Results (Full Study)

**Study scale:** 52 scenario units × 11 methods × 4 look schedules (**2,224 cells**), **20,000 A/A** and **10,000 A/B** replicates per unit, **0 failed units**, **40/40 sanity gates passing**, and **1,126,400 in-loop engine checks with 0 mismatches**. At this sample size, the Holm-adjusted one-sided binomial test flags primary-cell excesses of **≥ 5.50–5.52% FPR** (detection limit). Full narrative: [REPORT.md](REPORT.md); every cell: [docs/results/full/REPORT.md](docs/results/full/REPORT.md) and [summary.json](docs/results/full/summary.json).

![peekaudit full study headline false-positive rate audit](docs/results/full/headline_audit.png)

### Claimed Sequential Methods at a Glance

| Method | Claimed regime | Primary FPR violations (all looks) | Arms ≥ 150 users | Product rule\* | Stress (`pareto_a15`) | A/B coverage violations | Worst primary FPR [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| `gbstats.seq.rel` (N\* = 5,000) | Anytime | **14 / 96** | 10 / 96 | 5 / 96 | 6 / 16 | 0 / 96 | 16.7% [16.2, 17.2] (`lognorm`, N=1k, 20% B, `stream140`) |
| `gbstats.seq.rel.tuned` (N\* = N_max) | Anytime | **22 / 96** | 9 / 96 | 9 / 96 | 8 / 16 | 1 / 96 | 37.2% [36.6, 37.9] (`lognorm`, N=1k, 20% B, `stream140`) |
| `gbstats.seq.abs` (N\* = 5,000) | Anytime | **0 / 96** | 0 / 96 | 0 / 96 | 1 / 16 | 0 / 96 | 5.3% [4.9, 5.6] (`bern_p01`, N=20k, 20% B, `stream140`, consistent) |
| `spotify.gst` (power ρ = 2) | Planned (≤ N_max) | **21 / 60** | 14 / 60 | — | 6 / 12 | 8 / 60 | 20.5% [19.9, 21.1] (`bern_p01`, N=1k, 20% B, `daily14`) |
| `ref.acs` (N\* = N_max) | Anytime | **3 / 96** | 1 / 96 | — | 0 / 16 | 0 / 96 | 8.9% [8.6, 9.3] (`bern_p01`, N=1k, 20% B, `overrun21`) |
| `ref.msprt` | Anytime | **11 / 96** | 4 / 96 | — | 1 / 16 | 0 / 96 | 13.5% [13.0, 14.0] (`bern_p10`, N=1k, 20% B, `stream140`) |
| `ref.gst_obf` (LD OBF) | Planned (≤ N_max) | **17 / 72** | 17 / 72 | — | 6 / 12 | 5 / 72 | 19.7% [19.1, 20.2] (`bern_p01`, N=1k, 20% B, `daily14`) |

*\*GrowthBook's default product rule (`hasEnoughData`) shows a result only once both arms' metric totals are non-zero and the larger arm's total (conversions or summed revenue) reaches 150. It is applied analytically to the gbstats cells on the same simulated data ([product_rule.md](docs/results/full/product_rule.md)).*

### Key Findings

- **Where the excesses come from:** Many of the largest false-positive spikes occur at the earliest looks of small, imbalanced experiments (at N_max = 1,000 with 20% to B, the first of 140 looks has 6 users in A and 1 in B). The shipped engine libraries apply no minimum sample size. Applying a per-arm guard of ≥ 150 users removes most tiny-arm spikes, but does **not** eliminate skew-driven or rare-event excesses. GrowthBook's product rule removes rare-conversion excesses mostly by showing no result at all, while leaving skewed revenue excesses in place (summed revenue passes 150 within a few users).
- **gbstats 0.8.0 sequential (relative, default N\* = 5,000):** Holds 5% on normal data, 10% conversions, and the ratio metric, and has 0/96 A/B coverage violations. Violates in **14 of 96** primary cells: lognormal revenue with 20% to B (16.7% [16.2, 17.2] at N = 1,000, `stream140`, 93% from arms < 150, guarded 3.7% [3.5, 4.0], product rule **12.6% [12.1, 13.1]**; at N = 20,000: 11.9% [11.5, 12.4], guarded 9.0% [8.6, 9.4], product rule 11.9%), 1% conversions (6.3% to 14.1%, unchanged by the users guard; 0.0% to 1.4% under the product rule because 50/50 at N = 20,000 never reaches 150 conversions in either arm), and one Pareto α = 2.5 cell (5.6% [5.3, 5.9]). Stress (`pareto_a15`): 6/16, up to 14.3% [13.8, 14.8].
- **gbstats 0.8.0 sequential (absolute, N\* = 5,000):** **0 of 96** primary violations (and 0/96 under the product rule), and only 1 of 16 stress cells (5.7% [5.3, 6.0]). The relative-scale rare-conversion inflation comes from the delta-method relative variance, not the confidence-sequence boundary itself.
- **gbstats 0.8.0 sequential (relative, N\* = N_max):** Worse on small experiments — **22 of 96** primary cells, reaching **37.2% [36.6, 37.9]** on lognormal at N = 1,000, 20% to B, `stream140` (guarded 5.7% [5.3, 6.0]; product rule 27.3% [26.7, 27.9]), plus 1 coverage violation (94.0% [93.5, 94.5]). Guarded: 9/96 (7 with 1% conversions); product rule: 9/96 (all lognormal or Pareto revenue).
- **spotify-confidence 4.1.0 group sequential test (power family, ρ = 2):** Violates in **21 of 60** claimed primary cells (all but one with 20% to B; guarded: 14/60) and 8/60 coverage cells (worst 81.7% [80.9, 82.4]). Three primary violations are single-look z-test failures at N = 1,000 with 200 users in B (1% conversions 13.3% [12.9, 13.8], lognormal 7.1%, Pareto α = 2.5 6.1%). Largest sequential excesses: **20.5% [19.9, 21.1]** (1% conversions, `daily14`; guarded 16.8%) and **20.4% [19.8, 20.9]** (10% conversions, `stream140`; 44% at look 1, guarded 5.1% [4.8, 5.4]). A like-for-like reference GST with spotify's own ρ = 2 spending and `n - 1` variances (`ref.gst_pow2`) violates in the exact same 21 cells, except on one-unit binary arms where spotify's `p(1 - p)` variance is 0 and reports significance (SE = 0, p = 0), accounting for about half of the 20.4% cell (reference: **11.5% [11.0, 11.9]**; [gst_reference.md](docs/results/full/gst_reference.md)). Past N_max (`overrun21`, outside claim): up to **8.2% [7.8, 8.5]** on normal data.
- **Fixed-horizon peeking & Bayesian controls (informational):** Peeking at fixed-horizon z/t-tests inflates FPR to 21–22% (`daily14`) and ~40% (`stream140`) at N = 20,000 — matching exact crossing probabilities (22.0% and 39.9%) — and 23–24% / 46% at N = 1,000. GrowthBook's Bayesian "chance to win ≥ 95%" with the default improper prior is algebraically a two-sided 10% relative z-test (single-look FPR 9.8% on normal data) and reaches 37–39% when peeked daily.
- **Cross-check with the quick study:** Comparing the nested 4,000-replicate quick study ([docs/results/quick/REPORT.md](docs/results/quick/REPORT.md)) against the full study's remaining 16,000 independent replicates via `peekaudit compare` finds **0 of 2,224** cells differing after Holm for either FPR/power or coverage. All 132 quick violations are confirmed; 43 borderline cells (all ≤ 6.7% FPR, inside the quick 95% CI) become detectable at the full study's tighter limit ([quick_vs_full.md](docs/results/full/quick_vs_full.md)).

### Power vs. Expected Stopping Sample Size

Under A/B effects calibrated so a fixed-horizon two-sided z-test achieves 80% power at N_max, group sequential tests retain ~75–88% power while stopping at 64–78% of N_max, whereas anytime-valid confidence sequences pay a substantial power penalty (~40–64% on well-behaved metrics, dropping to 12–28% on heavy-tailed revenue):

![Power vs mean stopping sample size for claimed sequential methods](docs/results/full/power_vs_stopping_n.png)

**Full faceted A/A FPR figures (all 11 methods × 7 metrics × 4 schedules):**
[N_max = 1,000, 50/50](docs/results/full/fpr_n1000_b50.png) ·
[N_max = 1,000, 20% B](docs/results/full/fpr_n1000_b20.png) ·
[N_max = 20,000, 50/50](docs/results/full/fpr_n20000_b50.png) ·
[N_max = 20,000, 20% B](docs/results/full/fpr_n20000_b20.png)

---

## Experimental Setup

| Dimension | Specification |
|---|---|
| **Audited engines** *(imported from PyPI, never vendored)* | [`gbstats` 0.8.0](https://pypi.org/project/gbstats/) (MIT): sequential ACS (`rel`, `rel.tuned`, `abs`), Welch t-test, Bayesian chance-to-win.<br>[`spotify-confidence` 4.1.0](https://pypi.org/project/spotify-confidence/) (Apache-2.0): group sequential z-test (power ρ = 2), fixed-horizon z-test. |
| **Reference methods** | Naive peeked z-test, normal-mixture mSPRT (Johari et al.), asymptotic CS (Waudby-Smith et al.), Lan-DeMets O'Brien-Fleming GST (plus ρ = 2 control `ref.gst_pow2`). The GST solver reproduces Armitage et al. (1969) and Jennison & Turnbull (2000). |
| **Metrics (7)** | `normal` N(1, 1), `bern_p10` (10%), `bern_p01` (1%), `lognorm` (σ = 1.5, skew 33.5), `pareto_a25` (α = 2.5, finite variance), `pareto_a15` (α = 1.5, infinite-variance stress family, A/A only), `ratio` (clicks / sessions). |
| **Sample sizes & splits** | Planned N_max ∈ {1,000, 20,000}; treatment share π ∈ {50%, 20%}; deterministic round-half-up arm counts. |
| **Look schedules (4)** | `fixed1` (1 look at N_max), `daily14` (14 equal looks to N_max), `stream140` (140 looks to N_max), `overrun21` (21 looks to 1.5 × N_max). |
| **Engine mirror verification** | Vectorised mirrors match real engine calls with **0 mismatches** on 1,126,400 in-loop replicate-looks and on randomised grids with degenerate inputs ([verify.json](docs/results/verify.json)). |

Full mathematical specifications, validation gates, and recorded design deviations: [docs/DESIGN.md](docs/DESIGN.md).

---

## Install

Requires [uv](https://docs.astral.sh/uv/). peekaudit is distributed from git:

```sh
# Install as a CLI tool from git main (--python 3.11 satisfies gbstats 0.8.0's numpy/pandas pins)
uv tool install --python 3.11 "peekaudit[engines] @ git+https://github.com/h-a-forster/peekaudit"

# Or clone for development (canonical study environment: Python 3.11)
git clone https://github.com/h-a-forster/peekaudit
cd peekaudit
uv sync --locked
uv run peekaudit versions
```

Python 3.11 satisfies `gbstats` 0.8.0's declared pins (`numpy<2`, `pandas<2`). Inside a checkout on Python 3.12+, `[tool.uv] override-dependencies` in [pyproject.toml](pyproject.toml) lifts those caps cleanly (`gbstats`' own test suite passes on NumPy 2 / pandas 2). Because `uv tool install` and `pip install` ignore project-level overrides, pass `--python 3.11` as shown above (or supply `--overrides` with the four override lines from `pyproject.toml`).

---

## Quick Start

### Run the Conformance Check (CLI or Python)

Check any registered or custom method against the built-in batteries (`smoke`, `quick`, `standard`; exit code `0` = pass, `1` = violation, `2` = error):

```console
$ uv run peekaudit conform --method ref.gst_obf --battery smoke
ref.gst_obf on battery 'smoke': PASS (0 of 2 cells violate FPR <= 0.05; cells can flag FPR >= 6.50%)
  normal-n2000-b50-aa      daily14    FPR  4.70% [3.47, 6.20]  Holm p 1
  bern_p10-n2000-b50-aa    daily14    FPR  4.50% [3.30, 5.98]  Holm p 1
```

Audit your own sequential method directly from pytest:

```python
from peekaudit.conformance import BATTERIES, assert_conforms
from peekaudit.methods import ScalarMethod


def decide(n_a, sum_a, sumsq_a, n_b, sum_b, sumsq_b):
    """Called at every look; return (-1 | 0 | +1, ci_lower, ci_upper), or None for no result."""
    ...


assert_conforms(ScalarMethod("my.method", decide), BATTERIES["smoke"])
```

### Exact Rational Stopping-Time Laws (Discrete Sequential Tests)

Beyond Monte Carlo simulation, `peekaudit.exact` (`peekaudit exact`) provides an exact rational (`fractions.Fraction`) dynamic-programming lattice for bounded-horizon discrete Bernoulli/binomial sequential tests — Wald SPRTs, conjugate `Beta(a, b)` mixture e-processes, finite rational mixtures, and predictable-plugin betting martingales — returning exact stopping-time PMF/CDF, Type I error, power, ASN, quantiles, certified float64/decimal enclosures, Wald overshoot comparisons, and naive `float64` boundary-drift diagnostics (verified against brute-force $2^N$ path enumeration up to $N = 16$ with zero discrepancy). Full documentation and tables: [docs/EXACT_LAWS.md](docs/EXACT_LAWS.md).

```console
$ uv run peekaudit exact --p0 1/3 --p1 2/3 --alpha 0.05 --beta 0.20 -N 60
Exact rational stopping-time law (sprt, N=60, p0=1/3)
  H0 (p=1/3): Type I = [0.05511324, 0.05511325]  accept = [0.94481709, 0.94481710]  never = [0.00006965, 0.00006966]  ASN = [7.84208416, 7.84208417]  Q50/Q90 = 5/15
  H1 (p=2/3): Power  = [0.88181193, 0.88181194]  accept = [0.11810213, 0.11810214]  never = [0.00008593, 0.00008594]  ASN = [9.51907592, 9.51907593]  Q50/Q90 = 8/18
  Wald approx: alpha=0.050000 (exact-Wald=+0.005113), power=0.800000 (exact-Wald=+0.081812), ASN_H0=5.807 (err=+2.035), ASN_H1=8.251 (err=+1.268)
  float64 (log) H0: flips=7, dTypeI=-0.004372, dASN=+0.0786, TV=0.011931
  float64 (log) H1: flips=7, dPower=-0.000570, dASN=+0.4046, TV=0.190897
```

![Exact rational stopping-time laws vs. Wald and float64 approximations](docs/results/exact/exact_stopping_laws.png)

### Reproduce and Report a Study

```sh
uv run python scripts/run_study.py --config quick --out runs/quick --workers 3   # ~50 min
uv run peekaudit status runs/quick
uv run peekaudit sensitivity runs/quick --workers 3   # arms >= 150 & GrowthBook product rule, ~2 min
uv run peekaudit report runs/quick --publish docs/results/quick
```

Runs checkpoint one JSON file per unit, log progress to `runs/<study>/progress.log`, and resume cleanly where they stopped. Use `--units 'normal-*'` to split `--config full` (~53 min wall on 4 workers) across shorter sessions into the same directory, or `--force` to recompute after code changes. Additional tools:
- `peekaudit compare SMALL LARGE --out STEM` — nesting-aware Fisher exact cross-check between two studies.
- `uv run python scripts/product_rule_sensitivity.py --study full` — recomputes GrowthBook's product-rule rates directly against a published `summary.json`.
- `uv run python scripts/gst_reference_comparison.py --run runs/full --out docs/results/full` — paired McNemar comparison of `spotify.gst` vs. `ref.gst_pow2` and `ref.gst_obf`.

---

## Validation & Standalone Reproductions

```sh
uv run pytest                 # fast suite: closed forms, published constants, engine agreement
uv run pytest --runslow       # adds slow Monte Carlo size checks
uv run peekaudit verify --n 2000 --n-gst 200 --json verify.json   # mirrors & identities vs real engines
uv run ruff check . && uv run ruff format --check .
```

Minimal standalone scripts call the engines directly without any peekaudit adapter code:
- [scripts/zero_count_example.py](scripts/zero_count_example.py) — why z-tests over-reject with rare conversions and a small arm.
- [scripts/gbstats_rare_conversion_repro.py](scripts/gbstats_rare_conversion_repro.py) — `gbstats` sequential test on 1% conversions (relative vs. absolute scale).
- [scripts/spotify_indexerror_repro.py](scripts/spotify_indexerror_repro.py) — `spotify-confidence` `IndexError` on a single-unit control arm (outside the study grid).
- [scripts/spotify_overrun_repro.py](scripts/spotify_overrun_repro.py) — `spotify-confidence` recomputing earlier sequential bounds once a later look exceeds the planned sample size.
- [scripts/spotify_single_unit_repro.py](scripts/spotify_single_unit_repro.py) — `spotify-confidence` reporting significance from a one-unit binary group (`SE = 0`).

Upstream issues filed from these findings and their status are tracked in [docs/upstream.md](docs/upstream.md) (issue texts in [docs/upstream/](docs/upstream/README.md)). A separate 2026-11-09 audit of three additional libraries (`tea-tasting` 2.0.0, `expectation` 0.6.1, `gsdesign` 0.1.5) is in [docs/results/newlib-2026-11-09/](docs/results/newlib-2026-11-09/README.md), and a weekly living audit (`scripts/living.py`) monitors newer releases against [docs/results/living/baseline.json](docs/results/living/baseline.json).

---

## Scope & Limitations

- **Pinned PyPI versions only:** Results apply to `gbstats` 0.8.0 (PyPI, 2024-06-20) and `spotify-confidence` 4.1.0 as shipped. GrowthBook's hosted `main` branch has diverged from the PyPI release while retaining the same version string.
- **Library layer, not product layer:** Product-layer code is not executed or audited. GrowthBook's default minimum metric total (`hasEnoughData`) is applied analytically as a sensitivity rule read from its source; other display rules (`minPercentChange`), p-value adjustments, CUPED, and data-quality checks are not modelled.
- **Statistical behaviour, not bug claims:** Calibration findings describe statistical properties under stated data-generating conditions. Look-frequency results at `stream140` lower-bound truly continuous monitoring, and excesses below the ~5.5% detection limit can go undetected.

---

## Citation

If you use peekaudit, please cite [CITATION.cff](CITATION.cff):

```bibtex
@software{peekaudit,
  author  = {{peekaudit contributors}},
  title   = {peekaudit: auditing sequential-testing guarantees of open-source A/B engines},
  version = {0.1.1},
  year    = {2026},
  url     = {https://github.com/h-a-forster/peekaudit}
}
```

## Licence

MIT. See [LICENSE](LICENSE). The audited engines keep their own licences.
