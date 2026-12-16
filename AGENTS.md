# AGENTS.md

Guide for agents and contributors continuing this project. The authoritative spec is
[docs/DESIGN.md](docs/DESIGN.md). Read it before changing any formula, scenario or reporting
rule. If you deviate from it, update DESIGN.md in the same change and record the deviation.

## What this is

A simulation audit of the sequential-testing guarantees of open-source A/B engines
(gbstats 0.8.0, spotify-confidence 4.1.0) against reference methods (naive z, mSPRT,
asymptotic CS, Lan-DeMets OBF GST). It reports false-positive rate, coverage at stopping,
power and expected N, with exact CP intervals and Holm control. It also ships a reusable
conformance check.

## Conventions

- uv + hatchling, `src/peekaudit`, Python 3.11+ (3.11 is the canonical study environment:
  `.python-version`). Typed code, ruff (line length 100), pytest.
- Core runtime deps: numpy, scipy only. Engines are the optional `engines` extra and are
  included in the dev group. Engines are imported, never vendored; copied test vectors carry
  an attribution comment.
- `[tool.uv] override-dependencies` lifts gbstats' numpy<2 / pandas<2 caps on Python 3.12+
  only. `bokeh<3.10` is required (chartify 5.0.1 breaks on bokeh 3.10). Do not remove either
  without re-running the engine tests on 3.11 and 3.13.
- No network or LLM/model API calls at run time. CPU only. At most 4 worker processes in code;
  use `--workers 3` on the shared development machine.
- Long computations checkpoint each finished unit to disk, skip completed units on rerun and
  log progress to `runs/<study>/progress.log` (DESIGN section 7).
- Scratch files go in `tmp/` (gitignored). Never commit `runs/`, `cache/` or `data/`; only
  small derived results under `docs/results/`.
- Statistical honesty: report what was run (R, seeds, versions, wall time); intervals, not
  just point estimates; Holm within the families of DESIGN section 6.2; state the Monte
  Carlo detection limit. A suspected engine defect needs a minimal standalone repro and an
  independent check that it is not an adapter mistake (DESIGN 5.2, item 4).
- The repository is public on GitHub; push, tag or publish only with the owner's go-ahead.

## Architecture map

| Path | Role | State |
|---|---|---|
| `src/peekaudit/stats.py` | Clopper-Pearson, exact binomial test, Holm, mean CI | done |
| `src/peekaudit/gst.py` | Lan-DeMets solver (recursive integration), spending functions | done |
| `src/peekaudit/exact.py` | Exact rational (`Fraction`) DP lattice for discrete Bernoulli sequential tests, Wald/float64 comparison, figure | done |
| `src/peekaudit/cli.py` | `run`, `status`, `sensitivity`, `report`, `compare`, `verify`, `conform`, `exact`, `versions` | done |
| `src/peekaudit/scenarios.py` | metrics, true moments, effect calibration, schedules, grids | done |
| `src/peekaudit/simulate.py` | seeded, chunked generation of cumulative sufficient statistics | done |
| `src/peekaudit/methods/base.py` | `MethodOutput`, `EvalContext`, `Method`, `ScalarMethod`, stopping rule | done |
| `src/peekaudit/methods/reference.py` | naive z, mSPRT, ACS, GST-OBF; GST rho = 2 (control, not in the grid) | done |
| `src/peekaudit/methods/gbstats_adapter.py` | gbstats engine calls + vectorised mirror | done |
| `src/peekaudit/methods/spotify_adapter.py` | spotify-confidence engine calls + mirror | done |
| `src/peekaudit/methods/tea_tasting_adapter.py` | optional tea-tasting engine adapter (`Mean`, `Proportion`) | done |
| `src/peekaudit/methods/expectation_adapter.py` | optional expectation engine adapter (`KSampleSequentialTest`, one-sample stream) | done |
| `src/peekaudit/methods/registry.py` | method names -> factories (study + optional adapters) | done |
| `src/peekaudit/verify.py` | mirror-vs-engine randomised grid and in-loop agreement | done |
| `src/peekaudit/runner.py` | units, config validation, process pool, checkpoints, provenance, progress log | done |
| `src/peekaudit/sensitivity.py` | FPR counting only looks with both arms >= 150, and under GrowthBook's product rule (DESIGN 4.3; checkpointed) | done |
| `src/peekaudit/gst_reference.py` | spotify.gst vs rho = 2 and OBF reference GSTs on a run's A/A data (checkpointed) | done |
| `src/peekaudit/compare.py` | cross-study cell-by-cell check (nesting-aware Fisher + Holm) | done |
| `src/peekaudit/report.py` | tables, Holm families, gates, detection limit, findings, limitations, figures | done |
| `src/peekaudit/conformance.py` | batteries, `check_conformance`, `assert_conforms` | done |
| `src/peekaudit/living.py` | living-audit battery per engine (real engine calls), verdicts, baseline comparison | done |
| `scripts/living.py` | living audit: fresh venv per engine, newest release, compare, issue | done |
| `scripts/reference_values.py` | recomputes the pinned oracle values and MC power table | done |
| `tests/` | unit tests; `@pytest.mark.slow` Monte Carlo tests run with `--runslow` | ongoing |
| `docs/DESIGN.md` | spec: formulas, validation, study design, milestones | done |

## How to test

```sh
uv sync
uv run pytest                # fast suite (~90 s; includes real-engine agreement tests)
uv run pytest --runslow      # adds Monte Carlo checks
uv run ruff check .
uv run ruff format --check .
```

CI (`.github/workflows/ci.yml`) runs on pushes to `main`, pull requests and manual
dispatch: ubuntu py3.11, ubuntu py3.13, windows py3.13, plus a lint job.

## How to run the study

```sh
uv run peekaudit run --config quick --out runs/quick      # target < 45 min, 4 workers
uv run peekaudit status runs/quick
uv run peekaudit sensitivity runs/quick                   # ~2 min, adds the guarded FPR
uv run peekaudit report runs/quick --publish docs/results/quick
uv run python scripts/run_study.py --config full --out runs/full --workers 3   # R_AA = 20,000; 53 min on 4 workers
uv run peekaudit sensitivity runs/full --workers 3                            # ~6 min
uv run peekaudit report runs/full --publish docs/results/full
uv run peekaudit compare docs/results/quick docs/results/full --out docs/results/full/quick_vs_full
uv run python scripts/gst_reference_comparison.py --run runs/full --out docs/results/full  # ~5 min, 3 workers
uv run python scripts/product_rule_sensitivity.py --study full --workers 3  # gbstats product rule without runs/; ~40 min on a loaded machine
```

Before a new long run, time a one-unit pilot and project the total. If it would overrun the
estimate by more than 50%, stop and report. Keep sessions under ~45 min: split with
`--units GLOB` into the same output directory. New experiments go to a new `runs/<name>`
and `docs/results/<name>`; never write into `runs/full` or `docs/results/full`. Wrap long
runs with `scripts/run_study.py` (retry up to 3 times; checkpoints make reruns idempotent)
and watch `progress.log`.
Completeness is one rule everywhere (`runner.unit_complete`: same config hash). The config
hash does not cover the code: after a code change that affects results, rerun with
`--force` (or a fresh `--out`); `run`/`status` warn about units from other code and the
report lists every git SHA found.

## Living audit

```sh
uv run python scripts/living.py            # newest releases vs docs/results/living/baseline.json
```

One fresh wheels-only venv per target: gbstats (PyPI), gbstats-main (GrowthBook main at
`living.GROWTHBOOK_COMMIT`, built from source without dependencies, then its dependencies
as wheels), spotify-confidence, tea-tasting, expectation. Every verdict comes from real
engine calls: mirror-vs-engine agreement on random inputs, engine-backed FPR cells (Holm
within the method), and the 2026-11-09 checks for tea-tasting and expectation. About 45 min;
output in `tmp/living/<date>/`. Exit 0: no verdict changed; 1: one changed; 2: a target could
not be installed or run. Seeds are fixed, but numpy, scipy, pandas and the platform move
too: the summary's "Environment changes" says which, so check them before blaming the
engine. `.github/workflows/living.yml` runs it weekly and opens (or comments on) one issue on
exit 1; a manual run does so only with the `notify` input. GitHub disables the schedule after
60 days without a commit: re-enable it in the Actions tab. The scheduled run of 2026-11-16 on
Linux exited 0, so the Windows-made baseline reproduces there. Check a change against the
study, then regenerate the baseline with `--update-baseline` (`--pin NAME==VERSION` rebuilds it
for the audited versions). Bumping `GROWTHBOOK_COMMIT` or changing the battery needs a new baseline in the same commit.

## Key facts already established (with evidence)

- spotify-confidence bounds equal the independent solver for power-family rho = 2 (K = 5, 10)
  to 2e-3 (`tests/test_engines_env.py`).
- The spotify sequential call on the full path equals look-by-look calls while totals stay
  <= the planned size. Once a call contains a total above the planned size, every bound in
  that call is recomputed at fractions relative to the call's largest total (equal to the
  independent solver at k/12 in `scripts/spotify_overrun_repro.py`), so earlier looks
  change; overrun must be verified look by look.
- gbstats sequential, relative effect, 1% conversions, 20,000 users 50/50, 140 looks: FPR
  15.2% [13.0, 17.6] in a direct engine simulation (1,000 reps, seed 1), absolute 1.5%
  (`scripts/gbstats_rare_conversion_repro.py`); matches the study (14.1%, 2.1%).
- spotify `ZTest.difference` costs ~0.4 s per call at 14 looks and ~8.5 s at 140 looks.
  gbstats sequential costs ~0.18 ms per call, the t-test ~0.8 ms, Bayes ~5.7 ms. Hence the
  vectorised mirrors plus in-loop verification on a replicate subsample.
- gbstats Bayes with the default improper prior and a 95% chance-to-win threshold is exactly
  a two-sided z-test at level 0.10 on the relative scale.
- gbstats 0.8.0 on PyPI (2024-06-20) is not the code GrowthBook main runs today, though both
  say 0.8.0 (re-checked 2026-10-30 at main 830555b9c1: different code, test API and pandas
  pin). The audit covers PyPI only. The rare-event repro gives identical numbers on main.
- GrowthBook product defaults (`packages/shared/src/constants.ts`, commit de93c5d6e1):
  sequential off, tuning 5000, confidence level 0.95, min sample size 150 (product layer).
  The product compares 150 with the larger arm's metric total, not users per arm (main
  c176516097, `hasEnoughData`; quoted at `c4cd05e0d7` in DESIGN 4.3). `peekaudit sensitivity`
  reports both: a guard on users per arm and that product rule (`product` guard).

## Status and next steps (2026-11-21)

- **Done (M0):** scaffold, `stats.py`, `gst.py`, engine environment tests, CLI `versions`,
  `scripts/reference_values.py`, DESIGN.md.
- **Done (M1):** `scenarios.py`, `simulate.py`: moment, Hill, KS-shortcut, calibration and
  chunk-determinism tests. Arm counts use round-half-up.
- **Done (M2):** `methods/base.py` (Method, MethodOutput with tie margin, EvalContext,
  ScalarMethod, stopping rule), `methods/reference.py`, `methods/registry.py`.
- **Done (M3, M4):** gbstats and spotify adapters. Mirrors agree with the engines exactly
  (bitwise-identical intervals in practice) on random grids incl. degenerate branches, on
  study data and on random GST paths with overrun. spotify's alpha is 1 - 0.95 =
  0.050000000000000044; the mirror uses it. The overrun rescaling (0.0198 full path vs
  0.0297 look by look) is a regression test. Only the scaffold's gbstats fixture is
  reproduced; the other sdist/repo fixtures are not yet copied (requires a download).
- **Done (M5):** `runner.py`, `verify.py`, CLI `run`/`status`/`verify`,
  `scripts/run_study.py`. Pilot on an idle core: `lognorm-n20000-b20-aa` 170 s (140 s of it
  real-engine verification, mostly spotify). Projection: quick ~32 min wall on 4 workers.
- **Done (M7):** `conformance.py`, `peekaudit conform`, smoke battery in CI.
- **Dropped:** `gbstats.seq.rel.guard150` (DESIGN 4.3): the compared quantity could not be
  confirmed from source.
- **Done (M6):** quick study at git `fa12471`, config hash `82e303ecf6547d58`: 52/52 units,
  0 failed, 0 unverified, 50.3 min wall / 200.6 CPU-min on 4 workers (machine loaded by
  other jobs). All 40 gates pass. Published to `docs/results/quick/`. A single-process
  rerun of one unit is byte-identical. `docs/results/verify.json`: 0 mismatches.
- **Done (M8):** README, CHANGELOG 0.1.0, version 0.1.0 (no tag). The spotify mirror's
  single-unit-control `IndexError` branch was added after the run; it cannot occur in the
  study grid (control arms start at 3 units).
- **Done (audit fixes, Unreleased in CHANGELOG):** one completeness rule (config hash) for
  run/status/report; per-unit provenance in the timing sidecar and a manifest start history
  (`runs/quick` predates this: its 52 units are attributed to the manifest's single start,
  `fa12471`, which the progress log confirms); config validation; `conformance.critical_rate`
  separates the FPR null (alpha) from the Holm FWER; wrapper log scrubbed of local paths;
  identity gates relabelled as mirror self-consistency; DESIGN 5.4 at m = 96.
  `peekaudit sensitivity` run on `runs/quick` (28 A/A units, 1.6 min, every unguarded count
  equals the run's). The generated report now has the detection limit, findings with
  Holm-adjusted p, the min-arm sensitivity, limitations and deviations; republished to
  `docs/results/quick/`. Study numbers are unchanged (no re-run needed: only reporting and
  the added sensitivity changed). README results rewritten around the small-arm mechanism.
- **Done (full study):** `runs/full` at git `e4e8dcc`, config hash `dde79da82e86a243`:
  52/52 units, 0 failed, 0 unverified, 53.2 min wall / 211.8 CPU-min on 4 workers; 40/40
  gates; 1,126,400 in-loop replicate-looks with 0 engine mismatches. Sensitivity 5.7 min on 3
  workers (every unguarded count equals the run's). Published to `docs/results/full/`
  (progress log scrubbed). Root `REPORT.md` and README lead with it.
- **Done (cross-check):** `peekaudit compare` (`compare.py`). Quick replicates are the first
  replicates of full (same seed and chunks; caches verified identical), so each quick rate is
  tested against full's remaining replicates. 0 of 2,224 cells differ after Holm (FPR/power
  and coverage); all 132 quick violations confirmed; 43 consistent -> violation, all within
  the quick 95% interval (<= 6.7% FPR). `docs/results/full/quick_vs_full.{md,json}`.
- **Done (upstream drafts):** `docs/upstream/` holds four drafts (filed 2026-11-07 and 11-12; `docs/upstream.md`): spotify
  IndexError, spotify bounds after overrun, gbstats relative FPR with few events / tiny arms,
  gbstats PyPI vs main (re-check before filing). Standalone repros in `scripts/`, tested in
  `tests/test_scripts.py`. A fifth draft (round 3, below): spotify significance from a
  one-unit binary group.
- **Done (engine-backed identities):** `verify.engine_identities`, run by `peekaudit verify`
  (or `--method identities`): real gbstats Bayes vs an independent textbook z at level 0.10,
  and the real gbstats absolute sequential engine vs `ref.acs`; 0 mismatches on 2,000 random
  inputs each (decisions, no-result flags, intervals). Finding while building it: gbstats
  refuses (no result) when either arm's variance is <= 0 or the control mean is 0, on both
  scales. `docs/results/verify.json` regenerated (9.6 min; all 0 mismatches).
- **Done (round 3 audit fixes):** like-for-like GST control `ref.gst_pow2` (rho = 2,
  reference variances; outside the study grid so `runs/full` stays valid) and
  `peekaudit.gst_reference` + `scripts/gst_reference_comparison.py`: 24 A/A units / 72 cells
  of `runs/full`, 5.2 min on 3 workers, run counts reproduced in every cell. pow2 violates in
  exactly spotify's cells (21/60 primary, 6/12 stress); spotify rejects more in 4 Bernoulli
  cells, mostly from one-unit binary arms (SE 0): 20.4% vs 11.5% in bern_p10-n1000-b20
  stream140. Published `docs/results/full/gst_reference.{md,json}`; REPORT/README reworded
  (OBF is only a qualitative control); new upstream draft + `scripts/spotify_single_unit_repro.py`.
  Also fixed: `verified_ok` now requires no-result and interval agreement too (report
  re-derives it from cell counts; published runs unchanged, 0 mismatches); `_git_sha` only
  trusts a peekaudit checkout at its repo top level; `compare.is_nested` needs whole-chunk
  counts; config validation rejects impossible unit designs (`scenarios.check_design`);
  DESIGN 4.2 single-unit binary edge case; REPORT peeking range restricted to N_max = 20,000
  and "1 to 30 users" attributed to spotify; README `uv tool install --python 3.11`.
  Generated reports for quick and full republished (text and deviations only; numbers
  unchanged). No study re-run was needed.
- **Done (2026-10-30, 0.1.1):** CHANGELOG 0.1.1 and `docs/release-notes-0.1.1.md` (tagged and released as `v0.1.1`);
  all five upstream drafts re-checked against gbstats 0.8.0 / spotify-confidence 4.1.0
  (still the latest PyPI releases; spotify main equals 4.1.0) and GrowthBook main
  830555b9c1: all still apply, results unchanged. Hygiene scan of tracked files and history:
  clean.
- **Done (product rule, 2026-11-21):** `peekaudit sensitivity` also applies GrowthBook's
  default product rule (DESIGN 4.3). `scripts/product_rule_sensitivity.py` computed it for the
  published quick and full studies' gbstats cells without a rerun, and reproduced every
  unguarded and units-guarded count of their `summary.json` (336 cells each, 0 mismatches):
  `docs/results/{quick,full}/product_rule.md`. The generated `docs/results/*/REPORT.md`
  files gain the column at the next run.
- The README installs from `main`, not `v0.1.1`: the tag lacks 2f2dd79
  (mirrors on AVX-512 NumPy 1.26), so pin a tag only once one includes it.
- **Deferred: variance reduction (CUPED).** Doing it robustly needs a pre-period covariate in
  `simulate.py` (per-arm sums of x, x^2 and xy, chunk-deterministic), a gbstats
  `RegressionAdjustedStatistic` sequential adapter with its own mirror or direct engine
  calls plus verification, true-effect and coverage definitions under adjustment, and a
  separate small study (`runs/cuped`, `docs/results/cuped`; e.g. normal and lognormal with
  correlation 0.5 and 0.8, N_max 1,000 and 20,000, daily14 and stream140, R_AA = 4,000).
  Estimated 4-6 h including validation; it must not touch `runs/full`.
