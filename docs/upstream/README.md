# Upstream issue drafts

Issue texts for engine behaviours found while building peekaudit, as written before
filing. Three were filed on 2026-11-07 and the overrun draft was posted as a comment on
spotify/confidence#110 on 2026-11-12; [../upstream.md](../upstream.md) links them and their
current state. The single-unit binary-arm draft was not filed. All five were last re-checked on 2026-10-30 against the latest PyPI releases
(gbstats 0.8.0, spotify-confidence 4.1.0; spotify's main branch equals 4.1.0) and still
apply; the gbstats rare-event result is also identical on GrowthBook main (830555b9c1).
Each engine-behaviour draft has a standalone reproduction in `scripts/` that imports only
the engine (plus numpy, scipy and pandas), so the behaviour cannot come from peekaudit's
adapters. Since 2026-11-21 the gbstats scripts carry a few-line bridge between 0.8.0's and
GrowthBook main's call signature: written to run on both; checked on 0.8.0 and against a
stand-in for main's API. The snippet in the filed issue is the 0.8.0-only version.

| Draft | Engine | Kind | Reproduction |
|---|---|---|---|
| [spotify-confidence-indexerror-single-unit-control.md](spotify-confidence-indexerror-single-unit-control.md) | spotify-confidence 4.1.0 | exception on a degenerate input | `scripts/spotify_indexerror_repro.py` |
| [spotify-confidence-sequential-bounds-after-overrun.md](spotify-confidence-sequential-bounds-after-overrun.md) | spotify-confidence 4.1.0 | earlier looks' bounds change after an overrun | `scripts/spotify_overrun_repro.py` |
| [spotify-confidence-significance-single-unit-binary-arm.md](spotify-confidence-significance-single-unit-binary-arm.md) | spotify-confidence 4.1.0 | significant result from a one-unit binary group (SE 0 or one-sided) | `scripts/spotify_single_unit_repro.py` |
| [gbstats-sequential-relative-rare-events.md](gbstats-sequential-relative-rare-events.md) | gbstats 0.8.0 | sequential FPR above alpha (relative effect, few events; tiny or skewed arms) | `scripts/gbstats_rare_conversion_repro.py` |
| [gbstats-pypi-release-behind-main.md](gbstats-pypi-release-behind-main.md) | gbstats 0.8.0 | packaging: PyPI release differs from main at the same version | none (source comparison, re-checked 2026-10-30) |

Not drafted, on purpose:

- spotify-confidence group sequential test exceeding 5% on small, skewed or rare-event arms,
  apart from the one-unit binary arm above. A reference GST with the same spending function
  (power family, rho = 2) and sample variances violates in exactly the same cells (21 of 60
  primary, 6 of 12 stress; `docs/results/full/gst_reference.md`), so the rest is a property
  of z-based group sequential tests on such data, not an engine defect.
- Over-rejection of fixed-horizon z- and t-tests with 1% conversions and 200 users in an arm
  (`scripts/zero_count_example.py`): a known property of the Wald test.

Before filing any draft:

1. Re-run the reproduction against the engine's latest release and main branch; update the
   version lines or drop the draft if the behaviour has changed.
2. Search the tracker for existing issues and link them instead of duplicating.
3. Keep the tone factual; the study numbers are in `docs/results/full/`.
