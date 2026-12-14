"""GrowthBook product-rule FPR for the gbstats sequential cells of a published study.

Usage: uv run python scripts/product_rule_sensitivity.py --study full [--workers 3]

Runs the same computation as ``peekaudit sensitivity`` (``sensitivity.unit_sensitivity``:
regenerated data, the same seeds and mirrors, the units guard and the product guard) for the
gbstats sequential methods on the A/A units of ``docs/results/<study>``, without the run
directory: each cell's unguarded count is checked against the published
``summary.json`` (the run's own counts) and its units-guarded count against the published
sensitivity rows. A cell that differs is reported and the script exits 1. Writes
``product_rule.md`` and ``product_rule.json`` next to the summary. One checkpoint per unit
under ``tmp/product_rule/<study>/`` (skipped on rerun), progress in ``progress.log`` there.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from peekaudit.report import _small_arm_section, sensitivity_rows
from peekaudit.runner import StudyConfig, effective_workers, pin_blas_threads
from peekaudit.scenarios import unit_from_id
from peekaudit.sensitivity import MIN_ARM, PRODUCT_MIN_TOTAL, SEQUENTIAL_METHODS, unit_sensitivity

METHODS = tuple(m for m in SEQUENTIAL_METHODS if m.startswith("gbstats."))


def _work(unit_id: str, cfg_dict: dict[str, Any], dest: str) -> str:
    cfg = StudyConfig.from_dict(cfg_dict)
    res = unit_sensitivity(unit_from_id(unit_id), cfg, METHODS, MIN_ARM)
    path = Path(dest) / f"{unit_id}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)
    return unit_id


def _done(path: Path, cfg: StudyConfig) -> bool:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        d.get("config_hash") == cfg.hash()
        and d.get("product_min_total") == PRODUCT_MIN_TOTAL
        and d.get("methods") == list(METHODS)
    )


def check(res: dict[str, Any], summary: dict[str, Any]) -> list[str]:
    """Cells whose unguarded or units-guarded count differs from the published study."""
    run = {(r["method"], r["unit"], r["schedule"]): r["rejections"] for r in summary["cells"]}
    guarded = {
        (r["method"], r["unit"], r["schedule"]): r["rejections_guarded"]
        for r in summary.get("sensitivity_min_arm", [])
    }
    bad = []
    for name, by_s in res["cells"].items():
        for s, c in by_s.items():
            key = (name, res["unit"], s)
            ok = run.get(key) == c["rejections"]
            ok &= key not in guarded or guarded[key] == c["rejections_guarded"]
            c["matches_run"] = ok
            if not ok:
                bad.append(f"{res['unit']} {name} {s}")
    res["matches_run"] = not bad
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", required=True, help="folder name under docs/results")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    pub = root / "docs" / "results" / args.study
    summary = json.loads((pub / "summary.json").read_text(encoding="utf-8"))
    cfg = StudyConfig.from_dict(summary["manifest"]["config"])
    if cfg.hash() != summary["manifest"]["config_hash"]:
        sys.exit("config hash differs from the published manifest")
    dest = root / "tmp" / "product_rule" / args.study
    dest.mkdir(parents=True, exist_ok=True)
    units = [u.id for u in cfg.unit_list() if u.hypothesis == "aa"]
    todo = [u for u in units if not _done(dest / f"{u}.json", cfg)]
    log_path = dest / "progress.log"

    def log(line: str) -> None:
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"{stamp} {line}\n")
        print(line, flush=True)

    n_workers = effective_workers(args.workers)
    log(f"start study={args.study} units={len(units)} todo={len(todo)} workers={n_workers}")
    t0 = time.perf_counter()
    pin_blas_threads()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_work, u, cfg.to_dict(), str(dest)) for u in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            log(
                f"[{i}/{len(todo)}] done {fut.result()} | {(time.perf_counter() - t0) / 60:.1f} min"
            )
    wall = (time.perf_counter() - t0) / 60
    results = [json.loads((dest / f"{u}.json").read_text(encoding="utf-8")) for u in units]
    bad = [b for r in results for b in check(r, summary)]
    rows = sensitivity_rows(summary["cells"], results)
    head = [
        f"# GrowthBook product rule: gbstats sequential cells ({args.study} study)",
        "",
        f"Generated by `scripts/product_rule_sensitivity.py --study {args.study}` on "
        f"{datetime.now(UTC).date().isoformat()}: {len(units)} A/A units, "
        f"{cfg.r_aa:,} replicates each, master seed {cfg.master_seed}, config hash "
        f"`{cfg.hash()}`, {wall:.1f} min wall on {n_workers} workers (this pass only).",
        "Same data, seeds and mirrors as the study; it uses `peekaudit sensitivity`'s code",
        "(`sensitivity.unit_sensitivity`), checked against the published `summary.json`:",
        f"{sum(len(by_s) for r in results for by_s in r['cells'].values())} cells, "
        f"{len(bad)} whose unguarded or units-guarded count differs from the study's.",
    ]
    lines = head + _small_arm_section(rows)
    (pub / "product_rule.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = {"study": args.study, "config_hash": cfg.hash(), "methods": list(METHODS),
           "product_min_total": PRODUCT_MIN_TOTAL, "min_arm": MIN_ARM, "mismatches": bad,
           "rows": rows}  # fmt: skip
    (pub / "product_rule.json").write_text(json.dumps(out, indent=1, default=float) + "\n",
                                           encoding="utf-8")  # fmt: skip
    log(f"end wall={wall:.1f} min mismatches={len(bad)}")
    for b in bad:
        print("MISMATCH", b)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
