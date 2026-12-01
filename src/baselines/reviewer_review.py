"""Reviewer items #3 and #4, and lead time on closing-bar windows.

Added 2026-11-30. Two reviewer points were named as reasons to reject:

* **#3 — time-of-day-adjusted classical baselines.** Volume z-score and CUSUM
  read the RAW volume z-score, so the busy closing hour lifts them. The same
  two detectors on `volume_tod_z` (each hour against the same hour of earlier
  sessions) are the natural classical answer to the clock, and may close much
  of the gap to FootprintNet, which reads `volume_tod_z` as an input.
* **#4 — calendar inputs in FootprintNet.** It reads the weekday; earnings
  cluster on weekdays and weeks of the quarter. Answered two ways: the
  calendar-only nulls (`baselines.calendar_only`), and FootprintNet retrained
  with no clock inputs (`footprint_train --no-clock`), scored here beside the
  original runs when they exist.

Every row goes through the same `Baseline.predict` -> metrics path as
`footprint_review`, and every table is written on closing-bar windows
(`eval.same_hour`), the view the paper reads, plus lead time on that view —
the median lead of Table 5, which the paper did not have.

The holdout is opened under `footprint_review`'s record: `--reason` is
required and the opening is appended to its `holdout_opened.json`.

Usage:
  python -m src.baselines.reviewer_review --tune-cusum-tod        # once, first
  python -m src.baselines.reviewer_review                          # validation
  python -m src.baselines.reviewer_review --split holdout --reason "..."
  python -m src.eval.lift_ci data/processed/reviewer/holdout/windows_same_hour.parquet
  # Table 6 under the sector-ETF target (round 3):
  python -m src.baselines.reviewer_review --split holdout --reason "..." \
      --events data/processed/holdout/events-sector.parquet \
      --out-dir data/processed/reviewer/holdout-sector --rows "REGEX"
"""

from __future__ import annotations

import argparse
import copy
import re
import time
from pathlib import Path

import pandas as pd

from src.baselines.always_quiet import AlwaysQuiet
from src.baselines.calendar_only import CalendarOnly
from src.baselines.clock_only import ClockOnly
from src.baselines.compare import comparison_table, conform, train_positives
from src.baselines.cusum import CUSUM
from src.baselines.footprint_net import FootprintDetector, knobs
from src.baselines.footprint_review import inside_holdout, open_holdout
from src.baselines.guide_review import (SLICES, configs, lead_rows,
                                        same_hour_rows, with_lift)
from src.baselines.ticker_prior import TickerPrior
from src.baselines.volume_zscore import VolumeZScore
from src.eval.budget_curve import budget_curve
from src.eval.lift_ci import alerted_windows
from src.eval.same_hour import same_hour_view
from src.eval.within_stock import within_stock_table
from src.pipeline import holdout as H
from src.pipeline.evalset import build_eval_frame, split_bounds
from src.utils.config import load_config

#: The time-of-day-adjusted feature both classical detectors are re-run on.
TOD_FEATURE = "volume_tod_z"


def footprint_rows(cfg_on: dict, seeds: list[int]):
    """Original runs and, where trained, the no-clock runs of every seed."""
    runs = Path(knobs(cfg_on)["runs_dir"])
    suffix = str(knobs(cfg_on)["no_clock_suffix"])
    for tag, sfx in (("", ""), ("_noclock", suffix)):
        for s in seeds:
            for kind in ("pretrained", "scratch"):
                path = runs / f"s{s}-{kind}{sfx}"
                if (path / "manifest.json").exists():
                    yield "learned", FootprintDetector(
                        cfg_on, path, "detect", f"footprint_{kind}{tag}[s{s}]")
                else:
                    print(f"  (missing {path}, row skipped)")


def detectors(cfg_off: dict, cfg_on: dict, seeds: list[int], conn=None,
              with_gb: bool = True):
    tod = cfg_off["baselines"]["cusum_tod"]
    if tod.get("drift") is None or tod.get("threshold") is None:
        raise SystemExit("baselines.cusum_tod is not tuned yet: run "
                         "--tune-cusum-tod on validation and record k, h first")
    train = train_positives(cfg_off)
    lo, hi = split_bounds(cfg_off, "train")
    yield "null", AlwaysQuiet(cfg_off)
    yield "null", ClockOnly(cfg_off)
    for name in cfg_off["baselines"]["calendar_only"]["variants"]:
        yield "null", CalendarOnly(cfg_off, name).fit(train, lo, hi, conn=conn)
    yield "stock only", TickerPrior(cfg_off).fit(train, conn=conn)
    yield "pure technical", VolumeZScore(cfg_off)
    yield "pure technical", CUSUM(cfg_off)
    yield "pure technical", VolumeZScore(cfg_off, feature=TOD_FEATURE,
                                         name="volume_zscore_tod")
    yield "pure technical", CUSUM(cfg_off, drift=float(tod["drift"]),
                                  threshold=float(tod["threshold"]),
                                  feature=TOD_FEATURE, name="cusum_tod")
    if with_gb:  # fitting it is the slow part; skipped when --rows excludes it
        yield from gradient_boosting_rows(cfg_off, conn)
    yield from footprint_rows(cfg_on, seeds)


def gradient_boosting_rows(cfg_off: dict, conn=None):
    """Gradient boosting as published and, once `gb_tune` has picked it, with
    the tuned values in `baselines.gradient_boosting_tuned`. One train draw
    for both, so they differ only in their hyperparameters."""
    from src.baselines.compare import build_training_frame
    from src.baselines.gradient_boosting import GradientBoosting

    tuned = cfg_off["baselines"].get("gradient_boosting_tuned")
    train = build_training_frame(cfg_off, conn)
    model = GradientBoosting(cfg_off).fit(train, conn=conn)
    yield "learned", model
    if tuned:
        c = copy.deepcopy(cfg_off)
        c["baselines"]["gradient_boosting"].update(tuned)
        model = GradientBoosting(c)
        model.name = "gradient_boosting_tuned"
        yield "learned", model.fit(train, conn=conn)
    else:
        print("  (baselines.gradient_boosting_tuned not set, tuned row skipped)")
    del train


def load_frame(cfg: dict, conn, split: str,
               tickers: list[str] | None = None,
               events_path: str | None = None) -> pd.DataFrame:
    _, cfg_on = configs(cfg)
    variant = "news_adjusted"
    if split == "holdout":
        lo, hi = H.holdout_window(cfg)
        events = pd.read_parquet(events_path or H.out_path(cfg))
        frame = build_eval_frame(cfg_on, conn, lo, hi, tickers=tickers,
                                 t0_variant=variant, events=events)
        frame = inside_holdout(frame, lo)
    else:
        if events_path:
            raise ValueError("--events applies to --split holdout only")
        lo, hi = split_bounds(cfg_on, split, conn=conn)
        frame = build_eval_frame(cfg_on, conn, lo, hi, tickers=tickers,
                                 t0_variant=variant)
    frame = conform(frame)
    if TOD_FEATURE not in frame.columns:
        raise ValueError(f"reviewer_review: frame has no {TOD_FEATURE!r}; build it "
                         f"with features.technical.enabled")
    return frame


def tune_cusum_tod(cfg: dict, conn, tickers: list[str] | None = None):
    """`tune_cusum` on volume_tod_z, validation all-hours frame — the
    procedure and grids the raw-z CUSUM was tuned with."""
    from src.baselines.cusum import tune_cusum
    cfg_off, _ = configs(cfg)
    frame = load_frame(cfg, conn, "val", tickers)
    return tune_cusum(cfg_off, frame, conn=conn, feature=TOD_FEATURE)


def run(cfg: dict, conn, split: str, out_dir: Path, seeds: list[int],
        tickers: list[str] | None = None,
        rows: str | None = None,
        events_path: str | None = None) -> dict[str, pd.DataFrame]:
    cfg_off, cfg_on = configs(cfg)
    variant = "news_adjusted"
    frame = load_frame(cfg, conn, split, tickers, events_path)
    with_gb = not rows or bool(re.search(rows, "gradient_boosting"))

    comp_same, within_same, lead, lead_same, windows, curves = [], [], [], [], [], []
    for family, model in detectors(cfg_off, cfg_on, seeds, conn=conn,
                                   with_gb=with_gb):
        # `rows`: a regex on the row name, to score a subset in a second pass
        # (keep always_quiet in every pass: lift is read against it).
        if rows and not re.search(rows, model.name):
            continue
        started = time.time()
        pred = model.predict(frame, threshold=float("inf"), conn=conn,
                             context=f"reviewer_review/{model.name}")
        c, w = same_hour_rows(cfg, cfg_off, model, pred, variant, family)
        comp_same.append(c)
        within_same.append(w)
        lead.extend(lead_rows(model.name, pred))
        same = same_hour_view(pred, cfg)
        lead_same.extend(lead_rows(model.name, same))
        windows.append(alerted_windows(model.name, same))
        budgets = list(cfg["eval"]["curve_budgets"])
        curves.append(budget_curve(model.name, pred, budgets).assign(view="all_hours"))
        curves.append(budget_curve(model.name, same, budgets).assign(view="closing_bar"))
        del pred, same
        print(f"  {model.name:34s} {time.time() - started:5.0f}s", flush=True)

    out = {"comparison_same_hour": with_lift(pd.concat(comp_same, ignore_index=True)),
           "within_stock_same_hour": pd.concat(within_same, ignore_index=True),
           "lead_time": pd.DataFrame(lead),
           "lead_time_same_hour": pd.DataFrame(lead_same),
           "budget_curve": pd.concat(curves, ignore_index=True)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, t in out.items():
        t.to_csv(out_dir / f"{name}.csv", index=False)
    pd.concat(windows, ignore_index=True).to_parquet(
        out_dir / "windows_same_hour.parquet", index=False)
    return out


def main() -> None:
    from src import db

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "holdout"])
    ap.add_argument("--reason", default=None, help="required for --split holdout")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--limit-tickers", type=int, default=None,
                    help="first N in-universe tickers only (smoke run)")
    ap.add_argument("--rows", default=None,
                    help="regex: score only matching rows (keep always_quiet)")
    ap.add_argument("--events", default=None,
                    help="holdout events parquet to use instead of holdout.out "
                         "(e.g. the sector-defined set from "
                         "`sector_benchmark --holdout`)")
    ap.add_argument("--tune-cusum-tod", action="store_true",
                    help="tune CUSUM on volume_tod_z on validation and print k, h")
    args = ap.parse_args()

    cfg = load_config()
    conn = db.get_conn(cfg["paths"]["db"])
    if args.tune_cusum_tod:
        tickers = None
        if args.limit_tickers:
            tickers = [r[0] for r in conn.execute(
                "SELECT ticker FROM companies WHERE in_universe = 1 "
                "ORDER BY ticker LIMIT ?", (args.limit_tickers,))]
        print(tune_cusum_tod(cfg, conn, tickers))
        return
    seeds = args.seeds or list(knobs(cfg)["seeds"])
    processed = Path(cfg["paths"]["processed"])
    out_dir = Path(args.out_dir or processed / "reviewer" / args.split)
    if args.split == "holdout" and not args.limit_tickers:
        # One record of every opening: footprint_review's marker.
        open_holdout(processed / "footprint-net" / "holdout", args.reason, reopen=True)
    tickers = None
    if args.limit_tickers:
        tickers = [r[0] for r in conn.execute(
            "SELECT ticker FROM companies WHERE in_universe = 1 "
            "ORDER BY ticker LIMIT ?", (args.limit_tickers,))]
    started = time.time()
    out = run(cfg, conn, args.split, out_dir, seeds, tickers=tickers, rows=args.rows,
              events_path=args.events)

    comp = out["comparison_same_hour"]
    lead = out["lead_time_same_hour"].set_index(["baseline", "slice"])
    for s in SLICES[1:]:
        view = comp[comp["slice"] == s].sort_values("lift", ascending=False)
        view = view.assign(median_lead_same_hour=[
            lead["median_lead_trading_h"].get((b, s)) for b in view["baseline"]])
        print(f"\n-- {args.split}, {s}, closing-bar windows --")
        print(view[["baseline", "precision", "lift", "recall",
                    "median_lead_same_hour"]].to_string(
                        index=False, float_format=lambda v: f"{v:.4f}"))
    w = out["within_stock_same_hour"]
    print("\n-- within-stock AUC, closing-bar windows --")
    print(w[w["slice"] != "all"][["baseline", "slice", "auc", "ci_lo", "ci_hi"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwrote {out_dir}  ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
