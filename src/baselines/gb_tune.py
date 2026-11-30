"""A small validation grid for gradient boosting (reviewer item, 2026-11-30).

The paper's gradient boosting used fixed hyperparameters (400 trees, depth 4,
learning rate 0.05), so its weak result was a lower bound. This tunes it the
way volume z-score and CUSUM were tuned: every point of a small grid
(`baselines.gradient_boosting.tune_grid`) is fitted on the TRAIN split, scored
on the VALIDATION frame, and ranked by precision at the alert budget on all
hours — the headline metric. Ties break on the closing-bar view's precision,
then on the fewest trees, the shallowest trees and the smallest learning rate.

Every point is written out, not just the winner, with lift per slice on both
views, so the size of the gain and how flat the grid is are both visible. The
winner's validation number is the number it was chosen on, so it is optimistic;
an unbiased figure for it comes from the holdout (`reviewer_review`, which
reads `baselines.gradient_boosting_tuned` once it is recorded).

Usage:
  python -m src.baselines.gb_tune
"""

from __future__ import annotations

import copy
import itertools
import time
from pathlib import Path

import pandas as pd

from src.baselines.compare import build_training_frame, comparison_table, conform
from src.baselines.gradient_boosting import GradientBoosting
from src.baselines.guide_review import with_lift
from src.baselines.always_quiet import AlwaysQuiet
from src.eval.same_hour import same_hour_view
from src.pipeline.evalset import build_eval_frame, split_bounds
from src.utils.config import load_config

VARIANT = "news_adjusted"
KEYS = ("n_estimators", "max_depth", "learning_rate")


def grid(cfg: dict) -> list[dict]:
    g = cfg["baselines"]["gradient_boosting"]["tune_grid"]
    return [dict(zip(KEYS, v)) for v in itertools.product(*(g[k] for k in KEYS))]


def with_params(cfg: dict, params: dict) -> dict:
    out = copy.deepcopy(cfg)
    out["baselines"]["gradient_boosting"].update(params)
    return out


def tables(cfg: dict, name: str, model, pred: pd.DataFrame,
           floor: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(all hours, closing bar) comparison rows with lift against always-quiet."""
    preds = {name: pred, "always_quiet": floor}
    allh = with_lift(comparison_table(cfg, preds, VARIANT))
    same = with_lift(comparison_table(
        cfg, {k: same_hour_view(v, cfg) for k, v in preds.items()}, VARIANT,
        view="closing_bar"))
    return allh[allh.baseline == name], same[same.baseline == name]


def run(cfg: dict, conn) -> pd.DataFrame:
    lo, hi = split_bounds(cfg, "val", conn=conn)
    frame = conform(build_eval_frame(cfg, conn, lo, hi, t0_variant=VARIANT))
    print("building the train-split training frame...", flush=True)
    train = build_training_frame(cfg, conn)
    floor = AlwaysQuiet(cfg).predict(frame, conn=conn, context="gb_tune floor")
    rows = []
    for params in grid(cfg):
        started = time.time()
        c = with_params(cfg, params)
        name = "gb[{n_estimators},{max_depth},{learning_rate}]".format(**params)
        model = GradientBoosting(c)
        model.name = name
        model.fit(train, conn=conn)
        pred = model.predict(frame, threshold=float("inf"), conn=conn,
                             context=f"gb_tune/{name}")
        allh, same = tables(c, name, model, pred, floor)
        row = dict(params)
        for view, t in (("all", allh), ("closing", same)):
            for _, r in t.iterrows():
                row[f"{view}_{r['slice']}_precision"] = r["precision"]
                row[f"{view}_{r['slice']}_lift"] = r["lift"]
                row[f"{view}_{r['slice']}_recall"] = r["recall"]
        rows.append(row)
        print(f"  {name:22s} all {row['all_all_lift']:.2f}x  closing sched "
              f"{row['closing_scheduled_lift']:.2f}x unsched "
              f"{row['closing_unscheduled_lift']:.2f}x  ({time.time() - started:.0f}s)",
              flush=True)
        del pred
    out = pd.DataFrame(rows)
    out = out.sort_values(["all_all_precision", "closing_all_precision",
                           "n_estimators", "max_depth", "learning_rate"],
                          ascending=[False, False, True, True, True])
    return out.reset_index(drop=True)


def main() -> None:
    from src import db

    cfg = load_config()
    conn = db.get_conn(cfg["paths"]["db"])
    started = time.time()
    out = run(cfg, conn)
    dest = Path(cfg["paths"]["processed"]) / "reviewer" / "gb_tune.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"\nwinner: {out.iloc[0][list(KEYS)].to_dict()}")
    print(out[[*KEYS, "all_all_lift", "all_scheduled_lift", "all_unscheduled_lift",
               "closing_scheduled_lift", "closing_unscheduled_lift"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"wrote {dest} ({time.time() - started:.0f}s)")


if __name__ == "__main__":
    main()
