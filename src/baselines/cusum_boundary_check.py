"""CUSUM at the old boundary on the corrected test frame (paper review, round 3).

The paper's Table 4 reports CUSUM at (k=1.5, eta=1.5), scored on the sealed
test set on 2026-09-10 after the evaluation frame was corrected. Between the
voided 8 September run and that run the boundary was also raised from 1.0 to
1.5 (the search had not enforced eta >= k). A reviewer asked whether the
conclusion depends on that change: score the SAME corrected frame at the old
boundary and report it next to the 10 September numbers.

This re-scores CUSUM only, once per boundary in
`baselines.cusum_boundary_check.thresholds`, with the drift `k` of
`baselines.cusum` and the news-adjusted t0 of Table 4. Volume z-score is
scored beside it as the reference row. Nothing here is tuned: the boundaries
are the two already on record. The eta=1.5 row must reproduce Table 4 exactly,
which is the check that the frame is the same one.

The test set is sealed. Unseal it first, deliberately and with a reason
(`python -m src.pipeline.split --unseal "..."`), and re-seal afterwards
(`--seal`); `Baseline.predict` refuses to score a sealed timestamp.

Usage:
  python -m src.baselines.cusum_boundary_check [--out PATH]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.baselines.always_quiet import AlwaysQuiet
from src.baselines.compare import comparison_table, conform
from src.baselines.cusum import CUSUM
from src.baselines.volume_zscore import VolumeZScore
from src.pipeline.evalset import build_eval_frame, split_bounds
from src.utils.config import load_config

VARIANT = "news_adjusted"
COLUMNS = ["baseline", "slice", "drift", "boundary", "precision", "base_rate",
           "lift", "recall", "median_lead_trading_h", "n_alerts"]


def knobs(cfg: dict) -> dict:
    return cfg["baselines"]["cusum_boundary_check"]


def detectors(cfg: dict) -> list:
    k = float(cfg["baselines"]["cusum"]["drift"])
    out = [AlwaysQuiet(cfg), VolumeZScore(cfg)]
    for h in knobs(cfg)["thresholds"]:
        out.append(CUSUM(cfg, drift=k, threshold=float(h), name=f"cusum[h={h}]"))
    return out


def run(cfg: dict, conn, split: str) -> pd.DataFrame:
    lo, hi = split_bounds(cfg, split, conn=conn)
    frame = conform(build_eval_frame(cfg, conn, lo, hi, t0_variant=VARIANT))
    preds, models = {}, {}
    for m in detectors(cfg):
        started = time.time()
        preds[m.name] = m.predict(frame, threshold=float("inf"), conn=conn,
                                  context=f"cusum_boundary_check/{m.name}")
        models[m.name] = m
        print(f"  {m.name:20s} {time.time() - started:5.0f}s", flush=True)
    table = comparison_table(cfg, preds, VARIANT, models=models)
    table["drift"] = [getattr(models[b], "drift", None) for b in table["baseline"]]
    table["boundary"] = [getattr(models[b], "threshold_h", None) for b in table["baseline"]]
    if "base_rate" not in table.columns:
        floor = table[table["baseline"] == "always_quiet"].set_index("slice")["precision"]
        table["base_rate"] = table["slice"].map(floor)
    return table[[c for c in COLUMNS if c in table.columns]]


def main() -> None:
    from src import db

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config()
    conn = db.get_conn(cfg["paths"]["db"])
    table = run(cfg, conn, args.split)
    out = Path(args.out or Path(cfg["paths"]["processed"]) / "reviewer"
               / f"cusum_boundary_{args.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    for s in ("all", "scheduled", "unscheduled"):
        print(f"\n-- {args.split}, {s} --")
        print(table[table["slice"] == s].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
