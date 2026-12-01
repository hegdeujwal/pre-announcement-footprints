"""Why CUSUM drops out of the budget curve at 4 and 8 alerts (paper §6.4).

The paper says CUSUM is not drawn in Fig. 6 because "its statistic is exactly
zero on 79% of closing-hour holdout windows, so above about 3.5 alerts per
stock-month the budget can be met only by admitting every tied zero". This
module is the source of both numbers.

It reads the saved closing-bar window scores of the holdout review
(`windows_same_hour.parquet`, written by `src.baselines.reviewer_review`) and
the budget curve beside it. Nothing is re-scored and the holdout is not
reopened: these are outputs already on record.

Per detector it reports:

* the share of closing-hour windows whose peak score is exactly 0, the share
  above 0, and the count below 0 (an unscored sentinel, kept separate so the
  shares add up);
* `stock_months` — the budget's denominator M on the closing-bar view, read
  back from the always-quiet row of the budget curve (every quiet window is
  a false alarm there, so M = quiet windows / false alarms per stock-month);
* `tie_budget` — non-zero windows / M: the largest budget, in alerts per
  stock-month, that can be met without reaching the zeros. Above it the cut
  lands on 0, every tied zero is admitted, and lift is 1.0 by construction;
* the curve budgets at or above `tie_budget`, with their threshold and lift,
  as the check that the curve did collapse there.

Usage:
  python -m src.eval.cusum_ties [--out PATH]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.config import load_config


def knobs(cfg: dict) -> dict:
    return cfg["eval"]["cusum_ties"]


def stock_months(curve: pd.DataFrame, view: str) -> int:
    """M on `view`, recovered from the always-quiet row (it alerts everything)."""
    aq = curve[(curve["baseline"] == "always_quiet") & (curve["view"] == view)
               & (curve["slice"] == "all")]
    if aq.empty:
        raise ValueError(f"budget curve has no always_quiet row for view {view!r}")
    r = aq.iloc[0]
    return int(round((r["n_alerts"] - r["true_positives"])
                     / r["false_alarms_per_stock_month"]))


def zero_ties(windows: pd.DataFrame, curve: pd.DataFrame,
              detectors: list[str], view: str) -> pd.DataFrame:
    months = stock_months(curve, view)
    rows = []
    for det in detectors:
        w = windows[windows["detector"] == det]
        if w.empty:
            raise ValueError(f"no windows for detector {det!r}")
        s = w["peak_score"].astype("float64")
        n, n_zero, n_pos = len(s), int((s == 0).sum()), int((s > 0).sum())
        tie_budget = n_pos / months
        c = curve[(curve["baseline"] == det) & (curve["view"] == view)
                  & (curve["slice"] == "all")]
        above = c[c["budget"] >= tie_budget]
        rows.append({
            "detector": det, "view": view, "n_windows": n,
            "n_zero": n_zero, "zero_share": n_zero / n,
            "n_positive_score": n_pos, "positive_share": n_pos / n,
            "n_below_zero": n - n_zero - n_pos,
            "stock_months": months, "tie_budget": tie_budget,
            "budgets_in_tie": ";".join(f"{b:g}" for b in above["budget"]),
            "threshold_in_tie": ";".join(f"{t:g}" for t in above["threshold"]),
            "lift_in_tie": ";".join(f"{x:.4f}" for x in above["lift"]),
            "false_alarms_per_stock_month_in_tie": ";".join(
                f"{x:.2f}" for x in above["false_alarms_per_stock_month"]),
        })
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = load_config()
    k = knobs(cfg)
    src = Path(cfg["paths"]["processed"]) / k["review_dir"]
    windows = pd.read_parquet(src / "windows_same_hour.parquet")
    curve = pd.read_csv(src / "budget_curve.csv")
    table = zero_ties(windows, curve, list(k["detectors"]), k["view"])
    out = Path(args.out or Path(cfg["paths"]["processed"]) / k["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(table.T.to_string(header=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
