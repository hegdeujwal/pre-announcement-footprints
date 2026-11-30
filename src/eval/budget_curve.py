"""Precision and lead time across alert budgets (reviewer items #6, #7).

The paper reports one operating point, 2 alerts per stock-month. This sweeps
the budget (`eval.curve_budgets`) on one detector's prediction frame and, at
each budget, reports per slice:

* precision and lift — the same window scoring as the headline metric
  (`metrics.window_summary`: a positive by its final bar, a quiet window by its
  one bar; ties at the cut admitted together), one threshold per budget shared
  by every slice, and a slice keeping every quiet window as `report` does;
* recall, and false alarms per stock-month (alerted quiet windows / M) — the
  x-axis of a delay / false-alarm curve;
* median lead in trading hours, from the first FLAG in each episode at that
  threshold (`metrics.detection_delays`), as in Table 4.

Pure function of a prediction frame; the budget is passed explicitly rather
than read from config, so the sweep cannot disturb the headline number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.eval.contract import actions_from_scores
from src.eval.metrics import (alert_budget, detection_delays, ticker_months,
                              validate_predictions, window_summary)

SLICES = ("all", "scheduled", "unscheduled")


def budget_curve(name: str, pred: pd.DataFrame, budgets: list[float]) -> pd.DataFrame:
    frame = validate_predictions(pred)
    windows = window_summary(frame)
    sched = frame.drop_duplicates("window_id").set_index("window_id")["is_scheduled"]
    windows["is_scheduled"] = sched.reindex(windows.index).astype("boolean")
    scores = windows["peak_score"].to_numpy(dtype="float64")
    scores = np.where(np.isfinite(scores), scores, -np.inf)
    order = np.sort(scores)[::-1]
    months = ticker_months(frame)
    pos = windows["is_positive"].to_numpy()
    quiet = ~pos
    rows = []
    for b in budgets:
        n = alert_budget(frame, float(b))
        if n <= 0 or n > len(order):
            continue
        threshold = order[n - 1]
        alerted = scores >= threshold
        delays = detection_delays(actions_from_scores(frame, float(threshold)))
        for s in SLICES:
            if s == "all":
                in_pos = pos
                d = delays
            else:
                want = s == "scheduled"
                in_pos = pos & (windows["is_scheduled"].fillna(False).to_numpy() == want)
                d = delays[delays["is_scheduled"].astype(bool) == want]
            keep = in_pos | quiet
            n_alert = int((alerted & keep).sum())
            tp = int((alerted & in_pos).sum())
            base = in_pos.sum() / keep.sum()
            prec = tp / n_alert if n_alert else np.nan
            lead = d["lead_trading_hours"].astype("float64")
            rows.append({"baseline": name, "budget": float(b), "slice": s,
                         "threshold": float(threshold), "n_alerts": n_alert,
                         "true_positives": tp, "precision": prec,
                         "base_rate": base, "lift": prec / base if base else np.nan,
                         "recall": tp / in_pos.sum() if in_pos.sum() else np.nan,
                         "false_alarms_per_stock_month": int((alerted & quiet).sum()) / months,
                         "n_detected": len(lead),
                         "median_lead_trading_h": lead.median() if len(lead) else np.nan})
    return pd.DataFrame(rows)
