"""CUSUM zero-tie check (paper §6.4): zero share and the tie budget."""

import pandas as pd
import pytest

from src.eval.cusum_ties import stock_months, zero_ties


def curve(rows):
    cols = ["baseline", "budget", "slice", "threshold", "n_alerts",
            "true_positives", "lift", "false_alarms_per_stock_month", "view"]
    return pd.DataFrame(rows, columns=cols)


def test_stock_months_read_back_from_always_quiet():
    # 10 windows, 2 positive -> 8 quiet; 8 quiet / 4 per month = 2 stock-months
    c = curve([["always_quiet", 1.0, "all", 0.0, 10, 2, 1.0, 4.0, "closing_bar"]])
    assert stock_months(c, "closing_bar") == 2
    with pytest.raises(ValueError):
        stock_months(c, "all_hours")


def test_zero_share_and_tie_budget():
    scores = [0.0] * 6 + [0.5, 1.0, 2.0] + [-1.0]  # 6 zero, 3 above, 1 sentinel
    w = pd.DataFrame({"detector": "cusum", "peak_score": scores})
    c = curve([["always_quiet", 1.0, "all", 0.0, 10, 2, 1.0, 4.0, "closing_bar"],
               ["cusum", 1.0, "all", 0.5, 2, 1, 2.0, 0.5, "closing_bar"],
               ["cusum", 2.0, "all", 0.0, 9, 2, 1.0, 3.5, "closing_bar"]])
    r = zero_ties(w, c, ["cusum"], "closing_bar").iloc[0]
    assert r["zero_share"] == 0.6 and r["n_below_zero"] == 1
    assert r["stock_months"] == 2 and r["tie_budget"] == 1.5
    assert r["budgets_in_tie"] == "2" and r["threshold_in_tie"] == "0"
    with pytest.raises(ValueError):
        zero_ties(w, c, ["missing"], "closing_bar")
