"""Paper fact checks, round 2: the session join and the closing-auction test."""

import copy

import pandas as pd
import pytest

from src.pipeline import paper_checks as P
from src.utils.config import load_config

HMS = ["09:30", "10:30", "11:30", "12:30", "13:30", "14:30", "15:30"]


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config())
    c["eval"]["paper_checks"].update(
        rebalance_days={"2026-06-26": "test rebalance"},
        published_auction={"date": "2026-06-26", "exchange": "Nasdaq",
                           "shares": 1000, "source": "test",
                           "baseline_days": ["2026-06-25"]})
    return c


def frames(auction_in_last_bar: bool):
    """Two stocks, an ordinary day and a rebalance day with a 900-share cross.

    Every hourly bar is 10 shares. The daily bar always holds the auction (100
    shares on the ordinary day, 1,000 on the rebalance day); the last hourly
    bar holds it too only when `auction_in_last_bar`.
    """
    hourly, daily = [], []
    for t in ("AAA", "BBB"):
        for day, cross in (("2026-06-25", 100), ("2026-06-26", 1000)):
            for hm in HMS:
                v = 10 + (cross if auction_in_last_bar and hm == "15:30" else 0)
                hourly.append({"ticker": t, "session": day, "hm": hm, "volume": v})
            daily.append({"ticker": t, "session": day, "hm": "00:00",
                          "volume": 70 + cross})
    return pd.DataFrame(hourly), pd.DataFrame(daily)


def test_summarise_sessions_joins_sum_last_bar_and_daily():
    h, d = frames(auction_in_last_bar=False)
    s = P.summarise_sessions(h, d, "15:30")
    row = s[(s.ticker == "AAA") & (s.session == "2026-06-25")].iloc[0]
    assert (row.hourly, row.bars, row.last_bar, row.daily) == (70, 7, 10, 170)
    assert row.hourly_to_daily == pytest.approx(70 / 170)


def test_auction_outside_the_bars_shows_as_a_coverage_drop(cfg):
    s = P.summarise_sessions(*frames(auction_in_last_bar=False), "15:30")
    t = P.auction_table(s, cfg, {"AAA": "Nasdaq", "BBB": "NYSE"}).set_index("kind")
    assert t.loc["rebalance", "hourly_to_daily"] < t.loc["baseline", "hourly_to_daily"]
    assert t.loc["rebalance", "last_bar_to_daily"] < t.loc["baseline", "last_bar_to_daily"]
    pub = t.loc["published auction"]
    assert pub.gap_increase_shares == 900       # AAA only: the Nasdaq stock
    assert pub.last_bar_increase_shares == 0


def test_auction_inside_the_last_bar_shows_as_a_last_bar_jump(cfg):
    s = P.summarise_sessions(*frames(auction_in_last_bar=True), "15:30")
    t = P.auction_table(s, cfg, {"AAA": "Nasdaq", "BBB": "Nasdaq"}).set_index("kind")
    assert t.loc["rebalance", "last_bar_to_daily"] > t.loc["baseline", "last_bar_to_daily"]
    assert t.loc["published auction", "gap_increase_shares"] == 0
