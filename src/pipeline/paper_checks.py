"""Paper fact checks, round 2 — four numbers the paper states, recomputed.

1. **Split boundaries.** The dates the temporal split actually used, from
   `split.boundaries` and the values stamped in `meta`, with event counts.
2. **News-match rate.** The share of filings whose t0 came from a news
   article, over (a) every in-universe filing in the window, the population
   the three-hour lookback was chosen on, and (b) the usable material events
   the study evaluates, split scheduled / unscheduled.
3. **Hourly-to-daily volume.** Per stock-session, the hourly bars' volume
   summed and divided by the same vendor's daily bar, over the study window.
4. **Closing auction.** Whether the vendor's last bar (15:30-16:00 ET) holds
   the closing auction. On index-rebalance days the auction is several times
   its usual size: if the last bar held it, the last bar's share of daily
   volume would jump; if not, the hourly bars' coverage of the day would drop
   instead. A second view sets the gap (daily minus hourly) for the universe's
   Nasdaq stocks against Nasdaq's published Closing Cross total for one day.

Read-only. Study window, in-universe stocks, the frozen snapshot.

Usage:
  python -m src.pipeline.paper_checks
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from src import db
from src.pipeline import split as S
from src.pipeline import t0 as T0
from src.utils.config import load_config
from src.utils.timeutils import date_str_to_ts, get_market_calendar, ts_to_iso

log = logging.getLogger(__name__)
HOUR_S = 3600


def knobs(cfg: dict) -> dict:
    return cfg["eval"]["paper_checks"]


def split_table(cfg: dict, conn) -> pd.DataFrame:
    """Boundaries from config and from `meta`, with what falls in each split."""
    train_end, val_end = S.boundaries(cfg)
    stamped = {S.TRAIN: db.get_meta(conn, S.META_TRAIN_END),
               S.VAL: db.get_meta(conn, S.META_VAL_END)}
    rows = []
    for name, c in S.counts(cfg, conn).items():
        end = min(c["end"], date_str_to_ts(cfg["study_window"]["end"]))
        rows.append({"split": name, "start_utc": ts_to_iso(c["start"]),
                     "end_utc": ts_to_iso(end),
                     "end_stamped_in_meta": (ts_to_iso(int(stamped[name]))
                                             if stamped.get(name) else ""),
                     "usable_events": c["events"], "bars": c["bars"],
                     "base_rate": round(c["base_rate"], 6)})
    return pd.DataFrame(rows)


def _median(values: list[float]) -> float:
    return float(pd.Series(values).median()) if values else float("nan")


def news_match_table(cfg: dict, conn) -> pd.DataFrame:
    """Match rate and median gap over the two populations the paper names."""
    rows = []
    matches = T0.match_all(cfg, conn)
    gaps = [m.gap_hours for m in matches if m.source == "news"]
    rows.append({"population": "in-universe filings (lookback chosen on)",
                 "kind": "all", "n": len(matches), "matched": len(gaps),
                 "median_gap_h": _median(gaps)})
    ev = pd.read_sql("SELECT is_scheduled, t0_source, t0_filing_utc, "
                     "t0_news_utc FROM events WHERE usable = 1", conn)
    for kind, part in (("all", ev), ("scheduled", ev[ev.is_scheduled == 1]),
                       ("unscheduled", ev[ev.is_scheduled != 1])):
        hit = part[part.t0_source == "news"]
        rows.append({"population": "usable material events", "kind": kind,
                     "n": len(part), "matched": len(hit),
                     "median_gap_h": _median(list(
                         (hit.t0_filing_utc - hit.t0_news_utc) / HOUR_S))})
    out = pd.DataFrame(rows)
    out["match_rate"] = (out.matched / out.n).round(4)
    out["median_gap_h"] = out.median_gap_h.round(2)
    out["lookback_h"] = cfg["news"]["t0_lookback_hours"]
    return out


def session_volumes(cfg: dict, conn) -> pd.DataFrame:
    """One row per (ticker, session): hourly sum, last bar, daily, bar count."""
    lo = date_str_to_ts(cfg["study_window"]["start"])
    hi = date_str_to_ts(cfg["study_window"]["end"])
    uni = "(SELECT ticker FROM companies WHERE in_universe = 1)"
    q = (f"SELECT b.ticker, b.ts_utc, b.volume FROM bars b WHERE b.interval = ? "
         f"AND b.ts_utc >= ? AND b.ts_utc < ? AND b.ticker IN {uni}")
    hourly = pd.read_sql(q, conn, params=(cfg["market"]["interval"], lo, hi))
    daily = pd.read_sql(q, conn, params=("1d", lo - 86400, hi))
    tz = get_market_calendar(cfg["market"]["calendar"]).tz
    for f in (hourly, daily):
        t = pd.to_datetime(f.ts_utc, unit="s", utc=True).dt.tz_convert(tz)
        f["session"] = t.dt.strftime("%Y-%m-%d")
        f["hm"] = t.dt.strftime("%H:%M")
    return summarise_sessions(hourly, daily, knobs(cfg)["last_bar_et"])


def summarise_sessions(hourly: pd.DataFrame, daily: pd.DataFrame,
                       last_bar_et: str) -> pd.DataFrame:
    """Join hourly and daily volume per (ticker, session). Pure; tested."""
    g = hourly.groupby(["ticker", "session"])["volume"]
    out = pd.DataFrame({"hourly": g.sum(), "bars": g.size()})
    last = (hourly[hourly.hm == last_bar_et]
            .set_index(["ticker", "session"])["volume"].rename("last_bar"))
    d = daily.set_index(["ticker", "session"])["volume"].rename("daily")
    out = out.join(last).join(d, how="inner")
    out = out[out.daily > 0].reset_index()
    out["hourly_to_daily"] = out.hourly / out.daily
    out["last_to_daily"] = out.last_bar / out.daily
    return out


def ratio_table(sess: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Distribution of the hourly-to-daily ratio, all sessions and by split."""
    train_end, val_end = S.boundaries(cfg)
    # Via a Timedelta, not astype("int64"): pandas 3 may parse date strings at
    # second resolution, so a fixed // 10**9 would not give seconds.
    day_ts = ((pd.to_datetime(sess.session) - pd.Timestamp("1970-01-01"))
              // pd.Timedelta(seconds=1))
    part = pd.Series(S.TEST, index=sess.index)
    part[day_ts < val_end] = S.VAL
    part[day_ts < train_end] = S.TRAIN
    rows = []
    for name, x in [("all", sess)] + [(p, sess[part == p])
                                       for p in (S.TRAIN, S.VAL, S.TEST)]:
        r = x.hourly_to_daily
        rows.append({"sessions_scope": name, "stock_sessions": len(x),
                     "stocks": x.ticker.nunique(),
                     "trading_days": x.session.nunique(),
                     **{k: round(float(r.quantile(q)), 4) for k, q in
                        (("p01", .01), ("p25", .25), ("median", .5),
                         ("p75", .75), ("p99", .99))}})
    return pd.DataFrame(rows)


def auction_table(sess: pd.DataFrame, cfg: dict,
                  exchange_of: dict[str, str]) -> pd.DataFrame:
    """The closing-auction test: rebalance days against ordinary full days."""
    k = knobs(cfg)
    full = sess[sess.bars == k["full_session_bars"]]
    rebal = k["rebalance_days"]
    rows = []

    def row(label, kind, x, note=""):
        rows.append({"view": "median share of daily volume", "day": label,
                     "kind": kind, "stock_sessions": len(x),
                     "hourly_to_daily": round(float(x.hourly_to_daily.median()), 4),
                     "last_bar_to_daily": round(float(x.last_to_daily.median()), 4),
                     "note": note})

    row("ordinary full sessions", "baseline", full[~full.session.isin(rebal)])
    for day, what in rebal.items():
        row(day, "rebalance", full[full.session == day], what)

    pub = k["published_auction"]
    nas = full[full.ticker.map(exchange_of) == pub["exchange"]]

    def totals(days):
        x = nas[nas.session.isin(days)].groupby("session")[
            ["daily", "hourly", "last_bar"]].sum()
        return x.mean() if len(x) else None

    base, day = totals(pub["baseline_days"]), totals([pub["date"]])
    if base is not None and day is not None:
        gap_jump = (day.daily - day.hourly) - (base.daily - base.hourly)
        last_jump = day.last_bar - base.last_bar
        rows.append({
            "view": f"{pub['exchange']}-listed universe stocks, total shares",
            "day": pub["date"], "kind": "published auction",
            "stock_sessions": int((nas.session == pub["date"]).sum()),
            "gap_increase_shares": int(gap_jump),
            "last_bar_increase_shares": int(last_jump),
            "published_cross_shares": int(pub["shares"]),
            "gap_increase_to_published": round(gap_jump / pub["shares"], 4),
            "note": f"baseline = mean of {', '.join(pub['baseline_days'])}; "
                    f"published total covers all {pub['exchange']}-listed "
                    f"securities. Source: {pub['source']}"})
    return pd.DataFrame(rows)


def run(cfg: dict) -> dict[str, pd.DataFrame]:
    conn = db.get_conn(cfg["paths"]["db"], readonly=True)
    try:
        sess = session_volumes(cfg, conn)
        if sess.empty:
            raise SystemExit("paper checks: no stock-sessions with both hourly "
                             "and daily bars in the study window")
        exchange_of = dict(conn.execute(
            "SELECT ticker, exchange FROM companies WHERE in_universe = 1"))
        out = {"split_boundaries": split_table(cfg, conn),
               "news_match": news_match_table(cfg, conn),
               "hourly_daily_ratio": ratio_table(sess, cfg),
               "closing_auction": auction_table(sess, cfg, exchange_of)}
    finally:
        conn.close()
    dst = Path(cfg["paths"]["processed"]) / knobs(cfg)["out_dir"]
    dst.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(dst / f"{name}.csv", index=False)
        log.info("wrote %s (%d rows)", dst / f"{name}.csv", len(df))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    for name, df in run(load_config()).items():
        print(f"\n=== {name} ===")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
