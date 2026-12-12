"""The materiality filter against a sector ETF instead of SPY (reviewer item).

The study keeps an event when the stock's move over the 24 hours after t0,
minus SPY's move over the same span, is at least 3% in absolute value. A
reviewer asked whether a sector benchmark would change that set: a bank that
falls 4% on a day banks fell 3% is not news about the bank.

This re-runs `materiality.measure` — the identical function, horizon and
rule — with the benchmark swapped for the stock's SPDR sector ETF, on every
event the study measured (material or not), and counts:

* events material under both, under SPY only, under the sector ETF only;
* the same split scheduled / unscheduled, and per study split.

Sector comes from the SEC SIC code in the cached EDGAR submissions file,
mapped by `eval.sector_benchmark.etf_by_sic_prefix` (longest prefix wins). A
stock with no SIC or no match keeps SPY and is counted. ETF bars are fetched
with the market collector's yfinance settings into `raw_dir` and cached; they
never enter `bars`, whose snapshot is frozen.

`--holdout` (paper review round 3) applies the same swap to the post-study
holdout: every holdout filing that passed every gate but materiality is
re-measured against its sector ETF, and the result is written as a second
holdout events file (`eval.sector_benchmark.holdout_out`) that the reviewer
review reads with `--events`. The original holdout file is never touched.

Usage:
  python -m src.pipeline.sector_benchmark            # fetch (once), measure, report
  python -m src.pipeline.sector_benchmark --holdout  # sector-defined holdout events
"""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path

import pandas as pd

from src.pipeline.materiality import BarSeries, interval_seconds, measure
from src.utils.config import load_config
from src.utils.timeutils import date_str_to_ts, ts_to_dt


def knobs(cfg: dict) -> dict:
    return cfg["eval"]["sector_benchmark"]


def sector_etf(sic: str | None, prefixes: dict[str, str]) -> str | None:
    """Longest SIC prefix in `prefixes`, or None."""
    if not sic:
        return None
    sic = str(sic)
    for n in range(len(sic), 0, -1):
        if sic[:n] in prefixes:
            return prefixes[sic[:n]]
    return None


def company_sic(cik: str, raw_root: str = "data/raw/edgar/data.sec.gov/submissions") -> str | None:
    path = Path(raw_root) / f"CIK{int(cik):010d}.json"
    if not path.exists():
        return None
    return str(json.loads(path.read_text(encoding="utf-8")).get("sic") or "") or None


def fetch_etf_bars(cfg: dict, etfs: list[str]) -> dict[str, BarSeries]:
    """Hourly bars per ETF, cached as parquet in raw_dir; fetched once."""
    import yfinance as yf

    from src.collectors.market import df_to_rows

    k = knobs(cfg)
    interval = cfg["market"]["interval"]
    raw = Path(k["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    out = {}
    for etf in sorted(set(etfs)):
        path = raw / f"{etf}-{interval}.parquet"
        if not path.exists():
            hist = yf.Ticker(etf).history(
                start=ts_to_dt(date_str_to_ts(k["bars_start"])),
                end=ts_to_dt(date_str_to_ts(k["bars_end"])),
                interval=interval, auto_adjust=True)
            rows = df_to_rows(hist, etf, interval)
            if not rows:
                raise SystemExit(f"sector_benchmark: {etf} returned no bars — "
                                 f"refusing to measure against nothing")
            pd.DataFrame(rows).to_parquet(path, index=False)
            time.sleep(float(cfg["market"]["min_interval_s"]))
        df = pd.read_parquet(path)
        # df_to_rows -> (ticker, ts_utc, open, high, low, close, volume, interval)
        cols = list(df.columns)
        ts, o, c = df[cols[1]], df[cols[2]], df[cols[5]]
        out[etf] = BarSeries(list(zip(ts.astype(int), o.astype(float), c.astype(float))),
                             interval_seconds(interval))
    return out


def stock_series(conn, ticker: str, interval: str) -> BarSeries | None:
    rows = conn.execute("SELECT ts_utc, open, close FROM bars WHERE ticker = ? "
                        "AND interval = ? ORDER BY ts_utc", (ticker, interval)).fetchall()
    return BarSeries([tuple(r) for r in rows], interval_seconds(interval)) if rows else None


def run(cfg: dict, conn) -> pd.DataFrame:
    k = knobs(cfg)
    interval = cfg["market"]["interval"]
    cut = float(cfg["materiality"]["min_abs_return"])
    comps = conn.execute("SELECT ticker, cik FROM companies WHERE in_universe = 1").fetchall()
    etf_of = {t: sector_etf(company_sic(cik), k["etf_by_sic_prefix"]) for t, cik in comps}
    etfs = fetch_etf_bars(cfg, [e for e in etf_of.values() if e])
    spy = cfg["market"]["benchmark"]
    events = pd.read_sql(
        "SELECT event_id, ticker, t0_utc, is_scheduled, abs_return, is_material, "
        "exclude_reason FROM events WHERE abs_return IS NOT NULL", conn)
    rows = []
    for ticker, g in events.groupby("ticker"):
        s = stock_series(conn, ticker, interval)
        bench = stock_series(conn, spy, interval)
        etf = etf_of.get(ticker)
        for r in g.itertuples():
            spy_move = measure(cfg, {ticker: s, spy: bench}, ticker, int(r.t0_utc))
            row = {"event_id": r.event_id, "ticker": ticker, "t0_utc": int(r.t0_utc),
                   "is_scheduled": bool(r.is_scheduled), "etf": etf or spy,
                   "spy_rel": spy_move.adjusted,
                   "stored_abs_return": r.abs_return}
            if etf:
                c2 = copy.deepcopy(cfg)
                c2["market"]["benchmark"] = etf
                m = measure(c2, {ticker: s, etf: etfs[etf]}, ticker, int(r.t0_utc))
                row["sector_rel"] = m.adjusted if m.benchmark_applied else None
            else:
                row["sector_rel"] = spy_move.adjusted
            rows.append(row)
    out = pd.DataFrame(rows)
    out["material_spy"] = out["spy_rel"].abs() >= cut
    out["material_sector"] = out["sector_rel"].abs() >= cut
    return out


def summary(out: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in (("all", out), ("scheduled", out[out.is_scheduled]),
                    ("unscheduled", out[~out.is_scheduled])):
        g = g.dropna(subset=["sector_rel"])
        both = int((g.material_spy & g.material_sector).sum())
        spy_only = int((g.material_spy & ~g.material_sector).sum())
        sec_only = int((~g.material_spy & g.material_sector).sum())
        n_spy = both + spy_only
        rows.append({"slice": name, "measured": len(g), "material_spy": n_spy,
                     "material_sector": both + sec_only, "both": both,
                     "spy_only": spy_only, "sector_only": sec_only,
                     "changed": spy_only + sec_only,
                     "changed_share_of_spy_material": (spy_only + sec_only) / n_spy
                     if n_spy else float("nan")})
    return pd.DataFrame(rows)


def holdout_events(cfg: dict, conn) -> pd.DataFrame:
    """The holdout events file with materiality measured against the sector ETF.

    Only the materiality gate changes. A filing excluded by any other gate
    (items, coverage, no post-t0 bar) keeps its verdict; a filing that reached
    the materiality test is re-measured with the identical `measure` call and
    the benchmark swapped, exactly as `run` does for the study's events.
    """
    from src.pipeline import holdout as H

    k = knobs(cfg)
    interval = cfg["market"]["interval"]
    cut = float(cfg["materiality"]["min_abs_return"])
    spy = cfg["market"]["benchmark"]
    events = pd.read_parquet(H.out_path(cfg))
    comps = dict(conn.execute("SELECT ticker, cik FROM companies WHERE in_universe = 1").fetchall())
    etf_of = {t: sector_etf(company_sic(cik), k["etf_by_sic_prefix"]) for t, cik in comps.items()}
    etfs = fetch_etf_bars(cfg, [e for e in etf_of.values() if e])
    out = events.copy()
    out["benchmark"] = None
    measured = out["exclude_reason"].isna() | (out["exclude_reason"] == "immaterial")
    for ticker, g in out[measured].groupby("ticker"):
        s = stock_series(conn, ticker, interval)
        etf = etf_of.get(ticker)
        bench, name = (etfs[etf], etf) if etf else (stock_series(conn, spy, interval), spy)
        c2 = copy.deepcopy(cfg)
        c2["market"]["benchmark"] = name
        for i, r in g.iterrows():
            m = measure(c2, {ticker: s, name: bench}, ticker, int(r["t0_utc"]))
            if m.reason or not m.benchmark_applied:
                reason, abs_ret, material = m.reason or "no_benchmark", None, 0
            else:
                abs_ret = abs(m.adjusted)
                material = int(abs_ret >= cut)
                reason = None if material else "immaterial"
            out.loc[i, ["abs_return", "is_material", "usable", "exclude_reason", "benchmark"]] = [
                abs_ret, material, int(reason is None), reason, name]
    if not out["usable"].any():
        raise SystemExit("sector holdout: no usable event — refusing to write an empty set")
    return out


def holdout_summary(spy: pd.DataFrame, sector: pd.DataFrame) -> pd.DataFrame:
    a = spy.set_index("event_id")["usable"].astype(bool)
    b = sector.set_index("event_id")["usable"].astype(bool).reindex(a.index)
    sched = spy.set_index("event_id")["is_scheduled"].astype(bool)
    rows = []
    for name, keep in (("all", a.index == a.index), ("scheduled", sched.to_numpy()),
                       ("unscheduled", ~sched.to_numpy())):
        x, y = a[keep], b[keep]
        rows.append({"slice": name, "usable_spy": int(x.sum()), "usable_sector": int(y.sum()),
                     "both": int((x & y).sum()), "spy_only": int((x & ~y).sum()),
                     "sector_only": int((~x & y).sum())})
    return pd.DataFrame(rows)


def main() -> None:
    import argparse

    from src import db

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", action="store_true",
                    help="write the sector-defined holdout events file instead")
    args = ap.parse_args()
    cfg = load_config()
    conn = db.get_conn(cfg["paths"]["db"])
    if args.holdout:
        from src.pipeline import holdout as H
        out = holdout_events(cfg, conn)
        dest = Path(cfg["paths"]["processed"]) / knobs(cfg)["holdout_out"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(dest, index=False)
        s = holdout_summary(pd.read_parquet(H.out_path(cfg)), out)
        s.to_csv(dest.with_name("sector_holdout_summary.csv"), index=False)
        print(s.to_string(index=False))
        print(f"wrote {dest}")
        return
    out = run(cfg, conn)
    dest = Path(cfg["paths"]["processed"]) / "reviewer"
    dest.mkdir(parents=True, exist_ok=True)
    out.to_parquet(dest / "sector_benchmark_events.parquet", index=False)
    s = summary(out)
    s.to_csv(dest / "sector_benchmark.csv", index=False)
    stored_ok = (out["spy_rel"] - out["stored_abs_return"].where(
        out["spy_rel"] >= 0, -out["stored_abs_return"])).abs().max()
    print(f"universe stocks on SPY (no sector): {(out.etf == cfg['market']['benchmark']).groupby(out.ticker).first().sum()}")
    print(f"max |SPY-relative re-measure - stored|: {stored_ok:.2e}")
    print(out.groupby("etf").size().to_string())
    print(s.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
