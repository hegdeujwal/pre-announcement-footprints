"""Data loading for the dashboard. Every read is cached; none of it writes.

The dashboard is a READER. It opens the database read-only and never calls a
collector, so it cannot move the frozen snapshot, spend an API quota, or touch
the sealed test split by accident. The one exception is in `screens.py`, not
here: a filing summary is generated when a user clicks for it, and is written
to its own file under data/summaries, never to the database.

Timestamps come out of here as UTC epoch integers, exactly as they are stored.
Formatting — and the timezone label that `UI-context.md` rule 7 requires on
every displayed time — happens at the point of display, never here.
"""
from __future__ import annotations

import json
import re
from contextlib import closing
from pathlib import Path

import pandas as pd
import streamlit as st

from src import db
from src.live.incidents import in_incident, incident_ranges
from src.utils.config import load_config
from src.utils.timeutils import bar_positions

REPO = Path(__file__).resolve().parents[1]
ALERT_LOG = REPO / "live-log" / "alerts.csv"
OUTCOME_LOG = REPO / "live-log" / "outcomes.csv"
QUARANTINE_LOG = REPO / "live-log" / "quarantine.csv"
EXCERPT_LOG = REPO / "live-log" / "filing_excerpts.csv"


@st.cache_data(ttl=300, show_spinner=False)
def config() -> dict:
    return load_config()


def _conn():
    """Read-only connection, wrapped so `with` actually CLOSES it.

    Not cached: SQLite connections are not shareable across Streamlit's script
    reruns, and reopening costs microseconds. `closing` is the point — a bare
    `with sqlite3.connect(...)` commits or rolls back and leaves the handle
    open, so every cached read here leaked one for the life of the session.

    Call `db_present()` first. `get_conn(readonly=True)` raises rather than
    fabricating an empty database, which is the right behaviour and the reason
    every reader below asks before it opens.
    """
    return closing(db.get_conn(config()["paths"]["db"], readonly=True))


def db_present() -> bool:
    """Is there a database to read at all?

    A MISSING DATABASE IS AN ORDINARY STATE HERE, not a failure. The database
    is gitignored and about a gigabyte of rebuildable cache; `live-log/
    alerts.csv` is committed and is the durable record. So a fresh clone — an
    examiner, a second machine — has the evidence file and nothing beside it.

    Every read below asks this before opening a connection. It used not to,
    and the consequence was worse than a missing chart: `budget_line` runs
    before routing, so a fresh clone met a raw `FileNotFoundError` traceback on
    every screen, including *Today's alerts*, which needs nothing but the CSV.
    An empty frame and a screen that says what is missing is the honest answer;
    a stack trace is not.
    """
    return Path(config()["paths"]["db"]).exists()


def window_hours() -> int:
    """The outcome window, in WALL-CLOCK hours, from config.

    Wall-clock, not trading hours: a company can file overnight or at a
    weekend, so "did a filing follow within two days" is a question about
    elapsed time. `src.live.outcomes` reasons about it the same way and two
    captions on these screens used to call it "48 trading hours", which is a
    different quantity — roughly seven days rather than two.
    """
    return int((config().get("live") or {}).get("outcome_window_hours", 48))


@st.cache_data(ttl=300, show_spinner=False)
def answerable_edge() -> int | None:
    """The newest instant at which an alert's window can close and be graded.

    The same edge `src.live.outcomes.backfill` uses: the newest filing
    acceptance time held locally, pulled back by `news.t0_lookback_hours`
    because t₀ is min(acceptance, earliest news) and so can be earlier than the
    acceptance time the horizon is measured on. An alert whose window closes at
    or before this could have been answered; one whose window closes after it
    genuinely cannot be, yet.

    Returns None when there is no database, or no filing in it — in which case
    nothing can be graded and no alert should be described as "still open".
    """
    if not db_present():
        return None
    with _conn() as conn:
        row = conn.execute("SELECT MAX(acceptance_utc) FROM filings "
                           "WHERE acceptance_utc IS NOT NULL").fetchone()
    if row is None or row[0] is None:
        return None
    lookback = int((config().get("news") or {}).get("t0_lookback_hours", 0))
    return int(row[0]) - lookback * 3600


# --------------------------------------------------------------------------
# alerts
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def alerts() -> pd.DataFrame:
    """The live alert log, with its features unpacked into columns.

    Read from the CSV in git rather than the database on purpose: that file is
    the durable, append-only record the monitor commits after every run, and
    the local database may be a rebuild that never saw those rows.
    """
    if not ALERT_LOG.exists():
        return pd.DataFrame()
    df = pd.read_csv(ALERT_LOG)
    if df.empty:
        return df

    feats = df["features"].map(lambda s: json.loads(s) if isinstance(s, str) else {})
    for col in sorted({k for d in feats for k in d}):
        df[col] = feats.map(lambda d, c=col: d.get(c))
    df["episode_start"] = episode_starts(df)
    df["incident"] = in_incident(config(), df["ts_utc"], df["raised_utc"])
    return df.sort_values("ts_utc", ascending=False).reset_index(drop=True)


def _bar_seconds(interval: str) -> int:
    """'60m' -> 3600. The bar grid the horizon is counted on."""
    units = {"m": 60, "h": 3600, "d": 86400}
    return int(interval[:-1]) * units[interval[-1]]


def episode_starts(df: pd.DataFrame) -> pd.Series:
    """True where an alert opens a new episode; False for a repeat inside one.

    The monitor logs every bar a detector fires on, so a stock that stays
    elevated for a day writes seven alerts. The offline evaluation allows at
    most ONE flag per `decision.horizon_hours`-bar window, and the alert
    budget is counted the same way. So: per (detector, ticker), an alert
    starts an episode, and the next `horizon` bars on that stock are repeats
    of it; the first alert after that starts the next one. Bars, not hours —
    a session is 6.5 hours and seven bars.

    Measured 2026-10-07: 71% of the live log was repeats, which is how a
    detector spending ~80 new flags a day looked like ~300 rows a day.
    """
    out = pd.Series(False, index=df.index)
    if df.empty:
        return out
    cfg = config()
    horizon = int(cfg["decision"]["horizon_hours"])
    pos = pd.Series(bar_positions(df["ts_utc"].to_numpy(),
                                  _bar_seconds(cfg["market"]["interval"])),
                    index=df.index)
    for _, idx in df.groupby(["detector", "ticker"]).groups.items():
        last = None
        for i in pos.loc[idx].sort_values().index:
            if last is None or pos[i] - last >= horizon:
                out[i] = True
                last = pos[i]
    return out


def incidents() -> list[dict]:
    """The recorded data incidents, for captions. From config, never retyped."""
    return [{"label": inc["label"], "reason": inc["reason"]}
            for inc in incident_ranges(config())]


@st.cache_data(ttl=300, show_spinner=False)
def quarantine() -> pd.DataFrame:
    """Sessions the live volume check removed instead of scoring."""
    if not QUARANTINE_LOG.exists():
        return pd.DataFrame()
    return pd.read_csv(QUARANTINE_LOG)


_OUTCOME_COLS = ["alert_id", "checked_utc", "filed", "accession_no",
                 "item_code", "t0_utc", "lead_trading_h",
                 "filed_scheduled", "filed_unscheduled"]


def _db_outcomes() -> pd.DataFrame:
    """Outcome rows in the local database, or an empty frame if there is none.

    The `try` wraps the `with` rather than sitting inside it, so a missing or
    unreadable database file — the error that actually happens here — is
    caught while opening, not missed.
    """
    if not db_present():
        return pd.DataFrame(columns=_OUTCOME_COLS)
    try:
        with _conn() as conn:
            # SELECT * and reindex: a database opened read-only is never
            # migrated, so an older one lacks the two kind columns.
            return pd.read_sql_query("SELECT * FROM alert_outcomes",
                                     conn).reindex(columns=_OUTCOME_COLS)
    except Exception:
        return pd.DataFrame(columns=_OUTCOME_COLS)


@st.cache_data(ttl=300, show_spinner=False)
def outcomes() -> pd.DataFrame:
    """Graded outcomes: did a filing follow within the window?

    Two sources, in order. **`live-log/outcomes.csv` first** — the grades the
    scheduled job worked out and committed beside the alert log, so every
    clone sees the same answers whatever its own database holds. Then any
    outcome in the local database that the file does not have yet (graded here
    with `python -m src.live.outcomes` since the last committed run). Both are
    first-write-wins, so where they overlap they agree on the answer; the file
    wins because it is the durable record.

    `filed` is 1 filed, 0 did not, and MISSING for an alert with no outcome on
    record at all. Counting a missing row as a miss would understate the hit
    rate; `outcome_state` below separates "not answerable yet" from "nobody
    has graded it".

    The empty frame carries the full column list, so a caller that merges on
    it gets the same shape either way.
    """
    frames = []
    if OUTCOME_LOG.exists():
        try:
            frames.append(pd.read_csv(OUTCOME_LOG,
                                      dtype={"accession_no": "string",
                                             "item_code": "string"}))
        except Exception:
            pass
    frames.append(_db_outcomes())
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=_OUTCOME_COLS)
    merged = pd.concat([f.reindex(columns=_OUTCOME_COLS) for f in frames],
                       ignore_index=True)
    return merged.drop_duplicates("alert_id", keep="first")[_OUTCOME_COLS]


#: The four states an alert can be in, and the words each gets on screen.
#:
#: The design was three: filed, not filed, and not answerable yet. A fourth
#: arrived silently and was collapsed into the third. The committed CSV and the
#: local database are SEPARATE records — the CSV is the durable one and the
#: database is a rebuildable cache — so an alert can be in the log with no
#: outcome row beside it, long after its window closed. Calling that "the
#: window has not closed" is false, and it hides that the hit rate's
#: denominator is a small fraction of the alerts that could be graded.
OUTCOME_WORDS = {
    "filed": "8-K followed",
    "none": "no 8-K in window",
    "open": "window still open",
    "unscored": "not scored — no outcome on record",
}


def _outcome_states(df: pd.DataFrame) -> pd.Series:
    """Which of the four states each alert is in, derived from the DATA.

    Derived from the alert's own timestamp against the answerable edge, not
    from whether the join found a row. The join can only ever say "there is no
    outcome here", which is a statement about this database rather than about
    the alert.
    """
    filed = (df["filed"] if "filed" in df
             else pd.Series(float("nan"), index=df.index, dtype="float64"))
    state = pd.Series("unscored", index=df.index, dtype="object")
    state[filed == 1] = "filed"
    state[filed == 0] = "none"

    edge = answerable_edge()
    if edge is not None:
        closes = df["ts_utc"].astype("int64") + window_hours() * 3600
        state[filed.isna() & (closes > edge)] = "open"
    return state


@st.cache_data(ttl=300, show_spinner=False)
def alerts_with_outcomes() -> pd.DataFrame:
    a, o = alerts(), outcomes()
    if a.empty:
        return a
    merged = a.merge(o, on="alert_id", how="left", suffixes=("", "_outcome"))
    merged["outcome_state"] = _outcome_states(merged)
    return merged


def coverage() -> dict:
    """How much of the committed log this database can actually say anything about.

    Surfaced on screen rather than left for a reader to infer from a
    denominator. The two records disagree by construction — the CSV is
    append-only and committed on every run, the database is a cache that may
    have been rebuilt since — and the size of the disagreement is the honest
    context for every rate on the live screen.
    """
    df = alerts_with_outcomes()
    if df.empty:
        return {"logged": 0, "graded": 0, "open": 0, "unscored": 0,
                "answerable": 0, "incident": 0}
    incident = int(df["incident"].sum()) if "incident" in df else 0
    logged = len(df)
    df = counted(df)
    state = df["outcome_state"]
    return {
        "logged": logged,
        # Logged, and kept in the log, but outside every rate below.
        "incident": incident,
        "graded": int(state.isin(("filed", "none")).sum()),
        "open": int((state == "open").sum()),
        "unscored": int((state == "unscored").sum()),
        # Every alert whose window has closed — graded or not. The denominator
        # the hit rate WOULD have if this database held every outcome.
        "answerable": int((state != "open").sum()),
    }


def counted(df: pd.DataFrame) -> pd.DataFrame:
    """Rows a rate may count: everything outside a recorded data incident."""
    return df[~df["incident"]] if "incident" in df else df


def hit_rate(df: pd.DataFrame) -> tuple[int, int, float | None]:
    """(resolved, filed, rate) over alerts whose window has actually closed.

    Pending alerts are excluded from BOTH numerator and denominator, which is
    the only way the figure means "of the ones we can grade, how many were
    right" rather than drifting with how recently the monitor last ran.
    """
    if df.empty or "filed" not in df:
        return 0, 0, None
    df = counted(df)
    resolved = df[df["filed"].notna()]
    if resolved.empty:
        return 0, 0, None
    filed = int((resolved["filed"] == 1).sum())
    return len(resolved), filed, filed / len(resolved)


def _is_scheduled(item_code, codes: set[str]) -> bool:
    """Did this 8-K carry a scheduled item code?

    `item_code` is the comma-joined list of every item on the filing, so a
    filing carrying 2.02 alongside three others is still scheduled: the results
    announcement had a date published weeks in advance, and a run-up before one
    is exactly the easy half rule 7 refuses to pool. Codes are compared as
    STRINGS — 1.10 and 1.1 are different item codes and a float destroys that.
    """
    if not isinstance(item_code, str):
        return False
    return any(part.strip() in codes for part in item_code.split(","))


def split_hit_rates(df: pd.DataFrame) -> dict:
    """The live hit rate, split scheduled vs unscheduled. AGENTS rule 7.

    A pooled figure is not allowed anywhere in this project, and the live
    screen is no exception: of the alerts graded so far, most of the hits are
    results announcements, whose dates were published weeks ahead. Pooling lets
    that easy half carry the headline — the pooled rate is more than double the
    unscheduled one — and the unscheduled number is the one the project exists
    to produce.

    The denominator is the same for both: every alert whose outcome is known.
    An alert that was followed by nothing is a miss on both sides, and there is
    no event to attach a slice to, so splitting the denominator would mean
    inventing one. What is split is the numerator, which is what "of the alerts
    we graded, how many anticipated an unscheduled disclosure" asks.
    """
    resolved, filed, rate = hit_rate(df)
    out = {"resolved": resolved, "filed": filed, "pooled": rate,
           "scheduled": 0, "scheduled_rate": None,
           "unscheduled": 0, "unscheduled_rate": None}
    if not resolved:
        return out

    # The grader's own answer, when it gave one: did an 8-K of each kind
    # follow ANYWHERE in the window (`live.outcomes.kinds_followed`) — the
    # same columns `live_vs_chance` reads, so the two cannot disagree. A
    # routine filing (excluded items only) counts in neither slice. The two
    # slices can overlap, so they need not add up to the pooled rate.
    graded = counted(df)
    graded = graded[graded["filed"].notna()]
    if "filed_unscheduled" in graded and graded["filed_unscheduled"].notna().all():
        sched = int(graded["filed_scheduled"].sum())
        unsched = int(graded["filed_unscheduled"].sum())
        out.update(scheduled=sched, scheduled_rate=sched / resolved,
                   unscheduled=unsched, unscheduled_rate=unsched / resolved)
        return out
    if "item_code" not in df:
        return out

    codes = {str(c) for c in config()["items"]["scheduled"]}
    hits = counted(df)
    hits = hits[hits["filed"] == 1]
    # Summed as Python bools: on an empty frame pandas' `.sum()` of the
    # mapped string column returns '' rather than 0.
    scheduled = sum(bool(_is_scheduled(c, codes)) for c in hits["item_code"])
    out.update(scheduled=scheduled, scheduled_rate=scheduled / resolved,
               unscheduled=filed - scheduled,
               unscheduled_rate=(filed - scheduled) / resolved)
    return out


def outcome_slice(df: pd.DataFrame) -> pd.Series:
    """Per-alert: was the 8-K that followed scheduled, unscheduled, or none?"""
    codes = {str(c) for c in config()["items"]["scheduled"]}
    item = (df["item_code"] if "item_code" in df
            else pd.Series(None, index=df.index, dtype="object"))
    return pd.Series(
        [("scheduled" if _is_scheduled(c, codes) else "unscheduled")
         if isinstance(c, str) and c else "—" for c in item],
        index=df.index, dtype="object")


# --------------------------------------------------------------------------
# figures the captions quote — DERIVED, never written down
#
# Each of these was once a hardcoded number in a caption on `screens.py`, true
# on the day it was typed and wrong a fortnight later: the log grew from 2,033
# alerts to several times that and every one of them drifted. A caption that
# states a figure has to compute it, or it becomes the least trustworthy thing
# on a screen whose whole argument is that its numbers are checkable.
# --------------------------------------------------------------------------
def strength_distribution(df: pd.DataFrame) -> dict:
    """Where alerts actually sit relative to their own thresholds.

    `ui._BANDS` was set from this distribution rather than from round numbers,
    so the caption explaining the bands has to read it from the same place the
    bands were chosen from.
    """
    if df.empty or "score" not in df or "threshold" not in df:
        return {"median": None, "p90": None, "n": 0}
    # Rule detectors only: FootprintNet's logit has no meaningful multiple of
    # its cut, and counting it would distort the bands' own reference point.
    if "detector" in df:
        df = df[~df["detector"].astype(str).str.startswith("footprint_")]
    mult = (df["score"] / df["threshold"]).replace(
        [float("inf"), float("-inf")], pd.NA).dropna()
    if mult.empty:
        return {"median": None, "p90": None, "n": 0}
    return {"median": float(mult.median()),
            "p90": float(mult.quantile(0.90)),
            "n": int(len(mult))}


#: Feature families a caption reports coverage for. A family is "present" on an
#: alert when ANY of its columns carries a value, matching `screens._SLOTS`,
#: which spends one reason slot on the first member it finds.
_FEATURE_FAMILIES = {
    "benchmark_relative": ("ret_rel_1h", "ret_rel_4h", "ret_rel_24h",
                           "ret_rel_120h"),
    "news": ("hours_since_news", "news_count_24h", "news_count_168h"),
}


def feature_coverage(df: pd.DataFrame) -> dict:
    """How many alerts carry each feature family, out of the whole log.

    Rule 1 names four reasons that must travel with an alert, and two of them
    are not always available. Saying which, with a count, is better than
    leaving a reader to wonder why some rows are shorter — and the count moves
    every time the monitor runs.
    """
    out = {"total": int(len(df))}
    for name, cols in _FEATURE_FAMILIES.items():
        present = [c for c in cols if c in df.columns]
        n = int(df[present].notna().any(axis=1).sum()) if present else 0
        out[name] = n
        out[f"{name}_pct"] = (n / len(df)) if len(df) else 0.0
    return out


def alert_clusters(df: pd.DataFrame, gap_hours: int | None = None) -> dict:
    """Alerts per distinct run of activity, per detector.

    The live frame gives every bar its own `window_id`, so one sustained
    anomaly writes several alerts and several denominator entries. Collapsing
    a ticker's alerts that sit within `gap_hours` of each other says how much
    of the raw count is repetition — which is the honest context for comparing
    the live hit rate against the offline precision, and is the reason the two
    are not adjusted to match.

    Clusters are transitive along consecutive alerts, matching
    `events.distinct_announcements`: three alerts an hour apart are one run,
    not two.
    """
    gap = (gap_hours if gap_hours is not None else window_hours()) * 3600
    out = {}
    if df.empty or "detector" not in df:
        return out
    for detector, rows in df.groupby("detector"):
        clusters = 0
        for _, per_ticker in rows.groupby("ticker"):
            stamps = sorted(int(t) for t in per_ticker["ts_utc"])
            if not stamps:
                continue
            clusters += 1
            clusters += sum(1 for a, b in zip(stamps, stamps[1:]) if b - a > gap)
        out[str(detector)] = {
            "alerts": int(len(rows)),
            "clusters": clusters,
            "per_cluster": (len(rows) / clusters) if clusters else float("nan"),
        }
    return out


# --------------------------------------------------------------------------
# the alert budget — UI-context.md rules 5 and 6
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def universe_size() -> int | None:
    """How many companies are in the universe, or None if there is no database.

    None rather than 0, and the distinction is the point: 0 would mean "the
    universe is empty", which is a claim about the study. None means "this
    clone cannot answer that", and every figure derived from it renders as "—"
    instead of a confident zero.
    """
    if not db_present():
        return None
    with _conn() as conn:
        return int(conn.execute(
            "SELECT COUNT(*) FROM companies WHERE in_universe = 1").fetchone()[0])


def budget_line(df: pd.DataFrame) -> dict:
    """How much of this month's allowance the log has spent.

    The budget is the constraint the whole system is tuned to, so rule 6 puts
    it on screen rather than in a footnote. Counted over the calendar month of
    the newest alert, not "now": the monitor runs daily and a viewer opening
    this on the 1st should still see the month the data is about.
    """
    cfg = config()
    rate = cfg["eval"]["alert_budget_per_stock_per_month"]
    n_universe = universe_size()
    # No universe, no allowance. The alerts themselves come from the committed
    # CSV and are still countable, so "used" stays real while the two figures
    # that need the database render as "—" rather than as a fabricated zero.
    allowance = None if n_universe is None else int(rate * n_universe)

    used = repeats = 0
    month = busiest = None
    spend: dict = {}
    if not df.empty:
        # tz dropped explicitly rather than by pandas' warning: these are UTC
        # epoch seconds, so the calendar month IS the UTC month and there is
        # no local-time question to get wrong.
        ts = pd.to_datetime(df["ts_utc"], unit="s", utc=True).dt.tz_localize(None)
        month = ts.max().to_period("M")
        # Counted the way the budget is defined: one flag per stock per
        # horizon, per detector — the repeats inside an episode are not new
        # spend — and outside any recorded data incident. Per detector, so
        # the allowance is what EACH detector may spend.
        in_month = (ts.dt.to_period("M") == month)
        if "incident" in df:
            in_month &= ~df["incident"]
        starts = df["episode_start"] if "episode_start" in df else True
        per_detector = df[in_month & starts].groupby("detector").size()
        spend = {str(k): int(v) for k, v in per_detector.items()}
        used = max(spend.values()) if spend else 0
        busiest = max(spend, key=spend.get) if spend else None
        repeats = int((in_month & ~starts).sum()) if "episode_start" in df else 0
    return {"rate": rate, "universe": n_universe, "allowance": allowance,
            "used": used, "busiest": busiest, "per_detector": spend,
            "repeats": repeats,
            "month": str(month) if month is not None else "—"}


# --------------------------------------------------------------------------
# per-ticker detail
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def bars(ticker: str, lo_utc: int, hi_utc: int) -> pd.DataFrame:
    cfg = config()
    if not db_present():
        return pd.DataFrame(columns=["ts_utc", "open", "high", "low", "close",
                                     "volume"])
    with _conn() as conn:
        return pd.read_sql_query(
            "SELECT ts_utc, open, high, low, close, volume FROM bars "
            "WHERE ticker = ? AND interval = ? AND ts_utc BETWEEN ? AND ? "
            "ORDER BY ts_utc",
            conn, params=(ticker, cfg["market"]["interval"], lo_utc, hi_utc))


@st.cache_data(ttl=300, show_spinner=False)
def news(ticker: str, lo_utc: int, hi_utc: int) -> pd.DataFrame:
    if not db_present():
        return pd.DataFrame(columns=["published_utc", "title", "source_name",
                                     "source_tier", "url"])
    with _conn() as conn:
        return pd.read_sql_query(
            "SELECT published_utc, title, source_name, source_tier, url FROM news "
            "WHERE ticker = ? AND published_utc BETWEEN ? AND ? "
            "ORDER BY published_utc DESC",
            conn, params=(ticker, lo_utc, hi_utc))


@st.cache_data(ttl=300, show_spinner=False)
def news_through() -> int | None:
    """The newest article time held locally, or None.

    News collection covered the study window and is off for the live monitor
    (`features.include_news_coverage`), so a live alert's window can fall
    after the last article on record. An empty panel there is a gap in the
    data, not a quiet stretch, and the screen has to be able to tell which.
    """
    if not db_present():
        return None
    with _conn() as conn:
        row = conn.execute("SELECT MAX(published_utc) FROM news").fetchone()
    return int(row[0]) if row and row[0] is not None else None


@st.cache_data(ttl=300, show_spinner=False)
def item_labels(items) -> str:
    """'5.02,7.01,9.01' -> '5.02 director or officer change · 7.01 …'.

    Names come from `items.names` in config, shortened from the SEC's own Form
    8-K item titles. A code with no name (the pre-2004 numbering still turns up
    in old filings) is shown as the bare code rather than guessed at.
    """
    names = {str(k): v for k, v in (config()["items"].get("names") or {}).items()}
    codes = [c.strip() for c in str(items or "").split(",") if c.strip()]
    if not codes:
        return "—"
    return " · ".join(f"{c} {names[c]}" if c in names else c for c in codes)


@st.cache_data(ttl=300, show_spinner=False)
def filing_excerpts() -> pd.DataFrame:
    """What each followed filing announced, quoted from it (src/live/excerpts).

    Read from the committed file, like the alert log, so a fresh clone with no
    database still shows them.
    """
    if not EXCERPT_LOG.exists():
        return pd.DataFrame(columns=["accession_no", "cik", "item", "excerpt",
                                     "note"])
    return pd.read_csv(EXCERPT_LOG, dtype=str, keep_default_na=False)


def what_followed(accession_no) -> dict | None:
    """Quotes and link for one filing, or None if it has not been read yet."""
    if not isinstance(accession_no, str) or not accession_no:
        return None
    df = filing_excerpts()
    rows = df[df["accession_no"] == accession_no]
    if rows.empty:
        return None
    quotes = rows[rows["item"] != ""].sort_values("item")
    cik = next((c for c in rows["cik"] if c), None)
    return {"quotes": list(zip(quotes["item"], quotes["excerpt"])),
            "note": next((n for n in rows["note"] if n), ""),
            "url": filing_url(cik, accession_no)}


def filing_url(cik, accession_no: str) -> str | None:
    """The filing's index page on sec.gov — the document itself, one click away.

    Built from `edgar.archives_base`, the same root the collector reads, so the
    dashboard links to exactly what the answer key was built from.
    """
    if cik is None or pd.isna(cik) or not accession_no:
        return None
    base = config()["edgar"]["archives_base"]
    return (f"{base}/data/{int(cik)}/{accession_no.replace('-', '')}/"
            f"{accession_no}-index.htm")


def filing(accession_no) -> dict | None:
    """What is needed to fetch and summarise one filing, or None."""
    if not isinstance(accession_no, str) or not accession_no or not db_present():
        return None
    with _conn() as conn:
        row = conn.execute(
            "SELECT cik, primary_doc, items, ticker, acceptance_utc FROM filings "
            "WHERE accession_no = ?", (accession_no,)).fetchone()
    if row is None:
        return None
    return dict(zip(("cik", "primary_doc", "items", "ticker", "acceptance_utc"), row))


@st.cache_data(ttl=3600, show_spinner=False)
def saved_summary(accession_no: str) -> dict | None:
    """A filing's LLM summary if one was generated (src/live/summaries).

    Cached for the session; the screen clears this cache right after it
    generates one, so a new summary shows at once.
    """
    from src.live import summaries

    return summaries.load(config(), accession_no)


def filings(ticker: str, limit: int = 20) -> pd.DataFrame:
    cfg = config()
    if not db_present():
        return pd.DataFrame(columns=["accession_no", "cik", "form", "items",
                                     "acceptance_utc"])
    forms = cfg["edgar"]["forms"]
    marks = ",".join("?" * len(forms))
    with _conn() as conn:
        return pd.read_sql_query(
            f"SELECT accession_no, cik, form, items, acceptance_utc FROM filings "
            f"WHERE ticker = ? AND form IN ({marks}) "
            f"AND acceptance_utc IS NOT NULL "
            f"ORDER BY acceptance_utc DESC LIMIT ?",
            conn, params=(ticker, *forms, limit))


# --------------------------------------------------------------------------
# live rates, split and with their uncertainty
# --------------------------------------------------------------------------
def wilson(k: int, n: int, level: float | None = None) -> tuple[float, float]:
    """Wilson score interval for k successes in n. (nan, nan) when n is 0.

    Wilson rather than the normal approximation because these rates sit near
    zero on small groups, where the textbook interval runs below 0%.
    """
    from scipy.stats import norm

    if not n:
        return float("nan"), float("nan")
    level = level or float(config()["dashboard"]["rate_interval"])
    z = float(norm.ppf(0.5 + level / 2))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def rates_by(df: pd.DataFrame, key: pd.Series) -> pd.DataFrame:
    """Live hit rates per group of `key`, scheduled and unscheduled apart.

    Counted on NEW flags only (`episode_start`) with a closed, graded window,
    outside every data incident. New flags, because one sustained anomaly
    writes an alert per bar: on raw rows a single stock filled 31 of one
    week's 58 graded alerts and set that week's rate to 64%. One row per
    (group, kind) with its count, hits, rate and interval.
    """
    g = counted(df)
    if "episode_start" in g:
        g = g[g["episode_start"]]
    g = g[g["outcome_state"].isin(["filed", "none"])]
    if g.empty or "filed_unscheduled" not in g:
        return pd.DataFrame()
    k = key.reindex(g.index)
    rows = []
    for name, grp in g.groupby(k, sort=True):
        n = len(grp)
        for kind, col in (("unscheduled", "filed_unscheduled"),
                          ("scheduled", "filed_scheduled")):
            hits = int(grp[col].fillna(0).astype(int).sum())
            lo, hi = wilson(hits, n)
            rows.append({"group": name, "kind": kind, "n": n, "hits": hits,
                         "rate": hits / n, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


@st.cache_data(ttl=300, show_spinner=False)
def _similar_cases() -> pd.DataFrame:
    # Item codes as text: read as numbers, "1.10" would come back as 1.1.
    name = config()["live"]["similar_cases"]["out"]
    for root in (config()["paths"]["results"], config()["paths"]["processed"]):
        path = REPO / root / name
        if path.exists():
            return pd.read_csv(path, dtype={"case_items": "string",
                                            "ticker": "string",
                                            "case_ticker": "string"})
    return pd.DataFrame()


def similar_cases(ticker: str, ts_utc: int) -> pd.DataFrame:
    """Past pre-filing look-alikes for one alerted hour (`src.live.similar_cases`)."""
    table = _similar_cases()
    if table.empty:
        return table
    hit = table[(table["ticker"] == ticker) & (table["ts_utc"] == int(ts_utc))]
    return hit.sort_values("rank")


def event_study() -> pd.DataFrame:
    """The event-study table (`src.eval.event_study`), committed copy first."""
    return comparison(config()["event_study"]["out"])


# --------------------------------------------------------------------------
# evaluation tables
# --------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def comparison(name: str) -> pd.DataFrame:
    """A result table: the committed copy in `paths.results` first.

    That copy is what a fresh clone has (`data/` is never committed); the
    working file in `paths.processed` is the fallback, for a table built
    locally and not yet exported. `scripts/export_results.py` keeps the two
    byte-identical, checked against `results/MANIFEST.md`.
    """
    for root in (config()["paths"]["results"], config()["paths"]["processed"]):
        path = REPO / root / name
        if path.exists():
            return pd.read_csv(path)
    return pd.DataFrame()


# --------------------------------------------------------------------------
# company names and logos — display only
# --------------------------------------------------------------------------
#: Legal-form endings dropped from a display name: "Apple Inc." → "Apple".
_LEGAL = re.compile(
    r"[,\s]+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|"
    r"llc|l\.?p|n\.?v|s\.?a|ag|se)\.?$", re.I)
_STATE = re.compile(r"\s*/[a-z]{2,3}/?\s*$", re.I)


def pretty_name(raw) -> str | None:
    """An SEC registrant name made readable: "NVIDIA CORP" → "Nvidia"."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    name = _STATE.sub("", raw.strip())
    for _ in range(2):
        name = _LEGAL.sub("", name).strip(" ,&")
    if name.isupper():
        words = []
        for w in name.split():
            # Keep acronyms: short tokens with no vowel (CVS) or with "&" (AT&T).
            keep = "&" in w or (len(w) <= 4 and not re.search(r"[AEIOU]", w))
            words.append(w if keep else w.capitalize())
        name = re.sub(r"\s+Com$", ".com", " ".join(words))
    return name or None


@st.cache_data(ttl=3600, show_spinner=False)
def company_names() -> dict:
    """ticker → display name. Database first, committed asset as fallback."""
    raw = pd.DataFrame(columns=["ticker", "name"])
    if db_present():
        with _conn() as conn:
            raw = pd.read_sql_query(
                "SELECT ticker, MIN(name) AS name FROM companies "
                "WHERE name IS NOT NULL GROUP BY ticker", conn)
    if raw.empty:
        path = REPO / config()["dashboard"]["company_names"]
        if path.exists():
            raw = pd.read_csv(path, keep_default_na=False)
    return {t: n for t, n in zip(raw["ticker"], raw["name"].map(pretty_name)) if n}


def company(ticker: str) -> str:
    """The display name for a ticker, or the ticker itself when unknown."""
    return company_names().get(ticker, ticker)


def logo_url(ticker: str) -> str | None:
    tpl = config()["dashboard"].get("logo_url") or ""
    return tpl.format(ticker=ticker) if tpl and ticker else None


@st.cache_data(ttl=300, show_spinner=False)
def bars_through() -> int | None:
    """The newest hourly bar held locally, or None without a database.

    The live monitor runs on another machine and commits only its logs, so
    alerts after this point have no local chart.
    """
    if not db_present():
        return None
    with _conn() as conn:
        row = conn.execute("SELECT MAX(ts_utc) FROM bars").fetchone()
    return int(row[0]) if row and row[0] is not None else None
