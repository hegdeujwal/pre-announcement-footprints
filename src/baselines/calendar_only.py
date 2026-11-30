"""Calendar-only — the null that knows the date and nothing else.

Added 2026-11-30 for reviewer item #4. `clock_only` prices the time of day,
and on closing-bar windows (`eval.same_hour`) it is worth nothing by
construction. The CALENDAR is not: earnings cluster on particular weekdays
and in particular weeks of the quarter, and FootprintNet reads the weekday as
an input while its Stage 2 negatives are matched on bar-of-session only. So
part of its earnings result could be the calendar rather than the market.

This row reads only the calendar bucket of the hour being scored:

    score = train-split filings whose final bar fell in this bucket
            / train-split sessions in this bucket          + seeded jitter

Buckets come from `baselines.calendar_only.variants` — the weekday (the only
calendar fact FootprintNet's inputs carry) and weekday x week of the calendar
quarter (more than any detector here can see). Fitted on the TRAIN split only,
as `ticker_prior` is. A bucket with no train session scores 0.

The jitter is strictly smaller than half the gap between any two distinct
bucket rates, so it orders hours inside a bucket at random and never moves an
hour across buckets — exactly "this calendar bucket, at a random stock and
hour". Without it a constant per-bucket score would admit thousands of ties
at the budget cut.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.baselines.base import Baseline
from src.utils.timeutils import get_market_calendar

#: Calendar facts a variant may combine.
FIELDS = ("weekday", "week_of_quarter")


def calendar_keys(ts: np.ndarray, fields: list[str]) -> pd.Series:
    """One string key per timestamp. Dates are New York dates: every scored
    bar is inside a session, where the UTC and New York dates agree, and the
    session list from the calendar is in New York dates too."""
    when = pd.to_datetime(np.asarray(ts, dtype="int64"), unit="s", utc=True)
    when = when.tz_convert("America/New_York")
    parts = []
    for f in fields:
        if f == "weekday":
            parts.append(pd.Series(when.dayofweek, dtype="int64").astype(str))
        elif f == "week_of_quarter":
            start = pd.PeriodIndex(when.tz_localize(None), freq="Q").start_time
            days = (when.tz_localize(None).normalize() - start).days
            parts.append(pd.Series(np.asarray(days) // 7, dtype="int64").astype(str))
        else:
            raise ValueError(f"calendar_only: unknown field {f!r}; known {FIELDS}")
    key = parts[0]
    for p in parts[1:]:
        key = key + "|" + p
    return key.reset_index(drop=True)


class CalendarOnly(Baseline):
    """Ranks every hour by its calendar bucket's train-split filing rate."""

    def __init__(self, cfg: dict | None = None, name: str = "calendar_weekday") -> None:
        super().__init__(cfg)
        knobs = self.cfg["baselines"]["calendar_only"]
        if name not in knobs["variants"]:
            raise ValueError(f"calendar_only: no variant {name!r}; "
                             f"configured: {sorted(knobs['variants'])}")
        self.name = name
        self.fields = list(knobs["variants"][name])
        self.seed = int(knobs.get("seed", 0))
        self.rate: pd.Series | None = None

    def fit(self, train: pd.DataFrame, lo: int, hi: int, conn=None) -> "CalendarOnly":
        """Rate per bucket from `train`'s positive episodes and the sessions in
        [lo, hi). Only positives are read; their FINAL bar is the one the
        budget metric scores, so that is the bar that is bucketed."""
        if conn is not None:
            from src.pipeline import split
            split.assert_not_test(self.cfg, conn, train["ts_utc"], f"{self.name}.fit")
        pos = train[train["t0_utc"].notna()]
        if pos.empty:
            raise ValueError(f"{self.name}: training frame holds no positive episodes")
        final = pos.groupby("window_id")["ts_utc"].max().to_numpy()
        hits = calendar_keys(final, self.fields).value_counts()
        cal = get_market_calendar(self.cfg["market"]["calendar"])
        lo_day = pd.Timestamp(lo, unit="s", tz="UTC").tz_convert("America/New_York").date()
        hi_day = pd.Timestamp(hi, unit="s", tz="UTC").tz_convert("America/New_York").date()
        sessions = cal.sessions_in_range(pd.Timestamp(lo_day), pd.Timestamp(hi_day))
        # Midday New York of each session, as epoch seconds, for the same keys.
        noon = (pd.DatetimeIndex(sessions).tz_localize(None) + pd.Timedelta(hours=12)) \
            .tz_localize("America/New_York").tz_convert("UTC")
        noon_s = noon.asi8 // 10**9
        noon_s = noon_s[(noon_s >= lo) & (noon_s < hi)]
        days = calendar_keys(noon_s, self.fields).value_counts()
        self.rate = (hits.reindex(days.index).fillna(0.0) / days).astype("float64")
        return self

    def score(self, frame: pd.DataFrame) -> pd.Series:
        if self.rate is None:
            raise RuntimeError(f"{self.name}: call fit() before score()")
        keys = calendar_keys(frame["ts_utc"].astype("int64").to_numpy(), self.fields)
        base = keys.map(self.rate).fillna(0.0).to_numpy(dtype="float64")
        distinct = np.unique(np.append(self.rate.to_numpy(), 0.0))
        gaps = np.diff(distinct)
        gap = gaps[gaps > 0].min() if (gaps > 0).any() else 1.0
        rng = np.random.default_rng(self.seed)
        jitter = rng.uniform(0.0, 0.49 * gap, len(frame))
        return pd.Series(base + jitter, index=frame.index, dtype="float64")
