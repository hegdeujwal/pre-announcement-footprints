"""The five dashboard pages, in reading order.

  Overview     — what the project found, for any reader
  Alerts       — the triage queue: what fired, and why
  Company      — one alert in full: indicators, chart, news, filings
  Live record  — every alert raised live, and how it turned out
  Methodology  — the evaluation tables, for an examiner

Each page is a plain function rendering into the current page; `dashboard.py`
owns the top bar, navigation, budget and disclaimer. Long explanations live in
"About" expanders so the page itself reads as headline → evidence → detail.
"""
from __future__ import annotations

import html
import re

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from app import data, ui

HOUR = 3600
DAY = 86400
_SEED = re.compile(r"\[s?\d+\]$")

_SLICE_WORDS = {"scheduled": "Results announcements (scheduled)",
                "unscheduled": "Surprise announcements (unscheduled)"}


def _slice_colour() -> dict[str, str]:
    """Looked up per render, so it follows the viewer's light / night mode."""
    return {"scheduled": ui.SCHED, "unscheduled": ui.SERIES}


_OUTCOME_PILL = {"filed": ("8-K followed", "#067647", "#DCFAE6"),
                 "none": ("No 8-K", "#475467", "#EEF0F4"),
                 "open": ("Window open", "#B54708", "#FEF0C7"),
                 "unscored": ("Not scored", "#475467", "#EEF0F4")}


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def _family(name) -> str:
    return _SEED.sub("", str(name))


def _plain(name) -> str:
    names = data.config()["dashboard"].get("plain_names") or {}
    return names.get(_family(name), _family(name))


def _label(name) -> str:
    """Plain name plus the code name, for tables an examiner cross-checks."""
    plain, code = _plain(name), str(name)
    return code if plain == _family(name) else f"{plain} · {code}"


def _outcome(row: pd.Series) -> tuple[str, str]:
    state = row.get("outcome_state")
    if not isinstance(state, str) or state not in data.OUTCOME_WORDS:
        state = "unscored"
    return state, data.OUTCOME_WORDS[state]


def _fmt_sd(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:+.1f}σ"


def _fmt_pct(v) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:+.1%}"


def _move(row: pd.Series) -> tuple[str, str]:
    """(label, value) for the price move: benchmark-relative when recorded."""
    for key, label in (("ret_rel_4h", "vs market, 4h"), ("ret_rel_24h", "vs market, 24h"),
                       ("ret_4h", "4h"), ("ret_24h", "24h")):
        if key in row.index and pd.notna(row.get(key)):
            return label, _fmt_pct(row[key])
    return "", "—"


def _news_words(row: pd.Series) -> str:
    if pd.notna(row.get("hours_since_news")):
        return f"{row['hours_since_news'] / 24:.0f}d ago"
    if pd.notna(row.get("news_count_24h")):
        return f"{row['news_count_24h']:.0f} in 24h"
    return "—"


def _since_8k(row: pd.Series) -> str:
    v = row.get("days_since_last_8k")
    return "—" if v is None or pd.isna(v) else f"{v:.0f}d ago"


def _open_company(ticker: str, alert_id: str) -> None:
    """Callback: jump from a queue row to its Company page."""
    st.session_state["co_ticker"] = ticker
    st.session_state["co_want"] = alert_id
    st.session_state["nav"] = "Company"


def _card(key: str):
    return st.container(key=f"card-{key}")


# ==========================================================================
# 1 · OVERVIEW
# ==========================================================================
def _plain_table() -> pd.DataFrame:
    """One row per detector family and slice, seeds pooled by median, from the
    fresh same-hour holdout — the view where the clock is worth nothing."""
    cfg = data.config()["dashboard"]
    t = data.comparison(cfg["plain_results"])
    if t.empty:
        return t
    t = t[(t["t0_variant"] == cfg["plain_t0_variant"])
          & t["slice"].isin(["scheduled", "unscheduled"])]
    t = t.assign(family=t["baseline"].map(_family))
    t = t[t["family"].isin(cfg["plain_names"])]
    return (t.groupby(["family", "slice"])[
        ["precision", "lift", "recall", "n_alerts", "n_positive",
         "median_lead_trading_h"]].median().reset_index())


def _get(p: pd.DataFrame, family: str, sl: str, col: str) -> float:
    r = p[(p["family"] == family) & (p["slice"] == sl)]
    return float(r[col].iloc[0]) if len(r) else float("nan")


def _footprint_chart() -> None:
    t = data.event_study()
    if t.empty:
        st.caption("Event study not built yet.")
        return
    t = t[t["bar"] == -1].set_index("slice")["share_above_threshold"]
    slices = [s for s in ("unscheduled", "scheduled") if s in t and f"{s} control" in t]
    words = [_SLICE_WORDS[s].split(" (")[0] for s in slices]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=words, y=[t[f"{s} control"] * 100 for s in slices], name="Ordinary day",
        marker=dict(color=ui.DIM), text=[f"{t[f'{s} control']:.1%}" for s in slices],
        textposition="outside", hovertemplate="%{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Bar(
        x=words, y=[t[s] * 100 for s in slices], name="Hour before the news",
        marker=dict(color=[_slice_colour()[s] for s in slices]),
        text=[f"{t[s]:.1%}" for s in slices], textposition="outside",
        hovertemplate="%{y:.1f}%<extra></extra>"))
    fig = ui.chart(fig, 290, "% of stocks with unusual volume", legend=True)
    fig.update_layout(barmode="group", bargap=.35, hovermode="closest")
    fig.update_yaxes(range=[0, max(t[s] for s in slices) * 125], ticksuffix="%")
    st.plotly_chart(fig, width="stretch")
    st.caption(" · ".join(
        f"{w}: **{t[s] / t[f'{s} control']:.0f}×** as often as an ordinary day"
        for w, s in zip(words, slices)))


def _times_better(p: pd.DataFrame) -> None:
    order = [d for d in data.config()["dashboard"]["plain_names"] if d in set(p["family"])]
    ours = data.config()["dashboard"]["plain_ours"]
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=.06,
                        subplot_titles=["Results", "Surprise"])
    top = 1.0
    for c, sl in enumerate(("scheduled", "unscheduled"), start=1):
        k = p[p["slice"] == sl].set_index("family").reindex(order).dropna(subset=["lift"])
        top = max(top, float(k["lift"].max()))
        fig.add_trace(go.Bar(
            y=[_plain(d) for d in k.index], x=k["lift"], orientation="h",
            marker=dict(color=[_slice_colour()[sl] if d == ours else ui.DIM
                               for d in k.index]),
            text=[f"{v:.1f}×" for v in k["lift"]], textposition="outside",
            showlegend=False, hovertemplate="%{x:.2f}× guessing<extra></extra>"),
            row=1, col=c)
        fig.add_vline(x=1, line_dash="dot", line_color=ui.CONTROL, line_width=1.2,
                      row=1, col=c)
    fig = ui.chart(fig, 290, "")
    fig.update_xaxes(range=[0, top * 1.3], showgrid=True, gridcolor=ui.GRID)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_layout(hovermode="closest", margin=dict(t=30, b=20, l=6, r=6))
    fig.update_annotations(font=dict(size=12, color=ui.MUTED))
    st.plotly_chart(fig, width="stretch")
    st.caption("Dotted line = 1×, no better than raising alerts at random.")


def _caught_grid(p: pd.DataFrame) -> None:
    grid = [d for d in data.config()["dashboard"]["plain_grid"] if d in set(p["family"])]
    rows = ("scheduled", "unscheduled")
    titles = [f"{_plain(d)}<br><b>{_get(p, d, sl, 'recall') * 100:.0f} of 100</b>"
              for sl in rows for d in grid]
    fig = make_subplots(rows=2, cols=len(grid), subplot_titles=titles,
                        horizontal_spacing=.03, vertical_spacing=.16)
    for i, sl in enumerate(rows, start=1):
        for j, d in enumerate(grid, start=1):
            n = int(round(_get(p, d, sl, "recall") * 100))
            fig.add_trace(go.Scatter(
                x=[k % 10 for k in range(100)], y=[k // 10 for k in range(100)],
                mode="markers", hoverinfo="skip", showlegend=False,
                marker=dict(symbol="square", size=9, line=dict(width=0),
                            color=[_slice_colour()[sl] if k < n else ui.EMPTY
                                   for k in range(100)])), row=i, col=j)
    fig = ui.chart(fig, 450, "")
    for i, sl in enumerate(rows, start=1):
        fig.update_yaxes(title=dict(text=_SLICE_WORDS[sl].split(" (")[0],
                                    font=dict(size=12, color=ui.INK)), row=i, col=1)
    fig.update_xaxes(visible=False, range=[-.8, 9.8])
    fig.update_yaxes(showticklabels=False, showgrid=False, showline=False,
                     zeroline=False, range=[-.8, 9.8])
    fig.update_layout(hovermode=False, margin=dict(t=50, b=6, l=40, r=6))
    fig.update_annotations(font=dict(size=12, color=ui.INK))
    st.plotly_chart(fig, width="stretch")
    st.caption("Every detector gets the same number of alerts, so this is a fair race. "
               "Coloured = the announcement had an alert before it.")


def overview() -> None:
    p = _plain_table()
    cfg = data.config()["dashboard"]
    ours = cfg["plain_ours"]
    day = float(cfg["trading_hours_per_day"])

    st.title("Does trading move before the news?", anchor=False)
    st.caption("US companies must disclose important events in an SEC filing "
               "called an 8-K. We look for unusual trading *before* that filing "
               "is public — using public price and volume data only.")
    if p.empty:
        ui.note("The holdout result table is not built yet: "
                "`python -m src.baselines.footprint_review --split holdout`.")
        return

    c = st.columns(4)
    ui.stat(c[0], "Results announcements warned",
            f"{_get(p, ours, 'scheduled', 'recall') * 100:.0f} / 100",
            "Scheduled 8-Ks with a FootprintNet alert before them. Fresh "
            "post-study data, same hour of day.")
    ui.stat(c[1], "Surprise announcements warned",
            f"{_get(p, ours, 'unscheduled', 'recall') * 100:.0f} / 100",
            "Unscheduled 8-Ks — the harder, more important half.")
    ui.stat(c[2], "Better than guessing",
            f"{_get(p, ours, 'scheduled', 'lift'):.1f}× · "
            f"{_get(p, ours, 'unscheduled', 'lift'):.1f}×",
            "Results · surprise. Precision at the fixed alert budget, against "
            "alerts raised at random.")
    ui.stat(c[3], "Typical warning",
            f"{_get(p, ours, 'scheduled', 'median_lead_trading_h') / day:.0f} · "
            f"{_get(p, ours, 'unscheduled', 'median_lead_trading_h') / day:.0f} days",
            f"Results · surprise. Median trading days ({day:g} market hours "
            f"each) from alert to announcement, for warned announcements.")

    left, right = st.columns(2, gap="medium")
    with left, _card("ov1"):
        st.markdown("##### 1 · Trading gets unusual before announcements")
        _footprint_chart()
    with right, _card("ov2"):
        st.markdown("##### 2 · Our model beats guessing — and the simple rules")
        _times_better(p)

    with _card("ov3"):
        st.markdown("##### 3 · Out of 100 announcements, how many got a warning first?")
        _caught_grid(p)

    df = data.alerts_with_outcomes()
    if not df.empty:
        with _card("ov4"):
            st.markdown("##### 4 · In live use since August 2026")
            _live_by_detector(df)

    best = p[p["slice"] == "unscheduled"].sort_values("recall").iloc[-1]
    with st.expander("What this does — and does not — show"):
        st.markdown(
            "- **The footprint is real**, most clearly before results "
            "announcements, whose dates are known in advance.\n"
            "- **Surprise announcements are hard.** Our model beats guessing "
            "on them"
            + (f", but *{_plain(best['family']).lower()}* still does better "
               f"({_get(p, best['family'], 'unscheduled', 'recall') * 100:.0f} "
               f"of 100) — reported as a finding." if best["family"] != ours
               else ".")
            + "\n- **Scheduled and unscheduled are never pooled**, and plain "
            "accuracy is never reported: announcements are so rare that "
            "\"nothing will happen\" is over 99% accurate and useless.\n"
            "- **Not advice, not an accusation.** No person, fund or intent "
            "is identified.")


# ==========================================================================
# 2 · ALERTS — the triage queue
# ==========================================================================
def _queue_stats(view: pd.DataFrame, all_rows: pd.DataFrame) -> None:
    split = data.split_hit_rates(view)
    hours = data.window_hours()
    bad = int(view["incident"].sum()) if "incident" in view else 0
    view = data.counted(view)
    strongest = view.apply(
        lambda r: ui.strength(r["score"], r["threshold"], r["detector"])[2],
        axis=1).max() if not view.empty else float("nan")
    state = (view["outcome_state"] if "outcome_state" in view
             else pd.Series("unscored", index=view.index))
    c = st.columns(5)
    c[0].metric("In view", ui.num(len(view) + bad),
                help=f"Of {ui.num(len(all_rows))} alerts ever logged."
                + (f" {bad} sit inside a recorded data incident and feed no "
                   f"other figure." if bad else ""))
    c[1].metric("Awaiting outcome", ui.num(int((state == "open").sum())),
                help=f"The {hours}-hour (wall-clock) window has not closed yet.")
    c[2].metric("Not scored", ui.num(int((state == "unscored").sum())),
                help="Window closed, but no outcome on record yet.")
    c[3].metric("Strongest", f"{strongest:.1f}×" if pd.notna(strongest) else "—",
                help="Highest multiple of its own alert threshold. NOT a probability.")
    c[4].metric("Unscheduled hit rate",
                ui.pct(split["unscheduled_rate"], 1)
                if split["unscheduled_rate"] is not None else "—",
                help=(f"{split['unscheduled']} of {split['resolved']} graded "
                      f"alerts were followed by an unscheduled 8-K within "
                      f"{hours} hours; {split['scheduled']} by a scheduled one."
                      if split["resolved"] else "No graded alerts in this view."))


def alerts() -> None:
    df = data.alerts_with_outcomes()
    if df.empty:
        st.title("Alerts", anchor=False)
        st.info("No alerts yet. The system flags roughly **2 per stock per "
                "month by design**, so an empty queue is a normal state.")
        return

    clean = data.counted(df)
    newest = int(df["ts_utc"].max())
    latest = int(clean["ts_utc"].max()) if not clean.empty else newest

    head, f1, f2, f3, f4 = st.columns([2.2, 1.6, 1.3, 1.3, 1], vertical_alignment="bottom")
    head.title("Alerts", anchor=False)
    scope = f1.segmented_control("Window", ["Latest session", "7 days", "All"],
                                 default="Latest session", key="al_scope",
                                 label_visibility="collapsed") or "Latest session"
    which = f2.selectbox("Detector", ["All detectors"] + sorted(df["detector"].unique()),
                         format_func=lambda d: d if d == "All detectors" else _plain(d),
                         label_visibility="collapsed")
    state = f3.selectbox("Outcome", ["All outcomes", "8-K followed", "No 8-K",
                                     "Window open", "Not scored"],
                         label_visibility="collapsed")
    new_only = f4.toggle("New only", value=True,
                         help="Hide repeat alerts on a stock already flagged by the "
                              "same detector inside its episode.")

    cutoff = {"Latest session": latest - latest % DAY,
              "7 days": newest - 7 * DAY, "All": 0}[scope]
    view = df[df["ts_utc"] >= cutoff]
    if scope == "Latest session":
        view = view[view["ts_utc"] < cutoff + DAY]
    hidden = 0
    if new_only and "episode_start" in view:
        hidden = int((~view["episode_start"]).sum())
        view = view[view["episode_start"]]
    if which != "All detectors":
        view = view[view["detector"] == which]
    if state != "All outcomes":
        want = {"8-K followed": "filed", "No 8-K": "none",
                "Window open": "open", "Not scored": "unscored"}[state]
        view = view[view["outcome_state"] == want]

    st.caption(f"Session of **{ui.when_parts(latest)[0].rsplit(' ', 2)[0]}** · "
               "strongest first · select a row to open it")
    _queue_stats(view, df)
    if view.empty:
        st.info("No alerts match these filters. The system flags roughly 2 per "
                "stock per month by design.")
        return

    # Sort ONCE on the source frame so a selected row maps back by position.
    view = view.assign(_mult=view.apply(
        lambda r: ui.strength(r["score"], r["threshold"], r["detector"])[2], axis=1)
    ).assign(_bad=view["incident"] if "incident" in view else False
    ).sort_values(["_bad", "_mult"], ascending=[True, False]).reset_index(drop=True)

    logos = bool(data.config()["dashboard"].get("logo_url"))
    rows = []
    for _, r in view.iterrows():
        key, words, mult = ui.strength(r["score"], r["threshold"], r["detector"])
        label, move = _move(r)
        et, ist = ui.when_parts(r["ts_utc"])
        rows.append({
            **({"": data.logo_url(r["ticker"])} if logos else {}),
            "Company": data.company(r["ticker"]),
            "Symbol": r["ticker"],
            "Strength": round(mult, 1) if pd.notna(mult) else None,
            "Level": words,
            # Rule 1: the reasons travel in the row.
            "Volume": _fmt_sd(r.get("volume_z")),
            "Price move": (f"{move} {label.replace('vs market', 'vs mkt')}"
                           if label else move),
            "Last 8-K": _since_8k(r),
            "News": _news_words(r),
            "Flagged": f"{et} · {ist}",
            "Outcome": ("Data incident — not counted" if r.get("incident")
                        else _outcome(r)[1]),
            "Detector": _plain(r["detector"]),
        })
    table = pd.DataFrame(rows)
    if (table["News"] == "—").all():
        table = table.drop(columns="News")    # off live; "About" says why
    top = float(view["_mult"].max()) if view["_mult"].notna().any() else 10.0
    picked = st.dataframe(
        table, width="stretch", hide_index=True, height=440,
        on_select="rerun", selection_mode="single-row",
        column_config={
            "": st.column_config.ImageColumn("", width=40),
            "Company": st.column_config.TextColumn(width="medium"),
            "Symbol": st.column_config.TextColumn(width="small"),
            "Flagged": st.column_config.TextColumn(
                "Flagged", width="medium", help="US market time · your local time."),
            "Strength": st.column_config.ProgressColumn(
                "Strength", format="%.1f×", min_value=0, max_value=max(top, 1.0),
                width="small", help="Multiple of the detector's own threshold. "
                                    "Not a probability. Blank for model flags."),
            "Volume": st.column_config.TextColumn(
                help="Hourly volume against this stock's own normal, in standard "
                     "deviations (σ)."),
            "Price move": st.column_config.TextColumn(
                help="Benchmark-relative when recorded, raw otherwise."),
        })
    if hidden:
        st.caption(f"{hidden:,} repeat alerts hidden — switch off *New only* to see them.")

    sel = picked.selection.rows if picked and picked.selection else []
    if sel and sel[0] < len(view):
        _alert_preview(view.iloc[sel[0]])

    with st.expander("About this queue"):
        dist = data.strength_distribution(df)
        cov = data.feature_coverage(df)
        st.markdown(
            "- **Strength** is how far a score sat above its detector's own "
            "threshold — *Extreme* ≥10×, *Strong* ≥4×, *Elevated* ≥2×. "
            + (f"The median alert sits at {dist['median']:.1f}×, the 90th "
               f"percentile at {dist['p90']:.1f}×. " if dist["median"] else "")
            + "FootprintNet alerts show as *Model flag*: its score is a logit, "
              "not a multiple.\n"
            f"- **Price move vs market** is recorded on "
            f"{ui.pct(cov['benchmark_relative_pct'], 0)} of alerts; the rest "
            f"show the raw move. **News** is "
            + ("off for the live monitor (the Phase 8 experiment), so it reads —."
               if not cov["news"] else
               f"recorded on {ui.pct(cov['news_pct'], 0)} of alerts.")
            + "\n- Times are US market time, with your local time beside it.")
        if "incident" in df and df["incident"].any():
            for inc in data.incidents():
                st.markdown(f"- **Data incident ({inc['label']})** — shown, "
                            f"counted in no rate or budget. {inc['reason']}")


def _alert_preview(r: pd.Series) -> None:
    """The selected row, opened in place, with a jump to its Company page."""
    key, words, mult = ui.strength(r["score"], r["threshold"], r["detector"])
    state, _ = _outcome(r)
    o = _OUTCOME_PILL[state]
    with _card("preview"):
        a, b = st.columns([3, 1], vertical_alignment="center")
        with a:
            ui.company_header(
                r["ticker"], data.company(r["ticker"]), data.logo_url(r["ticker"]),
                badges=(ui.band_pill(key, f"{words} {ui.times(mult)}"
                                     if mult == mult else words)
                        + ui.pill(_plain(r["detector"]))
                        + ui.pill(o[0], o[1], o[2])),
                sub=ui.when(r["ts_utc"]))
        b.button("Open company page →", key=f"open-{r['alert_id']}",
                 on_click=_open_company, args=(r["ticker"], r["alert_id"]),
                 type="primary", width="stretch")
        label, move = _move(r)
        cols = st.columns(4)
        for col, html_ in zip(cols, (
                ui.indicator("Trading volume", _fmt_sd(r.get("volume_z")), "vs its normal"),
                ui.indicator("Price move", move, label),
                ui.indicator("Last 8-K filing", _since_8k(r)),
                ui.indicator("News", _news_words(r)))):
            col.markdown(html_, unsafe_allow_html=True)


# ==========================================================================
# 3 · COMPANY — one alert in full
# ==========================================================================
def _indicators(row: pd.Series, price: pd.DataFrame) -> list[dict]:
    """Each indicator at the flagged hour beside its trailing 30-day normal.

    The normal uses bars STRICTLY BEFORE the flagged hour, so the spike is not
    inside the baseline it is judged against.
    """
    from src.pipeline.features import returns, volume_zscore

    out = []
    if price.empty:
        return out
    frame = price.set_index("ts_utc")[["close", "volume"]]
    cfg = data.config()
    hist = pd.concat([returns(frame, cfg), volume_zscore(frame, cfg)], axis=1)
    hist = hist[hist.index < int(row["ts_utc"])]
    for col in ("volume_z", "ret_1h", "ret_4h", "ret_24h", "ret_120h"):
        if col not in row.index or pd.isna(row.get(col)) or col not in hist:
            continue
        past = hist[col].dropna()
        if past.empty:
            continue
        fmt = _fmt_sd if col == "volume_z" else _fmt_pct
        out.append({"feature": col, "value": float(row[col]), "fmt": fmt,
                    "median": past.median(), "lo": past.quantile(.05),
                    "hi": past.quantile(.95),
                    "pct": float((past < row[col]).mean() * 100)})
    return out


def _volume_multiple(row: pd.Series, price: pd.DataFrame) -> float | None:
    """Flagged bar's volume ÷ the median of the same hour-of-day before it."""
    if price.empty:
        return None
    ts = int(row["ts_utc"])
    hit = price[price["ts_utc"] == ts]
    if hit.empty:
        return None
    hour = (price["ts_utc"] % DAY) // HOUR
    past = price[(price["ts_utc"] < ts) & (hour == (ts % DAY) // HOUR)]["volume"]
    med = past.median() if len(past) >= 5 else None
    return float(hit["volume"].iloc[0]) / med if med else None


def _price_chart(price: pd.DataFrame, row: pd.Series, flagged: int,
                 filed_at: int | None) -> None:
    from src.pipeline.features import volume_zscore

    tz = ui._zones()[0][1]
    ts = pd.to_datetime(price["ts_utc"], unit="s", utc=True).dt.tz_convert(tz)
    frame = price.set_index("ts_utc")[["close", "volume"]]
    z = volume_zscore(frame, data.config())["volume_z"].to_numpy()
    flag_x = pd.Timestamp(flagged, unit="s", tz="UTC").tz_convert(tz)

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=.04,
                        row_heights=[.5, .25, .25])
    fig.add_trace(go.Scatter(x=ts, y=price["close"], mode="lines", name="Price",
                             line=dict(color=ui.SERIES, width=1.8),
                             hovertemplate="$%{y:.2f}<extra>price</extra>"), 1, 1)
    flag = price["ts_utc"].to_numpy() == flagged
    fig.add_trace(go.Bar(x=ts, y=price["volume"], name="Volume",
                         marker=dict(color=[ui.MARKER if f else ui.DIM for f in flag]),
                         hovertemplate="%{y:,.0f}<extra>volume</extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=ts, y=z, mode="lines", name="Volume vs normal",
                             line=dict(color=ui.PRIMARY, width=1.3),
                             hovertemplate="%{y:+.1f}σ<extra>vs normal</extra>"), 3, 1)
    if pd.notna(row.get("threshold")) and row["detector"] == "volume_zscore":
        fig.add_hline(y=float(row["threshold"]), line_dash="dot", line_color=ui.MARKER,
                      line_width=1, row=3, col=1)
    for r_ in (1, 2, 3):
        fig.add_vline(x=flag_x, line_dash="dash", line_color=ui.MARKER,
                      line_width=1.3, row=r_, col=1)
        if filed_at:
            fig.add_vline(x=pd.Timestamp(filed_at, unit="s", tz="UTC").tz_convert(tz),
                          line_color=ui.INK, line_width=1.2, row=r_, col=1)
    fig = ui.chart(fig, 470, "")
    fig.update_yaxes(showgrid=True, gridcolor=ui.GRID, tickfont=dict(color=ui.MUTED))
    fig.update_yaxes(title=dict(text="price", font=dict(size=11, color=ui.MUTED)), row=1, col=1)
    fig.update_yaxes(title=dict(text="volume", font=dict(size=11, color=ui.MUTED)), row=2, col=1)
    fig.update_yaxes(title=dict(text="σ vs normal", font=dict(size=11, color=ui.MUTED)), row=3, col=1)
    # Hide weekends and the overnight gap, so the line does not draw straight
    # across hours the market was shut. Axis times are ET (the primary zone).
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]),
                                  dict(bounds=[16, 9.5], pattern="hour")],
                     showgrid=False)
    fig.update_xaxes(title=dict(text=f"time ({ui.zone_label()})",
                                font=dict(size=11, color=ui.MUTED)), row=3, col=1)
    fig.update_layout(showlegend=False, margin=dict(t=8, b=30, l=6, r=6))
    st.plotly_chart(fig, width="stretch")


def company() -> None:
    df = data.alerts_with_outcomes()
    if df.empty:
        ui.note("No alerts to inspect yet.")
        return

    tickers = sorted(df["ticker"].unique())
    # Default: the strongest rule alert of the newest session on sound bars.
    first = None
    clean = data.counted(df)
    # Prefer alerts the local price history covers, so the page opens on a
    # case with its chart rather than an empty panel.
    through = data.bars_through()
    if through is not None and (clean["ts_utc"] <= through).any():
        clean = clean[clean["ts_utc"] <= through]
    if not clean.empty:
        newest = int(clean["ts_utc"].max())
        recent = clean[clean["ts_utc"] >= newest - newest % DAY]
        mult = recent.apply(lambda r: ui.strength(
            r["score"], r["threshold"], r["detector"])[2], axis=1)
        first = recent.loc[mult.fillna(-1).idxmax()]
    want_t = st.session_state.get("co_ticker")
    if want_t not in tickers:
        want_t = first["ticker"] if first is not None else tickers[0]

    c1, c2, _ = st.columns([1.4, 1.6, 1])
    ticker = c1.selectbox("Company", tickers, index=tickers.index(want_t),
                          format_func=lambda t: f"{data.company(t)} · {t}")
    st.session_state["co_ticker"] = ticker
    rows = df[df["ticker"] == ticker].sort_values("ts_utc", ascending=False)
    label = {r.alert_id: f"{ui.when(r.ts_utc, False)} · {_plain(r.detector)}"
             for r in rows.itertuples()}
    ids = list(label)
    want = st.session_state.get("co_want")
    if want not in label and first is not None and first["alert_id"] in label:
        want = first["alert_id"]
    pick = c2.selectbox("Alert", ids, format_func=label.get,
                        index=ids.index(want) if want in label else 0)
    row = rows[rows["alert_id"] == pick].iloc[0]
    flagged = int(row["ts_utc"])
    hours = data.window_hours()
    state, _ = _outcome(row)
    live = state == "open"
    key, words, mult = ui.strength(row["score"], row["threshold"], row["detector"])
    o = _OUTCOME_PILL[state]

    with _card("head"):
        ui.company_header(
            ticker, data.company(ticker), data.logo_url(ticker),
            badges=(ui.band_pill(key, f"{words} {ui.times(mult)}" if mult == mult else words)
                    + ui.pill(_plain(row["detector"]))
                    + ui.pill(o[0], o[1], o[2])),
            sub="flagged " + ui.when(flagged))
    if live:
        ui.note("This alert's window is still open, so **nothing after the "
                "flagged hour is shown** — revealing what happened next would "
                "turn a surveillance tool into a hindsight demo.")

    hi = flagged if live else flagged + hours * HOUR
    lo = flagged - 30 * DAY
    price = data.bars(ticker, lo, hi)

    # ---- the indicators: the reason this hour was flagged ---------------
    st.subheader("What stood out", anchor=False)
    ind = {i["feature"]: i for i in _indicators(row, price)}
    vmult = _volume_multiple(row, price)
    vz = ind.get("volume_z")
    label_, move = _move(row)
    mv = {"4h": ind.get("ret_4h"), "24h": ind.get("ret_24h")}.get(label_)
    cards = [
        ui.indicator("Trading volume",
                     f"{vmult:.1f}× usual" if vmult else _fmt_sd(row.get("volume_z")),
                     (f"{_fmt_sd(row.get('volume_z'))} vs normal · same hour, past 30 days"
                      if vmult else "vs this stock's normal"),
                     vz["pct"] if vz else None),
        ui.indicator("Price move", move, label_, mv["pct"] if mv else None),
        ui.indicator("Last 8-K filing", _since_8k(row),
                     "a long quiet stretch makes a move stand out"),
        ui.indicator("News", _news_words(row),
                     "news is off for the live monitor"
                     if pd.isna(row.get("hours_since_news")) else ""),
    ]
    for col, h in zip(st.columns(4), cards):
        col.markdown(h, unsafe_allow_html=True)

    with st.expander("All indicators, against their trailing normal"):
        table = [{"feature": i["feature"], "at the flagged hour": i["fmt"](i["value"]),
                  "trailing median": i["fmt"](i["median"]),
                  "trailing 5–95%": f"{i['fmt'](i['lo'])} … {i['fmt'](i['hi'])}",
                  "percentile": f"{i['pct']:.0f}th"} for i in ind.values()]
        for col in ("days_since_last_8k", "hours_since_news", "news_count_24h"):
            if col in row.index and pd.notna(row.get(col)):
                table.append({"feature": col, "at the flagged hour":
                              _since_8k(row) if col == "days_since_last_8k"
                              else _news_words(row), "trailing median": "—",
                              "trailing 5–95%": "—", "percentile": "—"})
        if table:
            st.dataframe(pd.DataFrame(table), width="stretch", hide_index=True)
        else:
            st.caption("No price history stored for this window.")
        st.caption(f"Score {row['score']:.3f} against threshold "
                   f"{row['threshold']:.3f} · noticed {ui.when(row['raised_utc'], False)}")

    # ---- the chart --------------------------------------------------------
    st.subheader("Price and volume", anchor=False)
    filed_at = (int(row["t0_utc"]) if not live and state == "filed"
                and pd.notna(row.get("t0_utc")) else None)
    if not data.db_present():
        st.caption("No local database, so no price bars — rebuild it with the "
                   "Phase 2–3 collectors.")
    elif price.empty or (data.bars_through() or 0) < flagged:
        st.caption("No local price bars for this hour — the price history held "
                   "here ends " + ui.when(data.bars_through(), False) + "; the "
                   "live monitor fetches its own bars on another machine.")
    else:
        st.caption("Hourly, 30 days before the flag" + ("" if live else
                   f" and {hours} hours after") + ". Dashed = flagged hour"
                   + (" · solid = the 8-K went public" if filed_at else "") + ".")
        _price_chart(price, row, flagged, filed_at)

    # ---- context, in tabs -------------------------------------------------
    t_news, t_follow, t_files, t_similar = st.tabs(
        ["News", "What followed", "Filing history", "Similar past cases"])
    with t_news:
        _news_panel(ticker, lo, hi)
    with t_follow:
        _what_followed(row, state, live)
    with t_files:
        _filing_history(ticker)
    with t_similar:
        _similar_cases(row)


def _news_item(art: pd.Series) -> str:
    title = html.escape(str(art["title"]))
    url = art.get("url")
    head = (f'<a href="{html.escape(str(url))}" target="_blank">{title}</a>'
            if isinstance(url, str) and url.startswith("http") else
            f'<span style="font-weight:550">{title}</span>')
    src = art.get("source_name")
    return (f'<div class="fp-news">{head}<div class="fp-sub">'
            f'{ui.when(art["published_utc"], False)}'
            + (f' · <i>{html.escape(str(src))}</i>' if isinstance(src, str) else "")
            + '</div></div>')


def _news_panel(ticker: str, lo: int, hi: int) -> None:
    n = data.news(ticker, lo, hi)
    through = data.news_through()
    if n.empty:
        if through is not None and hi > through:
            st.caption(f"No articles on record. News was collected for the study "
                       f"window only (through {ui.when(through, False)}), so this "
                       f"is a gap in the data, not a quiet stretch.")
        else:
            st.caption("No articles in these 30 days — a quiet stretch before a "
                       "move is the interesting shape, not a gap in the data.")
        return
    k = int(data.config()["dashboard"]["news_preview"])
    st.markdown("".join(_news_item(a) for _, a in n.head(k).iterrows()),
                unsafe_allow_html=True)
    if len(n) > k:
        with st.expander(f"Show {len(n) - k} more headlines"):
            st.markdown("".join(_news_item(a) for _, a in n.iloc[k:].iterrows()),
                        unsafe_allow_html=True)
    st.caption("Headlines quoted as published, with their *publisher*.")


def _filing_history(ticker: str) -> None:
    f = data.filings(ticker)
    if f.empty:
        st.caption("No 8-K filings on record.")
        return
    st.dataframe(pd.DataFrame({
        f"accepted ({ui.zone_label()})": f["acceptance_utc"].map(lambda t: ui.when_parts(t)[0]),
        "filing": [data.filing_url(c, a) for c, a in zip(f["cik"], f["accession_no"])],
        "what it was": f["items"].map(data.item_labels),
    }), width="stretch", hide_index=True, height=300, column_config={
        "what it was": st.column_config.TextColumn(width="large"),
        "filing": st.column_config.LinkColumn("filing", display_text="sec.gov ↗")})
    st.caption("Item 2.02 (results) is scheduled; the rest count as unscheduled.")
    when = dict(zip(f["accession_no"], f["acceptance_utc"]))
    what = dict(zip(f["accession_no"], f["items"]))
    pick = st.selectbox("Summarise a filing", list(f["accession_no"]),
                        key=f"summary-pick-{ticker}",
                        format_func=lambda a: f"{ui.when(when[a], False)} · {what[a] or '—'}")
    _llm_summary(pick, "history")


def _similar_cases(row: pd.Series) -> None:
    """Look-alike pre-filing stretches. The caption is binding: on validation
    the look-alike's filing type matched what followed no better than chance."""
    ui.section("Similar past cases",
               "Other companies' last 14 hours before a filing that looked most "
               "like this one. Context, not a forecast — tested on past data, "
               "the look-alike's filing type matched what followed no more often "
               "than a guess.")
    cases = data.similar_cases(row["ticker"], int(row["ts_utc"]))
    if cases.empty:
        st.caption("No look-alikes on record for this hour "
                   "(`python -m src.live.similar_cases`).")
        return
    st.dataframe(pd.DataFrame({
        "company": cases["case_ticker"].map(lambda t: f"{data.company(t)} · {t}"),
        f"filed ({ui.zone_label()})": cases["case_t0_utc"].map(lambda t: ui.when_parts(t)[0]),
        "what it was": cases["case_items"].map(data.item_labels),
        "closeness": cases["distance"].map(lambda d: f"{d:.2f}"),
    }), width="stretch", hide_index=True, column_config={
        "what it was": st.column_config.TextColumn(width="large"),
        "closeness": st.column_config.TextColumn(help="Smaller is closer.")})


def _what_followed(row: pd.Series, state: str, live: bool) -> None:
    """The 8-K that followed, quoted verbatim — only once the window closed."""
    hours = data.window_hours()
    if live or state == "open":
        st.caption(f"The {hours}-hour window is still open, so what followed is not shown yet.")
        return
    if state == "none":
        st.caption(f"No 8-K followed within {hours} hours (wall-clock) — the "
                   f"outcome for most alerts. A footprint is a reason to look, "
                   f"not a prediction.")
        return
    if state != "filed":
        st.caption("No outcome is on record for this alert yet.")
        return
    acc = row.get("accession_no")
    lead = row.get("lead_trading_h")
    st.markdown(f"**8-K made public {ui.when(row.get('t0_utc'))}**"
                + (f" · {float(lead):.1f} trading hours after the flag"
                   if pd.notna(lead) else "")
                + f"  \n{data.item_labels(row.get('item_code'))}")
    info = data.what_followed(acc)
    if info and info["quotes"]:
        names = {str(k): v for k, v in (data.config()["items"].get("names") or {}).items()}
        for code, quote in info["quotes"]:
            st.markdown(f"**Item {code}** — {names.get(code, '')}\n\n> {quote}")
    elif info and info["note"]:
        st.caption(f"No quotation: {info['note']}.")
    if (info or {}).get("url"):
        st.markdown(f"[Open the full filing on sec.gov ↗]({info['url']})")
    _llm_summary(acc, "followed")


def _llm_summary(accession_no, key: str) -> None:
    """A plain-language summary, made only on click (sent to Groq), then saved."""
    from src.live import summaries

    f = data.filing(accession_no)
    if f is None:
        return
    saved = data.saved_summary(accession_no)
    if saved is None:
        if not st.button("Generate summary", key=f"summary-{key}-{accession_no}",
                         help="Sends this filing's text to an AI model on Groq "
                              "for a short summary. Made once, then saved."):
            return
        with st.spinner("Reading the filing…"):
            try:
                saved = summaries.generate(data.config(), accession_no, f["cik"],
                                           f["primary_doc"], f["items"],
                                           ticker=f["ticker"])
            except summaries.SummaryError as exc:
                st.error(f"No summary: {exc}.")
                return
        data.saved_summary.clear()
    with _card(f"sum-{key}"):
        st.markdown("**Summary** · " + data.item_labels(f["items"]))
        st.markdown(saved["summary"])
    st.caption(f"Written by an AI model ({saved['model']}) on "
               f"{ui.when(saved['created_utc'], False)}. It can be wrong — the "
               f"filing on sec.gov is the record.")


# ==========================================================================
# 4 · LIVE RECORD
# ==========================================================================
def _rate_bars(r: pd.DataFrame, order: list, xlab: str) -> go.Figure:
    fig = go.Figure()
    for kind, colour in (("unscheduled", ui.SERIES), ("scheduled", ui.SCHED)):
        k = r[r["kind"] == kind].set_index("group").reindex(order).dropna(subset=["n"])
        if k.empty:
            continue
        fig.add_trace(go.Bar(
            x=list(k.index), y=k["rate"] * 100, name=f"followed by {kind} 8-K",
            marker=dict(color=colour),
            error_y=dict(type="data", symmetric=False, array=(k["hi"] - k["rate"]) * 100,
                         arrayminus=(k["rate"] - k["lo"]) * 100,
                         color=ui.CONTROL, thickness=1.2, width=4),
            text=[f"{v:.1f}%" for v in k["rate"] * 100], textposition="outside",
            customdata=k[["hits", "n"]].to_numpy(),
            hovertemplate=f"{kind}: %{{customdata[0]:.0f}} of %{{customdata[1]:,.0f}}"
                          "<extra></extra>"))
    fig = ui.chart(fig, 290, "% of new alerts", legend=True)
    fig.update_layout(barmode="group", bargap=.35, bargroupgap=.06, hovermode="closest")
    fig.update_yaxes(ticksuffix="%")
    return fig


def _live_by_detector(df: pd.DataFrame) -> bool:
    g = df.assign(_who=df["detector"].map(_plain))
    by = data.rates_by(g, g["_who"])
    if by.empty:
        st.caption("No graded new alerts yet.")
        return False
    order = [_plain(d) for d in data.config()["dashboard"]["plain_names"]]
    order = [o for o in order if o in set(by["group"])]
    order += sorted(set(by["group"]) - set(order))
    st.plotly_chart(_rate_bars(by, order, ""), width="stretch")
    st.caption("Share of new alerts followed by an 8-K within two days; the thin "
               "line is the uncertainty range. By chance, a random stock files a "
               "results 8-K under 1% of the time and a surprise one about 4%.")
    return True


def _live_charts(df: pd.DataFrame, hours: int) -> None:
    level = float(data.config()["dashboard"]["rate_interval"])
    ui.section("How the live rate behaves",
               f"New flags only — one per stock per episode — with a closed "
               f"{hours}-hour window, outside data incidents. Bars carry a "
               f"{level:.0%} interval.")
    left, right = st.columns(2, gap="medium")
    with left, _card("lv1"):
        st.markdown("##### Which detector's alerts came true?")
        if not _live_by_detector(df):
            return
    week = pd.to_datetime(df["ts_utc"], unit="s", utc=True).dt.tz_localize(None) \
        .dt.to_period("W-SUN").dt.start_time
    by_week = data.rates_by(df, week)
    min_n = int(data.config()["dashboard"]["week_min_flags"])
    by_week = by_week[by_week["n"] >= min_n]
    with right, _card("lv2"):
        st.markdown("##### Is it holding up week to week?")
        fig = go.Figure()
        for kind, colour, dash in (("unscheduled", ui.SERIES, "solid"),
                                   ("scheduled", ui.SCHED, "dash")):
            k = by_week[by_week["kind"] == kind].sort_values("group")
            fig.add_trace(go.Scatter(
                x=list(k["group"]) + list(k["group"])[::-1],
                y=list(k["hi"] * 100) + list(k["lo"] * 100)[::-1], mode="lines",
                fill="toself", fillcolor=ui.BAND, line=dict(width=0),
                hoverinfo="skip", showlegend=False))
            fig.add_trace(go.Scatter(
                x=k["group"], y=k["rate"] * 100, mode="lines+markers",
                name=f"followed by {kind} 8-K", line=dict(color=colour, width=2, dash=dash),
                marker=dict(size=7, color=colour),
                hovertemplate=f"{kind}: %{{y:.1f}}%<extra></extra>"))
        fig = ui.chart(fig, 290, "% of new alerts", legend=True)
        fig.update_yaxes(rangemode="tozero", ticksuffix="%")
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Weeks with at least {min_n} graded alerts; shaded = uncertainty.")

    g = data.counted(df)
    if "episode_start" in g:
        g = g[g["episode_start"]]
    g = g[(g["outcome_state"] == "filed") & g["lead_trading_h"].notna()]
    if g.empty or "filed_unscheduled" not in g:
        return
    with _card("lv3"):
        st.markdown("##### How much warning did a hit give?")
        fig = go.Figure()
        for kind, col, colour in (("unscheduled", "filed_unscheduled", ui.SERIES),
                                  ("scheduled", "filed_scheduled", ui.SCHED)):
            k = g[g[col].fillna(0).astype(int) == 1]["lead_trading_h"]
            if k.empty:
                continue
            fig.add_trace(go.Histogram(
                x=k, xbins=dict(start=0, size=1), marker=dict(color=colour),
                name=f"{kind} ({len(k):,}, median {k.median():.1f} h)", opacity=.85,
                hovertemplate=f"{kind}: %{{y}}<extra></extra>"))
        fig = ui.chart(fig, 250, "new alerts", legend=True)
        fig.update_layout(barmode="group", bargap=.15, hovermode="closest")
        fig.update_xaxes(title=dict(text="trading hours from alert to the 8-K",
                                    font=dict(size=11, color=ui.MUTED)))
        st.plotly_chart(fig, width="stretch")


def live_record() -> None:
    df = data.alerts_with_outcomes()
    st.title("Live record", anchor=False)
    if df.empty:
        ui.note("The live alert log is empty.")
        return
    hours = data.window_hours()
    split = data.split_hit_rates(df)
    cov = data.coverage()
    st.caption(f"Every alert written down before the answer was known, then "
               f"checked: did an 8-K follow within {hours} hours (wall-clock)?")

    c = st.columns(4)
    ui.stat(c[0], "Alerts logged", ui.num(cov["logged"]),
            "Append-only and hash-chained; committed to git after every run.")
    ui.stat(c[1], "Windows closed", ui.num(cov["answerable"]),
            f"{hours} hours have passed, so an answer exists.")
    ui.stat(c[2], "Graded", ui.num(cov["graded"]), "Closed, with an outcome on record.")
    ui.stat(c[3], "Not scored", ui.num(cov["unscored"]),
            "Closed, but nobody has looked the answer up yet.")

    h = st.columns(3)
    ui.stat(h[0], "Unscheduled — the headline",
            ui.pct(split["unscheduled_rate"], 1) if split["unscheduled_rate"] is not None else "—",
            f"{split['unscheduled']} of {split['resolved']} graded alerts.")
    ui.stat(h[1], "Scheduled (item " + ", ".join(data.config()["items"]["scheduled"]) + ")",
            ui.pct(split["scheduled_rate"], 1) if split["scheduled_rate"] is not None else "—",
            f"{split['scheduled']} of {split['resolved']}. Results dates are "
            f"published weeks ahead — the easy half.")
    ui.stat(h[2], "Any 8-K (not the headline)",
            ui.pct(split["pooled"], 1) if split["pooled"] is not None else "—",
            "Routine filings included; never quoted alone.")

    _live_charts(df, hours)

    with st.expander("About these numbers"):
        st.markdown(ui.honest_rate(split, hours))
        clusters = data.alert_clusters(df)
        st.markdown(
            "- **Not comparable to the offline precision.** Live, every bar is "
            "its own window, so one sustained anomaly writes several alerts — "
            + "; ".join(f"{_plain(n)}: {ui.num(c['alerts'])} alerts in "
                        f"{ui.num(c['clusters'])} clusters"
                        for n, c in sorted(clusters.items())) + ".\n"
            "- **Append-only, checkably.** Each row hashes itself and the row "
            "before (`python -m src.live.alertlog --verify`); git history covers "
            "truncation.\n"
            + (f"- **{cov['incident']:,} alerts sit inside a recorded data "
               f"incident** and feed no rate. "
               + " ".join(f"*{i['label']}*: {i['reason']}" for i in data.incidents())
               + "\n" if cov.get("incident") else "")
            + (f"- **{cov['unscored']:,} closed windows have no grade yet** — "
               f"shown as *not scored*, never as misses "
               f"(`python -m src.live.outcomes`).\n" if cov["unscored"] else ""))
        q = data.quarantine()
        if not q.empty:
            st.markdown(f"- The volume check quarantined **{len(q):,} "
                        f"stock-sessions** whose hourly volumes contradicted the "
                        f"vendor's daily total; they were never scored.")

    with st.expander(f"Full alert log ({len(df):,} rows)"):
        bar_at, local = ui.when_columns(df["ts_utc"])
        names = data.company_names()
        show = pd.DataFrame({
            f"bar ({ui.zone_label()})": bar_at,
            "local": local,
            "company": df["ticker"].map(lambda t: names.get(t, t)),
            "symbol": df["ticker"],
            "detector": df["detector"].map(_plain),
            "score": df["score"].map(lambda v: f"{v:.3f}"),
            "threshold": df["threshold"].map(lambda v: f"{v:.3f}"),
            "outcome": (df["outcome_state"].map(data.OUTCOME_WORDS).where(
                ~df["incident"], "Data incident — not counted")
                if "incident" in df else df["outcome_state"].map(data.OUTCOME_WORDS)),
            "8-K type": data.outcome_slice(df),
            "lead (trading h)": df.get("lead_trading_h", pd.Series(index=df.index))
                                  .map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
        })
        st.dataframe(show, width="stretch", hide_index=True, height=460)
        st.caption("Lead is in trading hours; the outcome window is wall-clock — "
                   "a company can file overnight.")


# ==========================================================================
# 5 · METHODOLOGY — the evaluation, for an examiner
# ==========================================================================
#: Phase 10 artifacts, newest FIRST. The two 2026-09-08 files are VOID: their
#: frame gave a positive 48 bars and a quiet window one, so pure noise scored
#: 29.6x. Preferring either would put a disowned number on screen.
_PHASE10 = (
    ("phase10/FINAL-test-evaluation-r2.csv",
     "Phase 10 final evaluation on the sealed test set, re-run once on "
     "2026-09-10 after the evaluation frame was corrected."),
    ("phase10/FINAL-test-evaluation-corrected.csv",
     "⚠ **VOID — shown only because the 2026-09-10 re-run is missing.** Its "
     "frame ranked on window length (pure noise scored 29.6x). Do not quote."),
    ("phase10/FINAL-test-evaluation.csv",
     "⚠ **VOID — the original 2026-09-08 file, uncorrected.** Pure noise scored "
     "29.6x on its frame, and three arithmetic defects stand. Do not quote."),
)
#: Phase 8 news ablation on the corrected frame (2026-09-10).
_P8_WITHOUT = "baseline-comparison-val-r2.csv"
_P8_WITH = "p8-with-news-val-r2.csv"

_LIFT_CAVEAT = (
    "**The `lift vs floor` column in THIS file is not trustworthy.** Its frame "
    "rewarded window length: a scorer made of pure random noise reaches 29.6× "
    "lift on it. Load `FINAL-test-evaluation-r2.csv` instead.")

_NULL_NOTE = (
    "**Every row can be checked against a `random_noise` baseline**, run "
    "through the identical path. A scorer that knows nothing must land on the "
    "always-quiet floor; if it reads above it, the frame is broken.")

_CLOCK_NOTE = (
    "**The unscheduled lifts in this table are mostly time of day, not a "
    "footprint.** Filings land after the close, so 89.5% of unscheduled "
    "pre-filing windows end on the session's busiest last bar. A clock-only "
    "detector scores 6.7× here. The fair comparison is **Same hour of day** below.")

_SAME_HOUR = "footprint-net/holdout/comparison_same_hour.csv"
_LIFT_CI = "footprint-net/holdout/lift_ci.csv"


def _same_hour() -> None:
    table = data.comparison(_SAME_HOUR)
    ui.section("Same hour of day — the fair comparison",
               "Closing-bar windows only, so the clock is worth nothing. Fresh "
               "data (Aug 1 – Oct 17 2026), looked at once. A range is the "
               "spread over 5 seeds.")
    if table.empty:
        st.caption("Not built yet: `python -m src.baselines.footprint_review --split holdout`.")
        return
    table = table.assign(group=table["baseline"].map(_family))
    cols = {}
    for sl in ("scheduled", "unscheduled"):
        v = table[table["slice"] == sl].groupby("group")["lift"].agg(["min", "max"])
        cols[f"{sl} lift"] = v.apply(
            lambda r: f"{r['min']:.2f}×" if abs(r["max"] - r["min"]) < .005
            else f"{r['min']:.2f}–{r['max']:.2f}×", axis=1)
        cols[f"_{sl}"] = v["max"]
    show = pd.DataFrame(cols).sort_values("_scheduled", ascending=False)
    st.dataframe(show[[c for c in show if not c.startswith("_")]]
                 .rename(index=_label).rename_axis("detector").reset_index(),
                 width="stretch", hide_index=True)
    ci = data.comparison(_LIFT_CI)
    if not ci.empty:
        rows = ci[ci["detector"].str.startswith("footprint_")
                  & ~ci["detector"].str.contains("surprise")
                  & (((ci["slice"] == "scheduled") & (ci["reference"] == "volume_zscore"))
                     | ((ci["slice"] == "unscheduled") & (ci["reference"] == "ticker_prior")))]
        st.dataframe(pd.DataFrame({
            "slice": rows["slice"], "FootprintNet": rows["detector"],
            "against": rows["reference"],
            "lift ratio": rows["lift_ratio"].map(lambda v: f"{v:.2f}×"),
            "95% interval": [f"{a:.2f}–{b:.2f}×" for a, b in zip(rows["ci_lo"], rows["ci_hi"])],
            "draws it wins": rows["p_better"].map(lambda v: ui.pct(v, 0)),
        }), width="stretch", hide_index=True)
        st.caption("Resampling whole stocks. An interval above 1× means the gap is not luck.")


def _event_study() -> None:
    t = data.event_study()
    if t.empty:
        st.caption("No event-study table yet (`python -m src.eval.event_study`).")
        return
    t = t[t["bar"].notna()]
    ui.section("The footprint itself — trading around t₀",
               "Every train/validation event lined up on its own t₀, in trading-"
               "hour bars. Grey = the same stock ten sessions earlier at the same "
               "time of day — what \"unusual\" has to beat.")

    def facet(col: str, ylab: str, scale: float, fmt: str) -> go.Figure:
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=.04,
                            subplot_titles=("Unscheduled", "Scheduled"))
        for c, (sl, colour, dash) in enumerate(
                (("unscheduled", ui.SERIES, "solid"), ("scheduled", ui.SCHED, "dash")), 1):
            ev = t[t["slice"] == sl].sort_values("bar")
            ctl = t[t["slice"] == f"{sl} control"].sort_values("bar")
            fig.add_trace(go.Scatter(
                x=ctl["bar"], y=ctl[col] * scale, mode="lines", name="control",
                legendgroup="c", showlegend=c == 1,
                line=dict(color=ui.CONTROL, width=1.4, dash="dot"),
                hovertemplate=f"control %{{y:{fmt}}}<extra></extra>"), 1, c)
            fig.add_trace(go.Scatter(
                x=ev["bar"], y=ev[col] * scale, mode="lines",
                name=f"{sl} ({int(ev['n_events'].max()):,})",
                line=dict(color=colour, width=2, dash=dash),
                hovertemplate=f"{sl} %{{y:{fmt}}}<extra></extra>"), 1, c)
            fig.add_vline(x=-.5, line_dash="dash", line_color=ui.MARKER, line_width=1,
                          row=1, col=c)
        fig = ui.chart(fig, 290, ylab, legend=True)
        fig.update_xaxes(title=dict(text="trading-hour bars from t₀",
                                    font=dict(size=11, color=ui.MUTED)))
        fig.update_layout(margin=dict(t=40, b=40, l=6, r=6),
                          legend=dict(y=-.32, yanchor="top"))
        fig.update_annotations(font=dict(size=12, color=ui.MUTED))
        return fig

    st.plotly_chart(facet("share_above_threshold", "% of events with unusual volume",
                          100, ".1f"), width="stretch")

    def at(sl, bar):
        r = t[(t["slice"] == sl) & (t["bar"] == bar)]
        return float(r["share_above_threshold"].iloc[0]) if len(r) else float("nan")

    u, uc = at("unscheduled", -1), at("unscheduled control", -1)
    st.caption(f"Last hour before t₀: **{u:.1%}** of unscheduled events clear the "
               f"threshold against {uc:.1%} for the control (~{u / uc:.1f}×). The "
               f"saw-tooth is the opening hour, present in both lines.")
    with st.expander("Does the price move too?"):
        st.plotly_chart(facet("abs_rel_ret_median_pct", "median |move vs SPY| (%)",
                              1, ".2f"), width="stretch")
        st.caption("Barely before t₀, sharply at it: the footprint is in volume, not price.")


def _news_ablation(without: pd.DataFrame, with_news: pd.DataFrame, variant: str) -> None:
    ui.section("Phase 8 — does the news channel help?",
               "Gradient boosting with and without news features, validation "
               "split, corrected frame. Read the lift against the random-noise column.")
    slices = ["all", "scheduled", "unscheduled"]

    def pick(df, base):
        d = df[(df.t0_variant == variant) & (df.baseline == base)]
        return d.set_index("slice").reindex(slices)

    a, b = pick(without, "gradient_boosting"), pick(with_news, "gradient_boosting")
    noise = with_news[(with_news.t0_variant == variant)
                      & with_news.baseline.str.startswith("random_noise")]
    lo = noise.groupby("slice")["lift"].min().reindex(slices)
    hi = noise.groupby("slice")["lift"].max().reindex(slices)
    hits_a = (a.precision * a.n_alerts).round()
    hits_b = (b.precision * b.n_alerts).round()
    st.dataframe(pd.DataFrame({
        "slice": slices,
        "lift without news": a["lift"].map(lambda v: f"{v:.2f}×").to_numpy(),
        "lift with news": b["lift"].map(lambda v: f"{v:.2f}×").to_numpy(),
        "random noise": [f"{l:.2f}–{h:.2f}×" for l, h in zip(lo, hi)],
        "hits (without → with)": [f"{int(x)} → {int(y)}" for x, y in zip(hits_a, hits_b)],
        "lead without": a["median_lead_trading_h"].map(lambda v: f"{v:.1f} h").to_numpy(),
        "lead with": b["median_lead_trading_h"].map(lambda v: f"{v:.1f} h").to_numpy(),
    }), width="stretch", hide_index=True)
    clear = [sl for sl in slices if b.loc[sl, "lift"] > hi[sl]]
    st.caption((f"With news it clears the noise range on: {', '.join(clear)}. "
                if clear else "With news it clears the noise range on no slice. ")
               + "Not yet a significant gain; news also shortens the warning.")


def methodology() -> None:
    table, source = pd.DataFrame(), ""
    for name, caption in _PHASE10:
        table = data.comparison(name)
        if not table.empty:
            source = caption
            break
    if table.empty:
        table = data.comparison(_P8_WITHOUT)
    st.title("Methodology", anchor=False)
    if table.empty:
        ui.note("No comparison table built yet.")
        return
    st.caption("How the detectors were measured, against what, and on which data.")

    pooled = table[table["slice"] == "all"]["base_rate"].dropna()
    rate = float(pooled.iloc[0]) if len(pooled) else None
    void = "re-run" not in source
    with st.expander("Measurement rules", expanded=False):
        st.markdown(
            "**Plain accuracy is not reported anywhere, by design.** "
            + (f"Only **{rate * 100:.3f}%** of hours precede an event, so always "
               f"saying \"nothing is coming\" is **{(1 - rate) * 100:.2f}%** "
               f"accurate and useless. " if rate is not None else "")
            + "The headline is precision at the fixed alert budget.\n\n"
            "**Scheduled and unscheduled are never pooled.** Results dates are "
            "published weeks ahead; pooling would let the easy half carry the "
            "number.\n\n" + ("" if void else _NULL_NOTE))
        if source:
            st.caption(f"Source: {source}")
    if void:
        st.warning(_LIFT_CAVEAT)

    c1, c2, _ = st.columns([1, 1.6, 1])
    variants = sorted(table["t0_variant"].unique())
    variant = c1.selectbox(
        "t₀ variant", variants,
        index=variants.index("news_adjusted") if "news_adjusted" in variants else 0,
        help="`filing` = 8-K acceptance time. `news_adjusted` = the earlier of that "
             "and the first news article — the honest clock.")
    sl = c2.radio("Slice", ["all", "scheduled", "unscheduled"], horizontal=True)
    view = table[(table["t0_variant"] == variant) & (table["slice"] == sl)] \
        .sort_values("precision", ascending=False)

    ui.section("Detector comparison", "Precision at the fixed alert budget, sealed test set.")
    if len(view):
        top = view.iloc[0]
        noise = view[view.baseline.str.startswith("random_noise")]["lift"]
        st.success(f"**{top['baseline']}** leads this slice at "
                   f"**{ui.pct(top['precision'], 3)}** precision, "
                   f"{top['lift']:.1f}× the do-nothing floor"
                   + (f" (random noise: {noise.min():.1f}–{noise.max():.1f}×)"
                      if len(noise) else "")
                   + ". If a simple baseline wins, it is shown winning.")
    st.dataframe(pd.DataFrame({
        "detector": view["baseline"].map(_label),
        "precision": view["precision"].map(lambda v: ui.pct(v, 3)),
        "ceiling": view["max_precision"].map(lambda v: ui.pct(v, 2)),
        "lift vs floor": view["lift"].map(lambda v: f"{v:.1f}×"),
        "recall": view["recall"].map(lambda v: ui.pct(v, 1)),
        "median lead": view["median_lead_trading_h"].map(
            lambda v: "—" if pd.isna(v) else f"{v:.1f} h"),
        "alerts": view["n_alerts"].map(ui.num),
    }), width="stretch", hide_index=True)
    if sl != "scheduled":
        st.warning(_CLOCK_NOTE)

    _same_hour()
    _event_study()

    with st.expander("Calibration and action distribution"):
        ui.section("Calibration", "When a detector says 70%, is it right ~70% of the time?")
        st.dataframe(view[["baseline", "brier", "brier_skill_score", "ece"]],
                     width="stretch", hide_index=True)
        st.caption("Blank is honest: CUSUM and the volume z-score emit scores that "
                   "are **not probabilities**, so they get no Brier or ECE.")
        ui.section("Action distribution", "WAIT vs FLAG per detector.")
        st.dataframe(view[["baseline", "n_wait_hours", "n_flag_hours",
                           "pct_hours_flagged", "pct_windows_alerted", "degenerate"]],
                     width="stretch", hide_index=True)

    with_news, without = data.comparison(_P8_WITH), data.comparison(_P8_WITHOUT)
    if not with_news.empty and not without.empty:
        _news_ablation(without, with_news, variant)
