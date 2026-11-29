"""Design system and binding-rule helpers for the dashboard.

DESIGN LANGUAGE. A light base theme, set in `.streamlit/config.toml`
(colours, Inter / JetBrains Mono, radius), plus an opt-in **dark mode**
(the toggle beside the page tabs): the same design repainted, `_DARK_CSS`,
with a twin palette, `_DARK`, that keeps every colour's meaning. Both palettes are fixed, so
every colour is still chosen against a known background — the earlier
dark-mode breakage came from hardcoding colour in an *unthemed* app. Read
colours as `ui.INK` etc. (resolved per viewer session), never as copies taken
at import time. Every screen builds from the components here, so spacing, type
and colour stay consistent.

THE BINDING RULES (`UI-context.md`), kept as functions rather than prose:

  rule 2  `footprint`, never "insider trading", never an implied person
  rule 5  never plain accuracy; the headline is precision at the alert budget
  rule 6  the budget is on screen, with how much of it is spent
  rule 7  every timestamp carries its timezone AND whether the market was open
  rule 9  the disclaimer is on every screen
"""
from __future__ import annotations

import datetime as dt
import html
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.utils.timeutils import is_market_open

# --------------------------------------------------------------------------
# palette — one meaning per colour
# --------------------------------------------------------------------------
#: Two palettes with the same keys and the same meaning per key. Screens read
#: `ui.INK`, `ui.SERIES`, … ; the module `__getattr__` below answers from the
#: palette of the *current viewer's* session, so one viewer switching to dark
#: mode never repaints another viewer's page (sessions share this module).
_LIGHT = {
    "INK": "#141A2E", "MUTED": "#6B7385", "LINE": "#E3E6EE",
    "SURFACE": "#FFFFFF", "PRIMARY": "#3F51D9",
    # Unscheduled (the headline) and scheduled — the slice colours on charts.
    "SERIES": "#3F51D9", "SCHED": "#12A594",
    # Alert severity — the flagged-hour marker and the strength badges.
    "MARKER": "#E8590C", "CONTROL": "#9AA3B5", "DIM": "#CBD1DD",
    "EMPTY": "#E9ECF3",
    "BAND": "rgba(63,81,217,.10)", "GRID": "rgba(20,26,46,.07)",
}
#: Dark mode: the light theme's twin. Same hues and the same meaning per key,
#: lifted just enough to read on a dark ground — indigo = unscheduled,
#: teal = scheduled, orange = severity.
_DARK = {
    "INK": "#E6E8EF", "MUTED": "#9098AB", "LINE": "#2A3040",
    "SURFACE": "#171B26", "PRIMARY": "#7B8BFF",
    "SERIES": "#7B8BFF", "SCHED": "#2BC4AE",
    "MARKER": "#F7894A", "CONTROL": "#6B7385", "DIM": "#3A4152",
    "EMPTY": "#262C3A",
    "BAND": "rgba(123,139,255,.14)", "GRID": "rgba(230,232,239,.07)",
}


def is_dark() -> bool:
    try:
        return bool(st.session_state.get("dark"))
    except Exception:  # no script run context (imports, tests)
        return False


def palette() -> dict[str, str]:
    return _DARK if is_dark() else _LIGHT


def __getattr__(name: str) -> str:
    if name in _LIGHT:
        return palette()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

#: Strength band → (text colour, background) for badges.
_BAND_COLOURS = {
    "extreme": ("#B42318", "#FEE4E2"),
    "strong": ("#C4320A", "#FFEAD5"),
    "elevated": ("#B54708", "#FEF0C7"),
    "marginal": ("#475467", "#EEF0F4"),
    "model": ("#5925DC", "#EBE9FE"),
}

DISCLAIMER = (
    "Research prototype — not investment advice, and not evidence of "
    "wrongdoing. A **footprint** is unusual public trading ahead of a "
    "disclosure; it has innocent explanations and identifies no person, fund "
    "or intent."
)

#: Severity bands, FIXED (not recomputed per render) so "Strong" means the same
#: thing on Tuesday as on Monday. Set from the observed distribution of the
#: rule detectors' score / threshold.
_BANDS = [(10.0, "Extreme"), (4.0, "Strong"), (2.0, "Elevated"), (0.0, "Marginal")]

#: The brand mark: rising volume bars, the last one a spike in the severity
#: colour — the footprint before the news.
def logo_svg() -> str:
    p = palette()
    return (
        '<svg class="fp-mark" width="30" height="30" viewBox="0 0 32 32" aria-hidden="true">'
        f'<rect width="32" height="32" rx="8" fill="{p["PRIMARY"]}"/>'
        '<rect x="7" y="17" width="3.6" height="8" rx="1.2" fill="#fff" opacity=".55"/>'
        '<rect x="12.4" y="14" width="3.6" height="11" rx="1.2" fill="#fff" opacity=".75"/>'
        '<rect x="17.8" y="15.5" width="3.6" height="9.5" rx="1.2" fill="#fff" opacity=".9"/>'
        f'<rect x="23.2" y="7" width="3.6" height="18" rx="1.2" fill="{p["MARKER"]}"/>'
        '</svg>')


def _css(p: dict[str, str]) -> str:
    INK, MUTED, LINE, SURFACE, PRIMARY = (
        p[k] for k in ("INK", "MUTED", "LINE", "SURFACE", "PRIMARY"))
    return f"""
<style>
  /* Chrome: no sidebar, no default header — navigation lives in the top bar. */
  [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"],
  [data-testid="stSidebarCollapseButton"] {{ display: none !important; }}
  header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
  .block-container {{ padding-top: 1.1rem !important; padding-bottom: 2.5rem;
                      max-width: 1320px; }}
  h1 {{ font-size: 1.55rem !important; letter-spacing: -.02em; }}
  h2 {{ font-size: 1.12rem !important; letter-spacing: -.01em;
        margin-top: 1.4rem !important; }}
  h3 {{ font-size: .98rem !important; }}

  /* Top bar */
  .fp-top {{ display:flex; align-items:center; justify-content:space-between;
             gap:1rem; flex-wrap:wrap; padding:.2rem 0 .7rem 0; }}
  .fp-brand {{ display:flex; align-items:center; gap:.65rem; }}
  .fp-word {{ font-weight:700; font-size:1.08rem; color:{INK};
              letter-spacing:-.015em; line-height:1.1; }}
  .fp-tag {{ font-size:.74rem; color:{MUTED}; line-height:1.2; }}
  .fp-clock {{ display:flex; align-items:center; gap:.6rem; font-size:.8rem;
               color:{MUTED}; flex-wrap:wrap; }}
  .fp-clock b {{ color:{INK}; font-weight:600; }}

  /* Navigation: the keyed radio, restyled as tabs. */
  .st-key-nav [role="radiogroup"] {{ gap:.25rem; border-bottom:1px solid {LINE};
                                     width:100%; flex-wrap:wrap; }}
  .st-key-nav label {{ padding:.5rem .9rem .55rem .9rem; margin:0 !important;
                       border-bottom:2px solid transparent; cursor:pointer; }}
  .st-key-nav [data-testid="stRadioOption"] div:has(+ [data-testid="stMarkdownContainer"]) {{ display:none !important; }}
  .modebar-container {{ display:none !important; }}
  .st-key-nav label p {{ font-weight:550; color:{MUTED}; font-size:.9rem; }}
  .st-key-nav [data-selected="true"] {{ border-bottom-color:{PRIMARY} !important; }}
  .st-key-nav [data-selected="true"] p {{ color:{INK} !important; }}
  .st-key-nav {{ margin-bottom:.6rem; }}

  /* Cards: metrics and keyed containers. */
  [data-testid="stMetric"] {{ background:{SURFACE}; border:1px solid {LINE};
                              border-radius:12px; padding:.8rem 1rem; }}
  [data-testid="stMetricLabel"] p {{ font-size:.74rem; color:{MUTED};
                                     font-weight:550; }}
  [class*="st-key-card"] {{ background:{SURFACE}; border:1px solid {LINE};
                            border-radius:14px; padding:1rem 1.15rem; }}
  [data-testid="stExpander"] details {{ background:{SURFACE}; border-radius:12px; }}
  [data-testid="stCaptionContainer"] {{ color:{MUTED}; }}

  /* Pieces */
  .fp-pill {{ display:inline-block; padding:.12rem .55rem; border-radius:999px;
              font-size:.74rem; font-weight:600; line-height:1.5;
              white-space:nowrap; }}
  .fp-sub {{ color:{MUTED}; font-size:.8rem; }}
  .fp-mono {{ font-family:"JetBrains Mono", ui-monospace, monospace; }}
  .fp-co {{ display:flex; align-items:center; gap:.8rem; }}
  .fp-logo {{ width:44px; height:44px; border-radius:10px; border:1px solid {LINE};
              background:#fff; object-fit:contain; padding:4px; }}
  .fp-avatar {{ width:44px; height:44px; border-radius:10px; display:flex;
                align-items:center; justify-content:center; font-weight:700;
                color:#fff; font-size:.95rem; flex:none; }}
  .fp-name {{ font-size:1.3rem; font-weight:700; color:{INK};
              letter-spacing:-.02em; line-height:1.15; }}
  .fp-ind {{ background:{SURFACE}; border:1px solid {LINE}; border-radius:12px;
             padding:.85rem 1rem; height:100%; }}
  .fp-ind .k {{ font-size:.74rem; color:{MUTED}; font-weight:550; }}
  .fp-ind .v {{ font-size:1.45rem; font-weight:700; color:{INK};
                letter-spacing:-.02em; margin:.1rem 0 .15rem 0; }}
  .fp-ind .n {{ font-size:.76rem; color:{MUTED}; min-height:1.1rem; }}
  .fp-gauge {{ position:relative; height:6px; border-radius:6px;
               background:linear-gradient(90deg,#E9ECF3 0%,#E9ECF3 70%,
                 #FDE2CF 90%,#FBC7A6 100%); margin:.55rem 0 .2rem 0; }}
  .fp-gauge i {{ position:absolute; top:-4px; width:3px; height:14px;
                 border-radius:2px; background:{INK}; }}
  .fp-news {{ padding:.6rem 0; border-bottom:1px solid {LINE}; }}
  .fp-news:last-child {{ border-bottom:0; }}
  .fp-news a {{ color:{INK}; font-weight:550; text-decoration:none; }}
  .fp-news a:hover {{ color:{PRIMARY}; }}
  .fp-foot {{ margin-top:2rem; padding-top:.9rem; border-top:1px solid {LINE}; }}
  .fp-meter {{ height:8px; border-radius:8px; background:#E9ECF3; overflow:hidden;
               margin:.35rem 0 .25rem 0; }}
  .fp-meter span {{ display:block; height:100%; background:{PRIMARY}; }}
</style>
"""


#: Dark mode — the light theme repainted, nothing added. The base theme in
#: config.toml stays light (Streamlit's own widgets are painted from it), so
#: this sheet repaints the surfaces those widgets use; the components already
#: take their colours from the palette. Charts get the dark palette through
#: `chart()`. Dataframes are canvas-drawn from the base theme, so they are
#: flipped with a filter — the one trick here.
_DARK_CSS = """
<style>
  .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .stMain {
    background:#0F121A !important; color:#E6E8EF; }
  .stApp p, .stApp li, .stApp label, .stMarkdown, .stApp td, .stApp th,
  [data-testid="stWidgetLabel"] p { color:#E6E8EF; }
  .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color:#F2F3F8 !important; }
  .stApp a { color:#7B8BFF; }
  [data-testid="stCaptionContainer"], .fp-sub { color:#9098AB !important; }
  [data-testid="stMetricLabel"] p, .fp-ind .k, .fp-ind .n { color:#9098AB !important; }

  /* Cards keep their shape; only the surface changes. */
  [data-testid="stExpander"] details { border-color:#2A3040 !important; }
  [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
    color:#E6E8EF !important; }
  [data-testid="stExpander"] summary:hover p { color:#7B8BFF !important; }

  /* Badges: their light chips become dark chips with the same hue. */
  .fp-pill { filter: invert(1) hue-rotate(180deg) brightness(1.05); }

  /* Meters and gauges, from the light theme's tracks. */
  .fp-meter { background:#262C3A !important; }
  .fp-gauge { background: linear-gradient(90deg,#262C3A 0%,#262C3A 70%,
      #5A3A2A 90%,#8A4A26 100%) !important; }
  .fp-logo { border-color:#2A3040 !important; }

  /* Widgets painted from the light base theme. */
  [data-baseweb="select"] > div, [data-baseweb="input"], [data-baseweb="base-input"],
  .stApp input, .stApp textarea {
    background:#171B26 !important; color:#E6E8EF !important;
    border-color:#2A3040 !important; }
  [data-baseweb="select"] span { color:#E6E8EF !important; }
  [data-baseweb="select"] svg { fill:#9098AB !important; color:#9098AB !important; }
  [data-baseweb="popover"] > div, [data-baseweb="popover"] ul, [data-baseweb="menu"] {
    background:#171B26 !important; border-color:#2A3040 !important; }
  [data-baseweb="popover"] li { color:#E6E8EF !important; }
  [data-baseweb="popover"] li:hover, [data-baseweb="popover"] [aria-selected="true"] {
    background:#222838 !important; }
  [data-baseweb="tag"] { background:#262C3A !important; }
  [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-tertiary"] {
    background:#171B26 !important; color:#E6E8EF !important;
    border-color:#2A3040 !important; }
  [data-testid="stBaseButton-secondary"]:hover { border-color:#7B8BFF !important;
    color:#7B8BFF !important; }
  button[data-variant="segmented_control"] { background:#171B26 !important;
    color:#9098AB !important; border-color:#2A3040 !important; }
  button[data-variant="segmented_control"] p { color:inherit !important; }
  button[data-variant="segmented_control"][data-selected="true"] {
    background:rgba(123,139,255,.16) !important; color:#E6E8EF !important;
    border-color:#7B8BFF !important; }
  [data-testid="stCheckbox"] label > span + div { background:#3A4152 !important; }
  [data-testid="stCheckbox"] label[data-selected="true"] > span + div {
    background:#7B8BFF !important; }
  [data-testid="stAlert"] > div { background:rgba(123,139,255,.10) !important;
    border-color:rgba(123,139,255,.25) !important; }
  [data-testid="stAlert"] p { color:#E6E8EF !important; }
  [data-testid="stTooltipIcon"] svg { stroke:#9098AB; }

  /* Tables are drawn on a canvas from the light theme, so flip them whole. */
  [data-testid="stDataFrame"], [data-testid="stTable"] {
    filter: invert(.9) hue-rotate(180deg); }
</style>
"""


def inject_css() -> None:
    # st.html, not st.markdown: markdown parsing mangled some selectors.
    st.html(_css(palette()) + (_DARK_CSS if is_dark() else ""))


# --------------------------------------------------------------------------
# formatting
# --------------------------------------------------------------------------
def num(v, dp: int = 0) -> str:
    return "—" if v is None or pd.isna(v) else f"{v:,.{dp}f}"


def pct(v, dp: int = 2) -> str:
    return "—" if v is None or pd.isna(v) else f"{v * 100:.{dp}f}%"


def _zones() -> tuple[tuple[str, ZoneInfo], tuple[str, ZoneInfo]]:
    from app import data

    z = data.config()["dashboard"]["timezones"]
    return ((z["primary"]["label"], ZoneInfo(z["primary"]["tz"])),
            (z["secondary"]["label"], ZoneInfo(z["secondary"]["tz"])))


def _local(ts: int, zone: ZoneInfo) -> dt.datetime:
    return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).astimezone(zone)


def market_state(ts) -> str:
    try:
        return "market open" if is_market_open(int(ts)) else "market closed"
    except Exception:
        return ""


def when(ts, with_market: bool = True) -> str:
    """A time as a reader wants it: the market's clock first, theirs beside it.

    "20 Nov 15:30 ET · 02:00 IST (+1d) · market open". Stored values stay UTC;
    this converts at display only. The market flag is rule 7.
    """
    if ts is None or pd.isna(ts):
        return "—"
    (pl, pz), (sl, sz) = _zones()
    a, b = _local(ts, pz), _local(ts, sz)
    shift = (b.date() - a.date()).days
    out = (f"{a:%d %b %H:%M} {pl} · {b:%H:%M} {sl}"
           + (f" ({shift:+d}d)" if shift else ""))
    if with_market and (m := market_state(ts)):
        out += f" · {m}"
    return out


def when_parts(ts) -> tuple[str, str]:
    """(primary, secondary) strings for a two-line or two-column display."""
    if ts is None or pd.isna(ts):
        return "—", "—"
    (pl, pz), (sl, sz) = _zones()
    a, b = _local(ts, pz), _local(ts, sz)
    shift = (b.date() - a.date()).days
    return (f"{a:%d %b %H:%M} {pl}",
            f"{b:%H:%M} {sl}" + (f" {shift:+d}d" if shift else ""))


def when_columns(ts: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Vectorised `when_parts` for a whole column — a 50k-row log in one pass."""
    (pl, pz), (sl, sz) = _zones()
    t = pd.to_datetime(ts, unit="s", utc=True)
    a, b = t.dt.tz_convert(pz), t.dt.tz_convert(sz)
    shift = (b.dt.date - a.dt.date).map(lambda d: d.days if pd.notna(d) else 0)
    first = a.dt.strftime(f"%d %b %H:%M {pl}")
    second = b.dt.strftime(f"%H:%M {sl}") + shift.map(lambda d: f" {d:+d}d" if d else "")
    return first.fillna("—"), second.fillna("—")


def zone_label() -> str:
    return _zones()[0][0]


def utc(ts, with_market: bool = True) -> str:
    """Explicit UTC, kept for logs and tooltips where the raw clock matters."""
    if ts is None or pd.isna(ts):
        return "—"
    out = dt.datetime.fromtimestamp(int(ts), dt.timezone.utc).strftime(
        "%Y-%m-%d %H:%M UTC")
    if with_market and (m := market_state(ts)):
        out += " · " + m.replace("open", "OPEN")
    return out


def times(mult: float) -> str:
    return "—" if mult != mult else f"{mult:.1f}×"


# --------------------------------------------------------------------------
# strength — a multiple of threshold, never a probability
# --------------------------------------------------------------------------
def is_model(detector) -> bool:
    """FootprintNet's score is a logit, so a multiple of its cut means nothing."""
    return isinstance(detector, str) and detector.startswith("footprint_")


def strength(score: float, threshold: float,
             detector: str | None = None) -> tuple[str, str, float]:
    """(band key, words, multiple-of-threshold) for one alert.

    Not "confidence": these scores are not probabilities, so presenting one as
    "0.41 confident" would invent a calibration the number does not have.
    """
    if is_model(detector):
        return "model", "Model flag", float("nan")
    if not threshold:
        return "marginal", "Marginal", float("nan")
    mult = score / threshold
    for edge, words in _BANDS:
        if mult >= edge:
            return words.lower(), words, mult
    return "marginal", "Marginal", mult


def honest_rate(split: dict, hours: int) -> str:
    """Rule 8's calibration line, unscheduled first, never pooled alone."""
    if not split["resolved"] or split["pooled"] is None:
        return (f"No alert has both a closed {hours}-hour window and an "
                f"outcome on record, so there is no hit rate to quote.")
    return (
        f"**{split['unscheduled']} of {split['resolved']}** graded alerts "
        f"({pct(split['unscheduled_rate'], 1)}) were followed by an "
        f"**unscheduled** 8-K within {hours} hours (wall-clock); "
        f"**{split['scheduled']}** ({pct(split['scheduled_rate'], 1)}) by a "
        f"scheduled one. Any 8-K at all is {pct(split['pooled'], 1)} — never "
        f"quoted as one number. Alerts with no outcome on record are excluded.")


# --------------------------------------------------------------------------
# components
# --------------------------------------------------------------------------
def topbar(data_through: int | None) -> None:
    """Brand on the left; the clock in both zones and market state on the right."""
    now = int(dt.datetime.now(dt.timezone.utc).timestamp())
    a, b = when_parts(now)
    m = market_state(now)
    colour = ("#067647", "#DCFAE6") if m == "market open" else ("#475467", "#EEF0F4")
    through = (f'<span>Data through <b>{when_parts(data_through)[0]}</b></span>'
               f'<span style="opacity:.35">|</span>' if data_through else "")
    st.markdown(
        f'<div class="fp-top"><div class="fp-brand">{logo_svg()}<div>'
        f'<div class="fp-word">Footprints</div>'
        f'<div class="fp-tag">Unusual trading before SEC announcements</div>'
        f'</div></div><div class="fp-clock">{through}'
        f'<span>Now <b>{a.split(" ", 2)[2]}</b> · {b}</span>'
        f'{pill(m, *colour) if m else ""}</div></div>',
        unsafe_allow_html=True)


def pill(text: str, fg: str | None = None, bg: str = "#EEF0F4") -> str:
    fg = fg or palette()["MUTED"]
    return (f'<span class="fp-pill" style="color:{fg};background:{bg}">'
            f'{html.escape(text)}</span>')


def band_pill(key: str, words: str) -> str:
    fg, bg = _BAND_COLOURS.get(key, _BAND_COLOURS["marginal"])
    return pill(words, fg, bg)


def _initials(name: str) -> str:
    parts = [p for p in name.replace("&", " ").split() if p[:1].isalnum()]
    return ("".join(p[0] for p in parts[:2]) or name[:2]).upper()


def _avatar_colour(ticker: str) -> str:
    hues = ["#3F51D9", "#12A594", "#7C3AED", "#0E7490", "#B54708", "#475467"]
    return hues[sum(map(ord, ticker)) % len(hues)]


def avatar_html(ticker: str, name: str, logo: str | None) -> str:
    """Company logo, falling back to an initials badge if it fails to load."""
    badge = (f'<div class="fp-avatar" style="background:{_avatar_colour(ticker)}'
             f'{";display:none" if logo else ""}">{html.escape(_initials(name))}</div>')
    if not logo:
        return badge
    return (f'<img class="fp-logo" src="{html.escape(logo)}" alt="" '
            f'onerror="this.style.display=\'none\';'
            f'this.nextElementSibling.style.display=\'flex\'">' + badge)


def company_header(ticker: str, name: str, logo: str | None,
                   badges: str = "", sub: str = "") -> None:
    st.markdown(
        f'<div class="fp-co">{avatar_html(ticker, name, logo)}<div>'
        f'<div class="fp-name">{html.escape(name)} '
        f'<span class="fp-sub fp-mono">{html.escape(ticker)}</span></div>'
        f'<div style="margin-top:.3rem;display:flex;gap:.35rem;flex-wrap:wrap;'
        f'align-items:center">{badges}'
        f'{f"<span class=fp-sub>{html.escape(sub)}</span>" if sub else ""}'
        f'</div></div></div>', unsafe_allow_html=True)


def indicator(label: str, value: str, normal: str = "",
              percentile: float | None = None) -> str:
    """One indicator card: the value, its normal, and where it sits (0–100)."""
    gauge = ""
    if percentile is not None and percentile == percentile:
        p = max(0.0, min(100.0, float(percentile)))
        gauge = (f'<div class="fp-gauge"><i style="left:calc({p:.0f}% - 1.5px)">'
                 f'</i></div><div class="n">higher than {p:.0f}% of the past '
                 f'30 days</div>')
    return (f'<div class="fp-ind"><div class="k">{html.escape(label)}</div>'
            f'<div class="v">{html.escape(value)}</div>'
            f'<div class="n">{html.escape(normal)}</div>{gauge}</div>')


def section(title: str, explain: str = "") -> None:
    st.subheader(title, anchor=False)
    if explain:
        st.caption(explain)


def stat(col, label: str, value: str, note: str = "") -> None:
    col.metric(label, value, help=note or None)


def note(text: str) -> None:
    """A notice. MARKDOWN, not HTML — `st.info` escapes tags."""
    st.info(text)


def chart(fig: go.Figure, height: int = 240, ylab: str = "",
          legend: bool = False) -> go.Figure:
    """The one chart template: Inter, light grid, transparent background."""
    INK, MUTED, LINE, GRID = (palette()[k] for k in ("INK", "MUTED", "LINE", "GRID"))
    hover = (dict(bgcolor="#171B26", bordercolor="#2A3040") if is_dark() else {})
    fig.update_layout(
        height=height, margin=dict(t=14, b=30, l=6, r=6),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color=INK),
        showlegend=legend, hovermode="x unified",
        hoverlabel=dict(font=dict(family="Inter, sans-serif",
                                  **({"color": INK} if is_dark() else {})), **hover),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0,
                    font=dict(size=11, color=MUTED)),
        xaxis=dict(title="", showgrid=False, zeroline=False,
                   linecolor=LINE, tickfont=dict(color=MUTED)),
        yaxis=dict(title=dict(text=ylab, font=dict(size=11, color=MUTED)),
                   showgrid=True, gridcolor=GRID, zeroline=False,
                   tickfont=dict(color=MUTED), automargin=True),
    )
    return fig


def _month(m) -> str:
    try:
        return dt.datetime.strptime(str(m), "%Y-%m").strftime("%B %Y")
    except ValueError:
        return str(m)


def budget_strip(b: dict) -> None:
    """Rule 6: the budget and how much of it is spent, always visible."""
    used, allow = b["used"], b["allowance"]
    INK = palette()["INK"]
    share = (used / allow) if allow else None
    bar = (f'<div class="fp-meter"><span style="width:{min(share, 1) * 100:.1f}%">'
           f'</span></div>' if share is not None else "")
    st.markdown(
        f'<div class="fp-sub"><b style="color:{INK}">Alert budget</b> '
        f'{b["rate"]} / stock / month · <b style="color:{INK}">{num(used)} of '
        f'{num(allow)} spent in {_month(b["month"])}</b> by the busiest detector'
        + (f" ({pct(share, 1)})" if share is not None else
           " — universe unknown without the local database")
        + f'</div>{bar}', unsafe_allow_html=True)


def disclaimer() -> None:
    """Rule 9 — on every screen (the shell calls this once per page)."""
    st.caption(DISCLAIMER)
