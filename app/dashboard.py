"""The dashboard shell: brand bar, page tabs, budget and disclaimer.

    .venv/bin/streamlit run app/dashboard.py

Read-only throughout: it opens the database read-only and calls no collector,
so it cannot move the frozen snapshot or spend an API quota. The theme
(type, colour, radius) is in `.streamlit/config.toml`; components in `ui.py`.

Every page is wrapped here so the budget (rule 6) and the disclaimer (rule 9)
cannot be forgotten by a page.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import data, screens, ui  # noqa: E402

#: Reading order: the finding, the queue, one case, the record, the method.
PAGES = {
    "Overview": screens.overview,
    "Alerts": screens.alerts,
    "Company": screens.company,
    "Live record": screens.live_record,
    "Methodology": screens.methodology,
}
LOGO = Path(__file__).parent / "assets" / "logo.svg"


def main() -> None:
    st.set_page_config(page_title="Footprints — pre-announcement trading",
                       page_icon=str(LOGO) if LOGO.exists() else None,
                       layout="wide", initial_sidebar_state="collapsed")
    ui.inject_css()

    # The page lives in the URL too, so a view can be bookmarked or shared.
    if "nav" not in st.session_state:
        asked = st.query_params.get("page")
        st.session_state["nav"] = asked if asked in PAGES else "Overview"

    with st.spinner("Loading the alert log…"):
        alerts = data.alerts()
    sound = data.counted(alerts)
    ui.topbar(int(sound["ts_utc"].max()) if not sound.empty else None)
    page = st.radio("Page", list(PAGES), key="nav", horizontal=True,
                    label_visibility="collapsed")
    st.query_params["page"] = page

    PAGES[page]()

    st.markdown('<div class="fp-foot"></div>', unsafe_allow_html=True)
    ui.budget_strip(data.budget_line(alerts))
    st.caption(ui.DISCLAIMER)


if __name__ == "__main__":
    main()
