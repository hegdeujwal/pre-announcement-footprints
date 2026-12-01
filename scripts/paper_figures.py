"""Draw the paper's Fig. 5 and Fig. 6 from the committed result tables.

Fig. 5  closing-hour lift on the post-study holdout, every Table 5 detector,
        scheduled and unscheduled side by side (horizontal bars).
Fig. 6  lift (top) and median lead (bottom) against the alert budget, closing-
        hour windows of the holdout; volume z-score raw and time-of-day
        adjusted, FootprintNet (pretrained, mean of five seeds) and the
        stock-only prior.

Reads results/ only (CSV), so it needs no database and no model. FootprintNet
rows are the mean over seeds, as in Table 5.

Usage:
  python scripts/paper_figures.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
REVIEWER = REPO / "results" / "reviewer" / "holdout"
FPN = REPO / "results" / "footprint-net" / "holdout"
SLICES = ("scheduled", "unscheduled")

# Table 5 order, top to bottom; (row label, detector group, source table).
FIG5_ROWS = [
    ("Clock only", "clock_only", "reviewer"),
    ("Calendar (weekday)", "calendar_weekday", "reviewer"),
    ("Calendar (weekday × quarter)", "calendar_weekday_quarter", "reviewer"),
    ("Stock-only prior", "ticker_prior", "reviewer"),
    ("Volume z-score", "volume_zscore", "reviewer"),
    ("CUSUM", "cusum", "reviewer"),
    ("Volume z-score (tod adj.)", "volume_zscore_tod", "reviewer"),
    ("CUSUM (tod adj.)", "cusum_tod", "reviewer"),
    ("Gradient boosting", "gradient_boosting", "reviewer"),
    ("Gradient boosting (tuned)", "gradient_boosting_tuned", "reviewer"),
    ("FootprintNet (surprise)", "footprint_surprise", "fpn"),
    ("FootprintNet (scratch)", "footprint_scratch", "reviewer"),
    ("FootprintNet (pretrained)", "footprint_pretrained", "reviewer"),
    ("FootprintNet (pretrained, no clock)", "footprint_pretrained_noclock", "reviewer"),
]

# Fig. 6 series: (legend label, group, colour, line style, marker).
FIG6_SERIES = [
    ("Volume z-score", "volume_zscore", "#2a7ae2", "-", "o"),
    ("Volume z-score (time-of-day adjusted)", "volume_zscore_tod", "#f07030", "--", "s"),
    ("FootprintNet (pretrained, mean of 5 seeds)", "footprint_pretrained", "#10b090", "-.", "^"),
    ("Stock-only prior", "ticker_prior", "#7a5cc0", ":", "D"),
]

SCHED_COLOUR, UNSCHED_COLOUR = "#4a6fd0", "#f0a040"


def group_of(name: str) -> str:
    return re.sub(r"\[s\d+\]$", "", name)


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.size": 10, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#e3e3e3",
        "axes.edgecolor": "#555555", "axes.axisbelow": True,
        "savefig.dpi": 300, "savefig.bbox": "tight"})


def closing_lift(path: Path) -> pd.DataFrame:
    t = pd.read_csv(path)
    t = t[t["slice"].isin(SLICES)].assign(group=lambda d: d["baseline"].map(group_of))
    return t.groupby(["group", "slice"])["lift"].mean().unstack("slice")


def fig5(out: Path) -> None:
    lifts = {"reviewer": closing_lift(REVIEWER / "comparison_same_hour.csv"),
             "fpn": closing_lift(FPN / "comparison_same_hour.csv")}
    rows = [(label, lifts[src].loc[g]) for label, g, src in FIG5_ROWS]
    fig, ax = plt.subplots(figsize=(7.0, 5.6))
    h = 0.38
    for i, (label, v) in enumerate(rows):
        y = len(rows) - 1 - i
        for dy, s, c in ((h / 2, "scheduled", SCHED_COLOUR), (-h / 2, "unscheduled", UNSCHED_COLOUR)):
            ax.barh(y + dy, v[s], height=h, color=c, label=s.capitalize() if i == 0 else None)
            ax.text(max(v[s], 1.0) + 0.06, y + dy, f"{v[s]:.2f}", va="center", fontsize=7.5, color="#333333")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.axvline(1.0, color="#555555", ls=":", lw=1)
    ax.text(1.03, -0.95, "chance", fontsize=8, color="#555555")
    ax.set_xlabel("Lift over chance (holdout, closing-hour windows)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(max(v) for _, v in rows) * 1.12)
    ax.set_ylim(-1.1, len(rows) - 0.4)
    ax.legend(loc="upper right", frameon=False)
    fig.savefig(out / "fig_lift.png")
    plt.close(fig)


def fig6(out: Path) -> None:
    b = pd.read_csv(REVIEWER / "budget_curve.csv")
    b = b[b["view"] == "closing_bar"].assign(group=lambda d: d["baseline"].map(group_of))
    mean = b.groupby(["group", "slice", "budget"])[["lift", "median_lead_trading_h"]].mean()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.6))
    for col, s in enumerate(SLICES):
        for row, (metric, ylabel) in enumerate((("lift", "Lift over chance"),
                                                ("median_lead_trading_h", "Median lead (trading hours)"))):
            ax = axes[row, col]
            for label, g, c, ls, m in FIG6_SERIES:
                d = mean.loc[(g, s)]
                ax.plot(d.index, d[metric], color=c, ls=ls, marker=m, ms=4.5, lw=1.6, label=label)
            ax.set_xscale("log", base=2)
            ax.set_xticks([0.5, 1, 2, 4, 8])
            ax.set_xticklabels(["0.5", "1", "2", "4", "8"])
            ax.minorticks_off()
            ax.set_ylabel(ylabel)
            ax.set_xlabel("Alert budget (alerts per stock-month)")
            if row == 0:
                ax.set_title(f"{s.capitalize()} filings")
                ax.axhline(1.0, color="#555555", ls=":", lw=1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fig.savefig(out / "fig_budget.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(REPO / "paper" / "figures"))
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    style()
    fig5(out)
    fig6(out)
    print(f"wrote {out / 'fig_lift.png'} and {out / 'fig_budget.png'}")


if __name__ == "__main__":
    main()
