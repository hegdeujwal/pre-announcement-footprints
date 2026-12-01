"""Paper review round 3: CUSUM boundary check, sector holdout, reference choice."""

import copy

import pandas as pd
import pytest

from src.baselines import cusum_boundary_check as C
from src.baselines import reviewer_review as R
from src.eval.lift_ci import paired_intervals
from src.pipeline.sector_benchmark import holdout_summary
from src.utils.config import load_config


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config())


def test_boundary_check_scores_every_configured_boundary_at_the_study_drift(cfg):
    models = C.detectors(cfg)
    names = [m.name for m in models]
    assert names[:2] == ["always_quiet", "volume_zscore"]
    cusums = models[2:]
    assert [m.threshold_h for m in cusums] == [float(h) for h in
                                               cfg["baselines"]["cusum_boundary_check"]["thresholds"]]
    assert {m.drift for m in cusums} == {float(cfg["baselines"]["cusum"]["drift"])}
    assert 1.5 in [m.threshold_h for m in cusums]  # the Table 4 row it must reproduce


def test_events_override_is_holdout_only(cfg):
    with pytest.raises(ValueError):
        R.load_frame(cfg, conn=None, split="val", events_path="x.parquet")


def test_holdout_summary_counts_both_spy_only_and_sector_only():
    spy = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "usable": [1, 1, 0, 0],
                        "is_scheduled": [1, 0, 1, 0]})
    sec = pd.DataFrame({"event_id": ["a", "b", "c", "d"], "usable": [1, 0, 1, 0]})
    s = holdout_summary(spy, sec).set_index("slice")
    assert s.loc["all", ["usable_spy", "usable_sector", "both", "spy_only",
                         "sector_only"]].tolist() == [2, 2, 1, 1, 1]
    assert s.loc["scheduled", "sector_only"] == 1
    assert s.loc["unscheduled", "spy_only"] == 1


def test_paired_intervals_accept_any_reference_present():
    rows = []
    for det, alerted in (("a", [True, True, False, False]), ("b", [True, False, True, False])):
        for i, (t, pos, sch) in enumerate([("X", True, True), ("X", False, None),
                                           ("Y", True, False), ("Y", False, None)]):
            rows.append({"detector": det, "window_id": str(i), "ticker": t,
                         "is_positive": pos, "is_scheduled": sch,
                         "peak_score": 1.0, "alerted": alerted[i]})
    w = pd.DataFrame(rows)
    out = paired_intervals(w, ["b"], n_boot=50, seed=0)
    assert set(out["reference"]) == {"b"} and set(out["detector"]) == {"a"}
    with pytest.raises(ValueError):
        paired_intervals(w, ["missing"], n_boot=10, seed=0)
