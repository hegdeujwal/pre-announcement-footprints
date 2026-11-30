"""Reviewer item #4: the calendar-only null, and FootprintNet without clock inputs."""

import copy

import numpy as np
import pandas as pd
import pytest

from src.baselines.calendar_only import CalendarOnly, calendar_keys
from src.utils.config import load_config
from src.utils.timeutils import iso_utc_to_ts

HOUR = 3600


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config())


def test_keys_use_new_york_weekday_and_week_of_quarter():
    # 2025-10-01 is a Wednesday and the first day of Q4; 2025-10-15 is week 2.
    ts = [iso_utc_to_ts("2025-10-01T19:30:00Z"), iso_utc_to_ts("2025-10-15T19:30:00Z")]
    assert list(calendar_keys(ts, ["weekday"])) == ["2", "2"]
    assert list(calendar_keys(ts, ["weekday", "week_of_quarter"])) == ["2|0", "2|2"]


def test_unknown_field_is_refused():
    with pytest.raises(ValueError):
        calendar_keys([0], ["moon_phase"])


def train_frame():
    """Positives whose final bar is always a Thursday; one quiet Monday bar."""
    rows = []
    for i, day in enumerate(["2025-10-02", "2025-10-09", "2025-10-16"]):
        for h in (18, 19):
            rows.append({"window_id": f"p{i}", "ticker": "A",
                         "ts_utc": iso_utc_to_ts(f"{day}T{h}:30:00Z"), "t0_utc": 1})
    rows.append({"window_id": "q", "ticker": "A",
                 "ts_utc": iso_utc_to_ts("2025-10-06T15:30:00Z"), "t0_utc": None})
    return pd.DataFrame(rows)


def test_rate_puts_the_filing_weekday_first_and_never_crosses_buckets(cfg):
    lo, hi = iso_utc_to_ts("2025-10-01T00:00:00Z"), iso_utc_to_ts("2025-11-01T00:00:00Z")
    model = CalendarOnly(cfg, "calendar_weekday").fit(train_frame(), lo, hi)
    assert model.rate.idxmax() == "3"                      # Thursday
    assert model.rate["0"] == 0.0                          # Mondays saw no filing
    thu = [iso_utc_to_ts(f"2025-11-{d:02d}T19:30:00Z") for d in (6, 13, 20)]
    mon = [iso_utc_to_ts(f"2025-11-{d:02d}T19:30:00Z") for d in (3, 10, 17)]
    s = model.score(pd.DataFrame({"ts_utc": thu + mon}))
    assert s.iloc[:3].min() > s.iloc[3:].max()            # jitter never reorders buckets
    assert s.iloc[:3].nunique() == 3                       # but breaks ties inside one


def test_unknown_variant_is_refused(cfg):
    with pytest.raises(ValueError):
        CalendarOnly(cfg, "calendar_moon")


def test_score_before_fit_is_refused(cfg):
    with pytest.raises(RuntimeError):
        CalendarOnly(cfg).score(pd.DataFrame({"ts_utc": [0]}))


# -- FootprintNet without clock inputs ------------------------------------

def bars(cfg):
    from src.baselines import footprint_net as F
    ts = [iso_utc_to_ts("2025-10-01T13:30:00Z") + i * HOUR for i in range(7)]
    df = pd.DataFrame({c: np.arange(7.0) for c in F.knobs(cfg)["channels"]})
    return df.assign(ts_utc=ts)


def test_clock_inputs_set_the_input_width(cfg):
    from src.baselines import footprint_net as F
    n = len(F.knobs(cfg)["channels"])
    assert F.bar_inputs(bars(cfg), cfg).shape[1] == n + 2
    assert F.bar_inputs(bars(cfg), cfg, clock=[]).shape[1] == n
    assert F.bar_inputs(bars(cfg), cfg, clock=["weekday"]).shape[1] == n + 1


def test_without_clock_changes_only_the_clock_list(cfg):
    from src.baselines import footprint_train as T
    out, suffix = T.without_clock(cfg)
    assert out["baselines"]["footprint_net"]["clock_inputs"] == []
    assert cfg["baselines"]["footprint_net"]["clock_inputs"] == ["bars_to_close", "weekday"]
    assert suffix == "-noclock"
    assert T.run_name(42, "scratch", 1.0, suffix) == "s42-scratch-noclock"
    assert T.run_name(42, "scratch", 0.25) == "s42-scratch-f25"


def test_unknown_clock_input_is_refused(cfg):
    from src.baselines import footprint_net as F
    cfg["baselines"]["footprint_net"]["clock_inputs"] = ["moon_phase"]
    with pytest.raises(ValueError):
        F.clock_inputs(cfg)


def test_noclock_run_trains_and_scores_without_clock(cfg, tmp_path):
    pytest.importorskip("torch")
    from src.baselines import footprint_net as F
    from src.baselines import footprint_train as T
    from tests import test_footprint_net as TF
    small = copy.deepcopy(cfg)
    k = small["baselines"]["footprint_net"]
    k.update(length=TF.L, hidden=8, threads=1, runs_dir=str(tmp_path / "runs"))
    k["pretrain"].update(windows_per_epoch=256, epochs=1, batch=64, warmup=2)
    k["finetune"].update(epochs=1, batch=64, negatives_per_positive=3, patience=3)
    noclock, suffix = T.without_clock(small)
    fr = TF.frame(noclock)
    data = T.Prepared(fr, noclock, int(fr["ts_utc"].quantile(0.8)))
    assert data.X.shape[1] == len(k["channels"])
    run = tmp_path / "runs" / T.run_name(42, "scratch", 1.0, suffix)
    man = T.finetune(data, noclock, 42, run, None, log=lambda *_: None)
    assert man["clock_inputs"] == []
    # Scored under the ORIGINAL config: the run's manifest, not the config, decides.
    det = F.FootprintDetector(small, run, "detect")
    assert det.clock == []
    assert det.score(fr.head(200)).notna().any()
