"""Reviewer items: the gradient-boosting grid and the tod-CUSUM guard."""

import copy

import pytest

from src.baselines import gb_tune as G
from src.baselines import reviewer_review as R
from src.utils.config import load_config


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config())


def test_grid_is_the_full_product_of_the_configured_values(cfg):
    g = G.grid(cfg)
    knobs = cfg["baselines"]["gradient_boosting"]["tune_grid"]
    assert len(g) == len(knobs["n_estimators"]) * len(knobs["max_depth"]) * \
        len(knobs["learning_rate"])
    assert {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05} in g


def test_with_params_leaves_the_published_config_alone(cfg):
    out = G.with_params(cfg, {"n_estimators": 800})
    assert out["baselines"]["gradient_boosting"]["n_estimators"] == 800
    assert cfg["baselines"]["gradient_boosting"]["n_estimators"] == 400


def test_review_refuses_an_untuned_tod_cusum(cfg):
    cfg["baselines"]["cusum_tod"].update(drift=None, threshold=None)
    rows = R.detectors(cfg, cfg, seeds=[], conn=None)
    with pytest.raises(SystemExit):
        for _ in rows:
            pass


def test_sector_etf_takes_the_longest_prefix():
    from src.pipeline.sector_benchmark import sector_etf
    m = {"28": "XLB", "283": "XLV", "2844": "XLP"}
    assert sector_etf("2834", m) == "XLV"
    assert sector_etf("2844", m) == "XLP"
    assert sector_etf("2810", m) == "XLB"
    assert sector_etf("9999", m) is None
    assert sector_etf(None, m) is None
