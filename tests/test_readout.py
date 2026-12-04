import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from readout.clean import clean, hourly_srm_scan, parse_timestamps  # noqa: E402
from readout.simulate import simulate  # noqa: E402
from readout.stats import mde, sample_size, srm_test, two_proportion  # noqa: E402


def test_parse_mixed_formats():
    s = pd.Series(["2017-01-05 10:20:30.123456", "05/01/2017 10:20", "1483611630"])
    out = parse_timestamps(s)
    assert out.notna().all()
    assert (out.dt.date == pd.Timestamp("2017-01-05").date()).all()


def test_two_proportion_matches_statsmodels_formula():
    r = two_proportion(1200, 10_000, 1300, 10_000)
    assert r["abs_lift"] == pytest.approx(0.01)
    assert r["abs_ci"][0] < 0.01 < r["abs_ci"][1]
    assert 0.02 < r["p_value"] < 0.04  # z is about 2.14


def test_srm_detects_imbalance():
    assert srm_test(50_000, 50_100)["flag"] is False
    assert srm_test(50_000, 48_500)["flag"] is True


def test_mde_and_sample_size_are_consistent():
    n = sample_size(0.12, 0.005)
    assert mde(n, 0.12) == pytest.approx(0.005, rel=0.05)


@pytest.fixture(scope="module")
def cleaned():
    raw, truth = simulate(n_users=60_000, seed=3)
    df, audit = clean(raw)
    return raw, truth, df, audit


def test_cleaning_removes_injected_defects(cleaned):
    raw, truth, df, audit = cleaned
    assert df.user_id.is_unique
    assert not (df.user_id >= 990_000).any()  # bots gone
    expected = np.where(df.group == "control", "old_page", "new_page")
    assert (df.landing_page == expected).all()
    assert df.converted.isin([0, 1]).all()
    a = audit.to_frame().set_index("step")
    assert a.loc["drop bot-like users", "note"].startswith("40 users")


def test_outage_window_is_found(cleaned):
    _, truth, df, _ = cleaned
    w = hourly_srm_scan(df)
    assert len(w) == 1
    assert str(w.iloc[0].start) == truth["outage_window"][0]
    assert str(w.iloc[0].end) == truth["outage_window"][1]
