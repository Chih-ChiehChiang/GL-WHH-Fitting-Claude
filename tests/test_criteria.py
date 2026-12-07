import numpy as np
import pytest

from hc2.criteria import crossing, zero_crossing
from hc2.pipeline import analyse_file
from hc2.session import Settings


def test_crossing_linear_interpolation():
    x = np.array([8.0, 7.0, 6.0, 5.0])
    y = np.array([10.0, 9.0, 3.0, 0.0])
    c = crossing(x, y, 6.0)
    assert c.x == pytest.approx(6.5)
    assert c.resolution == pytest.approx(1.0)
    # first vs last crossing
    y2 = np.array([10.0, 4.0, 8.0, 0.0])
    assert crossing(x, y2, 6.0, "first").x == pytest.approx(7 + 1 / 3)
    assert crossing(x, y2, 6.0, "last").x == pytest.approx(5.75)


def test_zero_crossing_and_reentrant_tail():
    x = np.arange(10.0, 0.0, -1.0)  # 10 .. 1
    R = np.array([5, 4, 2, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0])
    z = zero_crossing(x, R, 0.1)
    assert z.n_reentrant == 1
    # last point above threshold is x = 5 (R = 0.3), next x = 4 (R = 0)
    assert z.x == pytest.approx(5 - 0.2 / 0.3)


def test_rt_fifty_percent_equals_true_tc(rt, truth):
    tab = rt.criteria[rt.criteria["channel"] == "Ch2"]
    H = tab["fixed_mean"].to_numpy()
    true = truth.tc_a_of_h(np.round(H, 3))
    assert np.allclose(tab["50%Rn"], true, atol=0.005)
    # ordering T90 > T50 > T10 > T0 and no flags
    assert (tab["90%Rn"] > tab["50%Rn"]).all() and (tab["50%Rn"] > tab["10%Rn"]).all()
    assert (tab["10%Rn"] > tab["R=0"]).all()
    assert (tab["flags"] == "").all()
    assert (tab["n re-entrant"] == 0).all()


def test_rh_fifty_percent_equals_true_hc2(rh, truth):
    tab = rh.criteria[(rh.criteria["channel"] == "Ch2") & (rh.criteria["branch"] == "up+")]
    true = truth.hc2_a(tab["setpoint"].to_numpy())
    # Rn at +8 T includes the odd-in-H term (+8 %), so 50 % of that Rn sits slightly higher
    assert np.allclose(tab["50%Rn"], true, atol=0.02)
    assert (tab["90%Rn"] > tab["50%Rn"]).all()


def test_zero_threshold_from_hold(rt, truth):
    fl = rt.floors["Ch2"]
    assert fl.source == "base-T hold"
    assert fl.sd == pytest.approx(truth.noise_frac * truth.rn_a, rel=0.15)


def test_absolute_and_manual_settings(synth_dir):
    s = Settings()
    s.criteria.absolute = [5.0]
    s.criteria.zero.method = "absolute"
    s.criteria.zero.absolute = 0.5
    s.rn_default.method = "manual"
    s.rn_default.manual_value = 100.0
    a = analyse_file(synth_dir / "synthetic_RT.csv", s, do_fits=False)
    assert "5Ohm" in a.criteria.columns
    assert (a.criteria["Rn (Ohm)"] == 100.0).all()
    assert a.floors["Ch2"].threshold == 0.5


def test_window_linear_rn(synth_dir, truth):
    s = Settings()
    s.rn_default.method = "window_linear"
    s.rn_default.window = (6.5, 8.0)
    a = analyse_file(synth_dir / "synthetic_RT.csv", s, do_fits=False)
    rn = a.rn["Ch2"][a.curves["Ch2"][0].id]
    # extrapolated normal state follows the 0.2 %/K slope
    assert rn.profile[0] == pytest.approx(truth.rn_a, rel=1e-3)
    assert np.ptp(rn.profile) > 0.5
